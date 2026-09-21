import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from gymnasium.wrappers import RecordEpisodeStatistics, RecordVideo, ClipAction
from torch.distributions.normal import Normal
import tqdm
from collections import defaultdict


class Reporter:
    def __init__(self, report_type="mean", timeit=False) -> None:
        self.timeit = timeit
        self.records = defaultdict(float)
        self.counter = defaultdict(int)
        self.type = report_type

    def update(self, name, x):
        if self.type == "mean":
            val = self.records[name]
            new_val = val + (1 / (self.counter[name] + 1) * (x - val))
            self.records[name] = new_val
            self.counter[name] += 1

    def report(self):
        for k in self.records.keys():
            print(f"{self.type} {k} records:", self.records[k])


class Policy(nn.Module):
    def __init__(self, state_dim, action_dim, device, hidden_dim=32):
        super().__init__()
        self.linear = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim * 2),
        ).to(device=device)

    def forward(self, obs):
        return self.linear(obs)

    def reinforce_loss(self, buffer) -> torch.Tensor:
        loss = 0
        for rewards, action_log_probs in buffer:
            loss += torch.sum(rewards) * torch.sum(action_log_probs)

        return -loss / len(buffer)


def tempreature_schedule(epoch, max_epoch, start=3, end=1, decay_fraction=0.5):
    if epoch > max_epoch * decay_fraction:
        return end

    return start - (epoch / (max_epoch * decay_fraction)) * (start - end)


def train(
    env_id,
    device,
    epochs,
    batch_size,
    model_path=None,
    num_envs=5,
    hidden_dim=32,
    learning_rate=1e-2,
    max_grad_norm=2,
    temperature_start=3,
    temperature_end=1,
    temperature_decay_fraction=0.5,
):

    def make_env(env_id, i, video_folder):
        capture_video = False
        if i == 0:
            capture_video = True

        def env_maker():
            env = gym.make(env_id, render_mode="rgb_array")
            env = ClipAction(env)
            env = RecordEpisodeStatistics(env)
            if capture_video:
                env = RecordVideo(
                    env,
                    video_folder=video_folder,
                    episode_trigger=lambda i: i % 200 == 0,
                    name_prefix=f"{env_id}_",
                )
            return env

        return env_maker

    envs = gym.vector.SyncVectorEnv(
        [make_env(env_id, n, video_folder="./videos/") for n in range(num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.NEXT_STEP,
    )

    action_space = np.prod(envs.single_action_space.shape)
    state_space = np.prod(envs.single_observation_space.shape)
    model = Policy(
        state_dim=state_space,
        action_dim=action_space,
        device=device,
        hidden_dim=hidden_dim,
    )
    if model_path:
        model.load_state_dict(torch.load(model_path, weights_only=True))
        print("model loaded from checkpoint")

    model.train()

    optimizer = torch.optim.AdamW(params=model.parameters(), lr=learning_rate)

    try:
        # an epoch
        for e in range(epochs):
            print(f"EPOCH {e+1} Started...")
            buffer = []
            eps_rewards = [
                torch.tensor([], dtype=torch.float32) for _ in range(num_envs)
            ]
            eps_action_log_probs = [
                torch.tensor([], dtype=torch.float32) for _ in range(num_envs)
            ]

            episode_end = np.zeros(envs.num_envs, dtype=bool)
            observations, _ = envs.reset()
            # a batch
            pbar = tqdm.tqdm(total=batch_size)

            while (
                len(buffer) < batch_size
            ):  # while the size of the buffer is less than what we need.
                observations_tensor = torch.tensor(observations, device=device)
                out = model(observations_tensor)

                # shape is (num_envs, 2)
                loc = out[:, 0] + 1e-5

                # scale the temp to explore more at the beginning and less at the end of training
                temp = tempreature_schedule(
                    e,
                    epochs,
                    temperature_start,
                    temperature_end,
                    temperature_decay_fraction,
                )
                scale = torch.square(out[:, 1]) + 1e-5
                scale = scale * temp

                # reporter.update("loc", loc[0].item())
                # reporter.update("scale", scale[0].item())

                actions_dist = Normal(loc=loc, scale=scale)
                actions = actions_dist.sample()
                actions_log_prob = actions_dist.log_prob(torch.as_tensor(actions))

                assert len(actions_log_prob) == len(actions)

                new_observations, rewards, terminations, truncations, _ = envs.step(
                    actions.detach().cpu().numpy()
                )
                episode_end = np.logical_or(terminations, truncations)

                observations = new_observations

                # Store the data
                for i in range(num_envs):
                    eps_rewards[i] = torch.cat(
                        (eps_rewards[i], torch.as_tensor(rewards[i]).unsqueeze(0))
                    )

                    eps_action_log_probs[i] = torch.cat(
                        (
                            eps_action_log_probs[i],
                            torch.as_tensor(actions_log_prob[i]).unsqueeze(0),
                        )
                    )
                    # add to buffer if episode_end
                    if episode_end[i]:
                        buffer.append(
                            (
                                eps_rewards[i].to(device, dtype=torch.float32),
                                eps_action_log_probs[i].to(device),
                            )
                        )
                        pbar.update(1)
                        # empty the storage for the next episode
                        eps_rewards[i] = torch.tensor([], dtype=torch.float)
                        eps_action_log_probs[i] = torch.tensor([], dtype=torch.float)

            pbar.close()
            print(
                "mean reward for this batch:",
                np.mean([torch.sum(r).cpu() for r, _ in buffer]),
            )
            # reporter.report()

            loss = model.reinforce_loss(buffer)
            print("loss:", loss.item())
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            # torch.save(model.state_dict(), f"./checkpoints/{env_id}_{time.time()}.pt")

    finally:
        envs.close()

    return
