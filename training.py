import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from gymnasium.wrappers import RecordEpisodeStatistics, RecordVideo
from torch.distributions.categorical import Categorical
import tqdm


class Policy(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.linear = nn.Sequential(
            nn.Linear(4, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 2),
        ).to(device=device)

    def forward(self, obs):
        return self.linear(obs)

    def reinforce_loss(self, buffer) -> torch.Tensor:
        loss = 0
        for rewards, action_log_probs in buffer:
            loss += torch.sum(rewards) * torch.sum(action_log_probs)

        return -loss / len(buffer)


def train(
    epochs,
    batch_size,
    model_path=None,
):

    num_envs = 8
    envs = gym.vector.SyncVectorEnv(
        [
            lambda: RecordEpisodeStatistics(gym.make("CartPole-v1"))
            for _ in range(num_envs)
        ],
        autoreset_mode=gym.vector.AutoresetMode.NEXT_STEP,
    )

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print("device:", device)

    model = Policy(device=device)
    if model_path:
        model.load_state_dict(torch.load(model_path, weights_only=True))
        print("model loaded from checkpoint")

    model.train()

    optimizer = torch.optim.AdamW(params=model.parameters(), lr=1e-2)

    try:
        # an epoch
        for e in range(epochs):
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
                actions_logits = model(observations_tensor)
                assert actions_logits.size(0) == num_envs

                actions_dist = Categorical(logits=actions_logits)
                actions = actions_dist.sample()
                actions_log_prob = actions_dist.log_prob(torch.as_tensor(actions))

                assert len(actions_log_prob) == len(actions)

                new_observations, rewards, terminations, truncations, _ = envs.step(
                    actions.cpu().numpy()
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
            loss = model.reinforce_loss(buffer)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            torch.save(model.state_dict(), f"./checkpoints/{time.time()}.pt")
            if e % 5 == 0:
                eval(model, device)
            print(f"epoch {e} done")
    finally:
        envs.close()
    return


def eval(model, device, iterations=100):
    env = RecordVideo(
        gym.make("CartPole-v1", render_mode="rgb_array"),
        video_folder="./videos",
        episode_trigger=lambda i: i + 1 % 50 == 0,
    )
    rewards = []
    for i in range(iterations):
        obs, _ = env.reset()
        done = False
        reward = 0
        while not done:
            logits = model(torch.tensor(obs, device=device))
            dist = Categorical(logits=logits)
            action = dist.sample().to("cpu").numpy()
            obs, r, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            reward += r
        rewards.append(reward)
    env.close()
    print(np.mean(rewards))
