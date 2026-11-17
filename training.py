import time
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium.wrappers import RecordEpisodeStatistics, RecordVideo, ClipAction
from torch.distributions.normal import Normal
import tqdm
from collections import defaultdict
from operator import itemgetter

# todo:
# keep the size of the buffer fixed and sample from buffer.
# Like, sample train for a couple of iterations, then generate trajectories again.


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


class ReplayBuffer:
    def __init__(self, max_size, sampling="random"):
        # fix size of the buffer
        self.max_size = max_size
        # uniform prob over the samples
        self.sampling = sampling
        # simple database
        self.data = []

    def extend(self, newd):
        self.data.extend(newd)
        self.data = self.data[-self.max_size :]

    def sample(self, size):
        l = len(self.data)
        indices = np.random.randint(low=0, high=len(self.data), size=size)
        return itemgetter(*indices)(self.data)

    def __len__(self):
        return len(self.data)


# Policy optimization
class Policy(nn.Module):
    def __init__(self, state_dim, action_dim, device, hidden_dim=32):
        super().__init__()
        # parametarized policy
        self.linear = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
        ).to(device=device)

    def forward(self, obs):
        # get the mean of the multi-dim gaussian dist.
        # STD is fix
        return self.linear(obs)

    def reinforce_loss(self, batch) -> torch.Tensor:
        # estimate Q value function with MC sampling
        # the MC return estimation needs to be computed starting from each action.
        # the weighting should be equal for each "step". Normalization shouldn't be on episodes, but steps.

        loss = 0
        batch_rewards = batch[0]
        batch_aprobs = batch[1]
        batch_size = len(batch_rewards)
        for i in range(batch_size):
            rewards, action_log_probs = batch_rewards[i], batch_aprobs[i][1]
            loss += torch.sum(rewards) * torch.sum(action_log_probs)

        return -loss / len(batch)

    def AC_Q_loss(self):
        # estimate Q value function with another estimator, with TD target
        pass

    def AC_TD_loss(self):
        # estimate advantage function with TD samples
        pass


# Policy Iteration with Value Approximation
class ValueFunction(nn.Module):
    # Value function approximation (+ epsilon-greedy policy)
    pass


class EpsilonGreedyPolicy:
    def __init__(self, policy, epsilon, action_space) -> None:
        self.policy = policy
        self.action_space = action_space
        assert epsilon <= 1
        self.epsilon = epsilon

    def step(self, obs):
        rand = torch.rand(size=1)
        if rand <= self.epsilon:
            # random action
            return self.action_space.sample()

        # greedy action
        return self.policy.step(obs)


def exploration_temp_schedule(epoch, max_epoch, start=3, end=1, decay_fraction=0.5):
    if epoch > max_epoch * decay_fraction:
        return end

    return start - (epoch / (max_epoch * decay_fraction)) * (start - end)


def train(config):
    config = SimpleNamespace(**config)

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
                    name_prefix=f"{env_id}",
                )
            return env

        return env_maker

    envs = gym.vector.SyncVectorEnv(
        [
            make_env(config.env_id, n, video_folder="./videos/")
            for n in range(config.num_envs)
        ],
        autoreset_mode=gym.vector.AutoresetMode.NEXT_STEP,
    )

    action_space_dim = np.prod(envs.single_action_space.shape)
    state_space_dim = np.prod(envs.single_observation_space.shape)
    model = Policy(
        state_dim=state_space_dim,
        action_dim=action_space_dim,
        device=config.device,
        hidden_dim=config.hidden_dim,
    )
    if config.model_path:
        model.load_state_dict(torch.load(config.model_path, weights_only=True))
        print("model loaded from checkpoint")

    model.train()

    optimizer = torch.optim.AdamW(params=model.parameters(), lr=config.learning_rate)

    replay_buffer = ReplayBuffer(
        max_size=10_000,
    )

    try:
        # an iteration
        for e in range(config.iterations):
            print(f"Iteration {e+1}")
            eps_rewards = [
                torch.tensor([], dtype=torch.float32) for _ in range(config.num_envs)
            ]
            eps_action_log_probs = [
                torch.tensor([], dtype=torch.float32) for _ in range(config.num_envs)
            ]

            episode_end = np.zeros(envs.num_envs, dtype=bool)
            observations, _ = envs.reset()
            # a batch

            print("Gathering experience...")
            pbar = tqdm.tqdm(total=2 * config.batch_size)

            temp_buffer = []
            while (
                len(temp_buffer) < config.batch_size * 2
            ):  # while the size of the buffer is less than what we need.
                observations_tensor = torch.tensor(observations, device=config.device)
                out = model(observations_tensor)

                # shape is (num_envs, 2)
                loc = out[:, 0] + 1e-5

                # reporter.update("loc", loc[0].item())
                # reporter.update("scale", scale[0].item())

                actions_dist = Normal(loc=loc, scale=1)
                actions = actions_dist.sample()
                actions_log_prob = actions_dist.log_prob(torch.as_tensor(actions))

                assert len(actions_log_prob) == len(actions)

                new_observations, rewards, terminations, truncations, _ = envs.step(
                    actions.detach().cpu().numpy()
                )
                episode_end = np.logical_or(terminations, truncations)

                observations = new_observations

                # Store the data
                for i in range(config.num_envs):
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
                        temp_buffer.append(
                            (
                                eps_rewards[i][:200].to(
                                    config.device, dtype=torch.float32
                                ),
                                eps_action_log_probs[i][:200].to(config.device),
                            )
                        )
                        pbar.update(1)
                        # empty the storage for the next episode
                        eps_rewards[i] = torch.tensor([], dtype=torch.float)
                        eps_action_log_probs[i] = torch.tensor([], dtype=torch.float)

                        if len(temp_buffer) >= config.batch_size:
                            break

            pbar.close()
            replay_buffer.extend(temp_buffer)
            print(
                "mean reward for this batch:",
                np.mean([torch.sum(r).cpu() for r, _ in temp_buffer]),
            )
            # reporter.report()

            print("Updating Weights...")
            for i in tqdm.trange(2):
                batch = replay_buffer.sample()
                loss = model.reinforce_loss(batch)
                print("loss:", loss.item())
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                # torch.save(model.state_dict(), f"./checkpoints/{env_id}_{time.time()}.pt")

    finally:
        envs.close()

    return
