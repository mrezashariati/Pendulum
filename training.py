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
        indices = np.random.randint(low=0, high=len(self.data), size=size)
        return list(itemgetter(*indices)(self.data))

    def __len__(self):
        return len(self.data)


# Policy optimization
class Policy(nn.Module):
    def __init__(self, state_dim, action_dim, device, hidden_dim=32):
        super().__init__()
        # parametarized policy
        self.linear = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh(),
        ).to(device=device)

    def forward(self, obs):
        # get the mean of the multi-dim gaussian dist.
        # STD is fix
        return self.linear(obs)

    def reinforce_loss(self, config, policy, trajectories) -> torch.Tensor:
        # estimate Q value function with MC sampling

        loss = 0.0
        steps = 0
        for i in tqdm.trange(len(trajectories)):
            rewards = trajectories[i][0]
            states = trajectories[i][1]
            actions = trajectories[i][2]

            for t in range(len(states)):
                steps += 1

                loc = policy(states[t])
                action_distribution = Normal(loc=loc, scale=config.gaussian_dist_scale)
                action_log_prob = action_distribution.log_prob(actions[t])
                rewards_after = rewards[t:]
                rewards_after = rewards * torch.tensor(
                    [config.discount_factor**n for n in range(1, len(rewards) + 1)]
                ).to(config.device)
                sa_value_estimate = torch.sum(rewards_after)

                loss += sa_value_estimate * action_log_prob

        return -loss / steps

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
            env = RecordEpisodeStatistics(env)
            if capture_video:
                env = RecordVideo(
                    env,
                    video_folder=video_folder,
                    episode_trigger=lambda i: i % (config.batch_size / config.num_envs)
                    == 0,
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

    policy = Policy(
        state_dim=state_space_dim,
        action_dim=action_space_dim,
        device=config.device,
        hidden_dim=config.hidden_dim,
    )
    if config.model_path:
        policy.load_state_dict(torch.load(config.model_path, weights_only=True))
        print("model loaded from checkpoint")

    policy.train()

    optimizer = torch.optim.AdamW(params=policy.parameters(), lr=config.learning_rate)

    replay_buffer = ReplayBuffer(
        max_size=config.buffer_max_size,
    )

    try:
        # an iteration
        for it in range(config.iterations):
            print(f"Iteration {it+1}")

            with torch.no_grad():
                # experience gathering loop
                temp_buffer = []
                target_size = (
                    int(config.fresh_data_ratio * config.batch_size)
                    if it != 0
                    else config.batch_size
                )

                # init storages
                trajectories_rewards = [
                    torch.tensor([], dtype=torch.float32)
                    for _ in range(config.num_envs)
                ]
                trajectories_states = [
                    torch.tensor([], dtype=torch.float32)
                    for _ in range(config.num_envs)
                ]
                trajectories_actions = [
                    torch.tensor([], dtype=torch.float32)
                    for _ in range(config.num_envs)
                ]

                trajectories_ends = np.zeros(envs.num_envs, dtype=bool)

                # start the env
                observations, _ = envs.reset()

                pbar = tqdm.tqdm(
                    total=target_size,
                    desc="Generating experience",
                    unit="episode",
                )

                action_clipping_count = 0

                while len(temp_buffer) < target_size:
                    observations_tensor = torch.tensor(
                        observations, device=config.device
                    )
                    loc = policy(observations_tensor)
                    # fix scale for now, can be trained later
                    actions = Normal(loc=loc, scale=config.gaussian_dist_scale).sample()
                    actions = actions.cpu().numpy()
                    actions_clipped = np.clip(
                        actions,
                        envs.single_action_space.low,
                        envs.single_action_space.high,
                    )
                    # log
                    action_clipping_count += np.sum(actions_clipped != actions)

                    actions = actions_clipped

                    new_observations, rewards, terminations, truncations, _ = envs.step(
                        actions
                    )
                    trajectories_ends = np.logical_or(terminations, truncations)

                    # Data storage and buffer management
                    for i in range(config.num_envs):
                        trajectories_rewards[i] = torch.cat(
                            (
                                trajectories_rewards[i],
                                torch.as_tensor(rewards[i]).unsqueeze(0),
                            )
                        )
                        trajectories_actions[i] = torch.cat(
                            (
                                trajectories_actions[i],
                                torch.as_tensor(actions[i]).unsqueeze(0),
                            )
                        )

                        trajectories_states[i] = torch.cat(
                            (
                                trajectories_states[i],
                                torch.as_tensor(observations[i]).unsqueeze(0),
                            )
                        )

                        # add to buffer if episode_end
                        if trajectories_ends[i]:

                            temp_buffer.append(
                                [
                                    trajectories_rewards[i].to(
                                        config.device, dtype=torch.float32
                                    ),
                                    trajectories_states[i].to(config.device),
                                    trajectories_actions[i].to(config.device),
                                ]
                            )

                            pbar.update(1)
                            # empty the storage for the next episode
                            trajectories_rewards[i] = torch.tensor(
                                [], dtype=torch.float
                            )
                            trajectories_states[i] = torch.tensor([], dtype=torch.float)
                            trajectories_actions[i] = torch.tensor(
                                [], dtype=torch.float
                            )

                            if len(temp_buffer) >= target_size:
                                break

                    observations = new_observations

                print("actions clipped count:", action_clipping_count)
                pbar.close()
                print(
                    np.histogram(
                        torch.concat([d for _, _, d in temp_buffer])
                        .cpu()
                        .numpy()
                        .flatten(),
                        bins=np.arange(-2.5, 3, 0.5),
                    )
                )

            replay_buffer.extend(temp_buffer)

            print(
                "mean reward for the new trajecotries:",
                np.mean([torch.sum(r).cpu() for r, _, _ in temp_buffer]),
            )

            # optimization
            print("Optimaizing Policy...")
            trajectories = replay_buffer.sample(size=config.batch_size)
            loss = policy.reinforce_loss(config, policy, trajectories)
            print("loss:", loss.item())
            optimizer.zero_grad()
            loss.backward()
            # nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
            optimizer.step()
            # torch.save(model.state_dict(), f"./checkpoints/{env_id}_{time.time()}.pt")

    finally:
        envs.close()

    return
