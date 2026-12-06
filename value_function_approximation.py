from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium.wrappers import RecordEpisodeStatistics, RecordVideo
from collections import defaultdict
import copy

from torch.utils.tensorboard import SummaryWriter

# todo:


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
        return self.policy(obs)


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

    def report(self, header="", writer=None, step=None):
        # with a TensorBoard writer: one scalar per running mean at x = step
        if writer is not None:
            for k, v in self.records.items():
                writer.add_scalar(k, v, step)
            return

        # fallback without a writer: one aligned line "<header> | name value | ..."
        parts = [f"{k} {v:>9.3f}" for k, v in sorted(self.records.items())]
        print(" | ".join([header] + parts))


class ValueFunctionApproximator(nn.Module):
    """MLP Q-network: maps a state to one Q-value per discretized action."""

    def __init__(self, statedim, actiondim, hiddendim, discount_factor, device) -> None:
        super().__init__()
        self.statedim = statedim
        self.actiondim = actiondim
        self.hiddendim = hiddendim
        self.device = device
        self.discount_factor = discount_factor

        self.model = nn.Sequential(
            nn.Linear(statedim, hiddendim),
            nn.ReLU(),
            nn.Linear(hiddendim, hiddendim),
            nn.ReLU(),
            nn.Linear(hiddendim, actiondim),
        ).to(device)

        # zero the output layer so all initial Q-values are 0
        nn.init.zeros_(self.model[-1].weight)
        nn.init.zeros_(self.model[-1].bias)

    def forward(self, x):
        return self.model(x)

    def td_loss(
        self,
        observations,
        actions_idx,
        rewards,
        dones,
        num_envs,
        reference_vfa: nn.Module,
    ):
        assert (
            (len(observations) % num_envs == 0)
            and (len(actions_idx) % num_envs == 0)
            and (len(dones) % num_envs == 0)
            and (len(rewards) % num_envs == 0)
        )

        # for Pendulum env, the episoded is truncated after 200 time steps
        steps_per_env = len(dones) // num_envs

        observations = np.array(observations)

        observations = observations.reshape(-1, 4, observations.shape[1]).transpose(
            1, 0, 2
        )
        dones = np.array(dones).reshape(steps_per_env, -1).T
        actions_idx = np.array(actions_idx).reshape(steps_per_env, -1).T
        # reward scaled by 1/8
        rewards = np.array(rewards).reshape(steps_per_env, -1).T / 8

        loss = 0
        for i in range(1, dones.shape[1] - 1):
            if np.all(dones[:, i - 1]):
                continue

            o1 = observations[:, i, :]
            a1_idx = actions_idx[:, i]
            o2 = observations[:, i + 1, :]
            a2_idx = actions_idx[:, i + 1]
            r = rewards[:, i]

            values = self.model(torch.tensor(o1, device=self.device))
            values1 = values[range(len(a1_idx)), a1_idx]

            # use the reference function esitmator to increase stability
            values = reference_vfa(torch.tensor(o2, device=self.device))
            values2 = values[range(len(a2_idx)), a2_idx].clone().detach()

            targets = torch.as_tensor(r, device=self.device, dtype=torch.float32) + (
                self.discount_factor * values2
            )
            loss += (targets - values1).square().mean()

        return loss


def train(config):
    config = SimpleNamespace(**config)

    def tempreture_schedule(values, init_value, final_value, t, horizon):
        # multiplies the values by some constant calculated from init value, steps and
        # final value
        # geometric schedule: the scale is multiplied by a constant factor per step
        scale = init_value * (final_value / init_value) ** (t / horizon)
        # not in place, so the caller's raw values stay unscaled
        return values * scale

    def make_env(env_id, i, video_folder):
        capture_video = False
        # record video only for the first env
        if i == 0:
            capture_video = True

        def env_maker():
            env = gym.make(env_id, render_mode="rgb_array")
            env = RecordEpisodeStatistics(env)
            if capture_video:
                env = RecordVideo(
                    env,
                    video_folder=video_folder,
                    episode_trigger=lambda i: i % 8 == 0,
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

    state_space_dim = np.prod(envs.single_observation_space.shape)

    # discretize the continuous space of actions
    # Box(-2.0, 2.0, (1,), float32) - 50 actions
    # TODO: make this general so othe envs can use too
    actions_discretized = np.linspace(-2, 2, 11)

    valuef_estimator = ValueFunctionApproximator(
        state_space_dim,
        len(actions_discretized),
        config.hidden_dim,
        config.discount_factor,
        device=config.device,
    )

    target_valuef_estimator = copy.deepcopy(valuef_estimator)
    target_valuef_estimator.requires_grad_(False)  # no gradients for its params

    optimizer = torch.optim.AdamW(
        params=valuef_estimator.parameters(), lr=config.learning_rate
    )

    try:

        @torch.no_grad
        def get_actions_for_observations(observations, it):
            actions_idx = []
            for o in observations:
                o = torch.as_tensor(o, device=config.device)
                values = valuef_estimator(o)
                values_normalized = tempreture_schedule(
                    values,
                    config.init_schedule_scaling,
                    config.final_schedule_scaling,
                    it,
                    config.iterations,
                )
                probs = F.softmax(values_normalized, dim=-1)

                # apply the temprature schedule

                # non-greedy sampling
                idx = torch.multinomial(probs, num_samples=1).item()
                reporter.update("q", values[idx].item())  # Q of the chosen action

                # force direction: fraction of chosen actions with torque > 0 / < 0
                torque = actions_discretized[idx]
                reporter.update("pos", float(torque > 0))
                reporter.update("neg", float(torque < 0))

                actions_idx.append(idx)

            return actions_idx

        updates = 0
        reporter = Reporter()
        writer = SummaryWriter()  # logs to ./runs/<timestamp>_<host>

        # initiate buffer
        obs_list, action_idx_list, rewards_list, dones_list = [], [], [], []

        observations, _ = envs.reset()

        # each iteration = one step in every env (num_envs transitions)
        for it in range(config.iterations):
            # sample a discrete action index per env (softmax over Q-values)
            actions_idx = get_actions_for_observations(observations, it)

            # map indices to continuous torques and step all envs at once
            new_observations, rewards, terminations, truncations, infos = envs.step(
                actions=np.array(
                    [actions_discretized[idx] for idx in actions_idx]
                ).reshape(-1, 1)
            )

            # if done is true, this means the new observations are the final observations for this episode
            dones = np.logical_or(terminations, truncations)

            # LOGGING: check if envs is done, if yes print statistics
            if "episode" in infos:
                finished = infos["_episode"]  # which envs finished
                for episode_return in infos["episode"]["r"][finished]:
                    reporter.update("return", episode_return)
                # print(infos["episode"]["l"][finished])  # finished episodes' lengths

            # store: each extend adds NUM_ENVS numbers
            obs_list.extend(observations)
            action_idx_list.extend(actions_idx)
            dones_list.extend(dones)
            rewards_list.extend(rewards)

            if (it + 1) % config.update_every == 0:
                # optimization step
                loss = valuef_estimator.td_loss(
                    obs_list,
                    action_idx_list,
                    rewards_list,
                    dones_list,
                    config.num_envs,
                    target_valuef_estimator,
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                reporter.update("loss", loss.item())
                obs_list, action_idx_list, rewards_list, dones_list = [], [], [], []
                updates += 1

                if updates % config.log_every == 0:
                    # geometric scale, same formula as tempreture_schedule
                    scale = config.init_schedule_scaling * (
                        config.final_schedule_scaling / config.init_schedule_scaling
                    ) ** (it / config.iterations)

                    # 1 if a target copy happened in this log window (incl. this update)
                    target_moved = (
                        updates // config.target_update_every
                        > (updates - config.log_every) // config.target_update_every
                    )

                    # terminal: one aligned line per log window
                    reporter.report(
                        header=f"update {updates:>6} | it {it + 1:>7}/{config.iterations} | scale {scale:.3f} | target {'✓' if target_moved else '✗'}"
                    )

                    # TensorBoard: x axis = iteration; running means over the window
                    reporter.report(writer=writer, step=it + 1)
                    writer.add_scalar("schedule/scale", scale, it + 1)
                    writer.add_scalar("target/moved", float(target_moved), it + 1)

                    writer.flush()
                    reporter = Reporter()  # fresh means for the next window

                # move the target: copy online weights into the target network
                if updates % config.target_update_every == 0:
                    target_valuef_estimator.load_state_dict(
                        valuef_estimator.state_dict()
                    )

            # replace
            observations = new_observations

    finally:
        envs.close()

    return
