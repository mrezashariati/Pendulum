import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from gymnasium.wrappers import RecordEpisodeStatistics, RecordVideo
from torch.distributions.categorical import Categorical
import tqdm

from action_heatmap import save_action_heatmap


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

    def reinforce_loss(
        self, episodes_action_log_probs, episodes_rewards, episode_lengths
    ) -> torch.Tensor:
        consumed_index = 0
        loss = 0
        for i in range(len(episode_lengths)):
            episode_total_reward = episodes_rewards[i]
            episode_length = episode_lengths[i].item()
            loss += episode_total_reward * torch.sum(
                episodes_action_log_probs[
                    consumed_index : consumed_index + episode_length
                ]
            )
            consumed_index += episode_length

        return -loss / len(episode_lengths)


def train(
    epochs,
    batch_size,
    heatmap_path="action_counts_heatmap.png",
):
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env = RecordEpisodeStatistics(env)
    env = RecordVideo(
        env,
        "./videos",
        name_prefix=f"cartpole-{time.time()}",
        episode_trigger=lambda i: i % batch_size == 0,
    )

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print("device:", device)

    model = Policy(device=device)
    model.train()

    optimizer = torch.optim.AdamW(params=model.parameters(), lr=1e-2)
    action_counts = np.zeros((epochs, env.action_space.n), dtype=np.int64)

    try:
        # an epoch
        for e in range(epochs):
            eps_rewards = torch.tensor([], dtype=torch.float, device=device)
            eps_action_log_probs = torch.tensor([], dtype=torch.float, device=device)
            eps_lengths = torch.tensor([], dtype=torch.int, device=device)

            # a batch
            for _ in tqdm.trange(batch_size):
                obs, _ = env.reset(options={"low": -0.2, "high": 0.2})
                done = False
                ep_reward = 0
                ep_action_log_probs = torch.tensor([], dtype=torch.float, device=device)

                # an episode
                # TODO: this is CPU intensive I think.
                # Can I gather episodes in parallel?

                while not done:
                    obs_tensor = torch.tensor(obs, device=device)
                    action_logits = model(obs_tensor)
                    action_dist = Categorical(logits=action_logits)
                    action = action_dist.sample().item()
                    action_counts[e, action] += 1
                    action_log_prob = action_dist.log_prob(
                        torch.as_tensor(action, device=device)
                    )

                    new_obs, reward, terminated, truncated, _ = env.step(action)
                    ep_action_log_probs = torch.concatenate(
                        (
                            ep_action_log_probs,
                            torch.as_tensor(action_log_prob).unsqueeze(0),
                        ),
                        dim=-1,
                    )
                    ep_reward += reward
                    done = terminated or truncated
                    obs = new_obs

                eps_action_log_probs = torch.concatenate(
                    (eps_action_log_probs, ep_action_log_probs), dim=-1
                )
                eps_rewards = torch.concatenate(
                    (
                        eps_rewards,
                        torch.tensor(ep_reward, device=device).unsqueeze(0),
                    ),
                    dim=-1,
                )
                eps_lengths = torch.concatenate(
                    (
                        eps_lengths,
                        torch.tensor(
                            ep_action_log_probs.size(-1),
                            device=eps_lengths.device,
                            dtype=eps_lengths.dtype,
                        ).unsqueeze(0),
                    )
                )

            print("Batch mean reward:", eps_rewards.mean().item())
            loss = model.reinforce_loss(eps_action_log_probs, eps_rewards, eps_lengths)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    finally:
        env.close()

    heatmap_path = save_action_heatmap(action_counts, heatmap_path)
    print("Action heatmap:", heatmap_path)
    return action_counts
