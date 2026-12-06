"""
Observations are stored as the flattened env gives them, ``continuous``
(float) and ``discrete`` (int) parts, and encoded by the network itself (its
normalisation is saved with the weights, so inference matches training). The
old in-place ``normalize_replay_buffer`` is therefore not needed. Actions are
MultiDiscrete (int).
"""

import numpy as np
import torch


def split_obs(obs) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray(obs["continuous"], dtype=np.float32),
        np.asarray(obs["discrete"], dtype=np.int64),
    )


class LabelDataset:
    """Aggregated (observation, expert label) pairs, for DAgger."""

    def __init__(self):
        self.continuous, self.discrete, self.labels = [], [], []

    def add(self, obs, label):
        continuous, discrete = split_obs(obs)
        self.continuous.append(continuous)
        self.discrete.append(discrete)
        self.labels.append(np.asarray(label, dtype=np.int64))

    def __len__(self):
        return len(self.labels)

    def tensors(self):
        return (
            torch.as_tensor(np.stack(self.continuous)),
            torch.as_tensor(np.stack(self.discrete)),
            torch.as_tensor(np.stack(self.labels)),
        )


class HybridLabelDataset:
    """(observation, hybrid label) pairs: continuous targets (float) and buttons (int)."""

    def __init__(self):
        self.continuous, self.discrete, self.targets, self.buttons = [], [], [], []

    def add(self, obs, label: dict):
        continuous, discrete = split_obs(obs)
        self.continuous.append(continuous)
        self.discrete.append(discrete)
        self.targets.append(np.asarray(label["continuous"], dtype=np.float32))
        self.buttons.append(np.asarray(label["discrete"], dtype=np.int64))

    def __len__(self):
        return len(self.targets)

    def tensors(self):
        return tuple(torch.as_tensor(np.stack(x)) for x in
                     (self.continuous, self.discrete, self.targets, self.buttons))


class ReplayBuffer:
    """Fixed-size FIFO store of transitions, for off-policy RL (RLPD, SAC).

    Same logic as before (circular pointer, uniform sampling); a sample is
    (continuous, discrete, action, reward, next_continuous, next_discrete,
    terminated, truncated).
    """

    def __init__(self, continuous_dim: int, discrete_dim: int, action_dim: int, max_size: int = 1_000_000):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        self.continuous = torch.zeros((max_size, continuous_dim))
        self.discrete = torch.zeros((max_size, discrete_dim), dtype=torch.long)
        self.action = torch.zeros((max_size, action_dim), dtype=torch.long)
        self.reward = torch.zeros((max_size, 1))
        self.next_continuous = torch.zeros((max_size, continuous_dim))
        self.next_discrete = torch.zeros((max_size, discrete_dim), dtype=torch.long)
        self.terminated = torch.zeros((max_size, 1))
        self.truncated = torch.zeros((max_size, 1))

    def add(self, obs, action, reward: float, next_obs, terminated: bool, truncated: bool):
        c, d = split_obs(obs)
        nc, nd = split_obs(next_obs)
        i = self.ptr
        self.continuous[i] = torch.as_tensor(c)
        self.discrete[i] = torch.as_tensor(d)
        self.action[i] = torch.as_tensor(np.asarray(action, dtype=np.int64))
        self.reward[i] = float(reward)
        self.next_continuous[i] = torch.as_tensor(nc)
        self.next_discrete[i] = torch.as_tensor(nd)
        self.terminated[i] = float(terminated)
        self.truncated[i] = float(truncated)
        # When full, the oldest entries are overwritten (first in, first out)
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def __len__(self):
        return self.size

    def sample(self, batch_size: int):
        ix = torch.randint(0, self.size, size=(batch_size,))
        return (
            self.continuous[ix], self.discrete[ix], self.action[ix], self.reward[ix],
            self.next_continuous[ix], self.next_discrete[ix],
            self.terminated[ix], self.truncated[ix],
        )
