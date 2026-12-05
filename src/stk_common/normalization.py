"""Observation normalisation statistics from a separate expert pass.

Adapted from dAgger-RLPD-STK (``stk_experiment.py: prepare_offline_data``,
``replay_buffer.py: compute_observation_statistics``): the expert drives
``n_transitions`` steps (random tracks, 4 karts), and the mean / std of the
*continuous* part of the flattened observation are computed once. They are
used only for normalisation (not as training data), saved to a file, and
reusable across runs and methods (DAgger, RLPD) with ``--stats-file``.

The actors copy them into their network (``ObservationEncoder``), so they are
saved with the weights and applied identically at inference.
"""

from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from tqdm.auto import tqdm

from stk_common.experts import Expert

#: Below this std, a feature is (nearly) constant: it is only centred (as before)
MIN_STD = 1e-3
#: Seeds of the statistics pass, apart from the evaluation seeds (100_000 + s)
STATS_SEED_OFFSET = 200_000


def collect_observation_statistics(
    env: gym.Env, expert: Expert, n_transitions: int, seed: int = 0
) -> dict:
    """The expert drives ``n_transitions`` steps; returns the continuous mean / std."""
    if n_transitions < 2:
        raise ValueError("n_transitions must be at least 2")
    continuous = np.empty((n_transitions, env.observation_space["continuous"].shape[0]), np.float32)
    episode = 0
    n = 0
    with tqdm(total=n_transitions, desc="Normalisation pass", unit="step") as progress:
        while n < n_transitions:
            obs, _ = env.reset(seed=STATS_SEED_OFFSET + seed * 10_000 + episode)
            expert.reset()
            episode += 1
            progress.set_postfix(race=episode, track=env.unwrapped.current_track)
            terminated = truncated = False
            while not (terminated or truncated) and n < n_transitions:
                continuous[n] = obs["continuous"]
                n += 1
                progress.update()
                obs, _, terminated, truncated, _ = env.step(expert())
    return {
        "mean": torch.as_tensor(continuous.mean(axis=0)),
        "std": torch.as_tensor(continuous.std(axis=0)).clamp_min(MIN_STD),
        "n_transitions": n_transitions,
        "episodes": episode,
    }


def save_statistics(path: Path, statistics: dict):
    torch.save(statistics, path)


def load_statistics(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)
