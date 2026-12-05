"""The course's hand-coded experts as teachers (adapted from dAgger-RLPD-STK
``stk_experiment.py``: ``agent3_class``, ``Agent3DAggerExpert``, ``agent3_action``).

Generalised to any team, and the expert's action is converted to the
flattened MultiDiscrete action (all actions).
"""

import importlib
import os
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
from pystk2_gymnasium.envs import kart_action_space

from stk_common.envs import ACTION_KEYS


def use_course_agents(course_src: Path):
    """Make ``agents.teamX`` importable from the course repository.

    Appended to sys.path, so that the installed pystk2_gymnasium wins over the
    course repo's copy. Changes the working directory, since team 2 loads its
    configuration relative to src/main: resolve your own paths before.
    """
    course_src = Path(course_src).resolve()
    if not (course_src / "agents").is_dir():
        raise FileNotFoundError(f"course agents not found in {course_src}")
    if str(course_src) not in sys.path:
        sys.path.append(str(course_src))
    os.chdir(course_src / "main")


def load_expert_class(team: int):
    """``AgentX`` of ``agents/teamX/agentX.py`` (call use_course_agents first)."""
    module = importlib.import_module(f"agents.team{team}.agent{team}")
    return getattr(module, f"Agent{team}")


def to_multidiscrete(action: dict, nvec) -> np.ndarray:
    """Expert dict action -> flattened MultiDiscrete action (ACTION_KEYS order).

    Continuous values go to the *nearest* choice of the env's grid
    (Discretizer.continuous: low + (high - low) * k / (n - 1)); the env's own
    Discretizer.discretize truncates instead, which biases the labels.
    """
    spaces = kart_action_space()
    label = []
    for key, n in zip(ACTION_KEYS, nvec):
        space = spaces[key]
        value = float(np.asarray(action[key]).item())
        if isinstance(space, gym.spaces.Box):
            low, high = float(space.low.flat[0]), float(space.high.flat[0])
            value = min(max(value, low), high)
            label.append(int(round((value - low) / (high - low) * (int(n) - 1))))
        else:
            label.append(int(bool(value)))
    return np.array(label, dtype=np.int64)


class Expert:
    """Labels the learner's kart from the raw observation.

    As ``Agent3DAggerExpert``: the learner's (flattened) observation is
    ignored; the expert reads the same state as a raw dict from the base env.
    Experts keep an internal state (timers, drift direction): call ``reset()``
    after each env reset and ``__call__`` at every step, whoever drives.
    """

    def __init__(self, env: gym.Env, expert_class):
        self.native_env = env.unwrapped
        self.expert_class = expert_class
        self.expert = None
        self.nvec = [int(n) for n in env.action_space.nvec]
        if len(self.nvec) != len(ACTION_KEYS):
            raise ValueError(f"expected a MultiDiscrete action over {ACTION_KEYS}, got {self.nvec}")

    def reset(self):
        # A new instance clears its timers; its own reset() would restart the env
        self.expert = self.expert_class(self.native_env)

    def __call__(self) -> np.ndarray:
        raw_obs = self.native_env.get_observation(self.native_env.kart_ix, False)
        return to_multidiscrete(self.expert.choose_action(raw_obs), self.nvec)
