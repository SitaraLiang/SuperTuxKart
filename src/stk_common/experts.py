"""The course's hand-coded experts as teachers (adapted from dAgger-RLPD-STK
``stk_experiment.py``: ``agent3_class``, ``Agent3DAggerExpert``, ``agent3_action``).

Generalised to any team, and the expert's action is converted to the
flattened MultiDiscrete action (all actions).
"""

import importlib
import json
import os
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
from pystk2_gymnasium.envs import kart_action_space

from stk_common.envs import ACTION_KEYS, HYBRID_CONTINUOUS_KEYS, HYBRID_DISCRETE_KEYS


#: Working directory at import, before use_course_agents() (relative "best:" paths resolve against it)
LAUNCH_DIR = Path.cwd()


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


def load_expert_class(team):
    """``AgentX`` of ``agents/teamX/agentX.py`` (call use_course_agents first).

    ``"4new"``: team 4 with speed control before turns (archive/src/team4new).
    ``"newv1"``: the frozen new driver v1 (archive/src/new_driver_v1, code + params).
    ``"new"``: the new driver (src/new_driver, now v2); ``"new:FILE.json"`` with tuned
    parameters (scripts/cem_driver.py, best_params.json).
    ``"best:FILE.json"``: a different team per track, ``{"default": "4",
    "tracks": {"abyss": "3", ...}}`` (written by scripts/evaluate_expert.py);
    returns ``{track: class, None: default class}``, which Expert accepts.
    """
    if str(team) == "newv1":  # Frozen new driver v1: its own code and parameters (archive/src/new_driver_v1)
        import functools
        v1_dir = Path(__file__).resolve().parents[2] / "archive" / "src" / "new_driver_v1"
        if str(v1_dir.parent) not in sys.path:
            sys.path.insert(0, str(v1_dir.parent))
        from new_driver_v1.driver import NewDriver as NewDriverV1, load_params as load_v1
        return functools.partial(NewDriverV1, params=load_v1(v1_dir / "best_params.json"))
    if str(team) == "new" or str(team).startswith("new:"):
        import functools
        from new_driver.driver import NewDriver, load_params
        if str(team) == "new":
            return NewDriver
        path = Path(str(team)[4:])
        return functools.partial(NewDriver, params=load_params(path if path.is_absolute() else LAUNCH_DIR / path))
    if str(team).startswith("best:"):
        path = Path(str(team)[5:])
        path = path if path.is_absolute() else LAUNCH_DIR / path
        spec = json.loads(path.read_text())
        mapping = {track: load_expert_class(t) for track, t in spec["tracks"].items()}
        mapping[None] = load_expert_class(spec["default"])
        return mapping
    if str(team) == "4new":
        from team4new.agent import Agent4New
        return Agent4New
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


def to_hybrid(action: dict) -> dict:
    """Expert dict action -> flattened-v0 hybrid action (exact continuous values).

    ``continuous``: [acceleration, steer] clipped to their bounds; ``discrete``:
    [brake, drift, fire, nitro, rescue] as 0/1.
    """
    spaces = kart_action_space()
    continuous = []
    for key in HYBRID_CONTINUOUS_KEYS:
        low, high = float(spaces[key].low.flat[0]), float(spaces[key].high.flat[0])
        continuous.append(min(max(float(np.asarray(action[key]).item()), low), high))
    discrete = [int(bool(np.asarray(action[key]).item())) for key in HYBRID_DISCRETE_KEYS]
    return {"continuous": np.array(continuous, dtype=np.float32), "discrete": np.array(discrete, dtype=np.int64)}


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
        if isinstance(env.action_space, gym.spaces.Dict):  # flattened-v0: hybrid labels
            self.convert = to_hybrid
        else:
            nvec = [int(n) for n in env.action_space.nvec]
            if len(nvec) != len(ACTION_KEYS):
                raise ValueError(f"expected a MultiDiscrete action over {ACTION_KEYS}, got {nvec}")
            self.convert = lambda action: to_multidiscrete(action, nvec)

    def reset(self):
        # A new instance clears its timers; its own reset() would restart the env.
        # Per-track teacher (dict): the class for the track of the race just reset
        expert_class = self.expert_class
        if isinstance(expert_class, dict):
            track = getattr(self.native_env, "current_track", None)
            expert_class = expert_class.get(track, expert_class[None])
        self.expert = expert_class(self.native_env)

    def __call__(self) -> np.ndarray:
        raw_obs = self.native_env.get_observation(self.native_env.kart_ix, False)
        return self.convert(self.expert.choose_action(raw_obs))
