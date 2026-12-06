"""Course expert team 3 as a pystk2 agent, to race it in the arena format.

Local use only (it imports the course repository, not uploadable):

    uv run pystk2 race --num-karts 4 --laps 1 --max-paths 20 --max-steps 3000 \
        --action-timeout 1 src/expert_team3 src/expert_team4 src/dagger_hybrid src/dagger_hybrid_v2
"""

import sys
from pathlib import Path
from typing import Callable, List

import gymnasium as gym
import numpy as np

#: Course team driving this kart
TEAM = 3
#: The course's src/ (agents.teamX, utils.track_utils)
COURSE_SRC = Path(__file__).resolve().parents[4] / "tme" / "pystk_project" / "src"

#: Raw dict observations and actions, as the experts read and return them
env_name = "supertuxkart/full-v0"
player_name = f"expert-team{TEAM}"

ACTION_DEFAULTS = {"acceleration": 0.0, "steer": 0.0, "brake": 0, "drift": 0,
                   "fire": 0, "nitro": 0, "rescue": 0}


class _NoEnv:
    """What the experts' constructors read from env. The track is unknown to an
    agent in pystk2 race, so team 3's fortmagma special case is off."""
    default_track = None


def _expert_class():
    if str(COURSE_SRC) not in sys.path:
        sys.path.append(str(COURSE_SRC))
    import importlib
    return getattr(importlib.import_module(f"agents.team{TEAM}.agent{TEAM}"), f"Agent{TEAM}")


def get_wrappers() -> List[Callable[[gym.Env], gym.Wrapper]]:
    return []


def create_state():
    """A fresh expert per race (its timers: stuck counter, drift direction)."""
    return _expert_class()(_NoEnv())


def get_actor(module_dir: Path, observation_space: gym.spaces.Space, action_space: gym.spaces.Space) -> Callable:
    _expert_class()  # Fail at setup, not at the first step, if the course code is missing

    def actor(expert, obs):
        raw = expert.choose_action(obs)
        action = {}
        for key, default in ACTION_DEFAULTS.items():
            value = raw.get(key, default)
            if key in ("acceleration", "steer"):
                low, high = (0.0, 1.0) if key == "acceleration" else (-1.0, 1.0)
                action[key] = np.array([min(max(float(np.asarray(value).item()), low), high)], dtype=np.float32)
            else:
                action[key] = int(bool(np.asarray(value).item()))
        return action

    return actor
