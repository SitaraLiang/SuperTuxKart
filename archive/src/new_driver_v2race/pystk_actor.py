"""The new driver (driver.py) as a pystk2 agent, to race it in the arena format.

    uv run pystk2 race --num-karts 4 --laps 1 --max-paths 20 --max-steps 3000 \\
        --action-timeout 1 src/new_driver archive/src/expert_team4 src/dagger_hybrid
"""

from pathlib import Path
from typing import Callable, List

import gymnasium as gym
import numpy as np

from .driver import NewDriver, load_params

#: Raw dict observations and actions
env_name = "supertuxkart/full-v0"
player_name = "new-driver-v2race"

#: Tuned parameters (scripts/cem_driver.py), if copied next to this file
PARAMS_FILE = Path(__file__).resolve().parent / "best_params.json"


def get_wrappers() -> List[Callable[[gym.Env], gym.Wrapper]]:
    return []


def create_state():
    """A fresh driver per race (its recovery counters)."""
    return NewDriver(params=load_params(PARAMS_FILE) if PARAMS_FILE.exists() else None)


def get_actor(module_dir: Path, observation_space: gym.spaces.Space, action_space: gym.spaces.Space) -> Callable:
    def actor(driver, obs):
        raw = driver.choose_action(obs)
        return {
            "acceleration": np.array([float(np.clip(raw["acceleration"], 0.0, 1.0))], dtype=np.float32),
            "steer": np.array([float(np.clip(raw["steer"], -1.0, 1.0))], dtype=np.float32),
            **{key: int(bool(raw[key])) for key in ("brake", "drift", "fire", "nitro", "rescue")},
        }

    return actor
