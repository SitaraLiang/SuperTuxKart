from pathlib import Path
from typing import Callable, List

import gymnasium as gym
import numpy as np

# IMPORTANT: use relative imports within your module
from .actors import make_residual_actor
from .driver import NewDriver, load_params

#: Raw observations: the driver reads them; actors.py flattens them for the network
env_name = "supertuxkart/full-v0"

#: Player name (displayed on top of the kart and on ML-Arena)
player_name = "rlpd-v3"

#: Driver v3 parameters (v1 tuning); per-track sets in per_track_params.json (read by driver.py)
PARAMS_FILE = Path(__file__).resolve().parent / "best_params.json"

BUTTONS = ("brake", "drift", "fire", "nitro", "rescue")


def get_wrappers() -> List[Callable[[gym.Env], gym.Wrapper]]:
    return []


def create_state():
    """A fresh driver per race (its recovery counters)."""
    return NewDriver(params=load_params(PARAMS_FILE))


def _valid(action: dict) -> dict:
    """A well-formed full-v0 action (clipped floats, 0/1 ints)."""
    acc = float(np.clip(np.asarray(action.get("acceleration", 1.0), dtype=np.float64).reshape(-1)[0], 0.0, 1.0))
    steer = float(np.clip(np.asarray(action.get("steer", 0.0), dtype=np.float64).reshape(-1)[0], -1.0, 1.0))
    acc = 1.0 if not np.isfinite(acc) else acc
    steer = 0.0 if not np.isfinite(steer) else steer
    return {"acceleration": np.array([acc], dtype=np.float32), "steer": np.array([steer], dtype=np.float32),
            **{k: int(bool(np.asarray(action.get(k, 0)).reshape(-1)[0])) for k in BUTTONS}}


def get_actor(module_dir: Path, observation_space: gym.spaces.Space, action_space: gym.spaces.Space) -> Callable:
    """Driver v3 (per-track settings) + learned correction (actors.py); never raises:
    on any error the driver alone drives, and if that fails too, full throttle straight."""
    residual = make_residual_actor(module_dir, observation_space, action_space, NewDriver)

    def actor(driver, obs):
        try:
            action = residual(driver, obs)
        except Exception:
            try:
                action = driver.choose_action(obs)
            except Exception:
                action = {}
        return _valid(action)

    return actor
