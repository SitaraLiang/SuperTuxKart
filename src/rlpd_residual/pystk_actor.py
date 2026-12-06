from pathlib import Path
from typing import Callable, List

import gymnasium as gym

# IMPORTANT: use relative imports within your module
from .actors import make_residual_actor
from .driver import NewDriver, load_params

#: Raw observations: the driver reads them; actors.py flattens them for the network
env_name = "supertuxkart/full-v0"

#: Player name (displayed on top of the kart and on ML-Arena)
player_name = "rlpd-residual"

#: New driver v1 parameters (scripts/cem_driver.py, results/cem_driver/20261205-234519)
PARAMS_FILE = Path(__file__).resolve().parent / "best_params.json"


def get_wrappers() -> List[Callable[[gym.Env], gym.Wrapper]]:
    return []


def create_state():
    """A fresh driver per race (its recovery counters)."""
    return NewDriver(params=load_params(PARAMS_FILE))


def get_actor(module_dir: Path, observation_space: gym.spaces.Space, action_space: gym.spaces.Space) -> Callable:
    """New driver v1 + learned correction of acceleration / steer (see actors.py)."""
    return make_residual_actor(module_dir, observation_space, action_space, NewDriver)
