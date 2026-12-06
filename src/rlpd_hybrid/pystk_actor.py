from pathlib import Path
from typing import Callable, List

import gymnasium as gym

# IMPORTANT: use relative imports within your module
from .actors import RescueFallback, make_rlpd_actor

#: Flattened observations; hybrid actions (continuous acceleration / steer, discrete buttons)
env_name = "supertuxkart/flattened-v0"

#: Player name (displayed on top of the kart and on ML-Arena)
player_name = "rlpd-hybrid"


def get_wrappers() -> List[Callable[[gym.Env], gym.Wrapper]]:
    """No extra wrapper: the policy encodes the flattened observation itself."""
    return []


def create_state():
    """Per-race state of the rescue rule."""
    return RescueFallback.new_state()


def get_actor(module_dir: Path, observation_space: gym.spaces.Space, action_space: gym.spaces.Space) -> Callable:
    """RLPD hybrid SAC actor, deterministic (tanh of the mean, buttons with p > 0.5) + rescue rule."""
    return make_rlpd_actor(module_dir, observation_space, action_space)
