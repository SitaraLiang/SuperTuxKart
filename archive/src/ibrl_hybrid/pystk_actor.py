from pathlib import Path
from typing import Callable, List

import gymnasium as gym

# IMPORTANT: use relative imports within your module
from .actors import RescueFallback, make_ibrl_actor

#: Flattened observations (as the DAgger baseline); hybrid actions:
#: continuous acceleration / steer, discrete buttons
env_name = "supertuxkart/flattened-v0"

#: Player name (displayed on top of the kart and on ML-Arena)
player_name = "ibrl-hybrid"

#: Press rescue when stuck (actors.RescueFallback), on top of the policy.
#: Validated on the DAgger baseline (scripts/evaluate_dagger.py: timeouts 4 -> 0).
RESCUE_FALLBACK = True


def get_wrappers() -> List[Callable[[gym.Env], gym.Wrapper]]:
    """No extra wrapper: the policy encodes the flattened observation itself."""
    return []


def create_state():
    """Per-race state of the rescue fallback (None: stateless agent)."""
    return RescueFallback.new_state() if RESCUE_FALLBACK else None


def get_actor(
    module_dir: Path,
    observation_space: gym.spaces.Space,
    action_space: gym.spaces.Space,
) -> Callable:
    """IBRL: hybrid DAgger policy + RL actor, the critics pick the action (see learn.py)."""
    return make_ibrl_actor(module_dir, observation_space, action_space, rescue=RESCUE_FALLBACK)
