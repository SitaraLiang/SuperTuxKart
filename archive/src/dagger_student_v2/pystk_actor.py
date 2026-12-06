from pathlib import Path
from typing import Callable, List

import gymnasium as gym

# IMPORTANT: use relative imports within your module
from .actors import make_hybrid_actor, new_actor_state

#: Flattened observations (as the DAgger baseline); hybrid actions:
#: continuous acceleration / steer, discrete buttons
env_name = "supertuxkart/flattened-v0"

#: Player name (displayed on top of the kart and on ML-Arena)
player_name = "dagger-student-v2"

#: Press rescue when stuck (actors.RescueFallback), on top of the policy.
#: Validated on the DAgger baseline (scripts/evaluate_dagger.py: timeouts 4 -> 0).
RESCUE_FALLBACK = True

#: Safety rules (actors.SafetyRules): None = off, or keyword arguments, e.g.
#: {"offroad": True, "turns": True}. Off until tested head-to-head (pystk2 race).
SAFETY_RULES = None


def get_wrappers() -> List[Callable[[gym.Env], gym.Wrapper]]:
    """No extra wrapper: the policy encodes the flattened observation itself."""
    return []


def create_state():
    """Per-race state of the rescue fallback and safety rules (None: stateless agent)."""
    return new_actor_state(RESCUE_FALLBACK, SAFETY_RULES is not None)


def get_actor(
    module_dir: Path,
    observation_space: gym.spaces.Space,
    action_space: gym.spaces.Space,
) -> Callable:
    """Hybrid policy trained by DAgger (see learn.py)."""
    return make_hybrid_actor(module_dir, observation_space, action_space, rescue=RESCUE_FALLBACK,
                             safety=SAFETY_RULES)
