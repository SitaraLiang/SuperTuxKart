from pathlib import Path
from typing import Callable, List

import gymnasium as gym

# IMPORTANT: use relative imports within your module
from .actors import RescueFallback, make_dagger_actor

#: The base environment name: flattened observations, all actions discretised
env_name = "supertuxkart/flattened_multidiscrete-v0"

#: Player name (displayed on top of the kart and on ML-Arena)
player_name = "DAgger-baseline"

#: Press rescue when stuck (actors.RescueFallback), on top of the policy.
#: On: scripts/evaluate_dagger.py, 63 test races, timeouts 4 -> 0, same speed.
RESCUE_FALLBACK = True

#: Press nitro with energy when going straight (actors.NitroRule).
#: Off until scripts/evaluate_dagger.py --nitro both shows it helps.
NITRO_RULE = False

#: Drift on full-lock steering (actors.DriftRule).
#: Off until scripts/evaluate_dagger.py --drift both shows it helps.
DRIFT_RULE = False

#: Fire as soon as an item is held (actors.FireRule).
#: Off until scripts/evaluate_dagger.py --fire both shows it helps.
FIRE_RULE = False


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
    """Greedy multi-head policy trained by DAgger (see learn.py)."""
    return make_dagger_actor(module_dir, observation_space, action_space, rescue=RESCUE_FALLBACK,
                             nitro=NITRO_RULE, drift=DRIFT_RULE,
                             fire=FIRE_RULE)
