"""
The learners' environment

Differences from the earlier lab: 4 karts and a random track at each reset
(instead of 1 kart on abyss), and the actor's own ``env_name`` (the same
wrappers as on ML-Arena) instead of hand-picked wrappers.

As on ML-Arena (challenge page): 17 tracks, every track except
EXCLUDED_TRACKS, and observations with at most MAX_PATHS path nodes ahead.
"""

import gymnasium as gym
from pystk2_gymnasium import AgentSpec
from pystk2_gymnasium.envs import kart_action_space

#: As on ML-Arena (scripts/check_submission.py)
NUM_KARTS = 4
#: Registered max_episode_steps of the pystk2-gymnasium environments
MAX_EPISODE_STEPS = 1500
#: Path nodes ahead in the observation, as on ML-Arena (the default, None,
#: means every node and makes each step about 4x slower)
MAX_PATHS = 20
#: Tracks that ML-Arena never draws
EXCLUDED_TRACKS = ("minigolf", "mines", "stk_enterprise", "xr591")
#: Order of a flattened MultiDiscrete action: the flattener sorts the keys
#: (pystk2_gymnasium/wrappers.py, SpaceFlattener)
ACTION_KEYS = sorted(kart_action_space().spaces)


def use_arena_tracks(env: gym.Env) -> gym.Env:
    """Restrict ``env`` to the arena's tracks: random resets and all_tracks().

    The env picks a random track in ``self.TRACKS`` (a class variable filled
    when the first env is created); an instance attribute shadows it.
    """
    base = env.unwrapped
    base.TRACKS = [t for t in type(base).TRACKS if t not in EXCLUDED_TRACKS]
    return env


def make_env(env_name: str, player_name: str, max_steps: int = MAX_EPISODE_STEPS) -> gym.Env:
    """One learner kart among NUM_KARTS (the others are the game's AI).

    The track is random among the arena's tracks at each reset, unless
    ``set_track(env, track)`` is used.
    """
    env = gym.make(
        env_name,
        render_mode=None,
        num_kart=NUM_KARTS,
        max_paths=MAX_PATHS,
        agent=AgentSpec(use_ai=False, name=player_name),
        max_episode_steps=max_steps,
        disable_env_checker=True,
    )
    return use_arena_tracks(env)


def all_tracks(env: gym.Env) -> list[str]:
    """The env's tracks: the arena's 17 when made by make_env / use_arena_tracks."""
    return list(env.unwrapped.TRACKS)


def set_track(env: gym.Env, track: str | None):
    """Track of the next resets (None: random). Read by reset_race()."""
    env.unwrapped.default_track = track
