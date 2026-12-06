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
#: Hybrid action of ``flattened-v0`` (SpaceFlattener, keys sorted within each
#: part): continuous = [acceleration, steer], discrete = [brake, drift, fire,
#: nitro, rescue]
HYBRID_CONTINUOUS_KEYS = [k for k in ACTION_KEYS if isinstance(kart_action_space()[k], gym.spaces.Box)]
HYBRID_DISCRETE_KEYS = [k for k in ACTION_KEYS if k not in HYBRID_CONTINUOUS_KEYS]


def use_arena_tracks(env: gym.Env) -> gym.Env:
    """Restrict ``env`` to the arena's tracks: random resets and all_tracks().

    The env picks a random track in ``self.TRACKS`` (a class variable filled
    when the first env is created); an instance attribute shadows it.
    """
    base = env.unwrapped
    base.TRACKS = [t for t in type(base).TRACKS if t not in EXCLUDED_TRACKS]
    return env


def make_env(env_name: str, player_name: str, max_steps: int = MAX_EPISODE_STEPS,
             use_ai: bool = False, render_mode: str | None = None,
             num_kart: int = NUM_KARTS) -> gym.Env:
    """One learner kart among ``num_kart`` (the others are the game's AI; 1: alone).

    The track is random among the arena's tracks at each reset, unless
    ``set_track(env, track)`` is used. With ``use_ai``, the game's AI drives
    the learner's kart too (the actions given to step() are ignored).
    ``render_mode="human"`` opens a game window (scripts/render_race.py).
    """
    env = gym.make(
        env_name,
        render_mode=render_mode,
        num_kart=num_kart,
        max_paths=MAX_PATHS,
        agent=AgentSpec(use_ai=use_ai, name=player_name),
        max_episode_steps=max_steps,
        disable_env_checker=True,
    )
    return use_arena_tracks(env)


def observation_transform(env: gym.Env):
    """``raw obs -> wrapped obs`` with the env's own observation wrappers.

    Applies, from the innermost to the outermost, every wrapper of ``env``
    that transforms observations (e.g. ConstantSizedObservations,
    PolarObservations, DiscreteActionsWrapper, FlattenerWrapper): the
    observation of *another* kart (``env.unwrapped.get_observation(ix, ...)``)
    then gets the same form as the one step() returns for the learner's kart.
    """
    wrappers = []
    w = env
    while isinstance(w, gym.Wrapper):
        # Only the transforming wrappers define observation() (not TimeLimit, ...)
        if callable(getattr(w, "observation", None)):
            wrappers.append(w)
        w = w.env
    wrappers.reverse()

    def transform(raw_obs):
        obs = raw_obs
        for wrapper in wrappers:
            obs = wrapper.observation(obs)
        return obs

    return transform


def all_tracks(env: gym.Env) -> list[str]:
    """The env's tracks: the arena's 17 when made by make_env / use_arena_tracks."""
    return list(env.unwrapped.TRACKS)


def set_track(env: gym.Env, track: str | None):
    """Track of the next resets (None: random). Read by reset_race()."""
    env.unwrapped.default_track = track
