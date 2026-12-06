"""Evaluation on fixed races (adapted from dAgger-RLPD-STK ``stk_experiment.py``:
``evaluate_policy``, ``write_json``).

The score is now the race outcome against 3 opponents (finished, rank) on
several tracks, instead of the return of a lap alone on one track.
"""

import json
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np

from stk_common.envs import NUM_KARTS, set_track

#: Evaluation seeds during training (they select the best checkpoint),
#: disjoint from collection seeds
EVAL_SEED_OFFSET = 100_000
#: Test seeds, to compare finished agents on races never used in training
TEST_SEED_OFFSET = 300_000


def eval_races(tracks: list[str], seeds_per_track: int, seed_offset: int = EVAL_SEED_OFFSET,
               balanced: bool = False) -> list[tuple]:
    """The same fixed race list for every evaluation, so they compare.

    Without ``balanced``: (track, seed); the learner's start slot then comes
    from the seed (the same on every track: 300000..300002 give slots 3, 3, 2,
    i.e. it always starts 4th or 3rd). With ``balanced``: (track, seed, slot)
    for the 4 start slots (0 = front of the grid), as on ML-Arena, where the
    multi-agent env shuffles the grid at every race.
    """
    if balanced:
        return [(t, seed_offset + s, slot) for t in tracks for s in range(seeds_per_track)
                for slot in range(NUM_KARTS)]
    return [(t, seed_offset + s) for t in tracks for s in range(seeds_per_track)]


def evaluate(env: gym.Env, act: Callable[[Any], Any], races,
             on_reset: Callable[[], Any] | None = None) -> list[dict]:
    """``act(obs) -> action`` drives alone on each (track, seed) race.

    ``on_reset()`` is called at the start of each race, e.g. to give a
    stateful actor a new state.
    """
    results = []
    agent = env.unwrapped.agent
    default_slot = agent.rank_start
    try:
        for race in races:
            track, seed = race[0], race[1]
            agent.rank_start = race[2] if len(race) > 2 else default_slot  # Forced start slot
            set_track(env, track)
            obs, _ = env.reset(seed=seed)
            if on_reset is not None:
                on_reset()
            terminated = truncated = False
            steps, ret, info = 0, 0.0, {}
            while not (terminated or truncated):
                obs, reward, terminated, truncated, info = env.step(act(obs))
                steps += 1
                ret += float(reward)
            results.append({
                "track": track,
                "seed": seed,
                "slot": int(env.unwrapped.kart_ix),
                "finished": bool(terminated),
                "rank": int(info.get("position", NUM_KARTS)),
                "steps": steps,
                "distance": float(info.get("distance", 0.0)),
                "return": ret,
            })
    finally:
        set_track(env, None)  # Back to random tracks
        agent.rank_start = default_slot  # Back to random start slots
    return results


def summarize(results: list[dict]) -> dict:
    finished = [r["steps"] for r in results if r["finished"]]
    return {
        "finish_rate": float(np.mean([r["finished"] for r in results])),
        "mean_rank": float(np.mean([r["rank"] for r in results])),
        "mean_steps_finished": float(np.mean(finished)) if finished else None,
        "mean_return": float(np.mean([r["return"] for r in results])),
    }


def write_json(path: Path, value: Any):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + "\n")
