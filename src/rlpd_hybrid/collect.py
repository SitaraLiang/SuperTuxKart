"""Offline dataset for RLPD: the new drivers race in the training setup.

Teacher per track: v2 (src/new_driver, tuned params) on --v2-tracks (where
v2 beat v1 in both head-to-heads), v1 (archive/src/new_driver_v1, frozen) on the
others. 4 karts (the 3 others are the game's AI), max_paths 20, flattened-v0
(the learner's observation), tracks in turn so that each gets the same number
of races.

Stored per transition: observation (continuous, discrete), action (acceleration
and steer normalised to [-1, 1], brake, drift, fire, nitro), env reward,
positions gained (for the overtake bonus, added in learn.py), next
observation, terminated (race finished; not the time limit). Steps where the
teacher presses rescue are not stored: the network does not choose rescue
(it is a rule), so their action would be mislabelled.

Run from the repository root (local only):

    PYTHONPATH=src uv run python -m rlpd_hybrid.collect --transitions 2000 --workers 1      # smoke test
    PYTHONPATH=src uv run python -m rlpd_hybrid.collect                                     # 200k transitions

Output: results/rlpd_hybrid/offline/<timestamp>/offline.npz, meta.json (per-track teacher, race results).
"""

import argparse
import functools
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from stk_common import ROOT
from stk_common.envs import MAX_EPISODE_STEPS, NUM_KARTS, all_tracks, make_env, set_track
from stk_common.evaluation import write_json
from stk_common.experts import Expert

#: Race seeds of the collection, apart from the other uses (100_000+ ... 800_000+)
COLLECT_SEED_OFFSET = 900_000
#: Tracks where v2 finished ahead of v1 on average in BOTH 102-race head-to-heads
#: (results/driver_v2tuned_vs_v1 and results/v2race_vs_v1, 6 races per track each); v1 elsewhere
DEFAULT_V2_TRACKS = ["black_forest", "candela_city", "cornfield_crossing", "snowtuxpeak"]
V1_DIR = ROOT / "archive" / "src" / "new_driver_v1"
V2_DIR = ROOT / "src" / "new_driver"
ENV_NAME = "supertuxkart/flattened-v0"


def teachers(v2_tracks):
    """{track: driver class, None: v1} for stk_common.experts.Expert."""
    sys.path.insert(0, str(V1_DIR.parent))
    from new_driver.driver import NewDriver as V2, load_params as load_v2
    from new_driver_v1.driver import NewDriver as V1, load_params as load_v1

    v1 = functools.partial(V1, params=load_v1(V1_DIR / "best_params.json"))
    v2 = functools.partial(V2, params=load_v2(V2_DIR / "best_params.json"))
    return {**{t: v2 for t in v2_tracks}, None: v1}


def collect_worker(worker: int, n_workers: int, n_transitions: int, v2_tracks, max_steps: int):
    """Races k = worker, worker + n_workers, ... until this worker has ``n_transitions``."""
    env = make_env(ENV_NAME, "rlpd-collect", max_steps)
    expert = Expert(env, teachers(v2_tracks))
    tracks = sorted(all_tracks(env))
    space = env.action_space["continuous"]
    low, high = space.low.astype(np.float32), space.high.astype(np.float32)
    rows = {k: [] for k in ("c", "d", "a", "reward", "gained", "c2", "d2", "terminated", "track")}
    races = []
    k = worker
    try:
        with tqdm(total=n_transitions, desc=f"worker {worker}", position=worker, unit="step") as progress:
            while len(rows["a"]) < n_transitions:
                track = tracks[k % len(tracks)]
                set_track(env, track)
                obs, _ = env.reset(seed=COLLECT_SEED_OFFSET + k)
                expert.reset()
                terminated = truncated = False
                position, steps, info, rescues = None, 0, {}, 0
                while not (terminated or truncated):
                    action = expert()
                    next_obs, reward, terminated, truncated, info = env.step(action)
                    steps += 1
                    new_position = int(info.get("position", NUM_KARTS))
                    gained = 0 if position is None else position - new_position
                    position = new_position
                    buttons = np.asarray(action["discrete"], dtype=np.float32)
                    if buttons[4] > 0:  # rescue: a rule, not the network's choice
                        rescues += 1
                    elif len(rows["a"]) < n_transitions:
                        a = 2 * (np.asarray(action["continuous"], np.float32) - low) / (high - low) - 1
                        rows["c"].append(np.asarray(obs["continuous"], np.float32))
                        rows["d"].append(np.asarray(obs["discrete"], np.int16))
                        rows["a"].append(np.concatenate([a, buttons[:4]]).astype(np.float32))
                        rows["reward"].append(float(reward))
                        rows["gained"].append(gained)
                        rows["c2"].append(np.asarray(next_obs["continuous"], np.float32))
                        rows["d2"].append(np.asarray(next_obs["discrete"], np.int16))
                        rows["terminated"].append(float(terminated))
                        rows["track"].append(track)
                        progress.update()
                    obs = next_obs
                races.append({"track": track, "seed": COLLECT_SEED_OFFSET + k,
                              "teacher": "v2" if track in v2_tracks else "v1", "finished": bool(terminated),
                              "rank": position, "steps": steps, "rescues": rescues})
                k += n_workers
    finally:
        env.close()
    return {key: np.stack(v) if key in ("c", "d", "a", "c2", "d2") else np.asarray(v)
            for key, v in rows.items()}, races


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--transitions", type=int, default=200_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--v2-tracks", nargs="*", default=DEFAULT_V2_TRACKS)
    parser.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "rlpd_hybrid" / "offline")
    args = parser.parse_args()
    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True)

    per_worker = -(-args.transitions // args.workers)
    jobs = [(w, args.workers, per_worker, args.v2_tracks, args.max_steps) for w in range(args.workers)]
    if args.workers == 1:
        results = [collect_worker(*jobs[0])]
    else:
        # Not multiprocessing.Pool: its workers are daemonic, and pystk starts its own child process
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(collect_worker, *zip(*jobs)))

    data = {key: np.concatenate([r[0][key] for r in results]) for key in results[0][0]}
    races = [race for r in results for race in r[1]]
    np.savez_compressed(run_dir / "offline.npz", **data)
    by_track = {}
    for race in races:
        t = by_track.setdefault(race["track"], {"teacher": race["teacher"], "races": 0, "finished": 0, "ranks": []})
        t["races"] += 1
        t["finished"] += race["finished"]
        t["ranks"].append(race["rank"])
    summary = {t: {"teacher": v["teacher"], "races": v["races"], "finish_rate": v["finished"] / v["races"],
                   "mean_rank": float(np.mean(v["ranks"]))} for t, v in sorted(by_track.items())}
    write_json(run_dir / "meta.json", {**vars(args), "transitions": int(len(data["a"])), "races": len(races),
                                       "finish_rate": float(np.mean([r["finished"] for r in races])),
                                       "mean_rank": float(np.mean([r["rank"] for r in races])),
                                       "per_track": summary, "race_list": races})
    print(f"{len(data['a'])} transitions from {len(races)} races "
          f"(finish {np.mean([r['finished'] for r in races]):.2f}, rank {np.mean([r['rank'] for r in races]):.2f}) "
          f"saved to {run_dir / 'offline.npz'}")


if __name__ == "__main__":
    main()
