"""Per-track CMA-ES tuning of driver v4's new settings (skid controller + predictive kart passing),
in races against the game's AI (not solo), so passing and blocking are exercised.

Start point per track: v4's per-track table (= v3 merged) with skid on and kart_v4 on, and the
defaults below. Only SEARCH_V4 is tuned (v3's settings stay as tuned before).
Score of a set = mean over --seeds races of finish steps + --rank-weight x (rank - 1).
At the end base (skid/kart_v4 off = v3 merged), the best set seen and the final CMA mean race
--check-seeds fresh seeds; the best scoring one is kept.

Output: results/tune_v4/<timestamp>/{<track>.json, per_track_params.json}; copy the last into
src/driver_v4/ to use it.

    PYTHONPATH=src uv run python scripts/tune_v4_cma.py --tracks olivermath --generations 1 --population 4 --seeds 1 --check-seeds 1  # smoke
    PYTHONPATH=src uv run python scripts/tune_v4_cma.py --opponents 3 --seeds 6 --check-seeds 8 --workers 16                       # all
    PYTHONPATH=src uv run python scripts/tune_v4_cma.py --search line --rank-weight 10 --workers 16   # racing line + wall_margin
"""

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tune_per_track import ROOT, TRACKS  # noqa: E402
from tune_per_track_cma import CMAES  # noqa: E402

SEARCH_V4 = {
    "skid_curv": (0.004, 0.03),
    "skid_start_dur": (0.6, 2.0),
    "skid_end_dur": (0.3, 1.5),
    "skid_min_hold": (5.0, 20.0),
    "skid_max_hold": (25.0, 80.0),
    "skid_max_cmd": (1.0, 2.0),
    "skid_start_frac": (0.5, 2.0),
    "kart_look": (10.0, 40.0),
    "kart_clear": (1.0, 3.5),
    "side_z": (1.0, 5.0),
    "side_x": (1.5, 4.0),
    "side_steer": (0.0, 0.4),
}
#: --search line: the racing line only (skid and v4 passing off), for the flash_v3 driver.
#: Solo tuning made the line hug the edges (no risk without opponents); here it races opponents.
SEARCH_LINE = {
    "inside_frac": (0.0, 0.8),
    "entry_frac": (0.0, 0.5),
    "entry_lead": (0.0, 30.0),
    "max_offset": (0.2, 1.0),
    "wall_margin": (0.5, 4.0),
}
#: A centred line, also checked at the end of --search line
CENTRED = {"inside_frac": 0.0, "entry_frac": 0.0, "max_offset": 0.3}
SEARCH = SEARCH_V4  # Set by --search
INTEGER = {"skid_min_hold", "skid_max_hold"}
TUNE_SEED_OFFSET = 10_000_000
CHECK_SEED_OFFSET = 11_000_000


def race(params: dict, track: str, seed: int, opponents: int, max_steps: int) -> tuple[int, int]:
    """(finish steps or max_steps, final rank) of driver v4 against ``opponents`` AI karts."""
    from stk_common.envs import make_env, set_track
    from driver_v4.driver import NewDriver

    env = make_env("supertuxkart/full-v0", "tune-v4", max_steps, num_kart=opponents + 1)
    try:
        set_track(env, track)
        obs, _ = env.reset(seed=seed)
        params = dict(params)
        zones = params.pop("_zones", [])
        driver = NewDriver(params=params, per_track=False)
        driver.zones = zones  # Hidden-obstacle zones of the track (per_track=False skips them)
        steps, done, terminated, info = 0, False, False, {}
        while not done:
            a = driver.choose_action(obs)
            action = {"acceleration": np.array([a["acceleration"]], np.float32),
                      "steer": np.array([a["steer"]], np.float32),
                      **{k: int(bool(a[k])) for k in ("brake", "drift", "fire", "nitro", "rescue")}}
            obs, _, terminated, truncated, info = env.step(action)
            steps += 1
            done = terminated or truncated
        return (steps if terminated else max_steps), int(info.get("position", opponents + 1))
    finally:
        env.close()


def to_params(base: dict, u: np.ndarray) -> dict:
    out = dict(base)
    for x, (key, (lo, hi)) in zip(np.clip(u, 0.0, 1.0), SEARCH.items()):
        v = lo + float(x) * (hi - lo)
        out[key] = int(round(v)) if key in INTEGER else v
    return out


def to_unit(params: dict) -> np.ndarray:
    return np.array([(float(params[k]) - lo) / (hi - lo) for k, (lo, hi) in SEARCH.items()]).clip(0, 1)


def evaluate(pool, sets, track, seeds, args):
    jobs = [(p, track, s, args.opponents, args.max_steps) for p in sets for s in seeds]
    res = list(pool.map(race, *zip(*jobs)))
    n, out = len(seeds), []
    for i in range(len(sets)):
        r = res[i * n:(i + 1) * n]
        steps, ranks = np.mean([x[0] for x in r]), np.mean([x[1] for x in r])
        out.append((float(steps + args.rank_weight * (ranks - 1)), float(steps), float(ranks)))
    return out


def tune_track(pool, track, table, args, run_dir):
    from driver_v4.driver import PARAMS

    v3 = {**PARAMS, **table.get(track, {}).get("params", {}), "_zones": table.get(track, {}).get("zones", [])}
    base = {**v3, "skid": 0, "kart_v4": 0}           # = v3 merged (flash_v3's driver)
    if args.search == "line":
        start = base                                 # Search from the current line
        names = ["v3", "centred", "line_best", "line_mean"]
        extra = [{**base, **CENTRED}]
    else:
        start = {**v3, "skid": 1, "kart_v4": 1}      # v4 defaults
        names = ["v3", "v4_default", "v4_best", "v4_mean"]
        extra = [start]
    rng = np.random.default_rng(args.seed + (TRACKS.index(track) if track in TRACKS else 0))
    seeds = [TUNE_SEED_OFFSET + s for s in range(args.seeds)]
    es = CMAES(to_unit(start), args.sigma, args.population)
    best, best_score, history, t0 = start, evaluate(pool, [start], track, seeds, args)[0][0], [], time.time()
    for gen in range(args.generations):
        units = es.ask(rng)
        sets = [to_params(start, u) for u in units]
        scores = [r[0] for r in evaluate(pool, sets, track, seeds, args)]
        es.tell(units, scores)
        i = int(np.argmin(scores))
        if scores[i] < best_score:
            best, best_score = sets[i], scores[i]
        history.append({"generation": gen, "best": scores[i], "mean": float(np.mean(scores)), "best_so_far": best_score})
        print(f"  {track} gen {gen}: best {scores[i]:.1f}  so far {best_score:.1f}  sigma {es.sigma:.3f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    mean_set = to_params(start, es.mean)
    check = [CHECK_SEED_OFFSET + s for s in range(args.check_seeds)]
    sets = [base, *extra, best, mean_set]
    res = evaluate(pool, sets, track, check, args)
    k = int(np.argmin([r[0] for r in res]))
    result = {"track": track, "kept": names[k], "check": {n: {"score": r[0], "steps": r[1], "rank": r[2]}
                                                          for n, r in zip(names, res)},
              "params": sets[k], "history": history}
    (run_dir / f"{track}.json").write_text(json.dumps(result, indent=1))
    print(f"{track}: " + "  ".join(f"{n} {r[1]:.1f} st / rank {r[2]:.2f}" for n, r in zip(names, res))
          + f"  -> keep {names[k]}", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", nargs="+", default=TRACKS)
    ap.add_argument("--search", choices=["v4", "line"], default="v4",
                    help="v4: skid + passing settings; line: racing line + wall_margin (skid / passing off)")
    ap.add_argument("--opponents", type=int, default=3, help="AI karts in each race")
    ap.add_argument("--rank-weight", type=float, default=30.0, help="steps per place in the score")
    ap.add_argument("--generations", type=int, default=12)
    ap.add_argument("--population", type=int, default=12)
    ap.add_argument("--sigma", type=float, default=0.2)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--check-seeds", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=1500)
    ap.add_argument("--table", type=Path, default=ROOT / "src" / "driver_v4" / "per_track_params.json")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results" / "tune_v4")
    args = ap.parse_args()
    global SEARCH
    SEARCH = SEARCH_LINE if args.search == "line" else SEARCH_V4

    table = json.loads(args.table.read_text())
    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps({**{k: str(v) for k, v in vars(args).items()},
                                                     "search": SEARCH}, indent=1))
    out = {}
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        for track in args.tracks:
            r = tune_track(pool, track, table, args, run_dir)
            out[track] = {**table.get(track, {}), "params": {k: v for k, v in r["params"].items() if k != "_zones"}}
            (run_dir / "per_track_params.json").write_text(json.dumps(out, indent=1))
    print(f"Saved {run_dir / 'per_track_params.json'}")


if __name__ == "__main__":
    main()
