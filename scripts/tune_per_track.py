"""Per-track tuning of driver v3 (src/driver_v3) with the cross-entropy method, on solo time trials.

For each track: CEM over the parameters in SEARCH, starting from
src/driver_v3/best_params.json (v1's tuning) as the mean; the score of a set is its
mean finish steps over --seeds races alone on the track (not finished = --max-steps).
At the end, the best set and the base set race --check-seeds fresh seeds;
the tuned set is kept only if it is faster there (else the base set is kept).

Output: <output-dir>/<timestamp>/<track>.json (history, base vs tuned) and
per_track_params.json = {track: {"length": track length, "params": {...}}} for
the driver (copy it to src/driver_v3/per_track_params.json). The driver recognises
the track from the largest value of paths_distance in its first observation
(the track length, unique per track).

Run from the repository root:

    PYTHONPATH=src uv run python scripts/tune_per_track.py --tracks abyss --generations 1 --population 4   # smoke test
    PYTHONPATH=src uv run python scripts/tune_per_track.py                                                 # all tracks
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TRACKS = ["abyss", "black_forest", "candela_city", "cocoa_temple", "cornfield_crossing", "fortmagma",
          "gran_paradiso_island", "hacienda", "lighthouse", "olivermath", "ravenbridge_mansion", "sandtrack",
          "scotland", "snowmountain", "snowtuxpeak", "volcano_island", "zengarden"]

#: Tuned parameters and their bounds (speed profile, line, steering, boosts, drift taps)
SEARCH = {
    "a_lat": (8.0, 60.0),
    "a_brake": (5.0, 40.0),
    "v_top": (25.0, 60.0),
    "throttle_band": (0.5, 6.0),
    "brake_margin": (0.5, 8.0),
    "curv_smooth": (0.0, 15.0),
    "look_base": (1.0, 10.0),
    "look_time": (0.1, 0.8),
    "steer_gain": (1.0, 10.0),
    "inside_frac": (0.0, 0.8),
    "entry_frac": (0.0, 0.5),
    "entry_lead": (0.0, 30.0),
    "slip_comp": (0.0, 1.0),
    "max_offset": (0.3, 1.0),
    "nitro_margin": (-2.0, 10.0),
    "nitro_max_steer": (0.1, 0.8),
    "pickup_dist": (0.0, 30.0),
    "pickup_width": (0.5, 4.0),
    "drift_tap": (0.0, 6.0),          # rounded; 0 = off
    "drift_min_curv": (0.005, 0.06),
    "drift_min_steer": (0.1, 0.8),
}
INTEGER = {"drift_tap"}
#: Seeds of the tuning races / of the final check (apart from the other uses)
TUNE_SEED_OFFSET = 6_000_000
CHECK_SEED_OFFSET = 7_000_000


def time_trial(params: dict, track: str, seed: int, max_steps: int) -> int:
    """Finish steps of driver v3 alone on ``track`` (max_steps if not finished)."""
    from stk_common.envs import make_env, set_track
    from driver_v3.driver import NewDriver

    env = make_env("supertuxkart/full-v0", "tune", max_steps, num_kart=1)
    try:
        set_track(env, track)
        obs, _ = env.reset(seed=seed)
        driver = NewDriver(params=params, per_track=False)
        steps, done, terminated = 0, False, False
        while not done:
            a = driver.choose_action(obs)
            action = {"acceleration": np.array([a["acceleration"]], np.float32),
                      "steer": np.array([a["steer"]], np.float32),
                      **{k: int(bool(a[k])) for k in ("brake", "drift", "fire", "nitro", "rescue")}}
            obs, _, terminated, truncated, _ = env.step(action)
            steps += 1
            done = terminated or truncated
        return steps if terminated else max_steps
    finally:
        env.close()


def to_params(base: dict, u: np.ndarray) -> dict:
    """[0, 1] vector -> parameters (bounds of SEARCH) on top of ``base``."""
    out = dict(base)
    for x, (key, (lo, hi)) in zip(np.clip(u, 0.0, 1.0), SEARCH.items()):
        value = lo + float(x) * (hi - lo)
        out[key] = int(round(value)) if key in INTEGER else value
    return out


def to_unit(params: dict) -> np.ndarray:
    return np.array([(float(params.get(k, lo)) - lo) / (hi - lo) for k, (lo, hi) in SEARCH.items()]).clip(0, 1)


def evaluate(pool, sets: list, track: str, seeds: list, max_steps: int) -> list[float]:
    jobs = [(p, track, s, max_steps) for p in sets for s in seeds]
    steps = list(pool.map(time_trial, *zip(*jobs)))
    n = len(seeds)
    return [float(np.mean(steps[i * n:(i + 1) * n])) for i in range(len(sets))]


def track_length(track: str) -> float:
    from stk_common.envs import make_env, set_track

    env = make_env("supertuxkart/full-v0", "length", 10, num_kart=1)
    try:
        set_track(env, track)
        obs, _ = env.reset(seed=0)
        return round(float(np.asarray(obs["paths_distance"], dtype=np.float64).max()), 2)
    finally:
        env.close()


def tune_track(pool, track: str, base: dict, args, run_dir: Path) -> dict:
    rng = np.random.default_rng(args.seed + TRACKS.index(track) if track in TRACKS else args.seed)
    mean, std = to_unit(base), np.full(len(SEARCH), args.init_std)
    seeds = [TUNE_SEED_OFFSET + s for s in range(args.seeds)]
    base_score = evaluate(pool, [base], track, seeds, args.max_steps)[0]
    best, best_score, history = dict(base), base_score, []
    start = time.time()
    for gen in range(args.generations):
        units = [mean] + [mean + std * rng.standard_normal(len(SEARCH)) for _ in range(args.population - 1)]
        units = [np.clip(u, 0, 1) for u in units]
        sets = [to_params(base, u) for u in units]
        scores = evaluate(pool, sets, track, seeds, args.max_steps)
        order = np.argsort(scores)
        elites = [units[i] for i in order[: max(1, int(args.elite_frac * len(units)))]]
        mean = args.smoothing * np.mean(elites, axis=0) + (1 - args.smoothing) * mean
        std = np.maximum(args.smoothing * np.std(elites, axis=0) + (1 - args.smoothing) * std, args.min_std)
        if scores[order[0]] < best_score:
            best, best_score = sets[order[0]], scores[order[0]]
        history.append({"generation": gen, "best": float(scores[order[0]]), "mean_of_set": float(np.mean(scores)),
                        "best_so_far": best_score})
        print(f"  {track} gen {gen}: best {scores[order[0]]:.1f}  best so far {best_score:.1f}  "
              f"(base {base_score:.1f}, {time.time() - start:.0f} s)", flush=True)

    # Check on fresh seeds: keep the tuned set only if it is faster there
    check = [CHECK_SEED_OFFSET + s for s in range(args.check_seeds)]
    base_check, tuned_check = evaluate(pool, [base, best], track, check, args.max_steps)
    keep = tuned_check < base_check
    result = {"track": track, "length": track_length(track), "base_tune": base_score, "tuned_tune": best_score,
              "base_check": base_check, "tuned_check": tuned_check, "kept": "tuned" if keep else "base",
              "params": best if keep else base, "history": history}
    (run_dir / f"{track}.json").write_text(json.dumps(result, indent=1))
    print(f"{track}: tuning {base_score:.1f} -> {best_score:.1f}; check {base_check:.1f} -> {tuned_check:.1f} "
          f"-> keep {result['kept']}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tracks", nargs="+", default=TRACKS)
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--elite-frac", type=float, default=0.25)
    parser.add_argument("--init-std", type=float, default=0.12)
    parser.add_argument("--min-std", type=float, default=0.02)
    parser.add_argument("--smoothing", type=float, default=0.7)
    parser.add_argument("--seeds", type=int, default=2, help="Races per candidate (the physics is near deterministic)")
    parser.add_argument("--check-seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--base", type=Path, default=ROOT / "src" / "driver_v3" / "best_params.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "per_track")
    args = parser.parse_args()

    from driver_v3.driver import load_params

    base = {**load_params(args.base), "start_delay": 10}
    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps({**{k: str(v) for k, v in vars(args).items()},
                                                     "search": SEARCH, "base_params": base}, indent=1))
    table = {}
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        for track in args.tracks:
            r = tune_track(pool, track, base, args, run_dir)
            table[track] = {"length": r["length"], "params": r["params"]}
            (run_dir / "per_track_params.json").write_text(json.dumps(table, indent=1))
    print(f"Saved {run_dir / 'per_track_params.json'}")


if __name__ == "__main__":
    main()
