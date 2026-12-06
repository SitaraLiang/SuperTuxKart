"""Tune the new driver's parameters (src/new_driver) with the cross-entropy method.

Each generation: --population parameter sets are sampled from a Gaussian
(in [0, 1] per parameter, mapped to the bounds of SEARCH); each drives the
same --tracks-per-gen races (random tracks, new seeds), with a single game-AI
kart (the score is time; little traffic: faster and less noisy than 4 karts;
alone is impossible: flattened-v0 fails with no other kart). Team 4 drives the same races: the
score of a set is the mean of steps / team 4's steps (< 1: faster than team
4; not finished = --max-steps). The best --elite-frac move the Gaussian.

Races run in --workers parallel processes (one pystk each).

--mode race: instead, every candidate races in ``pystk2 race`` - the arena's
own format (4 karts, 1 lap, 20 paths, 1 s per action) - against --opponents
(default: team 4, DAgger hybrid v1, DAgger baseline; ``--opponents`` with no
folder: 3 game-AI karts); score = mean finishing
position (1 = best, 4 = worst; an agent error counts 4). pystk2 race has no
seed: the grid changes every race, so this score is noisier (use more
--tracks-per-gen). Candidates are written as agent folders in candidates/.

At the end (and with --final-only on a saved run), the CEM mean and the best
set found are raced on all 17 tracks x --final-seeds against team 4; the
better one is saved as best_params.json.

Run from the repository root:

    uv run python scripts/cem_driver.py --generations 1 --population 4 --tracks-per-gen 2 --final-seeds 0   # smoke test
    uv run python scripts/cem_driver.py                                                                     # ~30-60 min
    uv run python scripts/cem_driver.py --mode race --generations 1 --population 4 --tracks-per-gen 2 --final-seeds 0   # smoke test
    uv run python scripts/cem_driver.py --mode race --tracks-per-gen 10                                     # arena format
    uv run python scripts/cem_driver.py --mode race --tracks-per-gen 10 --opponents                         # vs 3 AI karts
    uv run python scripts/cem_driver.py --mode race --search traffic --init src/new_driver/best_params.json \
        --tracks-per-gen 17 --opponents archive/src/new_driver_v1 archive/src/expert_team4   # traffic only, vs v1 (ref) + team4 + 1 AI

Outputs in results/cem_driver/<timestamp>/: history.csv (per generation),
candidates.csv (every set and its score), mean_genXX.json, best_params.json.
Use: cp results/cem_driver/<run>/best_params.json src/new_driver/  (pystk2 race),
or --expert-team new:results/cem_driver/<run>/best_params.json (DAgger).
"""

import argparse
import csv
import functools
import json
import multiprocessing as mp
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from new_driver.driver import PARAMS, NewDriver  # noqa: E402
from stk_common import DEFAULT_COURSE_SRC  # noqa: E402
from stk_common.envs import MAX_EPISODE_STEPS  # noqa: E402
from stk_common.evaluation import write_json  # noqa: E402

ENV_NAME = "supertuxkart/flattened-v0"
#: Training seeds: away from the evaluation (TEST_SEED_OFFSET 300000) and DAgger seeds
SEED_OFFSET = 700_000

#: Parameters searched and their bounds (the others keep driver.PARAMS)
SEARCH = {
    "a_lat": (8.0, 60.0),
    "a_brake": (5.0, 40.0),
    "v_top": (25.0, 60.0),
    "throttle_band": (0.5, 6.0),
    "brake_margin": (0.5, 8.0),
    "look_base": (1.0, 10.0),
    "look_time": (0.1, 0.8),
    "steer_gain": (1.0, 10.0),
    "inside_frac": (0.0, 0.8),
    "offroad_speed": (6.0, 25.0),
    "nitro_margin": (0.0, 10.0),
    "curv_smooth": (0.0, 15.0),    # Curvature smoothing (m)
    "entry_frac": (0.0, 0.8),      # Outside line before turns
    "entry_lead": (0.0, 40.0),
    "slip_comp": (0.0, 1.0),       # Steer on the velocity direction
    "max_offset": (0.3, 1.0),
    "avoid_width": (0.0, 3.0),     # Bananas / bubblegum
    "pickup_dist": (0.0, 30.0),    # Nitro / boxes
    "kart_shift": (0.0, 4.0),      # Passing karts
    "edge_margin": (0.0, 2.5),     # Distance kept from the road edge (bridges)
    "shift_scale_max": (1.0, 6.0), # How hard to swerve for close objects
    "offroad_factor": (0.8, 2.5),  # Off the road above this x half width (speed cap, then rescue)
    "fire_cone_x": (0.5, 5.0),     # Fire cone: only matters with opponents (--mode race)
    "fire_cone_z": (5.0, 60.0),
}
#: Searched by default (solo runs so far)
DEFAULT_SEARCH = list(SEARCH)
#: Bounds of traffic / item parameters, searched only on request (--search traffic):
#: solo races (1 AI kart) barely exercise them
SEARCH.update({
    "avoid_dist": (5.0, 40.0),
    "pickup_width": (0.5, 4.0),
    "kart_dist": (3.0, 25.0),
    "kart_width": (0.5, 3.0),
    "drop_dist": (2.0, 25.0),
    "swatter_dist": (2.0, 15.0),
    "zipper_max_steer": (0.0, 1.0),
})
#: --search groups
GROUPS = {
    "default": DEFAULT_SEARCH,
    "traffic": ["avoid_dist", "avoid_width", "pickup_dist", "pickup_width", "kart_dist", "kart_width",
                "kart_shift", "shift_scale_max", "edge_margin", "max_offset", "fire_cone_x", "fire_cone_z",
                "drop_dist", "swatter_dist", "zipper_max_steer"],
    "all": list(SEARCH),
}
KEYS = list(DEFAULT_SEARCH)
#: The 17 tracks of ML-Arena (all_tracks(make_env(...)), as in results/expert_eval)
ARENA_TRACKS = ("abyss", "black_forest", "candela_city", "cocoa_temple", "cornfield_crossing", "fortmagma",
                "gran_paradiso_island", "hacienda", "lighthouse", "olivermath", "ravenbridge_mansion",
                "sandtrack", "scotland", "snowmountain", "snowtuxpeak", "volcano_island", "zengarden")
LOW = np.array([SEARCH[k][0] for k in KEYS])
HIGH = np.array([SEARCH[k][1] for k in KEYS])


def select_search(names: list[str]):
    """Set the searched parameters (KEYS, LOW, HIGH) from parameter names and/or GROUPS."""
    global KEYS, LOW, HIGH
    keys = []
    for name in names:
        for key in GROUPS.get(name, [name]):
            if key not in SEARCH:
                raise SystemExit(f"--search: unknown parameter or group {key!r} "
                                 f"(groups: {', '.join(GROUPS)}; parameters: {', '.join(SEARCH)})")
            if key not in keys:
                keys.append(key)
    KEYS = keys
    LOW = np.array([SEARCH[k][0] for k in KEYS])
    HIGH = np.array([SEARCH[k][1] for k in KEYS])


#: Values of the parameters NOT searched (the defaults, or --init's)
BASE = dict(PARAMS)


def to_params(u: np.ndarray) -> dict:
    """A full parameter set: BASE, with the searched ones from ``u``."""
    return {**BASE, **{k: float(v) for k, v in zip(KEYS, LOW + np.clip(u, 0.0, 1.0) * (HIGH - LOW))}}


def to_unit(params: dict) -> np.ndarray:
    return np.clip((np.array([params[k] for k in KEYS]) - LOW) / (HIGH - LOW), 0.0, 1.0)


# --- Worker processes: one env each, races from a queue ---

def worker(tasks, results, max_steps: int, course_src: str):
    from stk_common.envs import make_env
    from stk_common.evaluation import evaluate
    from stk_common.experts import Expert, load_expert_class, use_course_agents

    use_course_agents(Path(course_src))
    team4 = load_expert_class(4)
    # 2 karts (+1 game AI): with 1 kart, flattened-v0 fails on the empty karts_position
    env = make_env(ENV_NAME, "cem", max_steps, num_kart=2)
    idle = {"continuous": np.zeros(2, np.float32), "discrete": np.zeros(5, np.int64)}
    try:
        while True:
            task = tasks.get()
            if task is None:
                break
            task_id, params, track, seed = task
            cls = team4 if params is None else functools.partial(NewDriver, params=params)
            expert = Expert(env, cls)
            errors = [0]

            def act(_obs):
                try:
                    return expert()
                except Exception:  # A failing driver idles for one step (counted)
                    errors[0] += 1
                    return idle

            r = evaluate(env, act, [(track, seed)], on_reset=expert.reset)[0]
            results.put((task_id, r["finished"], r["steps"] if r["finished"] else max_steps, errors[0]))
    finally:
        env.close()


class Pool:
    """Persistent race workers (non-daemonic: pystk starts its own subprocess)."""

    def __init__(self, n: int, max_steps: int, course_src: Path):
        ctx = mp.get_context("spawn")
        self.tasks, self.results = ctx.Queue(), ctx.Queue()
        self.procs = [ctx.Process(target=worker, args=(self.tasks, self.results, max_steps, str(course_src)))
                      for _ in range(n)]
        for p in self.procs:
            p.start()

    def run(self, jobs: list) -> dict:
        """jobs: [(task_id, params | None, track, seed)] -> {task_id: (finished, steps, errors)}."""
        for job in jobs:
            self.tasks.put(job)
        out = {}
        while len(out) < len(jobs):
            task_id, finished, steps, errors = self.results.get()
            out[task_id] = (finished, steps, errors)
        return out

    def close(self):
        for _ in self.procs:
            self.tasks.put(None)
        for p in self.procs:
            p.join(timeout=60)


def score_sets(pool: Pool, sets: list, races: list) -> list[dict]:
    """Each parameter set (and team 4) on the same races -> per set: score, finish rate."""
    jobs = [(("team4", i), None, t, s) for i, (t, s) in enumerate(races)]
    jobs += [((c, i), params, t, s) for c, params in enumerate(sets) for i, (t, s) in enumerate(races)]
    out = pool.run(jobs)
    ref = [out[("team4", i)][1] for i in range(len(races))]
    scored = []
    for c in range(len(sets)):
        steps = [out[(c, i)][1] for i in range(len(races))]
        scored.append({
            "score": float(np.mean([s / r for s, r in zip(steps, ref)])),
            "finish_rate": float(np.mean([out[(c, i)][0] for i in range(len(races))])),
            "value": float(np.mean(steps)), "ref": float(np.mean(ref)),
            "errors": int(sum(out[(c, i)][2] for i in range(len(races)))),
            "races": [{"track": t, "seed": sd, "steps": out[(c, i)][1], "team4_steps": ref[i],
                       "finished": bool(out[(c, i)][0])} for i, (t, sd) in enumerate(races)],
        })
    return scored


NEW_DRIVER_DIR = ROOT / "src" / "new_driver"
DEFAULT_OPPONENTS = [ROOT / "archive" / "src" / "expert_team4", ROOT / "src" / "dagger_hybrid",
                     ROOT / "src" / "dagger_baseline"]
PYSTK2 = Path(sys.executable).parent / "pystk2"


class RaceScorer:
    """Candidates in pystk2 race (arena format) vs fixed opponents; score = mean position."""

    def __init__(self, run_dir: Path, opponents: list[Path], workers: int):
        self.run_dir, self.opponents, self.workers = run_dir, opponents, workers
        if len(opponents) > 3:
            raise ValueError("at most 3 opponents (4 karts per race)")
        for folder in opponents:
            if not (folder / "pystk_actor.py").exists():
                raise FileNotFoundError(f"opponent {folder} has no pystk_actor.py")

    def candidate_dir(self, params: dict, tag: str) -> Path:
        folder = self.run_dir / "candidates" / tag
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("__init__.py", "driver.py", "pystk_actor.py"):  # __init__: pystk2 race needs it for relative imports
            shutil.copy(NEW_DRIVER_DIR / name, folder / name)
        write_json(folder / "best_params.json", params)  # Read by pystk_actor.create_state
        return folder

    def race(self, agent: Path, track: str, output: Path):
        """{agent key: position} and race steps, or None (error / timeout)."""
        command = [str(PYSTK2), "race", "--num-karts", "4", "--laps", "1", "--max-paths", "20",
                   "--max-steps", "3000", "--action-timeout", "1", "--track", track, "--hide",
                   "--output", str(output), str(agent), *map(str, self.opponents)]
        try:
            subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=900, check=False)
            result = json.loads(output.read_text())
        except (subprocess.TimeoutExpired, OSError, ValueError):
            return None
        if result.get("type") != "results":
            return None
        return {r["key"]: r["position"] for r in result["results"]}, result["steps"]

    def __call__(self, sets: list, races: list, tag: str) -> list[dict]:
        folders = [self.candidate_dir(params, f"{tag}_c{c:02d}") for c, params in enumerate(sets)]
        jobs = [(c, i, track) for c in range(len(sets)) for i, (track, _) in enumerate(races)]
        with ThreadPoolExecutor(self.workers) as pool:
            out = list(pool.map(lambda j: self.race(folders[j[0]], j[2], folders[j[0]] / f"race_{j[1]:02d}.json"), jobs))
        if all(r is None for r in out):  # Not a bad candidate: the setup is broken
            first = folders[0] / "race_00.json"
            detail = first.read_text()[:2000] if first.exists() else "no output file"
            raise RuntimeError(f"every race of {tag} failed; first one:\n{detail}")
        scored = []
        for c in range(len(sets)):
            mine = [r for (cc, _, _), r in zip(jobs, out) if cc == c]
            positions = [4 if r is None else r[0][0] for r in mine]
            team4 = [r[0][1] for r in mine if r is not None and 1 in r[0]]
            errors = sum(r is None for r in mine)
            scored.append({"score": float(np.mean(positions)), "finish_rate": 1.0 - errors / len(mine),
                           "value": float(np.mean(positions)), "ref": float(np.mean(team4)) if team4 else float("nan"),
                           "errors": int(errors)})
        return scored


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["solo", "race"], default="solo",
                        help="solo: time vs team 4, alone; race: position in pystk2 race vs --opponents")
    parser.add_argument("--opponents", nargs="*", type=Path, default=DEFAULT_OPPONENTS,
                        help="--mode race: up to 3 opponent agent folders (first one = reference, 'ref'); "
                             "the other karts are game AI. --opponents with no folder: 3 AI karts")
    parser.add_argument("--generations", type=int, default=15)
    parser.add_argument("--population", type=int, default=12)
    parser.add_argument("--elite-frac", type=float, default=0.25)
    parser.add_argument("--tracks-per-gen", type=int, default=6, help="Random tracks (one new seed each) per generation")
    parser.add_argument("--init-std", type=float, default=0.15, help="In [0, 1] units of each parameter's range")
    parser.add_argument("--min-std", type=float, default=0.03, help="Floor of the std (keeps exploring)")
    parser.add_argument("--smoothing", type=float, default=0.7, help="Weight of the elites in the update")
    parser.add_argument("--final-seeds", type=int, default=2, help="Seeds per track of the final check (0: skip)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--search", nargs="+", default=["default"],
                        help="Parameters to tune: names and/or groups (default, traffic, all); the others keep "
                             "their --init / default values")
    parser.add_argument("--init", type=Path,
                        help="Start from these parameters (e.g. a previous best_params.json) instead of the defaults")
    parser.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS)
    parser.add_argument("--course-src", type=Path, default=DEFAULT_COURSE_SRC)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "cem_driver")
    args = parser.parse_args()
    select_search(args.search)
    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True)
    write_json(run_dir / "config.json", {**vars(args), "searched": {k: SEARCH[k] for k in KEYS}})

    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    tracks = list(ARENA_TRACKS)
    n_elite = max(1, int(round(args.elite_frac * args.population)))
    if args.init is not None:
        from new_driver.driver import load_params
        start = {**PARAMS, **load_params(args.init)}
        print(f"Starting from {args.init}", flush=True)
    else:
        start = {**PARAMS}
    BASE.update(start)
    mean = to_unit(start)
    std = np.full(len(KEYS), args.init_std)
    best = {"score": float("inf"), "params": to_params(mean), "generation": -1}
    next_seed = SEED_OFFSET

    # solo: score = steps / team 4's (value = steps, ref = team 4's steps);
    # race: score = value = mean position (ref = the first opponent's mean position)
    history_fields = ["generation", "best_score", "elite_score", "mean_set_score", "best_finish",
                      "ref", "best_value", "mean_std", "seconds"]
    cand_fields = ["generation", "candidate", "score", "finish_rate", "value", "ref", "errors", *KEYS]
    with (run_dir / "history.csv").open("w", newline="") as h, (run_dir / "candidates.csv").open("w", newline="") as c:
        history, candidates = csv.DictWriter(h, fieldnames=history_fields), csv.DictWriter(c, fieldnames=cand_fields)
        history.writeheader()
        candidates.writeheader()
        if args.mode == "solo":
            pool = Pool(args.workers, args.max_steps, args.course_src.resolve())
            scorer = lambda sets, races, tag: score_sets(pool, sets, races)  # noqa: E731
        else:
            pool = None
            scorer = RaceScorer(run_dir, [o.resolve() for o in args.opponents], args.workers)
        try:
            start = time.time()
            for gen in range(args.generations):
                races = [(t, next_seed + i) for i, t in enumerate(random.sample(tracks, args.tracks_per_gen))]
                next_seed += args.tracks_per_gen
                # The current mean is candidate 0 (unperturbed): its score tracks progress
                units = [mean] + [np.clip(mean + std * rng.standard_normal(len(KEYS)), 0, 1)
                                  for _ in range(args.population - 1)]
                sets = [to_params(u) for u in units]
                scored = scorer(sets, races, f"g{gen:02d}")
                order = np.argsort([s["score"] for s in scored])
                elites = np.array([units[i] for i in order[:n_elite]])
                mean = (1 - args.smoothing) * mean + args.smoothing * elites.mean(axis=0)
                std = np.maximum((1 - args.smoothing) * std + args.smoothing * elites.std(axis=0), args.min_std)

                top = scored[order[0]]
                if top["score"] < best["score"] and top["finish_rate"] == 1.0:
                    best = {"score": top["score"], "params": sets[order[0]], "generation": gen}
                for i, (params, s) in enumerate(zip(sets, scored)):
                    candidates.writerow({"generation": gen, "candidate": i, **{k: round(v, 4) if isinstance(v, float) else v
                                                                                for k, v in s.items() if k != "races"},
                                         **{k: round(params[k], 4) for k in KEYS}})
                row = {"generation": gen, "best_score": round(top["score"], 4),
                       "elite_score": round(float(np.mean([scored[i]["score"] for i in order[:n_elite]])), 4),
                       "mean_set_score": round(scored[0]["score"], 4), "best_finish": top["finish_rate"],
                       "ref": round(top["ref"], 3), "best_value": round(top["value"], 3),
                       "mean_std": round(float(std.mean()), 4), "seconds": round(time.time() - start, 1)}
                history.writerow(row)
                h.flush()
                c.flush()
                write_json(run_dir / f"mean_gen{gen:02d}.json", to_params(mean))
                reference = "team4 = 1.000" if args.mode == "solo" else f"position; ref opponent {row['ref']:.2f}"
                print(f"gen {gen:2d}  best {row['best_score']:.3f}  elites {row['elite_score']:.3f}  "
                      f"mean-set {row['mean_set_score']:.3f}  ({reference})  std {row['mean_std']:.3f}  "
                      f"{row['seconds']:.0f}s", flush=True)

            final = {"mean": to_params(mean), "best": best["params"]}
            if args.final_seeds > 0:
                races = [(t, SEED_OFFSET + 50_000 + s) for t in tracks for s in range(args.final_seeds)]
                print(f"Final check: CEM mean and best set on {len(races)} new races", flush=True)
                scored = scorer([final["mean"], final["best"]], races, "final")
                for name, s in zip(final, scored):
                    print(f"  {name:<5} score {s['score']:.3f}  finish/no-error {s['finish_rate']:.2f}  "
                          f"value {s['value']:.2f} vs ref {s['ref']:.2f}", flush=True)
                write_json(run_dir / "final_check.json",
                           {n: {k: v for k, v in s.items() if k != "races"} for n, s in zip(final, scored)})
                if "races" in scored[0]:  # Solo mode: every race, and the ratio per track
                    with (run_dir / "final_races.csv").open("w", newline="") as file:
                        writer = csv.DictWriter(file, fieldnames=["set", "track", "seed", "steps", "team4_steps", "finished"])
                        writer.writeheader()
                        for name, sc in zip(final, scored):
                            writer.writerows({"set": name, **r} for r in sc["races"])
                    print(f"  {'track':<22}" + "".join(f"{n + ' / team4':>16}" for n in final))
                    for track in tracks:
                        ratios = [np.mean([r["steps"] / r["team4_steps"] for r in sc["races"] if r["track"] == track])
                                  for sc in scored]
                        print(f"  {track:<22}" + "".join(f"{v:>16.3f}" for v in ratios))
                ok = [(s["score"], n) for n, s in zip(final, scored) if s["finish_rate"] == 1.0]
                chosen = min(ok)[1] if ok else "mean"
            else:
                chosen = "mean"
            write_json(run_dir / "best_params.json", {**{k: v for k, v in final[chosen].items()}})
            print(f"best_params.json = CEM {chosen}; saved to {run_dir}")
        finally:
            if pool is not None:
                pool.close()


if __name__ == "__main__":
    main()
