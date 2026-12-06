"""Compare experts (e.g. team4 vs team4new) on the same balanced races.

Each expert drives the learner's kart against 3 game-AI karts on every arena
track from the 4 start slots (68 races with --seeds 1, test seeds), in
``supertuxkart/flattened-v0`` so that its continuous acceleration / steer are
applied exactly. Prints, per expert, finish rate, mean rank, last places and
steps to finish, then the paired difference with the first expert (same
races) and the mean rank by start slot.

Run from the repository root:

    uv run python scripts/evaluate_expert.py --tracks abyss                 # smoke test (4 races per expert)
    uv run python scripts/evaluate_expert.py --experts 4 4new               # 68 races per expert
    uv run python scripts/evaluate_expert.py --experts 4 1 2 3 5 6 7        # + best_per_track.json
    uv run python scripts/evaluate_expert.py --experts 4 best:results/expert_eval/<run>/best_per_track.json

best_per_track.json: for each track, the expert with the best mean rank
(ties: fewer steps), "default" = the best expert overall. Give it as
``best:PATH`` to --experts here or to --expert-team of dagger_hybrid.learn.

Outputs in results/expert_eval/<timestamp>/: races.csv, summary.json.
"""

import argparse
import csv
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stk_common import DEFAULT_COURSE_SRC  # noqa: E402
from stk_common.envs import MAX_EPISODE_STEPS, all_tracks, make_env  # noqa: E402
from stk_common.evaluation import TEST_SEED_OFFSET, eval_races, evaluate, write_json  # noqa: E402
from stk_common.experts import Expert, load_expert_class, use_course_agents  # noqa: E402

ENV_NAME = "supertuxkart/flattened-v0"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experts", nargs="+", default=["4", "4new"], help="Course teams (1-7), 4new or best:FILE.json")
    parser.add_argument("--tracks", nargs="+", help="Default: the 17 tracks of ML-Arena")
    parser.add_argument("--seeds", type=int, default=1, help="Races per track and start slot")
    parser.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS)
    parser.add_argument("--course-src", type=Path, default=DEFAULT_COURSE_SRC)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "expert_eval")
    args = parser.parse_args()
    # Resolve paths before use_course_agents() changes the working directory
    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True)
    use_course_agents(args.course_src.resolve())
    # Load every expert first: a wrong name fails before any race
    try:
        classes = {name: load_expert_class(name) for name in args.experts}
    except ImportError as error:
        parser.error(f"unknown expert ({error}); use a course team number (1-7), 4new or best:FILE.json")

    env = make_env(ENV_NAME, "expert", args.max_steps)
    idle = {"continuous": np.zeros(2, np.float32), "discrete": np.zeros(5, np.int64)}
    rows = []
    try:
        races = eval_races(args.tracks or all_tracks(env), args.seeds, TEST_SEED_OFFSET, balanced=True)
        print(f"{len(races)} balanced races per expert: {args.experts}", flush=True)
        for name in args.experts:
            expert = Expert(env, classes[name])
            errors = [0]

            def act(_obs):
                try:
                    return expert()
                except Exception:  # A failing expert idles for one step (counted)
                    errors[0] += 1
                    return idle

            for r in evaluate(env, act, races, on_reset=expert.reset):
                rows.append({"expert": name, **r})
            print(f"  team{name} done ({errors[0]} expert errors)", flush=True)
    finally:
        env.close()

    with (run_dir / "races.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {"races_per_expert": len(races), "experts": {}}
    print(f"\n{'expert':<10}{'finish':>8}{'rank':>7}{'wins':>6}{'last':>6}{'steps (fin.)':>14}")
    for name in args.experts:
        mine = [r for r in rows if r["expert"] == name]
        finished = [r["steps"] for r in mine if r["finished"]]
        s = {
            "finish_rate": float(np.mean([r["finished"] for r in mine])),
            "mean_rank": float(np.mean([r["rank"] for r in mine])),
            "wins": int(sum(r["rank"] == 1 for r in mine)),
            "last": int(sum(r["rank"] == 4 for r in mine)),
            "mean_steps_finished": float(np.mean(finished)) if finished else None,
        }
        summary["experts"][name] = s
        steps = f"{s['mean_steps_finished']:.1f}" if finished else "-"
        print(f"{name:<10}{s['finish_rate']:>8.2f}{s['mean_rank']:>7.2f}{s['wins']:>6}{s['last']:>6}{steps:>14}")

    # Paired comparison with the first expert (same track, seed, slot)
    first = args.experts[0]
    key = lambda r: (r["track"], r["seed"], r["slot"])  # noqa: E731
    base = {key(r): r for r in rows if r["expert"] == first}
    for name in args.experts[1:]:
        diff = [base[key(r)]["rank"] - r["rank"] for r in rows if r["expert"] == name and key(r) in base]
        mean, se = float(np.mean(diff)), float(np.std(diff, ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else 0.0
        better = sum(d > 0 for d in diff)
        worse = sum(d < 0 for d in diff)
        print(f"\nteam{name} vs team{first}: rank better by {mean:+.2f} +- {se:.2f} (s.e.), "
              f"better in {better}, same in {len(diff) - better - worse}, worse in {worse} races")
        summary["experts"][name]["paired_vs_first"] = {"mean_rank_gain": mean, "se": se,
                                                       "better": better, "worse": worse}

    slots = sorted({r["slot"] for r in rows})
    print(f"\n{'mean rank by start slot':<24}" + "".join(f"{'start ' + str(k + 1):>9}" for k in slots))
    for name in args.experts:
        by_slot = [np.mean([r["rank"] for r in rows if r["expert"] == name and r["slot"] == k]) for k in slots]
        print(f"{name:<24}" + "".join(f"{v:>9.2f}" for v in by_slot))
    # Best expert per track (mean rank, then mean steps; unfinished = max steps)
    tracks = sorted({r["track"] for r in rows})
    candidates = [n for n in args.experts if not n.startswith("best:")]
    def score(name, track=None):
        mine = [r for r in rows if r["expert"] == name and (track is None or r["track"] == track)]
        return (float(np.mean([r["rank"] for r in mine])),
                float(np.mean([r["steps"] if r["finished"] else args.max_steps for r in mine])))
    if len(candidates) > 1:
        best = {t: min(candidates, key=lambda n: score(n, t)) for t in tracks}
        default = min(candidates, key=score)
        print(f"\n{'best per track':<22}" + "".join(f"{n:>7}" for n in candidates))
        for t in tracks:
            print(f"{t:<18}{best[t]:>4}" + "".join(f"{score(n, t)[0]:>7.2f}" for n in candidates))
        oracle = float(np.mean([score(best[t], t)[0] for t in tracks]))
        print(f"per-track best (in-sample, optimistic): {oracle:.2f}; best single expert {default}: {score(default)[0]:.2f}")
        write_json(run_dir / "best_per_track.json", {"default": default, "tracks": best})
        summary["best_per_track"] = {"default": default, "tracks": best, "in_sample_mean_rank": oracle}
    write_json(run_dir / "summary.json", summary)
    print(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    main()
