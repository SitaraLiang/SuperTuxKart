"""Summary of a training run's evaluations (evaluations.csv): one line per evaluation.

Finished races, mean rank, races per position, mean steps of finished races.
Works for rlpd_hybrid, rlpd_residual (column env_steps) and dagger runs (column iteration).

    python scripts/eval_summary.py results/rlpd_hybrid/20261206-160830
    python scripts/eval_summary.py results/rlpd_hybrid/20261206-160830 --tracks    # + mean rank per track
"""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--tracks", action="store_true", help="Also the mean rank per track")
    args = parser.parse_args()
    rows = list(csv.DictReader((args.run_dir / "evaluations.csv").open()))
    key = "env_steps" if "env_steps" in rows[0] else "iteration"
    groups = defaultdict(list)
    for r in rows:
        groups[int(r[key])].append(r)

    print(f"{key:>10} {'finished':>9} {'mean rank':>10}   1st / 2nd / 3rd / 4th   {'steps (finished)':>16}")
    for step in sorted(groups):
        races = groups[step]
        ranks = Counter(int(r["rank"]) for r in races)
        finished = [int(r["steps"]) for r in races if r["finished"] == "True"]
        mean_rank = sum(int(r["rank"]) for r in races) / len(races)
        mean_steps = f"{sum(finished) / len(finished):.0f}" if finished else "-"
        positions = " / ".join(f"{ranks.get(p, 0):>3}" for p in (1, 2, 3, 4))
        print(f"{step:>10} {len(finished):>4} / {len(races):<3} {mean_rank:>10.3f}   {positions}   {mean_steps:>16}")

    if args.tracks:
        tracks = sorted({r["track"] for r in rows})
        steps = sorted(groups)
        print(f"\nMean rank per track ({key}: {', '.join(map(str, steps))})")
        for track in tracks:
            cells = []
            for step in steps:
                ranks = [int(r["rank"]) for r in groups[step] if r["track"] == track]
                cells.append(f"{sum(ranks) / len(ranks):5.2f}" if ranks else "    -")
            print(f"  {track:22} {' '.join(cells)}")


if __name__ == "__main__":
    main()
