"""Benchmark the course's hand-coded experts in head-to-head 4-kart races.

For every track, every group of 4 teams (out of --teams) races --seeds times,
with all actions enabled. One CSV row per (race, team) is written as the races
finish, then a summary is printed (mean rank, finish rate, errors, pairwise
win rate). The analysis notebook reads the CSV.

Run from the repository root:

    uv run python scripts/benchmark_experts.py --tracks abyss --seeds 1   # quick trial
    uv run python scripts/benchmark_experts.py                            # full run
"""

import argparse
import csv
import importlib
import itertools
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COURSE_SRC = ROOT.parent / "tme" / "pystk_project" / "src"
NUM_KARTS = 4  # As on ML-Arena (scripts/check_submission.py)

FIELDS = [
    "track", "seed", "group", "team", "rank", "finished",
    "finish_step", "steps", "distance", "errors", "first_error", "wall_seconds",
]

#: Sent when an expert raises, so that the race goes on (the error is recorded)
IDLE_ACTION = {
    "acceleration": 0.0, "steer": 0.0,
    "brake": 0, "drift": 0, "fire": 0, "nitro": 0, "rescue": 0,
}


def load_expert_class(team: int):
    module = importlib.import_module(f"agents.team{team}.agent{team}")
    return getattr(module, f"Agent{team}")


def run_race(env, teams, expert_classes, track, seed, max_steps):
    """One race: agent i (key str(i)) is driven by teams[i]."""
    env.unwrapped.default_track = track  # Read by reset() and by Agent3.__init__
    experts = [expert_classes[team](env.unwrapped) for team in teams]
    obs, _ = env.reset(seed=seed)

    n = len(teams)
    errors = [0] * n
    first_error = [""] * n
    finish_step = [None] * n
    infos = {}
    start = time.time()
    steps = 0
    done = False

    while not done and steps < max_steps:
        actions = {}
        for i, expert in enumerate(experts):
            try:
                actions[str(i)] = expert.choose_action(obs[str(i)])
            except Exception as error:  # A failing expert must stay visible
                errors[i] += 1
                first_error[i] = first_error[i] or repr(error)
                actions[str(i)] = IDLE_ACTION
        obs, _, done, _, info = env.step(actions)
        steps += 1
        infos = info["infos"]
        for i in range(n):
            if finish_step[i] is None and info["terminated"][str(i)]:
                finish_step[i] = steps

    wall = time.time() - start
    return [
        {
            "track": track,
            "seed": seed,
            "group": "-".join(f"team{t}" for t in teams),
            "team": f"team{team}",
            "rank": int(infos[str(i)]["position"]),
            "finished": finish_step[i] is not None,
            "finish_step": finish_step[i] if finish_step[i] is not None else "",
            "steps": steps,
            "distance": round(float(infos[str(i)]["distance"]), 1),
            "errors": errors[i],
            "first_error": first_error[i],
            "wall_seconds": round(wall, 1),
        }
        for i, team in enumerate(teams)
    ]


def print_summary(rows):
    teams = sorted({r["team"] for r in rows})
    print(f"\n{'team':<8}{'races':>6}{'mean rank':>11}{'finish %':>10}{'errors':>8}")
    summary = []
    for team in teams:
        mine = [r for r in rows if r["team"] == team]
        # Each track weighs the same: average per track first
        tracks = sorted({r["track"] for r in mine})
        rank = np.mean([np.mean([r["rank"] for r in mine if r["track"] == t]) for t in tracks])
        finished = np.mean([r["finished"] for r in mine]) * 100
        errors = sum(r["errors"] > 0 for r in mine)
        summary.append((rank, team, len(mine), finished, errors))
    for rank, team, races, finished, errors in sorted(summary):
        print(f"{team:<8}{races:>6}{rank:>11.2f}{finished:>9.0f}%{errors:>8}")

    # Pairwise: share of shared races where the row team finished ahead
    races = {}
    for r in rows:
        races.setdefault((r["track"], r["seed"], r["group"]), {})[r["team"]] = r["rank"]
    print("\nPairwise win rate (row ahead of column)")
    print(" " * 8 + "".join(f"{t:>8}" for t in teams))
    for a in teams:
        cells = []
        for b in teams:
            shared = [race for race in races.values() if a in race and b in race]
            if a == b or not shared:
                cells.append(f"{'-':>8}")
            else:
                cells.append(f"{np.mean([race[a] < race[b] for race in shared]):>8.2f}")
        print(f"{a:<8}" + "".join(cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--course-src", type=Path, default=DEFAULT_COURSE_SRC,
                        help="src/ folder of the course repository (pystk_project)")
    parser.add_argument("--teams", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--tracks", nargs="+", help="Default: every track")
    parser.add_argument("--seeds", type=int, default=2, help="Races per (track, group)")
    parser.add_argument("--laps", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=1500,
                        help="1500 = max_episode_steps of the registered environments")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "experts_benchmark.csv")
    args = parser.parse_args()

    src = args.course_src.resolve()
    if not (src / "agents").is_dir():
        parser.error(f"course agents not found in {src}")
    # Appended: the installed pystk2_gymnasium wins over the course repo's copy
    sys.path.append(str(src))
    # Team 2 loads its configuration from a path relative to src/main
    os.chdir(src / "main")

    import gymnasium as gym
    from pystk2_gymnasium import AgentSpec

    expert_classes = {team: load_expert_class(team) for team in args.teams}
    env = gym.make(
        "supertuxkart/multi-full-v0",
        render_mode=None,
        num_kart=NUM_KARTS,
        laps=args.laps,
        agents=[AgentSpec(use_ai=False, name=f"P{i}") for i in range(NUM_KARTS)],
        max_episode_steps=args.max_steps,
        disable_env_checker=True,
    )
    tracks = args.tracks or list(env.unwrapped.TRACKS)
    groups = list(itertools.combinations(args.teams, NUM_KARTS))
    total = len(tracks) * len(groups) * args.seeds
    print(f"{len(tracks)} tracks x {len(groups)} groups x {args.seeds} seeds = {total} races")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    count = 0
    try:
        with args.output.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDS)
            writer.writeheader()
            for track in tracks:
                for group_ix, group in enumerate(groups):
                    for seed in range(args.seeds):
                        count += 1
                        # Shuffle the agent order, so that no team always gets the same slot
                        order = list(group)
                        np.random.default_rng((group_ix, seed)).shuffle(order)
                        race = run_race(env, order, expert_classes, track,
                                        seed * 1000 + group_ix, args.max_steps)
                        rows += race
                        writer.writerows(race)
                        file.flush()
                        ranks = ", ".join(f"{r['team']}={r['rank']}" for r in sorted(race, key=lambda r: r["rank"]))
                        print(f"[{count}/{total}] {track} seed={seed} {ranks} "
                              f"({race[0]['steps']} steps, {race[0]['wall_seconds']}s)", flush=True)
    finally:
        env.close()

    print_summary(rows)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
