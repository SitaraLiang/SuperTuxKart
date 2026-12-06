"""Benchmark the course's hand-coded experts in 4-kart races, all actions enabled.

Two kinds of opponents (--opponents):

- ``experts``: head-to-head. For every track, every group of 4 teams (out of
  --teams) races --seeds times. Output: results/experts_benchmark.csv.
- ``ai``: each expert alone against 3 SuperTuxKart AI karts (--difficulty),
  on every track, --seeds times. The same race seed is used for every team on
  a track, so they face the same start. This is the setting of the DAgger
  training and evaluation (stk_common.envs.make_env). Output:
  results/experts_vs_ai.csv.

One CSV row per (race, team) is written as the races finish, then a summary is
printed (mean rank, finish rate, errors, and the pairwise win rate in
``experts`` mode). The analysis notebook reads the CSV.

Run from the repository root:

    uv run python scripts/benchmark_experts.py --tracks abyss --seeds 1   # quick trial
    uv run python scripts/benchmark_experts.py                            # head-to-head
    uv run python scripts/benchmark_experts.py --opponents ai             # each expert vs 3 AI karts
"""

import argparse
import csv
import itertools
import sys
import time
from pathlib import Path

import numpy as np

# Shared training code (src/stk_common), without having to set PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from stk_common import DEFAULT_COURSE_SRC, ROOT  # noqa: E402
from stk_common.envs import MAX_EPISODE_STEPS, MAX_PATHS, NUM_KARTS, all_tracks, use_arena_tracks  # noqa: E402
from stk_common.experts import load_expert_class, use_course_agents  # noqa: E402

FIELDS = [
    "track", "seed", "group", "team", "rank", "finished",
    "finish_step", "steps", "distance", "errors", "first_error", "wall_seconds",
]

#: Sent when an expert raises, so that the race goes on (the error is recorded)
IDLE_ACTION = {
    "acceleration": 0.0, "steer": 0.0,
    "brake": 0, "drift": 0, "fire": 0, "nitro": 0, "rescue": 0,
}


def run_race(env, teams, expert_classes, track, seed, max_steps=MAX_EPISODE_STEPS):
    """One race: agent i (key str(i)) is driven by ``expert_classes[teams[i]]``.

    Returns one dict per agent (rank, finished, finish_step, errors, ...).
    """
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


def print_summary(rows, pairwise: bool = True):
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

    if not pairwise:
        return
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
    parser.add_argument("--opponents", choices=["experts", "ai"], default="experts",
                        help="experts: head-to-head groups of 4; ai: each expert vs 3 AI karts")
    parser.add_argument("--difficulty", type=int, default=2,
                        help="AI karts' skill, 0 (lowest) to 2 (highest, the env's default)")
    parser.add_argument("--teams", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--tracks", nargs="+", help="Default: the 17 tracks of ML-Arena")
    parser.add_argument("--seeds", type=int, default=2, help="Races per (track, group)")
    parser.add_argument("--seed-offset", type=int,
                        help="vs AI only: race seeds offset + 0..seeds-1 (300000: the test races "
                             "of scripts/evaluate_dagger.py)")
    parser.add_argument("--laps", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS,
                        help="Default: max_episode_steps of the registered environments")
    parser.add_argument("--output", type=Path,
                        help="Default: results/experts_benchmark.csv (experts) or results/experts_vs_ai.csv (ai)")
    args = parser.parse_args()
    vs_ai = args.opponents == "ai"

    # Resolve paths before use_course_agents() changes the working directory
    default_name = "experts_vs_ai.csv" if vs_ai else "experts_benchmark.csv"
    args.output = (args.output or ROOT / "results" / default_name).resolve()
    try:
        use_course_agents(args.course_src)
    except FileNotFoundError as error:
        parser.error(str(error))

    import gymnasium as gym
    from pystk2_gymnasium import AgentSpec

    expert_classes = {team: load_expert_class(team) for team in args.teams}
    env = gym.make(
        "supertuxkart/multi-full-v0",
        render_mode=None,
        num_kart=NUM_KARTS,
        max_paths=MAX_PATHS,
        laps=args.laps,
        difficulty=args.difficulty,
        # vs AI: one controlled kart, the other karts are SuperTuxKart's AI
        agents=[AgentSpec(use_ai=False, name=f"P{i}") for i in range(1 if vs_ai else NUM_KARTS)],
        max_episode_steps=args.max_steps,
        disable_env_checker=True,
    )
    use_arena_tracks(env)
    tracks = args.tracks or all_tracks(env)
    if vs_ai:
        groups = [(team,) for team in args.teams]
    else:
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
                        # vs AI: the same race seed for every team (same start)
                        if vs_ai and args.seed_offset is not None:
                            race_seed = args.seed_offset + seed
                        else:
                            race_seed = seed * 1000 + (0 if vs_ai else group_ix)
                        race = run_race(env, order, expert_classes, track, race_seed, args.max_steps)
                        rows += race
                        writer.writerows(race)
                        file.flush()
                        ranks = ", ".join(f"{r['team']}={r['rank']}" for r in sorted(race, key=lambda r: r["rank"]))
                        print(f"[{count}/{total}] {track} seed={seed} {ranks} "
                              f"({race[0]['steps']} steps, {race[0]['wall_seconds']}s)", flush=True)
    finally:
        env.close()

    print_summary(rows, pairwise=not vs_ai)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
