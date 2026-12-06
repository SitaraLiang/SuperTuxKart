"""Sensitivity of team 4 to its configuration: is there room for CEM?

Team 4 (course repository, agents/team4) reads all its numbers from
configuration.yaml. Each variant below changes ONE parameter (x0.8 / x1.2,
or +-1 for integers) and drives the same races as team 4 unchanged (learner's
kart vs 3 game-AI karts, ``supertuxkart/flattened-v0``, as
scripts/evaluate_expert.py). Team 4 unchanged runs twice: the difference
between its two runs is the noise floor.

Only parameters that the driving code reads are varied (checked with grep:
the ``apex`` / ``edge`` sections and most ``speed`` thresholds are never read).

Score per race: steps to finish (not finished: --max-steps), and rank.
Printed per variant: paired difference with team 4 on the same races.
A variant clearly faster than the noise floor = room for CEM.

Run from the repository root:

    uv run python scripts/team4_sensitivity.py --tracks abyss          # smoke test (~26 races)
    uv run python scripts/team4_sensitivity.py                         # 17 tracks x 26 variants = 442 races

Outputs in results/team4_sensitivity/<timestamp>/: races.csv, summary.json,
configs/*.yaml (the configuration of each variant).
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
from stk_common.experts import Expert, use_course_agents  # noqa: E402

ENV_NAME = "supertuxkart/flattened-v0"

#: (dotted key in configuration.yaml, integer?) - the parameters team 4's driving reads
PARAMETERS = [
    ("main_agent.path_lookahead", True),   # path node aimed at (steering)
    ("pilot.default_gain", False),         # steering gain
    ("pilot.seuil_road_straight", False),  # "straight road" threshold
    ("pilot.epsilon", False),
    ("steering.empattement", False),       # wheelbase in the steering geometry
    ("speed.speed_gain", False),           # throttle = clip(gain / sqrt(1 + curvature))
    ("rescue.seuil_speed", False),         # stuck below this speed
    ("rescue.recovery_timer", True),
    ("rescue.seuil_blocked", True),
    ("nitro.seuil_energy", False),
    ("nitro.seuil_steer", False),
    ("nitro.max_curvature_for_nitro", False),
]


def variants(base, scale: float):
    """[(name, {key: value})]: team 4 twice, then each parameter down and up."""
    from omegaconf import OmegaConf

    out = [("team4", {}), ("team4_repeat", {})]
    for key, is_int in PARAMETERS:
        value = OmegaConf.select(base, key)
        if value is None:
            raise KeyError(f"{key} not in team 4's configuration.yaml")
        if is_int:
            low, high = int(value) - 1, int(value) + 1
            low = max(low, 1)
        else:
            low, high = float(value) * (1 - scale), float(value) * (1 + scale)
        for tag, v in (("down", low), ("up", high)):
            if v != value:
                out.append((f"{key}:{tag}", {key: v}))
    return out


def team4_class(config_path: Path):
    """Agent4 reading ``config_path`` instead of its configuration.yaml."""
    import agents.team4.agent4 as module

    class Agent4Variant(module.Agent4):
        def __init__(self, env, path_lookahead=2):
            default = module.CONFIG_PATH
            module.CONFIG_PATH = config_path  # Read once, in Agent4.__init__
            try:
                super().__init__(env, path_lookahead)
            finally:
                module.CONFIG_PATH = default

    return Agent4Variant


def paired(rows, name, base="team4", field="steps"):
    key = lambda r: (r["track"], r["seed"], r["slot"])  # noqa: E731
    ref = {key(r): r[field] for r in rows if r["variant"] == base}
    diff = [ref[key(r)] - r[field] for r in rows if r["variant"] == name and key(r) in ref]
    mean = float(np.mean(diff))
    se = float(np.std(diff, ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else 0.0
    return mean, se


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tracks", nargs="+", help="Default: the 17 tracks of ML-Arena")
    parser.add_argument("--seeds", type=int, default=1, help="Races per track")
    parser.add_argument("--scale", type=float, default=0.2, help="Relative change of real parameters")
    parser.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS)
    parser.add_argument("--course-src", type=Path, default=DEFAULT_COURSE_SRC)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "team4_sensitivity")
    args = parser.parse_args()
    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    (run_dir / "configs").mkdir(parents=True)
    course_src = args.course_src.resolve()
    use_course_agents(course_src)

    from omegaconf import OmegaConf

    base_path = course_src / "agents" / "team4" / "configuration.yaml"
    base = OmegaConf.load(str(base_path))
    configs = []
    for name, changes in variants(base, args.scale):
        conf = OmegaConf.load(str(base_path))
        for key, value in changes.items():
            OmegaConf.update(conf, key, value)
        path = run_dir / "configs" / f"{name.replace(':', '_')}.yaml"
        OmegaConf.save(conf, str(path))
        configs.append((name, changes, path))

    env = make_env(ENV_NAME, "team4-variant", args.max_steps)
    idle = {"continuous": np.zeros(2, np.float32), "discrete": np.zeros(5, np.int64)}
    rows = []
    try:
        races = eval_races(args.tracks or all_tracks(env), args.seeds, TEST_SEED_OFFSET)
        print(f"{len(configs)} variants x {len(races)} races", flush=True)
        for name, changes, path in configs:
            expert = Expert(env, team4_class(path))
            errors = [0]

            def act(_obs):
                try:
                    return expert()
                except Exception:  # A failing expert idles for one step (counted)
                    errors[0] += 1
                    return idle

            for r in evaluate(env, act, races, on_reset=expert.reset):
                rows.append({"variant": name, **r,
                             "steps": r["steps"] if r["finished"] else args.max_steps})
            mine = [r for r in rows if r["variant"] == name]
            print(f"  {name:<40} finish {np.mean([r['finished'] for r in mine]):.2f}  "
                  f"rank {np.mean([r['rank'] for r in mine]):.2f}  steps {np.mean([r['steps'] for r in mine]):.1f}"
                  f"  ({errors[0]} expert errors)", flush=True)
    finally:
        env.close()

    with (run_dir / "races.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Paired with team 4 on the same races; positive = faster / better rank
    summary = {"races_per_variant": len(races), "variants": {}}
    for name, changes, _ in configs:
        mine = [r for r in rows if r["variant"] == name]
        steps_gain, steps_se = paired(rows, name, field="steps")
        rank_gain, rank_se = paired(rows, name, field="rank")
        summary["variants"][name] = {
            "changes": changes, "finish_rate": float(np.mean([r["finished"] for r in mine])),
            "mean_rank": float(np.mean([r["rank"] for r in mine])),
            "steps_gain": steps_gain, "steps_se": steps_se, "rank_gain": rank_gain, "rank_se": rank_se,
        }
    noise = summary["variants"]["team4_repeat"]
    print(f"\nNoise floor (team4 vs itself): steps {noise['steps_gain']:+.1f} +- {noise['steps_se']:.1f}, "
          f"rank {noise['rank_gain']:+.2f} +- {noise['rank_se']:.2f}")
    print(f"\n{'variant (sorted: fastest first)':<42}{'finish':>7}{'steps saved':>16}{'rank gain':>14}")
    for name, s in sorted(summary["variants"].items(), key=lambda kv: -kv[1]["steps_gain"]):
        if name == "team4":
            continue
        flag = "  <-- faster beyond 2 s.e." if s["steps_gain"] > 2 * s["steps_se"] > 0 else ""
        print(f"{name:<42}{s['finish_rate']:>7.2f}{s['steps_gain']:>+9.1f} +-{s['steps_se']:>4.1f}"
              f"{s['rank_gain']:>+8.2f} +-{s['rank_se']:.2f}{flag}")
    write_json(run_dir / "summary.json", summary)
    print(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    main()
