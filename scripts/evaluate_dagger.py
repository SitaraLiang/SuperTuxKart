"""Compare checkpoints (DAgger baseline, BC from the game AI, ...), with and
without the rescue fallback.

Checkpoints are only read (never modified). Every variant drives the same
races: the 17 arena tracks x --seeds, against 3 SuperTuxKart AI karts, with *test*
seeds that the training never used (the training evaluation seeds selected
the best checkpoint, so they would favour it).

Run from the repository root:

    uv run python scripts/evaluate_dagger.py --tracks abyss --seeds 1            # smoke test
    uv run python scripts/evaluate_dagger.py                                     # DAgger baseline vs BC-AI, rescue on
    uv run python scripts/evaluate_dagger.py --rescue both --checkpoints dagger=src/dagger_baseline/pystk_actor.pth

Outputs in results/dagger_eval/<timestamp>/: races.csv, summary.json.
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

# Shared training code (src/), without having to set PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dagger_baseline.actors import RescueFallback, make_dagger_actor  # noqa: E402
from dagger_baseline.pystk_actor import env_name, player_name  # noqa: E402
from dagger_hybrid.actors import RescueFallback as HybridRescueFallback, make_hybrid_actor  # noqa: E402
from dagger_hybrid.pystk_actor import env_name as hybrid_env_name  # noqa: E402
from stk_common import ROOT  # noqa: E402
from stk_common.envs import ACTION_KEYS, MAX_EPISODE_STEPS, all_tracks, make_env  # noqa: E402
from stk_common.evaluation import TEST_SEED_OFFSET, eval_races, evaluate, write_json  # noqa: E402

DEFAULT_CHECKPOINTS = [
    f"dagger={ROOT / 'src' / 'dagger_baseline' / 'pystk_actor.pth'}",
    f"hybrid={ROOT / 'src' / 'dagger_hybrid' / 'pystk_actor.pth'}",
]
RESCUE_MODES = {"on": [True], "off": [False], "both": [False, True]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", nargs="+", default=DEFAULT_CHECKPOINTS, metavar="NAME=PATH")
    parser.add_argument("--rescue", choices=RESCUE_MODES, default="on", help="Rescue fallback (arena: on)")
    parser.add_argument("--nitro", choices=RESCUE_MODES, default="off", help="Nitro rule (actors.NitroRule)")
    parser.add_argument("--drift", choices=RESCUE_MODES, default="off", help="Drift rule (actors.DriftRule)")
    parser.add_argument("--fire", choices=RESCUE_MODES, default="off", help="Fire rule (actors.FireRule)")
    parser.add_argument("--force-off", nargs="+", default=[], choices=ACTION_KEYS, metavar="KEY",
                        help="Ablation: also run each variant with these buttons always 0 (e.g. fire)")
    parser.add_argument("--tracks", nargs="+", help="Default: the 17 tracks of ML-Arena")
    parser.add_argument("--start", choices=["balanced", "seed"], default="balanced",
                        help="balanced: every race from the 4 start slots (as on ML-Arena, where the grid is "
                             "shuffled); seed: the slot drawn from the seed (before: always 4th or 3rd)")
    parser.add_argument("--seeds", type=int, help="Races per track and slot (default: 1 balanced, 3 seed)")
    parser.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "dagger_eval")
    args = parser.parse_args()

    checkpoints = {}
    for item in args.checkpoints:
        name, _, path = item.partition("=")
        checkpoints[name] = Path(path).resolve()
        if not checkpoints[name].is_file():
            parser.error(f"checkpoint not found: {checkpoints[name]}")
    # Hybrid checkpoints (dagger_hybrid) race in their own env (flattened-v0);
    # the nitro / drift / fire rules and --force-off apply to discrete ones only
    # IBRL checkpoints (ibrl_hybrid) too: same env, their own loader
    kinds = {name: torch.load(path, map_location="cpu", weights_only=True)["config"].get("kind")
             for name, path in checkpoints.items()}
    hybrid = {name: kind in ("hybrid", "ibrl") for name, kind in kinds.items()}
    offs = [()] + ([tuple(args.force_off)] if args.force_off else [])
    variants = {
        f"{name}{'+rescue' if rescue else ''}{'+nitro' if nitro else ''}{'+drift' if drift else ''}"
        f"{'+fire' if fire else ''}{''.join('-' + k for k in off)}":
            (path, hybrid[name], rescue, nitro, drift, fire, off)
        for name, path in checkpoints.items() for rescue in RESCUE_MODES[args.rescue]
        for nitro in RESCUE_MODES[args.nitro] for drift in RESCUE_MODES[args.drift]
        for fire in RESCUE_MODES[args.fire] for off in offs
        if not (hybrid[name] and (nitro or drift or fire or off))
    }
    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True)

    rows = []
    races = None
    for is_hybrid in (False, True):
        group = {v: spec for v, spec in variants.items() if spec[1] == is_hybrid}
        if not group:
            continue
        env = make_env(hybrid_env_name if is_hybrid else env_name, player_name, args.max_steps)
        try:
            if races is None:  # The same races for every variant
                balanced = args.start == "balanced"
                seeds = args.seeds or (1 if balanced else 3)
                races = eval_races(args.tracks or all_tracks(env), seeds, TEST_SEED_OFFSET, balanced=balanced)
                print(f"{len(races)} races per variant: {list(variants)}")
            for variant, (checkpoint, _, rescue, nitro, drift, fire, off) in group.items():
                if is_hybrid:
                    kind = torch.load(checkpoint, map_location="cpu", weights_only=True)["config"].get("kind")
                    if kind == "ibrl":  # Archived: archive/src/ibrl_hybrid
                        sys.path.append(str(ROOT / "archive" / "src"))
                        from ibrl_hybrid.actors import make_ibrl_actor
                        make = make_ibrl_actor
                    else:
                        make = make_hybrid_actor
                    actor = make(checkpoint.parent, env.observation_space, env.action_space,
                                 rescue=rescue, checkpoint=checkpoint)
                    new_state = HybridRescueFallback.new_state
                else:
                    actor = make_dagger_actor(checkpoint.parent, env.observation_space, env.action_space,
                                              rescue=rescue, checkpoint=checkpoint, nitro=nitro,
                                              drift=drift, fire=fire, force_off=off)
                    new_state = RescueFallback.new_state
                states = []

                def new_race():
                    states.append(new_state() if rescue else None)

                results = evaluate(env, lambda obs: actor(states[-1], obs), races, on_reset=new_race)
                for result, state in zip(results, states):
                    rows.append({"variant": variant, **result,
                                 "rescues": state["rescues"] if state else 0})
                print(f"  {variant} done", flush=True)
        finally:
            env.close()

    with (run_dir / "races.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {"checkpoints": {k: str(v) for k, v in checkpoints.items()}, "races_per_variant": len(races),
               "start": args.start}
    print(f"\n{'variant':<30}{'finish':>8}{'timeouts':>10}{'rank':>7}{'wins':>6}{'last':>6}"
          f"{'steps (fin.)':>14}{'rescues':>9}")
    for variant in variants:
        mine = [r for r in rows if r["variant"] == variant]
        finished = [r["steps"] for r in mine if r["finished"]]
        s = {
            "finish_rate": float(np.mean([r["finished"] for r in mine])),
            "timeouts": int(sum(not r["finished"] for r in mine)),
            "mean_rank": float(np.mean([r["rank"] for r in mine])),
            "wins": int(sum(r["rank"] == 1 for r in mine)),
            "last": int(sum(r["rank"] == 4 for r in mine)),
            "mean_steps_finished": float(np.mean(finished)) if finished else None,
            "rescues": int(sum(r["rescues"] for r in mine)),
        }
        summary[variant] = s
        steps = f"{s['mean_steps_finished']:.1f}" if finished else "-"
        print(f"{variant:<30}{s['finish_rate']:>8.2f}{s['timeouts']:>10}{s['mean_rank']:>7.2f}"
              f"{s['wins']:>6}{s['last']:>6}{steps:>14}{s['rescues']:>9}")
    # Mean rank by start slot (0 = front of the grid)
    slots = sorted({r["slot"] for r in rows})
    if len(slots) > 1:
        print(f"\n{'mean rank by start slot':<30}" + "".join(f"{'start ' + str(k + 1):>9}" for k in slots))
        for variant in variants:
            by_slot = [np.mean([r["rank"] for r in rows if r["variant"] == variant and r["slot"] == k])
                       for k in slots]
            summary[variant]["mean_rank_by_slot"] = {str(k): float(v) for k, v in zip(slots, by_slot)}
            print(f"{variant:<30}" + "".join(f"{v:>9.2f}" for v in by_slot))
    write_json(run_dir / "summary.json", summary)
    print(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    main()
