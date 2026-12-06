"""Hybrid DAgger: imitate a course expert with continuous acceleration / steer.

Same loop as the DAgger baseline (dagger_baseline/learn.py), on
``supertuxkart/flattened-v0``: the expert's acceleration and steer are kept
as exact values (regression, MSE) instead of being rounded to 5 / 7 choices;
the 5 buttons stay classifications (cross-entropy). Motivation: team 4 ranks
3.33 against the AI on the 51 test races, its discrete copy 3.57
(results/team4_test_races.csv vs results/dagger_eval/), and steering is the
least accurate head of the discrete copy.

Loop: iteration 0, the expert drives and labels; afterwards the expert
drives with probability beta = beta_p ** iteration, else the policy; the
expert labels every visited state; the policy is trained on all the labels;
it is evaluated on fixed races and the best one (mean rank first) is kept.

Defaults since the second run: --squash clip --loss huber (the first run,
sigmoid + MSE, had a flat steering error: mae_steer about 0.15 from
iteration 1 on); the labels are saved in dataset.npz.

Run from the repository root (local only, this file is not uploaded):

    PYTHONPATH=src uv run python -m dagger_hybrid.learn --iterations 1 --episodes 1 --eval-tracks abyss --stats-transitions 2000   # smoke test
    PYTHONPATH=src uv run python -m dagger_hybrid.learn --stats-file results/dagger/20261205-124417/observation_normalization.pt
"""

import argparse
import csv
import random
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from stk_common import DEFAULT_COURSE_SRC, ROOT
from stk_common.buffers import HybridLabelDataset
from stk_common.envs import (HYBRID_CONTINUOUS_KEYS, HYBRID_DISCRETE_KEYS, MAX_EPISODE_STEPS, NUM_KARTS,
                             all_tracks, make_env)
from stk_common.evaluation import eval_races, evaluate, summarize, write_json
from stk_common.experts import Expert, load_expert_class, use_course_agents
from stk_common.imitation import train_hybrid
from stk_common.normalization import collect_observation_statistics, load_statistics, save_statistics

# Note the use of relative imports inside the actor
from .actors import HybridPolicy
from .pystk_actor import env_name, player_name

MODULE_DIR = Path(__file__).resolve().parent
METRICS = [f"mae_{k}" for k in HYBRID_CONTINUOUS_KEYS] + [f"acc_{k}" for k in HYBRID_DISCRETE_KEYS]


def idle_action(env) -> dict:
    return {
        "continuous": np.zeros(env.action_space["continuous"].shape, dtype=np.float32),
        "discrete": np.zeros(len(env.action_space["discrete"].nvec), dtype=np.int64),
    }


def collect(env, expert, policy, dataset, beta, episodes, seeds):
    """Drive ``episodes`` races on random tracks; the expert labels every state."""
    stats = {"steps": 0, "expert_errors": 0, "finished": 0}
    for _ in range(episodes):
        obs, _ = env.reset(seed=next(seeds))
        expert.reset()
        terminated = truncated = False
        while not (terminated or truncated):
            try:
                label = expert()
                dataset.add(obs, label)
            except Exception:  # A failing expert gives no label, the race goes on
                label = None
                stats["expert_errors"] += 1
            # Iteration 0 (no policy yet): the expert drives
            if policy is None or (label is not None and random.random() < beta):
                action = label if label is not None else idle_action(env)
            else:
                action = policy.act(obs)
            obs, _, terminated, truncated, _ = env.step(action)
            stats["steps"] += 1
        stats["finished"] += int(terminated)
    return stats


def save_dataset(path: Path, dataset: HybridLabelDataset):
    """All the labels so far (overwritten every iteration): e.g. how often team 4 steers at full lock."""
    continuous, discrete, targets, buttons = dataset.tensors()
    np.savez(path, continuous=continuous.numpy(), discrete=discrete.numpy(),
             targets=targets.numpy(), buttons=buttons.numpy())


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--expert-team", default="4", help="Course team (1-7), newv1, new[:FILE.json], 4new (src/team4new) or best:FILE.json (a team per track, scripts/evaluate_expert.py)")
    parser.add_argument("--course-src", type=Path, default=DEFAULT_COURSE_SRC)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--episodes", type=int, default=10, help="Races collected per iteration")
    parser.add_argument("--beta-p", type=float, default=0.0,
                        help="beta = beta_p ** iteration (0: the policy drives after iteration 0)")
    parser.add_argument("--epochs", type=int, default=10, help="Epochs over all the data, per iteration")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--mse-weight", type=float, default=10.0,
                        help="Weight of the continuous regression loss against the button cross-entropies")
    parser.add_argument("--squash", choices=["clip", "sigmoid"], default="clip",
                        help="Continuous head: clip (linear, clipped when acting) or sigmoid (first run)")
    parser.add_argument("--loss", choices=["huber", "mse"], default="huber", help="Continuous regression loss")
    parser.add_argument("--huber-beta", type=float, default=0.1)
    parser.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS)
    parser.add_argument("--eval-tracks", nargs="+", help="Default: the 17 tracks of ML-Arena")
    parser.add_argument("--eval-seeds", type=int, default=1, help="Races per evaluation track")
    parser.add_argument("--stats-transitions", type=int, default=100_000,
                        help="Expert steps of the separate normalisation pass")
    parser.add_argument("--stats-file", type=Path,
                        help="Reuse saved statistics (the observation is the same as the baseline's)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "dagger_hybrid")
    return parser.parse_args()


def main():
    args = parse_args()
    # Resolve paths before use_course_agents() changes the working directory
    course_src = args.course_src.resolve()
    stats_file = args.stats_file.resolve() if args.stats_file else None
    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True)
    use_course_agents(course_src)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    env = make_env(env_name, player_name, args.max_steps)
    expert = Expert(env, load_expert_class(args.expert_team))
    races = eval_races(args.eval_tracks or all_tracks(env), args.eval_seeds)
    collect_seeds = iter(range(args.seed * 1_000_000, (args.seed + 1) * 1_000_000))

    if stats_file is not None:
        statistics = load_statistics(stats_file)
        print(f"Normalisation statistics loaded from {stats_file}")
    else:
        statistics = collect_observation_statistics(env, expert, args.stats_transitions, args.seed)
    save_statistics(run_dir / "observation_normalization.pt", statistics)

    write_json(run_dir / "config.json", {
        **vars(args), "course_src": course_src, "stats_file": stats_file, "env_name": env_name,
        "num_karts": NUM_KARTS, "continuous_keys": HYBRID_CONTINUOUS_KEYS,
        "discrete_keys": HYBRID_DISCRETE_KEYS, "torch": torch.__version__,
    })
    history_file = (run_dir / "history.csv").open("w", newline="")
    history = csv.DictWriter(history_file, fieldnames=[
        "iteration", "beta", "labels", "collect_steps", "collect_finished", "expert_errors",
        "train_loss", *METRICS, "eval_finish_rate", "eval_mean_rank", "eval_mean_steps_finished", "seconds",
    ])
    history.writeheader()
    eval_file = (run_dir / "evaluations.csv").open("w", newline="")
    evaluations = csv.DictWriter(eval_file, fieldnames=[
        "iteration", "track", "seed", "slot", "finished", "rank", "steps", "distance", "return",
    ])
    evaluations.writeheader()

    dataset = HybridLabelDataset()
    policy = optimizer = None
    best_score = None
    try:
        progress = tqdm(range(args.iterations), desc="Hybrid DAgger", unit="iter")
        for iteration in progress:
            start = time.time()
            beta = args.beta_p**iteration  # 1 at iteration 0
            progress.set_postfix_str(f"collecting {args.episodes} races")
            stats = collect(env, expert, policy, dataset, beta, args.episodes, collect_seeds)

            if policy is None:
                policy = HybridPolicy(
                    env.observation_space["continuous"].shape[0],
                    env.observation_space["discrete"].nvec,
                    env.action_space["continuous"].low,
                    env.action_space["continuous"].high,
                    env.action_space["discrete"].nvec,
                    hidden=args.hidden,
                    squash=args.squash,
                )
                policy.encoder.set_statistics(statistics["mean"], statistics["std"])
                optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)

            progress.set_postfix_str("training")
            loss, metrics = train_hybrid(policy, optimizer, dataset, args.epochs, args.batch_size,
                                         args.mse_weight, args.loss, args.huber_beta)
            save_dataset(run_dir / "dataset.npz", dataset)
            progress.set_postfix_str(f"evaluating {len(races)} races")
            results = evaluate(env, policy.act, races)
            for r in results:
                evaluations.writerow({"iteration": iteration, **r})
            eval_file.flush()
            summary = summarize(results)

            row = {
                "iteration": iteration, "beta": beta, "labels": len(dataset),
                "collect_steps": stats["steps"], "collect_finished": stats["finished"],
                "expert_errors": stats["expert_errors"], "train_loss": round(loss, 4),
                **{k: round(v, 4) for k, v in metrics.items()},
                "eval_finish_rate": round(summary["finish_rate"], 3),
                "eval_mean_rank": round(summary["mean_rank"], 3),
                "eval_mean_steps_finished": summary["mean_steps_finished"] or "",
                "seconds": round(time.time() - start, 1),
            }
            history.writerow(row)
            history_file.flush()
            tqdm.write(str(row))
            progress.set_postfix(labels=len(dataset), loss=f"{loss:.3f}",
                                 mae_steer=f"{metrics['mae_steer']:.3f}",
                                 finish=f"{summary['finish_rate']:.2f}", rank=f"{summary['mean_rank']:.2f}")

            # Best policy: best mean rank first (arena points = 4 - placement), then finish rate
            score = (-summary["mean_rank"], summary["finish_rate"])
            if best_score is None or score > best_score:
                best_score = score
                policy.save(run_dir / "pystk_actor.pth")
                tqdm.write(f"  new best policy: {summary}")
    finally:
        history_file.close()
        eval_file.close()
        env.close()
        # Also after Ctrl-C: the best policy so far goes next to pystk_actor.py
        if (run_dir / "pystk_actor.pth").exists():
            shutil.copy(run_dir / "pystk_actor.pth", MODULE_DIR / "pystk_actor.pth")
            print(f"Run saved to {run_dir}; best policy copied to {MODULE_DIR / 'pystk_actor.pth'}")


if __name__ == "__main__":
    main()
