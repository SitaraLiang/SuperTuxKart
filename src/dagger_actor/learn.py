"""DAgger baseline: imitate a course expert with a multi-head classifier.

Adapted from dAgger-RLPD-STK (``dagger.py: run_dagger``). Changes from the
earlier lab:

- 4 karts, a random track at each episode (instead of 1 kart on abyss);
- all actions, discretised as in ``flattened_multidiscrete-v0`` (instead of
  acceleration/steer only): the policy is a classifier with one head per
  action, trained with the sum of the cross-entropies (instead of ridge
  regression);
- the expert is the best team of the benchmark (team 4 by default, see
  results/experts_benchmark.csv).

Loop (as before): iteration 0, the expert drives and labels (behaviour
cloning); afterwards, at each step the expert drives with probability
beta = beta_p ** iteration, else the policy drives; the expert labels every
visited state; the policy is trained on all the labels so far; it is evaluated
on fixed (track, seed) races and the best one is kept.

Run from the repository root (local only, this file is not uploaded):

    PYTHONPATH=src uv run python -m dagger_actor.learn --iterations 1 --episodes 1 --eval-tracks abyss   # smoke test
    PYTHONPATH=src uv run python -m dagger_actor.learn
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
import torch.nn.functional as F
from tqdm.auto import tqdm

from stk_common import DEFAULT_COURSE_SRC, ROOT
from stk_common.buffers import LabelDataset
from stk_common.envs import ACTION_KEYS, MAX_EPISODE_STEPS, NUM_KARTS, all_tracks, make_env
from stk_common.evaluation import eval_races, evaluate, summarize, write_json
from stk_common.experts import Expert, load_expert_class, use_course_agents
from stk_common.normalization import (
    collect_observation_statistics,
    load_statistics,
    save_statistics,
)

# Note the use of relative imports inside the actor
from .actors import MultiHeadPolicy
from .pystk_actor import env_name, player_name

MODULE_DIR = Path(__file__).resolve().parent


def train(policy, optimizer, dataset: LabelDataset, epochs: int, batch_size: int):
    """Sum of the per-head cross-entropies; returns the last epoch's metrics."""
    continuous, discrete, labels = dataset.tensors()
    n = len(labels)
    policy.train()
    for _ in range(epochs):
        permutation = torch.randperm(n)
        total_loss = 0.0
        correct = torch.zeros(labels.shape[1])
        for start in range(0, n, batch_size):
            ix = permutation[start : start + batch_size]
            logits = policy(continuous[ix], discrete[ix])
            loss = sum(F.cross_entropy(l, labels[ix, h]) for h, l in enumerate(logits))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(ix)
            for h, l in enumerate(logits):
                correct[h] += (l.argmax(dim=1) == labels[ix, h]).sum().item()
    policy.eval()
    accuracy = {key: float(c / n) for key, c in zip(ACTION_KEYS, correct)}
    return total_loss / n, accuracy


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
                action = label if label is not None else np.zeros(len(ACTION_KEYS), np.int64)
            else:
                action = policy.act(obs)
            obs, _, terminated, truncated, _ = env.step(action)
            stats["steps"] += 1
        stats["finished"] += int(terminated)
    return stats


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--expert-team", type=int, default=4)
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
    parser.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS)
    parser.add_argument("--eval-tracks", nargs="+", help="Default: the 17 tracks of ML-Arena")
    parser.add_argument("--eval-seeds", type=int, default=1, help="Races per evaluation track")
    parser.add_argument("--stats-transitions", type=int, default=100_000,
                        help="Expert steps of the separate normalisation pass (as in dAgger-RLPD-STK)")
    parser.add_argument("--stats-file", type=Path,
                        help="Reuse saved statistics (observation_normalization.pt of an earlier run)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "dagger")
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

    # Separate expert pass, used only for the normalisation statistics
    if stats_file is not None:
        statistics = load_statistics(stats_file)
        print(f"Normalisation statistics loaded from {stats_file}")
    else:
        print(f"Normalisation pass: the expert drives {args.stats_transitions} steps", flush=True)
        statistics = collect_observation_statistics(env, expert, args.stats_transitions, args.seed)
    save_statistics(run_dir / "observation_normalization.pt", statistics)
    print(f"  {statistics['n_transitions']} transitions, {statistics['episodes']} races", flush=True)

    write_json(run_dir / "config.json", {
        **vars(args), "course_src": course_src, "stats_file": stats_file, "env_name": env_name,
        "num_karts": NUM_KARTS, "action_keys": ACTION_KEYS, "torch": torch.__version__,
    })
    history_file = (run_dir / "history.csv").open("w", newline="")
    history = csv.DictWriter(history_file, fieldnames=[
        "iteration", "beta", "labels", "collect_steps", "collect_finished", "expert_errors",
        "train_loss", *[f"acc_{k}" for k in ACTION_KEYS],
        "eval_finish_rate", "eval_mean_rank", "eval_mean_steps_finished", "seconds",
    ])
    history.writeheader()
    eval_file = (run_dir / "evaluations.csv").open("w", newline="")
    evaluations = csv.DictWriter(eval_file, fieldnames=[
        "iteration", "track", "seed", "finished", "rank", "steps", "distance", "return",
    ])
    evaluations.writeheader()

    dataset = LabelDataset()
    policy = optimizer = None
    best_score = None
    try:
        progress = tqdm(range(args.iterations), desc="DAgger", unit="iter")
        for iteration in progress:
            start = time.time()
            beta = args.beta_p**iteration  # 1 at iteration 0
            progress.set_postfix_str(f"collecting {args.episodes} races")
            stats = collect(env, expert, policy, dataset, beta, args.episodes, collect_seeds)

            if policy is None:
                # Built after the expert-only iteration (the expert drives it)
                policy = MultiHeadPolicy(
                    env.observation_space["continuous"].shape[0],
                    env.observation_space["discrete"].nvec,
                    env.action_space.nvec,
                    hidden=args.hidden,
                )
                policy.encoder.set_statistics(statistics["mean"], statistics["std"])
                optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)

            progress.set_postfix_str("training")
            loss, accuracy = train(policy, optimizer, dataset, args.epochs, args.batch_size)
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
                **{f"acc_{k}": round(a, 4) for k, a in accuracy.items()},
                "eval_finish_rate": round(summary["finish_rate"], 3),
                "eval_mean_rank": round(summary["mean_rank"], 3),
                "eval_mean_steps_finished": summary["mean_steps_finished"] or "",
                "seconds": round(time.time() - start, 1),
            }
            history.writerow(row)
            history_file.flush()
            tqdm.write(str(row))
            progress.set_postfix(
                labels=len(dataset), loss=f"{loss:.3f}", acc_steer=f"{accuracy['steer']:.2f}",
                finish=f"{summary['finish_rate']:.2f}", rank=f"{summary['mean_rank']:.2f}",
            )

            # Best policy: most races finished, then best mean rank
            score = (summary["finish_rate"], -summary["mean_rank"])
            if best_score is None or score > best_score:
                best_score = score
                policy.save(run_dir / "pystk_actor.pth")
                tqdm.write(f"  new best policy: {summary}")
    finally:
        history_file.close()
        eval_file.close()
        env.close()

    # The submission loads pystk_actor.pth next to pystk_actor.py
    shutil.copy(run_dir / "pystk_actor.pth", MODULE_DIR / "pystk_actor.pth")
    print(f"Run saved to {run_dir}; best policy copied to {MODULE_DIR / 'pystk_actor.pth'}")


if __name__ == "__main__":
    main()
