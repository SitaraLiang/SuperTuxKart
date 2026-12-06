"""Behaviour cloning of SuperTuxKart's own AI (difficulty 2, the hardest).

The game's AI beats every course expert (results/experts_vs_ai.csv), so it is
a stronger teacher than team 4. Its action is only known for the steps it
drives itself (``AgentSpec(use_ai=True)``: the env then ignores our actions
and reports the AI's), so this is behaviour cloning, not DAgger: the policy is
never labelled on the states it reaches by itself.

1. Collection: the AI drives every kart of 4-kart races on the arena's
   tracks. Each step gives one label per kart still racing (or only the
   learner's kart with --own-kart-only): the other karts' observations go
   through the env's own wrappers (stk_common.envs.observation_transform),
   so they have the learner's form.
   Label alignment: ``get_kart_action`` returns the controls the kart applied
   during the last step, i.e. the AI's decision for the *previous* state; an
   observation is therefore paired with the action reported one step later.
   Continuous actions are rounded to the nearest choice (to_multidiscrete).
2. Training: the same multi-head policy as DAgger (actors.py), trained with
   the summed cross-entropy; every --eval-every epochs it drives fixed races
   against 3 AI karts, and the best policy is kept.

Run from the repository root (local only, this file is not uploaded):

    PYTHONPATH=src uv run python -m bc_ai_actor.learn --transitions 5000 --epochs 2 --eval-every 1 --eval-tracks abyss   # smoke test
    PYTHONPATH=src uv run python -m bc_ai_actor.learn
    PYTHONPATH=src uv run python -m bc_ai_actor.learn --dataset results/bc_ai/<run>/dataset.npz   # retrain, no collection
"""

import argparse
import csv
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from stk_common import ROOT
from stk_common.buffers import LabelDataset
from stk_common.envs import ACTION_KEYS, MAX_EPISODE_STEPS, NUM_KARTS, all_tracks, make_env, observation_transform
from stk_common.evaluation import eval_races, evaluate, summarize, write_json
from stk_common.experts import to_multidiscrete
from stk_common.imitation import train_classifier
from stk_common.normalization import MIN_STD, load_statistics, save_statistics

# Note the use of relative imports inside the actor
from .actors import MultiHeadPolicy
from .pystk_actor import env_name, player_name

MODULE_DIR = Path(__file__).resolve().parent
#: Race seeds of the collection, apart from evaluation (100_000+) and test (300_000+) seeds
COLLECT_SEED_OFFSET = 400_000


def collect_ai_labels(env, n_transitions: int, own_kart_only: bool, seed: int) -> tuple[LabelDataset, dict]:
    """The AI drives every kart; returns (flattened observation, AI action) pairs."""
    native = env.unwrapped
    transform = observation_transform(env)
    nvec = [int(n) for n in env.action_space.nvec]
    idle = np.zeros(len(nvec), dtype=np.int64)  # Ignored: the AI drives
    dataset = LabelDataset()
    stats = {"races": 0, "steps": 0, "tracks": {}}
    checked = False

    with tqdm(total=n_transitions, desc="Collecting AI labels", unit="label") as progress:
        while len(dataset) < n_transitions:
            obs, _ = env.reset(seed=COLLECT_SEED_OFFSET + seed * 100_000 + stats["races"])
            stats["races"] += 1
            track = native.current_track
            stats["tracks"][track] = stats["tracks"].get(track, 0) + 1
            progress.set_postfix(race=stats["races"], track=track)
            karts = [native.kart_ix] if own_kart_only else list(range(native.num_kart))
            previous = {ix: transform(native.get_observation(ix, True)) for ix in karts}
            if not checked:
                # The rebuilt observation of the learner's kart must be the env's own
                mine = previous[native.kart_ix]
                assert np.allclose(mine["continuous"], obs["continuous"]), "observation_transform differs from the env"
                assert np.array_equal(mine["discrete"], obs["discrete"]), "observation_transform differs from the env"
                checked = True

            terminated = truncated = False
            while not (terminated or truncated) and len(dataset) < n_transitions:
                _, _, terminated, truncated, _ = env.step(idle)
                stats["steps"] += 1
                before = len(dataset)
                for ix in karts:
                    raw = native.get_observation(ix, True)
                    if previous[ix] is not None:
                        # The action applied during this step: the AI's decision for previous[ix]
                        dataset.add(previous[ix], to_multidiscrete(raw["action"], nvec))
                    finished = native.world.karts[ix].has_finished_race
                    previous[ix] = None if finished else transform(raw)
                progress.update(len(dataset) - before)
    return dataset, stats


def save_dataset(path: Path, dataset: LabelDataset):
    continuous, discrete, labels = dataset.tensors()
    np.savez_compressed(path, continuous=continuous.numpy(), discrete=discrete.numpy(), labels=labels.numpy())


def load_dataset(path: Path) -> LabelDataset:
    data = np.load(path)
    dataset = LabelDataset()
    dataset.continuous = list(data["continuous"])
    dataset.discrete = list(data["discrete"])
    dataset.labels = list(data["labels"])
    return dataset


def label_frequencies(dataset: LabelDataset) -> dict:
    """Share of each choice, per action component (how often the AI uses nitro, ...)."""
    labels = np.stack(dataset.labels)
    return {
        key: np.round(np.bincount(labels[:, h]) / len(labels), 4).tolist()
        for h, key in enumerate(ACTION_KEYS)
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--transitions", type=int, default=200_000, help="Labels to collect")
    parser.add_argument("--own-kart-only", action="store_true",
                        help="Label only the learner's kart (default: the 4 AI karts)")
    parser.add_argument("--dataset", type=Path, help="Reuse dataset.npz of an earlier run (no collection)")
    parser.add_argument("--stats-file", type=Path,
                        help="Normalisation statistics to reuse (default: computed on the collected data)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--eval-every", type=int, default=5, help="Epochs between evaluations")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS)
    parser.add_argument("--eval-tracks", nargs="+", help="Default: the 17 tracks of ML-Arena")
    parser.add_argument("--eval-seeds", type=int, default=1, help="Races per evaluation track")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "bc_ai")
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 1. Data: the AI drives (a separate env: use_ai=True)
    if args.dataset is not None:
        dataset = load_dataset(args.dataset.resolve())
        collect_stats = {"dataset": str(args.dataset.resolve())}
        print(f"Dataset loaded: {len(dataset)} labels")
    else:
        env = make_env(env_name, player_name, args.max_steps, use_ai=True)
        try:
            start = time.time()
            dataset, collect_stats = collect_ai_labels(env, args.transitions, args.own_kart_only, args.seed)
            collect_stats["seconds"] = round(time.time() - start, 1)
        finally:
            env.close()
        save_dataset(run_dir / "dataset.npz", dataset)
        print(f"{len(dataset)} labels from {collect_stats['races']} races, {collect_stats['seconds']} s")

    frequencies = label_frequencies(dataset)
    if args.stats_file is not None:
        statistics = load_statistics(args.stats_file.resolve())
    else:
        continuous = np.stack(dataset.continuous)
        statistics = {
            "mean": torch.as_tensor(continuous.mean(axis=0)),
            "std": torch.as_tensor(continuous.std(axis=0)).clamp_min(MIN_STD),
            "n_transitions": len(dataset),
            "episodes": collect_stats.get("races"),
        }
    save_statistics(run_dir / "observation_normalization.pt", statistics)
    write_json(run_dir / "config.json", {
        **vars(args), "env_name": env_name, "num_karts": NUM_KARTS, "action_keys": ACTION_KEYS,
        "labels": len(dataset), "collection": collect_stats, "label_frequencies": frequencies,
        "torch": torch.__version__,
    })
    print("Label frequencies (share of each choice):")
    for key, shares in frequencies.items():
        print(f"  {key:<13}{shares}")

    # 2. Training, evaluated against 3 AI karts (a learner env: use_ai=False)
    env = make_env(env_name, player_name, args.max_steps)
    races = eval_races(args.eval_tracks or all_tracks(env), args.eval_seeds)
    policy = MultiHeadPolicy(
        env.observation_space["continuous"].shape[0],
        env.observation_space["discrete"].nvec,
        env.action_space.nvec,
        hidden=args.hidden,
    )
    policy.encoder.set_statistics(statistics["mean"], statistics["std"])
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)

    history_file = (run_dir / "history.csv").open("w", newline="")
    history = csv.DictWriter(history_file, fieldnames=[
        "epoch", "train_loss", *[f"acc_{k}" for k in ACTION_KEYS],
        "eval_finish_rate", "eval_mean_rank", "eval_mean_steps_finished", "seconds",
    ])
    history.writeheader()
    eval_file = (run_dir / "evaluations.csv").open("w", newline="")
    evaluations = csv.DictWriter(eval_file, fieldnames=[
        "epoch", "track", "seed", "slot", "finished", "rank", "steps", "distance", "return",
    ])
    evaluations.writeheader()

    best_score = None
    epoch = 0
    try:
        progress = tqdm(range(0, args.epochs, args.eval_every), desc="BC", unit="round")
        for _ in progress:
            start = time.time()
            n = min(args.eval_every, args.epochs - epoch)
            progress.set_postfix_str(f"training {n} epochs")
            loss, accuracy = train_classifier(policy, optimizer, dataset, n, args.batch_size)
            epoch += n
            progress.set_postfix_str(f"evaluating {len(races)} races")
            results = evaluate(env, policy.act, races)
            for r in results:
                evaluations.writerow({"epoch": epoch, **r})
            eval_file.flush()
            summary = summarize(results)
            row = {
                "epoch": epoch, "train_loss": round(loss, 4),
                **{f"acc_{k}": round(a, 4) for k, a in accuracy.items()},
                "eval_finish_rate": round(summary["finish_rate"], 3),
                "eval_mean_rank": round(summary["mean_rank"], 3),
                "eval_mean_steps_finished": summary["mean_steps_finished"] or "",
                "seconds": round(time.time() - start, 1),
            }
            history.writerow(row)
            history_file.flush()
            tqdm.write(str(row))
            progress.set_postfix(loss=f"{loss:.3f}", acc_steer=f"{accuracy['steer']:.2f}",
                                 finish=f"{summary['finish_rate']:.2f}", rank=f"{summary['mean_rank']:.2f}")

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
        # Also after Ctrl-C: the best policy so far goes next to pystk_actor.py
        # (this actor's own folder, not the DAgger baseline's)
        if (run_dir / "pystk_actor.pth").exists():
            shutil.copy(run_dir / "pystk_actor.pth", MODULE_DIR / "pystk_actor.pth")
            print(f"Run saved to {run_dir}; best policy copied to {MODULE_DIR / 'pystk_actor.pth'}")


if __name__ == "__main__":
    main()
