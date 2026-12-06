"""PPO fine-tuning of the DAgger baseline.

The actor is the DAgger policy itself (same MultiHeadPolicy, same .pth format,
so pystk_actor.py and the ML-Arena upload are unchanged). PPO only adds:

- a critic (separate MLP, same observation encoder and normalisation), trained
  alone for --critic-warmup updates before the actor moves, so the first
  policy updates use sensible advantages;
- a KL penalty towards the frozen DAgger policy (--kl-coef), so PPO does not
  unlearn the driving in its first, noisy updates.

Rollouts: 1 learner kart against 3 game-AI karts, random arena tracks, the
env's own reward (progress, position, finishing). Actions are sampled from the
per-head distributions; evaluation uses the greedy action, without the rescue
fallback (the network itself is scored). The initial policy is evaluated
first, so the kept policy is never worse than DAgger on the evaluation races.

Run from the repository root (local only, this file is not uploaded):

    PYTHONPATH=src uv run python -m ppo_actor.learn --updates 2 --rollout-steps 512 --eval-every 1 --eval-tracks abyss   # smoke test
    PYTHONPATH=src uv run python -m ppo_actor.learn
"""

import argparse
import copy
import csv
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tqdm.auto import tqdm

from stk_common import ROOT
from stk_common.envs import ACTION_KEYS, MAX_EPISODE_STEPS, NUM_KARTS, all_tracks, make_env
from stk_common.evaluation import eval_races, evaluate, summarize, write_json

# Note the use of relative imports inside the actor
from .actors import MultiHeadPolicy, ObservationEncoder
from .pystk_actor import env_name, player_name

MODULE_DIR = Path(__file__).resolve().parent
#: Race seeds of the PPO rollouts, apart from evaluation (100_000+), statistics
#: (200_000+), test (300_000+) and BC collection (400_000+) seeds
ROLLOUT_SEED_OFFSET = 500_000


class Critic(nn.Module):
    """State value, with the actor's observation encoding (copied statistics)."""

    def __init__(self, policy: MultiHeadPolicy, hidden: int = 256):
        super().__init__()
        config = policy.config
        self.encoder = ObservationEncoder(config["continuous_dim"], config["discrete_nvec"])
        self.encoder.set_statistics(policy.encoder.mean, policy.encoder.std)
        self.body = nn.Sequential(
            nn.Linear(self.encoder.output_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, continuous, discrete):
        return self.body(self.encoder(continuous, discrete)).squeeze(-1)


def as_tensors(obs: dict):
    continuous = torch.as_tensor(np.asarray(obs["continuous"], dtype=np.float32)).unsqueeze(0)
    discrete = torch.as_tensor(np.asarray(obs["discrete"], dtype=np.int64)).unsqueeze(0)
    return continuous, discrete


def distributions(policy, continuous, discrete):
    return [torch.distributions.Categorical(logits=l) for l in policy(continuous, discrete)]


def log_prob_and_entropy(policy, continuous, discrete, actions):
    """Joint log-probability (sum over heads) and summed entropy."""
    dists = distributions(policy, continuous, discrete)
    log_prob = sum(d.log_prob(actions[:, h]) for h, d in enumerate(dists))
    entropy = sum(d.entropy() for d in dists)
    return log_prob, entropy, dists


class Rollouts:
    """Runs the current policy in the env, across race boundaries."""

    def __init__(self, env, seed: int):
        self.env = env
        self.seed = seed
        self.races = 0
        self.finished_races = []  # (finished, rank, steps) of each completed race
        self.obs = self._reset()
        self.race_steps = 0

    def _reset(self):
        obs, _ = self.env.reset(seed=ROLLOUT_SEED_OFFSET + self.seed * 100_000 + self.races)
        self.races += 1
        self.race_steps = 0
        return obs

    @torch.no_grad()
    def collect(self, policy, critic, n_steps: int, gamma: float, reward_scale: float) -> dict:
        n_heads = len(policy.heads)
        continuous, discrete, actions = [], [], np.zeros((n_steps, n_heads), np.int64)
        log_probs, values, rewards, dones = (np.zeros(n_steps, np.float32) for _ in range(4))
        for t in range(n_steps):
            c, d = as_tensors(self.obs)
            action = torch.stack([dist.sample() for dist in distributions(policy, c, d)], dim=1)
            log_prob, _, _ = log_prob_and_entropy(policy, c, d, action)
            continuous.append(c[0])
            discrete.append(d[0])
            actions[t] = action[0].numpy()
            log_probs[t] = log_prob.item()
            values[t] = critic(c, d).item()

            self.obs, reward, terminated, truncated, info = self.env.step(actions[t])
            self.race_steps += 1
            rewards[t] = float(reward) * reward_scale
            if truncated and not terminated:
                # Time limit, not a real end: bootstrap from the last state's value
                rewards[t] += gamma * critic(*as_tensors(self.obs)).item()
            if terminated or truncated:
                dones[t] = 1.0
                self.finished_races.append((bool(terminated), int(info.get("position", NUM_KARTS)),
                                            self.race_steps))
                self.obs = self._reset()
        last_value = critic(*as_tensors(self.obs)).item()
        return {
            "continuous": torch.stack(continuous), "discrete": torch.stack(discrete),
            "actions": torch.as_tensor(actions), "log_probs": torch.as_tensor(log_probs),
            "values": values, "rewards": rewards, "dones": dones, "last_value": last_value,
        }


def gae(batch: dict, gamma: float, lam: float):
    """Generalised advantage estimation; returns (advantages, returns)."""
    rewards, values, dones = batch["rewards"], batch["values"], batch["dones"]
    advantages = np.zeros_like(rewards)
    next_value, running = batch["last_value"], 0.0
    for t in reversed(range(len(rewards))):
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * not_done - values[t]
        running = delta + gamma * lam * not_done * running
        advantages[t] = running
        next_value = values[t]
    returns = advantages + values
    return torch.as_tensor(advantages), torch.as_tensor(returns)


def ppo_update(policy, reference, critic, policy_opt, critic_opt, batch, advantages, returns,
               args, train_actor: bool) -> dict:
    n = len(returns)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl_ref": 0.0, "clip_frac": 0.0}
    n_batches = 0
    policy.train()
    for _ in range(args.ppo_epochs):
        permutation = torch.randperm(n)
        for start in range(0, n, args.minibatch):
            ix = permutation[start : start + args.minibatch]
            c, d, a = batch["continuous"][ix], batch["discrete"][ix], batch["actions"][ix]

            value_loss = F.mse_loss(critic(c, d), returns[ix])
            critic_opt.zero_grad()
            value_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), args.max_grad_norm)
            critic_opt.step()
            stats["value_loss"] += value_loss.item()

            if train_actor:
                log_prob, entropy, dists = log_prob_and_entropy(policy, c, d, a)
                ratio = torch.exp(log_prob - batch["log_probs"][ix])
                adv = advantages[ix]
                policy_loss = -torch.min(
                    ratio * adv, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv
                ).mean()
                with torch.no_grad():
                    ref_logits = reference(c, d)
                # KL(policy || reference) from log-softmax: torch's kl_divergence
                # returns inf where a reference probability underflows to 0
                # (DAgger's fire / rescue heads: team4 never uses them)
                kl_ref = 0.0
                for p, q_logits in zip(dists, ref_logits):
                    log_p, log_q = p.logits, F.log_softmax(q_logits, dim=-1)
                    kl_ref = kl_ref + (log_p.exp() * (log_p - log_q)).sum(-1).mean()
                loss = policy_loss - args.entropy_coef * entropy.mean() + args.kl_coef * kl_ref
                policy_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
                policy_opt.step()
                stats["policy_loss"] += policy_loss.item()
                stats["entropy"] += entropy.mean().item()
                stats["kl_ref"] += kl_ref.item()
                stats["clip_frac"] += ((ratio - 1).abs() > args.clip).float().mean().item()
            n_batches += 1
    policy.eval()
    return {k: v / max(n_batches, 1) for k, v in stats.items()}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", type=Path, default=ROOT / "src" / "dagger_baseline" / "pystk_actor.pth",
                        help="Starting policy (read only)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--rollout-steps", type=int, default=4096, help="Env steps per update")
    parser.add_argument("--critic-warmup", type=int, default=5, help="First updates train the critic only")
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4, help="Actor learning rate")
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.1)
    parser.add_argument("--entropy-coef", type=float, default=0.001)
    parser.add_argument("--kl-coef", type=float, default=0.02, help="KL penalty towards the initial policy")
    parser.add_argument("--reward-scale", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS)
    parser.add_argument("--eval-every", type=int, default=10, help="Updates between evaluations")
    parser.add_argument("--eval-tracks", nargs="+", help="Default: the 17 tracks of ML-Arena")
    parser.add_argument("--eval-seeds", type=int, default=1, help="Races per evaluation track")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "ppo")
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    policy = MultiHeadPolicy.load(args.init.resolve())
    reference = copy.deepcopy(policy).eval()
    for p in reference.parameters():
        p.requires_grad_(False)
    critic = Critic(policy, hidden=policy.config["hidden"])
    policy_opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)

    env = make_env(env_name, player_name, args.max_steps)
    if list(env.action_space.nvec) != policy.config["action_nvec"]:
        raise ValueError(f"checkpoint actions {policy.config['action_nvec']} != env {list(env.action_space.nvec)}")
    races = eval_races(args.eval_tracks or all_tracks(env), args.eval_seeds)
    write_json(run_dir / "config.json", {
        **vars(args), "env_name": env_name, "num_karts": NUM_KARTS, "action_keys": ACTION_KEYS,
        "torch": torch.__version__,
    })

    history_file = (run_dir / "history.csv").open("w", newline="")
    history = csv.DictWriter(history_file, fieldnames=[
        "update", "env_steps", "races", "train_finish_rate", "train_mean_rank",
        "policy_loss", "value_loss", "entropy", "kl_ref", "clip_frac",
        "eval_finish_rate", "eval_mean_rank", "eval_mean_steps_finished", "seconds",
    ])
    history.writeheader()
    eval_file = (run_dir / "evaluations.csv").open("w", newline="")
    evaluations = csv.DictWriter(eval_file, fieldnames=[
        "update", "track", "seed", "slot", "finished", "rank", "steps", "distance", "return",
    ])
    evaluations.writeheader()

    best_score = None

    def evaluate_and_keep(update: int) -> dict:
        nonlocal best_score
        results = evaluate(env, policy.act, races)
        for r in results:
            evaluations.writerow({"update": update, **r})
        eval_file.flush()
        summary = summarize(results)
        # Best mean rank first (arena points = 4 - placement), then finish rate
        score = (-summary["mean_rank"], summary["finish_rate"])
        if best_score is None or score > best_score:
            best_score = score
            policy.save(run_dir / "pystk_actor.pth")
            torch.save(critic.state_dict(), run_dir / "critic.pt")
            tqdm.write(f"  update {update}: new best policy {summary}")
        return summary

    try:
        tqdm.write(f"Evaluating the initial policy ({args.init}) on {len(races)} races")
        start_summary = evaluate_and_keep(0)
        history.writerow({"update": 0, "env_steps": 0, "races": 0,
                          "eval_finish_rate": round(start_summary["finish_rate"], 3),
                          "eval_mean_rank": round(start_summary["mean_rank"], 3),
                          "eval_mean_steps_finished": start_summary["mean_steps_finished"] or ""})
        history_file.flush()

        rollouts = Rollouts(env, args.seed)
        progress = tqdm(range(1, args.updates + 1), desc="PPO", unit="update")
        for update in progress:
            start = time.time()
            n_done = len(rollouts.finished_races)
            batch = rollouts.collect(policy, critic, args.rollout_steps, args.gamma, args.reward_scale)
            advantages, returns = gae(batch, args.gamma, args.lam)
            stats = ppo_update(policy, reference, critic, policy_opt, critic_opt, batch, advantages,
                               returns, args, train_actor=update > args.critic_warmup)
            recent = rollouts.finished_races[n_done:]
            row = {
                "update": update, "env_steps": update * args.rollout_steps, "races": len(recent),
                "train_finish_rate": round(np.mean([r[0] for r in recent]), 3) if recent else "",
                "train_mean_rank": round(np.mean([r[1] for r in recent]), 3) if recent else "",
                **{k: round(v, 4) for k, v in stats.items()},
            }
            if update % args.eval_every == 0 or update == args.updates:
                progress.set_postfix_str(f"evaluating {len(races)} races")
                summary = evaluate_and_keep(update)
                row.update({
                    "eval_finish_rate": round(summary["finish_rate"], 3),
                    "eval_mean_rank": round(summary["mean_rank"], 3),
                    "eval_mean_steps_finished": summary["mean_steps_finished"] or "",
                })
                # Rollouts resume on a fresh race (evaluation used the env)
                rollouts.obs = rollouts._reset()
            row["seconds"] = round(time.time() - start, 1)
            history.writerow(row)
            history_file.flush()
            progress.set_postfix(value_loss=f"{stats['value_loss']:.3f}", kl=f"{stats['kl_ref']:.3f}",
                                 rank=row["train_mean_rank"])
    finally:
        history_file.close()
        eval_file.close()
        env.close()
        # Also after Ctrl-C: the best policy so far goes next to pystk_actor.py
        # (this actor's own folder; the DAgger checkpoint is only read)
        if (run_dir / "pystk_actor.pth").exists():
            shutil.copy(run_dir / "pystk_actor.pth", MODULE_DIR / "pystk_actor.pth")
            print(f"Run saved to {run_dir}; best policy copied to {MODULE_DIR / 'pystk_actor.pth'}")


if __name__ == "__main__":
    main()
