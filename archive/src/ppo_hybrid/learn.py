"""PPO fine-tuning of the hybrid DAgger policy (continuous steer / acceleration).

Starts from hybrid v1 (results/dagger_hybrid/20261205-171505, the best
policy on the 51 test races: 3.47 vs 3.57). The saved policy keeps the
HybridPolicy format (same .pth as dagger_hybrid: pystk_actor.py and
scripts/evaluate_dagger.py work unchanged).

What PPO trains, and the changes from the discrete PPO (ppo_actor), whose
run stayed flat (rank ~3.57 over 100 updates, KL to DAgger 0.02-0.12):

- Continuous part: a Gaussian around the policy's acceleration / steer
  (learned log-std, kept outside the .pth: in critic.pt); the env gets the
  sample clipped to the bounds; the PPO ratio uses the unclipped sample.
- Buttons: not explored; greedy from the policy's own heads, kept close to
  the initial policy's choices by a distillation loss (--button-coef): the
  learned button use beat every rule we tried (nitro, drift, fire).
- KL leash to the initial policy only during --kl-updates (while the critic
  is still poor), then 0: staying close to DAgger means staying at team 4's
  level.
- Reward: the env's reward + --overtake-bonus per position gained (and the
  same penalty per position lost), so that overtaking pays at once.
- Start slots: random at every rollout race; evaluations are balanced (every
  track from the 4 slots, as on ML-Arena), with the rescue fallback on (as
  submitted). Every evaluated policy is saved (checkpoints/), the best one
  (mean rank first) is copied next to pystk_actor.py (also after Ctrl-C).

Run from the repository root (local only, this file is not uploaded):

    PYTHONPATH=src uv run python -m ppo_hybrid.learn --updates 2 --rollout-steps 512 --eval-every 1 --eval-tracks abyss   # smoke test
    PYTHONPATH=src uv run python -m ppo_hybrid.learn                     # 500 updates x 4096 steps = 2M steps
"""

import argparse
import copy
import csv
import math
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
from stk_common.envs import HYBRID_CONTINUOUS_KEYS, MAX_EPISODE_STEPS, NUM_KARTS, all_tracks, make_env
from stk_common.evaluation import eval_races, evaluate, summarize, write_json

# Note the use of relative imports inside the actor
from .actors import HybridPolicy, ObservationEncoder, RescueFallback
from .pystk_actor import env_name, player_name

MODULE_DIR = Path(__file__).resolve().parent
#: Race seeds of the rollouts, apart from the other uses (100_000+ ... 600_000+)
ROLLOUT_SEED_OFFSET = 700_000
DEFAULT_INIT = ROOT / "results" / "dagger_hybrid" / "20261205-171505" / "pystk_actor.pth"


class Critic(nn.Module):
    """State value, with the actor's observation encoding (copied statistics)."""

    def __init__(self, policy: HybridPolicy, hidden: int = 256):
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


def gaussian_log_prob(sample, mean, log_std):
    """Sum over the continuous dimensions."""
    var = torch.exp(2 * log_std)
    return (-((sample - mean) ** 2) / (2 * var) - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


class Rollouts:
    """Runs the current policy, across race boundaries (random track and start slot)."""

    def __init__(self, env, seed: int, overtake_bonus: float, rescue: bool):
        self.env = env
        self.seed = seed
        self.overtake_bonus = overtake_bonus
        self.fallback = RescueFallback() if rescue else None
        self.races = 0
        self.finished_races = []  # (finished, rank, steps)
        self.new_race()

    def new_race(self):
        self.obs, _ = self.env.reset(seed=ROLLOUT_SEED_OFFSET + self.seed * 100_000 + self.races)
        self.races += 1
        self.race_steps = 0
        self.position = None
        self.state = RescueFallback.new_state()

    @torch.no_grad()
    def collect(self, policy, log_std, critic, n_steps: int, gamma: float, reward_scale: float) -> dict:
        low, high = policy.low.numpy(), policy.high.numpy()
        continuous, discrete = [], []
        samples = np.zeros((n_steps, len(low)), np.float32)
        log_probs, values, rewards, dones = (np.zeros(n_steps, np.float32) for _ in range(4))
        for t in range(n_steps):
            c, d = as_tensors(self.obs)
            mean, logits = policy(c, d)
            sample = mean + torch.exp(log_std) * torch.randn_like(mean)
            continuous.append(c[0])
            discrete.append(d[0])
            samples[t] = sample[0].numpy()
            log_probs[t] = gaussian_log_prob(sample, mean, log_std).item()
            values[t] = critic(c, d).item()

            action = {
                "continuous": np.clip(samples[t], low, high).astype(np.float32),
                "discrete": np.array([int(l.argmax(dim=1).item()) for l in logits], dtype=np.int64),
            }
            if self.fallback is not None:
                action = self.fallback(self.state, self.obs, action)
            self.obs, reward, terminated, truncated, info = self.env.step(action)
            self.race_steps += 1

            position = int(info.get("position", NUM_KARTS))
            gained = 0 if self.position is None else self.position - position
            self.position = position
            rewards[t] = (float(reward) + self.overtake_bonus * gained) * reward_scale
            if truncated and not terminated:
                # Time limit, not a real end: bootstrap from the last state's value
                rewards[t] += gamma * critic(*as_tensors(self.obs)).item()
            if terminated or truncated:
                dones[t] = 1.0
                self.finished_races.append((bool(terminated), position, self.race_steps))
                self.new_race()
        last_value = critic(*as_tensors(self.obs)).item()
        return {
            "continuous": torch.stack(continuous), "discrete": torch.stack(discrete),
            "samples": torch.as_tensor(samples), "log_probs": torch.as_tensor(log_probs),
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
    return torch.as_tensor(advantages), torch.as_tensor(advantages + values)


def ppo_update(policy, log_std, reference, critic, policy_opt, critic_opt, batch, advantages, returns,
               args, train_actor: bool, kl_coef: float) -> dict:
    n = len(returns)
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    with torch.no_grad():
        ref_mean, ref_logits = reference(batch["continuous"], batch["discrete"])
        ref_buttons = torch.stack([l.argmax(dim=1) for l in ref_logits], dim=1)
    stats = {k: 0.0 for k in ("policy_loss", "value_loss", "kl_ref", "button_loss", "clip_frac")}
    n_batches = 0
    policy.train()
    for _ in range(args.ppo_epochs):
        permutation = torch.randperm(n)
        for start in range(0, n, args.minibatch):
            ix = permutation[start : start + args.minibatch]
            c, d = batch["continuous"][ix], batch["discrete"][ix]

            value_loss = F.mse_loss(critic(c, d), returns[ix])
            critic_opt.zero_grad()
            value_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), args.max_grad_norm)
            critic_opt.step()
            stats["value_loss"] += value_loss.item()

            if train_actor:
                mean, logits = policy(c, d)
                log_prob = gaussian_log_prob(batch["samples"][ix], mean, log_std)
                ratio = torch.exp(log_prob - batch["log_probs"][ix])
                adv = advantages[ix]
                policy_loss = -torch.min(
                    ratio * adv, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv
                ).mean()
                # KL(N(mean, s) || N(ref_mean, s)) with the same std s
                kl_ref = ((mean - ref_mean[ix]) ** 2 / (2 * torch.exp(2 * log_std))).sum(-1).mean()
                button_loss = sum(F.cross_entropy(l, ref_buttons[ix, h]) for h, l in enumerate(logits))
                entropy = log_std.sum()  # Gaussian entropy up to a constant
                loss = (policy_loss + kl_coef * kl_ref + args.button_coef * button_loss
                        - args.entropy_coef * entropy)
                policy_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(policy.parameters()) + [log_std], args.max_grad_norm)
                policy_opt.step()
                with torch.no_grad():
                    log_std.clamp_(math.log(args.min_std), math.log(args.max_std))
                stats["policy_loss"] += policy_loss.item()
                stats["kl_ref"] += kl_ref.item()
                stats["button_loss"] += button_loss.item()
                stats["clip_frac"] += ((ratio - 1).abs() > args.clip).float().mean().item()
            n_batches += 1
    policy.eval()
    return {k: v / max(n_batches, 1) for k, v in stats.items()}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", type=Path, default=DEFAULT_INIT, help="Starting hybrid policy (read only)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=500)
    parser.add_argument("--rollout-steps", type=int, default=4096, help="Env steps per update")
    parser.add_argument("--critic-warmup", type=int, default=5, help="First updates train the critic only")
    parser.add_argument("--kl-updates", type=int, default=20,
                        help="KL leash to the initial policy until this update, 0 afterwards")
    parser.add_argument("--kl-coef", type=float, default=0.1)
    parser.add_argument("--button-coef", type=float, default=1.0, help="Distillation of the initial buttons")
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4, help="Actor learning rate")
    parser.add_argument("--critic-lr", type=float, default=3e-4)
    parser.add_argument("--init-std", type=float, nargs=2, default=[0.1, 0.2],
                        metavar=("ACCELERATION", "STEER"), help="Initial exploration std")
    parser.add_argument("--min-std", type=float, default=0.02)
    parser.add_argument("--max-std", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.0)
    parser.add_argument("--overtake-bonus", type=float, default=1.0,
                        help="Reward per position gained (and penalty per position lost)")
    parser.add_argument("--reward-scale", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--no-rollout-rescue", action="store_true", help="Rollouts without the rescue fallback")
    parser.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS)
    parser.add_argument("--eval-every", type=int, default=25, help="Updates between evaluations")
    parser.add_argument("--eval-tracks", nargs="+", help="Default: the 17 tracks of ML-Arena")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "ppo_hybrid")
    return parser.parse_args()


def main():
    args = parse_args()
    if len(args.init_std) != len(HYBRID_CONTINUOUS_KEYS):
        raise ValueError(f"--init-std needs one value per {HYBRID_CONTINUOUS_KEYS}")
    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    (run_dir / "checkpoints").mkdir(parents=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    policy = HybridPolicy.load(args.init.resolve())
    reference = copy.deepcopy(policy).eval()
    for p in reference.parameters():
        p.requires_grad_(False)
    log_std = nn.Parameter(torch.log(torch.as_tensor(args.init_std, dtype=torch.float32)))
    critic = Critic(policy, hidden=policy.config["hidden"])
    policy_opt = torch.optim.Adam(list(policy.parameters()) + [log_std], lr=args.lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.critic_lr)

    env = make_env(env_name, player_name, args.max_steps)
    buttons = [int(n) for n in env.action_space["discrete"].nvec]
    if buttons != policy.config["button_nvec"]:
        raise ValueError(f"checkpoint buttons {policy.config['button_nvec']} != env {buttons}")
    # Balanced evaluation: every track from the 4 start slots (as on ML-Arena)
    races = eval_races(args.eval_tracks or all_tracks(env), 1, balanced=True)
    write_json(run_dir / "config.json", {
        **vars(args), "env_name": env_name, "num_karts": NUM_KARTS, "policy_config": policy.config,
        "eval_races": len(races), "torch": torch.__version__,
    })

    history_file = (run_dir / "history.csv").open("w", newline="")
    history = csv.DictWriter(history_file, fieldnames=[
        "update", "env_steps", "races", "train_finish_rate", "train_mean_rank", "std_acceleration",
        "std_steer", "policy_loss", "value_loss", "kl_ref", "button_loss", "clip_frac",
        "eval_finish_rate", "eval_mean_rank", "eval_mean_steps_finished", "seconds",
    ])
    history.writeheader()
    eval_file = (run_dir / "evaluations.csv").open("w", newline="")
    evaluations = csv.DictWriter(eval_file, fieldnames=[
        "update", "track", "seed", "slot", "finished", "rank", "steps", "distance", "return",
    ])
    evaluations.writeheader()

    best_score = None
    eval_fallback = RescueFallback()

    def evaluate_and_keep(update: int) -> dict:
        """Greedy policy + rescue fallback (as submitted); every evaluated policy is saved."""
        nonlocal best_score
        states = []
        results = evaluate(env, lambda obs: eval_fallback(states[-1], obs, policy.act(obs)), races,
                           on_reset=lambda: states.append(RescueFallback.new_state()))
        for r in results:
            evaluations.writerow({"update": update, **r})
        eval_file.flush()
        summary = summarize(results)
        policy.save(run_dir / "checkpoints" / f"update_{update:04d}.pth")
        score = (-summary["mean_rank"], summary["finish_rate"])  # Rank first (arena points)
        if best_score is None or score > best_score:
            best_score = score
            policy.save(run_dir / "pystk_actor.pth")
            torch.save({"critic": critic.state_dict(), "log_std": log_std.detach()}, run_dir / "critic.pt")
            tqdm.write(f"  update {update}: new best policy {summary}")
        return summary

    try:
        tqdm.write(f"Evaluating the initial policy ({args.init}) on {len(races)} balanced races")
        start_summary = evaluate_and_keep(0)
        history.writerow({"update": 0, "env_steps": 0, "races": 0,
                          "eval_finish_rate": round(start_summary["finish_rate"], 3),
                          "eval_mean_rank": round(start_summary["mean_rank"], 3),
                          "eval_mean_steps_finished": start_summary["mean_steps_finished"] or ""})
        history_file.flush()

        rollouts = Rollouts(env, args.seed, args.overtake_bonus, rescue=not args.no_rollout_rescue)
        progress = tqdm(range(1, args.updates + 1), desc="PPO hybrid", unit="update")
        for update in progress:
            start = time.time()
            n_done = len(rollouts.finished_races)
            batch = rollouts.collect(policy, log_std, critic, args.rollout_steps, args.gamma, args.reward_scale)
            advantages, returns = gae(batch, args.gamma, args.lam)
            kl_coef = args.kl_coef if update <= args.kl_updates else 0.0
            stats = ppo_update(policy, log_std, reference, critic, policy_opt, critic_opt, batch, advantages,
                               returns, args, train_actor=update > args.critic_warmup, kl_coef=kl_coef)
            recent = rollouts.finished_races[n_done:]
            std = torch.exp(log_std).detach().numpy()
            row = {
                "update": update, "env_steps": update * args.rollout_steps, "races": len(recent),
                "train_finish_rate": round(float(np.mean([r[0] for r in recent])), 3) if recent else "",
                "train_mean_rank": round(float(np.mean([r[1] for r in recent])), 3) if recent else "",
                "std_acceleration": round(float(std[0]), 4), "std_steer": round(float(std[1]), 4),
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
                rollouts.new_race()  # The evaluation used the env
            row["seconds"] = round(time.time() - start, 1)
            history.writerow(row)
            history_file.flush()
            progress.set_postfix(value_loss=f"{stats['value_loss']:.3f}", kl=f"{stats['kl_ref']:.3f}",
                                 std_steer=f"{std[1]:.3f}", rank=row["train_mean_rank"])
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
