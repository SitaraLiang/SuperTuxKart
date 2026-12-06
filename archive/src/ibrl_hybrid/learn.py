"""IBRL (Imitation Bootstrapped RL, Hu et al. 2023) on top of hybrid DAgger v1.

- Imitation policy mu: hybrid v1 (results/dagger_hybrid/20261205-171505),
  frozen. It also always gives the buttons.
- RL actor pi (TD3, deterministic) and an ensemble of critics Q, on the
  continuous part (acceleration, steer), normalised to [-1, 1].
- Acting: a_IL = mu(s), a_RL = pi(s) (+ exploration noise while training);
  the one with the higher min-Q is executed. Before --learning-starts steps,
  mu drives alone (the replay buffer starts with its own driving).
- Start (fix after the first run, where a random pi got the wheel half of the
  time, rl_share 0.50 and training rank 4.0): at --learning-starts, pi is
  fitted to mu's actions (pi starts as mu); then for --critic-warmup steps
  the critics train while mu still drives and pi is frozen; only then do the
  critics choose.
- Second fix (second run: from 30k steps, when pi started learning, the
  critic loss jumped 0.03 -> 556, rl_share ~0.5, mostly 4th places and
  timeouts: pi moved to actions mu never took, where the critics extrapolate):
  pi's loss is TD3+BC's, -lambda Q(s, pi(s)) + (pi(s) - mu(s))^2 (--bc-alpha),
  pi learns more slowly (--actor-lr), and its action is used only if its
  min-Q beats mu's by --choose-margin (near-ties go to mu).
- Critic target: r + gamma * max(Q'(s', mu(s')), Q'(s', pi'(s') + noise)),
  with Q' the min over the target ensemble (the imitation policy bootstraps
  the target: it is never worse than mu in the critic's eyes).
- Actor: maximise Q(s, pi(s)) every --policy-delay critic updates (TD3).

Why: the discrete PPO stayed flat and the hybrid PPO got worse once its leash
was removed (balanced rank 3.53 -> 3.72 at update 50, the usual fine-tuning
dip). IBRL starts at the imitation policy's level: the critics only switch to
pi where it is better, and every step is reused (off-policy).

Reward: the env's + --overtake-bonus per position gained (penalty per
position lost), as ppo_hybrid. Rollouts: random track and start slot, rescue
fallback on. Evaluation: balanced (17 tracks x 4 start slots), greedy, rescue
on; mu alone is evaluated first as the reference; every evaluated IBRL policy
is saved (checkpoints/), the best (mean rank first) is copied next to
pystk_actor.py (also after Ctrl-C). The column ``rl_share`` (share of steps
where pi's action was chosen) shows whether RL takes over.

Run from the repository root (local only, this file is not uploaded):

    PYTHONPATH=src uv run python -m ibrl_hybrid.learn --steps 3000 --learning-starts 1000 --eval-every 2000 --eval-tracks abyss   # smoke test
    PYTHONPATH=src uv run python -m ibrl_hybrid.learn                    # 1M env steps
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
from tqdm.auto import tqdm

from stk_common import ROOT
from stk_common.envs import MAX_EPISODE_STEPS, NUM_KARTS, all_tracks, make_env
from stk_common.evaluation import eval_races, evaluate, summarize, write_json

# Note the use of relative imports inside the actor
from .actors import HybridPolicy, IBRLPolicy, RescueFallback, denormalise
from .pystk_actor import env_name, player_name

MODULE_DIR = Path(__file__).resolve().parent
#: Race seeds of the rollouts, apart from the other uses (100_000+ ... 700_000+)
ROLLOUT_SEED_OFFSET = 800_000
DEFAULT_INIT = ROOT / "results" / "dagger_hybrid" / "20261205-171505" / "pystk_actor.pth"


class Replay:
    """FIFO buffer of (s, a, r, s', terminal); a is the executed normalised continuous action."""

    def __init__(self, capacity, continuous_dim, discrete_dim, action_dim):
        self.capacity, self.size, self.ptr = capacity, 0, 0
        self.c = np.zeros((capacity, continuous_dim), np.float32)
        self.d = np.zeros((capacity, discrete_dim), np.int16)
        self.a = np.zeros((capacity, action_dim), np.float32)
        self.r = np.zeros(capacity, np.float32)
        self.c2 = np.zeros((capacity, continuous_dim), np.float32)
        self.d2 = np.zeros((capacity, discrete_dim), np.int16)
        self.terminal = np.zeros(capacity, np.float32)

    def add(self, c, d, a, r, c2, d2, terminal):
        i = self.ptr
        self.c[i], self.d[i], self.a[i], self.r[i] = c, d, a, r
        self.c2[i], self.d2[i], self.terminal[i] = c2, d2, terminal
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n):
        ix = np.random.randint(0, self.size, n)
        t = lambda x, dtype=torch.float32: torch.as_tensor(x[ix], dtype=dtype)  # noqa: E731
        return (t(self.c), t(self.d, torch.long), t(self.a), t(self.r),
                t(self.c2), t(self.d2, torch.long), t(self.terminal))


def obs_tensors(obs):
    c = np.asarray(obs["continuous"], dtype=np.float32)
    d = np.asarray(obs["discrete"], dtype=np.int64)
    return c, d, torch.as_tensor(c).unsqueeze(0), torch.as_tensor(d).unsqueeze(0)


def update(policy, actor_target, critic_target, actor_opt, critic_opt, batch, args, update_actor: bool,
           update_targets: bool):
    """One critic update; an actor update if ``update_actor``; soft target updates if
    ``update_targets`` (the critic's target also during the warm-up, when pi is frozen)."""
    c, d, a, r, c2, d2, terminal = batch
    with torch.no_grad():
        il_next, _ = policy.il_action(c2, d2)
        noise = (torch.randn_like(a) * args.target_noise).clamp(-args.noise_clip, args.noise_clip)
        rl_next = (actor_target(c2, d2) + noise).clamp(-1, 1)
        q_next = torch.maximum(critic_target(c2, d2, il_next).min(dim=0).values,
                               critic_target(c2, d2, rl_next).min(dim=0).values)
        target = r + args.gamma * (1 - terminal) * q_next
    q = policy.critic(c, d, a)
    critic_loss = sum(F.mse_loss(qi, target) for qi in q)
    critic_opt.zero_grad()
    critic_loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.critic.parameters(), args.max_grad_norm)
    critic_opt.step()
    stats = {"critic_loss": critic_loss.item(), "q_mean": q.mean().item()}

    if update_actor:
        # TD3+BC (Fujimoto & Gu 2021): maximise Q while staying close to mu; Q is
        # normalised by its mean magnitude so that --bc-alpha does not depend on the reward scale
        pi = policy.actor(c, d)
        q_pi = policy.critic(c, d, pi)[0]
        with torch.no_grad():
            il_now, _ = policy.il_action(c, d)
        lam = args.bc_alpha / q_pi.abs().mean().detach().clamp_min(1e-6)
        bc = F.mse_loss(pi, il_now)
        actor_loss = -lam * q_pi.mean() + bc
        actor_opt.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.actor.parameters(), args.max_grad_norm)
        actor_opt.step()
        stats["actor_loss"] = actor_loss.item()
        stats["bc_mse"] = bc.item()
    if update_targets:
        pairs = [(policy.critic, critic_target)] + ([(policy.actor, actor_target)] if update_actor else [])
        with torch.no_grad():
            for net, target_net in pairs:
                for p, tp in zip(net.parameters(), target_net.parameters()):
                    tp.mul_(1 - args.tau).add_(args.tau * p)
    return stats


def init_actor_from_il(policy, replay, updates: int, batch_size: int, lr: float) -> float:
    """Fit pi to mu's (normalised) continuous action on the buffer's states: pi starts as mu.

    Without it, pi is random when the critics first choose between the two
    proposals, and they choose almost by coin flip (first run: rl_share 0.50,
    training rank 4.0 between 10k and 20k steps).
    """
    optimizer = torch.optim.Adam(policy.actor.parameters(), lr=lr)
    policy.actor.train()
    loss = torch.zeros(())
    for _ in range(updates):
        c, d, *_ = replay.sample(batch_size)
        with torch.no_grad():
            target, _ = policy.il_action(c, d)
        # tanh cannot reach +-1 exactly: aim just inside
        loss = F.mse_loss(policy.actor(c, d), target.clamp(-0.999, 0.999))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    policy.actor.eval()
    return loss.item()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", type=Path, default=DEFAULT_INIT, help="Imitation policy (hybrid, read only)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1_000_000, help="Env steps")
    parser.add_argument("--learning-starts", type=int, default=10_000, help="Steps driven by mu alone first")
    parser.add_argument("--actor-bc-updates", type=int, default=3_000,
                        help="At --learning-starts: fit pi to mu's actions on the buffer (pi starts as mu)")
    parser.add_argument("--critic-warmup", type=int, default=20_000,
                        help="After --learning-starts: critics train, mu still drives, pi is not updated")
    parser.add_argument("--buffer", type=int, default=300_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--train-every", type=int, default=64, help="Env steps between update bursts")
    parser.add_argument("--utd", type=float, default=1.0, help="Updates per env step")
    parser.add_argument("--policy-delay", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4, help="Critic learning rate")
    parser.add_argument("--actor-lr", type=float, default=1e-4)
    parser.add_argument("--bc-alpha", type=float, default=2.5,
                        help="TD3+BC: weight of Q against the distance to mu (smaller = closer to mu)")
    parser.add_argument("--choose-margin", type=float, default=0.05,
                        help="pi's action is used only if its min-Q exceeds mu's by this (Q units)")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--n-critics", type=int, default=2)
    parser.add_argument("--explore-noise", type=float, default=0.1, help="Std on pi's normalised action")
    parser.add_argument("--target-noise", type=float, default=0.2)
    parser.add_argument("--noise-clip", type=float, default=0.5)
    parser.add_argument("--overtake-bonus", type=float, default=1.0)
    parser.add_argument("--reward-scale", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=10.0)
    parser.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS)
    parser.add_argument("--log-every", type=int, default=1000, help="Env steps between history rows")
    parser.add_argument("--eval-every", type=int, default=50000, help="Env steps between evaluations")
    parser.add_argument("--eval-tracks", nargs="+", help="Default: the 17 tracks of ML-Arena")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "ibrl_hybrid")
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    (run_dir / "checkpoints").mkdir(parents=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    il = HybridPolicy.load(args.init.resolve())
    policy = IBRLPolicy(il.config, args.hidden, args.n_critics, margin=args.choose_margin)
    policy.il.load_state_dict(il.state_dict())
    policy.il.eval()
    policy.set_statistics(il.encoder.mean, il.encoder.std)
    actor_target = copy.deepcopy(policy.actor).eval()
    critic_target = copy.deepcopy(policy.critic).eval()
    actor_opt = torch.optim.Adam(policy.actor.parameters(), lr=args.actor_lr)
    critic_opt = torch.optim.Adam(policy.critic.parameters(), lr=args.lr)
    low, high = policy.il.low, policy.il.high

    env = make_env(env_name, player_name, args.max_steps)
    buttons = [int(n) for n in env.action_space["discrete"].nvec]
    if buttons != policy.il.config["button_nvec"]:
        raise ValueError(f"checkpoint buttons {policy.il.config['button_nvec']} != env {buttons}")
    races = eval_races(args.eval_tracks or all_tracks(env), 1, balanced=True)
    continuous_dim = env.observation_space["continuous"].shape[0]
    discrete_dim = len(env.observation_space["discrete"].nvec)
    replay = Replay(args.buffer, continuous_dim, discrete_dim, len(low))
    write_json(run_dir / "config.json", {**vars(args), "env_name": env_name, "num_karts": NUM_KARTS,
                                         "il_config": policy.il.config, "eval_races": len(races),
                                         "torch": torch.__version__})

    history_file = (run_dir / "history.csv").open("w", newline="")
    history = csv.DictWriter(history_file, fieldnames=[
        "env_steps", "races", "train_finish_rate", "train_mean_rank", "rl_share", "critic_loss",
        "actor_loss", "bc_mse", "q_mean", "eval_finish_rate", "eval_mean_rank", "eval_mean_steps_finished", "seconds",
    ])
    history.writeheader()
    eval_file = (run_dir / "evaluations.csv").open("w", newline="")
    evaluations = csv.DictWriter(eval_file, fieldnames=[
        "env_steps", "policy", "track", "seed", "slot", "finished", "rank", "steps", "distance", "return",
    ])
    evaluations.writeheader()

    fallback = RescueFallback()
    best_score = None

    def run_eval(env_steps: int, act, name: str) -> dict:
        states = []
        results = evaluate(env, lambda obs: fallback(states[-1], obs, act(obs)), races,
                           on_reset=lambda: states.append(RescueFallback.new_state()))
        for r in results:
            evaluations.writerow({"env_steps": env_steps, "policy": name, **r})
        eval_file.flush()
        return summarize(results)

    def evaluate_and_keep(env_steps: int) -> dict:
        nonlocal best_score
        summary = run_eval(env_steps, policy.act, "ibrl")
        policy.save(run_dir / "checkpoints" / f"steps_{env_steps:08d}.pth")
        score = (-summary["mean_rank"], summary["finish_rate"])  # Rank first (arena points)
        if best_score is None or score > best_score:
            best_score = score
            policy.save(run_dir / "pystk_actor.pth")
            tqdm.write(f"  {env_steps} steps: new best IBRL policy {summary}")
        return summary

    try:
        tqdm.write(f"Reference: the imitation policy alone ({args.init}) on {len(races)} balanced races")
        reference = run_eval(0, policy.il.act, "imitation")
        tqdm.write(f"  imitation policy: {reference}")
        history.writerow({"env_steps": 0, "races": 0, "eval_finish_rate": round(reference["finish_rate"], 3),
                          "eval_mean_rank": round(reference["mean_rank"], 3),
                          "eval_mean_steps_finished": reference["mean_steps_finished"] or ""})
        history_file.flush()

        n_races, race_steps, position, state = 0, 0, None, RescueFallback.new_state()
        obs, _ = env.reset(seed=ROLLOUT_SEED_OFFSET + args.seed * 1_000_000)
        window = {"finished": [], "ranks": [], "rl": 0, "acted": 0, "stats": []}
        updates, start = 0, time.time()
        progress = tqdm(range(1, args.steps + 1), desc="IBRL", unit="step", mininterval=5)
        for step in progress:
            if step == args.learning_starts + 1:
                # pi starts as mu (and its target copy too)
                bc_loss = init_actor_from_il(policy, replay, args.actor_bc_updates, args.batch_size, args.lr)
                actor_target.load_state_dict(policy.actor.state_dict())
                tqdm.write(f"  {step} steps: pi fitted to mu (MSE {bc_loss:.4f}); "
                           f"critic warm-up until {args.learning_starts + args.critic_warmup} steps")
            c, d, ct, dt = obs_tensors(obs)
            warming_up = step <= args.learning_starts + args.critic_warmup
            with torch.no_grad():
                if warming_up:  # mu drives (before learning, then during the critic warm-up)
                    action, logits = policy.il_action(ct, dt)
                    use_rl = torch.zeros(1, dtype=torch.bool)
                else:
                    rl = (policy.actor(ct, dt) + torch.randn(1, len(low)) * args.explore_noise).clamp(-1, 1)
                    action, logits, use_rl = policy.choose(ct, dt, rl)
                    window["acted"] += 1
                    window["rl"] += int(use_rl.item())
            env_action = {
                "continuous": denormalise(action, low, high)[0].numpy().astype(np.float32),
                "discrete": np.array([int(l.argmax(dim=1).item()) for l in logits], dtype=np.int64),
            }
            env_action = fallback(state, obs, env_action)
            next_obs, reward, terminated, truncated, info = env.step(env_action)
            race_steps += 1

            new_position = int(info.get("position", NUM_KARTS))
            gained = 0 if position is None else position - new_position
            position = new_position
            r = (float(reward) + args.overtake_bonus * gained) * args.reward_scale
            c2, d2, _, _ = obs_tensors(next_obs)
            # Only a real end stops the bootstrap (not the time limit)
            replay.add(c, d, action[0].numpy(), r, c2, d2, float(terminated))
            obs = next_obs
            if terminated or truncated:
                window["finished"].append(bool(terminated))
                window["ranks"].append(position)
                n_races += 1
                obs, _ = env.reset(seed=ROLLOUT_SEED_OFFSET + args.seed * 1_000_000 + n_races)
                race_steps, position, state = 0, None, RescueFallback.new_state()

            if step > args.learning_starts and step % args.train_every == 0:
                policy.train()
                for _ in range(int(args.train_every * args.utd)):
                    updates += 1
                    window["stats"].append(update(policy, actor_target, critic_target, actor_opt, critic_opt,
                                                  replay.sample(args.batch_size), args,
                                                  update_actor=not warming_up
                                                  and updates % args.policy_delay == 0,
                                                  update_targets=updates % args.policy_delay == 0))
                policy.eval()

            if step % args.log_every == 0 or step % args.eval_every == 0 or step == args.steps:
                stats = window["stats"]
                mean = lambda k: round(float(np.mean([s[k] for s in stats if k in s])), 4) \
                    if any(k in s for s in stats) else ""  # noqa: E731
                row = {
                    "env_steps": step, "races": len(window["ranks"]),
                    "train_finish_rate": round(float(np.mean(window["finished"])), 3) if window["ranks"] else "",
                    "train_mean_rank": round(float(np.mean(window["ranks"])), 3) if window["ranks"] else "",
                    "rl_share": round(window["rl"] / window["acted"], 3) if window["acted"] else "",
                    "critic_loss": mean("critic_loss"), "actor_loss": mean("actor_loss"),
                    "bc_mse": mean("bc_mse"), "q_mean": mean("q_mean"),
                }
                if step % args.eval_every == 0 or step == args.steps:
                    progress.set_postfix_str(f"evaluating {len(races)} races")
                    summary = evaluate_and_keep(step)
                    row.update({"eval_finish_rate": round(summary["finish_rate"], 3),
                                "eval_mean_rank": round(summary["mean_rank"], 3),
                                "eval_mean_steps_finished": summary["mean_steps_finished"] or ""})
                    # The evaluation used the env: new rollout race
                    n_races += 1
                    obs, _ = env.reset(seed=ROLLOUT_SEED_OFFSET + args.seed * 1_000_000 + n_races)
                    race_steps, position, state = 0, None, RescueFallback.new_state()
                row["seconds"] = round(time.time() - start, 1)
                history.writerow(row)
                history_file.flush()
                progress.set_postfix(rank=row["train_mean_rank"], rl_share=row["rl_share"],
                                     q=row["q_mean"], best_eval=-best_score[0] if best_score else "")
                window = {"finished": [], "ranks": [], "rl": 0, "acted": 0, "stats": []}
    finally:
        history_file.close()
        eval_file.close()
        env.close()
        # Also after Ctrl-C: the best IBRL policy so far goes next to pystk_actor.py
        if (run_dir / "pystk_actor.pth").exists():
            shutil.copy(run_dir / "pystk_actor.pth", MODULE_DIR / "pystk_actor.pth")
            print(f"Run saved to {run_dir}; best IBRL policy copied to {MODULE_DIR / 'pystk_actor.pth'}")


if __name__ == "__main__":
    main()
