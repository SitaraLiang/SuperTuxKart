"""RLPD (Ball, Smith, Kostrikov, Levine 2023) with a hybrid SAC agent.

Algorithm as the paper / official repository (github.com/ikostrikov/rlpd,
configs/rlpd_config.py, README D4RL locomotion command), and as
dAgger-RLPD-STK ``rlpd.py``:

- symmetric sampling: each mini-batch is half online (the agent's own
  driving), half offline (src/rlpd_hybrid/collect.py, the new drivers);
- an ensemble of E = 10 critics with LayerNorm; target = min over Z = 2
  target critics drawn at random (REDQ-style), soft updates tau = 0.005;
- UTD G = 20 critic updates per env step, then one actor and temperature
  update (on the last mini-batch); the actor maximises the MEAN of the
  ensemble;
- SAC entropy: learned temperature (init 1.0), target entropy -|A|/2,
  entropy in the critic target (backup_entropy True for locomotion);
- before --start-training (5000) env steps, uniform random actions and no
  update.

Hyperparameters (paper / repo): lr 3e-4 (actor, critic, temperature),
discount 0.99, hidden (256, 256), batch 256 (128 online + 128 offline).

Adaptations to this task (not in the paper):

- Hybrid action (Hybrid SAC, Delalleau et al. 2019): (acceleration, steer)
  tanh-Gaussian + 4 Bernoulli buttons (brake, drift, fire, nitro). The critic
  takes Q(s, a_cont, buttons). With only 2^4 = 16 button combinations, the
  actor loss takes the exact expectation over them (no REINFORCE); the critic
  target samples a' and buttons' from the policy, as the paper samples a'.
  Separate temperatures: continuous (target -2/2 = -1, paper rule) and
  buttons (--button-target-entropy, our choice: the paper has no discrete part).
- Rescue is a rule (RescueFallback), not learned; rescue steps are not stored.
- Warm start (asked for; the paper starts from scratch): the actor is first
  fitted to the offline data by maximum likelihood (--bc-steps); optionally
  the critics train alone for --actor-delay env steps first, so that the
  actor does not follow untrained critics and unlearn the warm start.
- Reward: env reward + --overtake-bonus per position gained (racing against
  3 opponents, not a lap alone).
- Evaluation: the balanced arena races (17 tracks x 4 start slots),
  deterministic actor + rescue rule; the best (mean rank first) is kept and
  copied next to pystk_actor.py.

Run from the repository root (local only):

    PYTHONPATH=src uv run python -m rlpd_hybrid.learn --offline results/rlpd_hybrid/offline/<run>/offline.npz \\
        --steps 300 --start-training 100 --bc-steps 50 --eval-every 300 --eval-tracks abyss   # smoke test
    PYTHONPATH=src uv run python -m rlpd_hybrid.learn --offline results/rlpd_hybrid/offline/<run>/offline.npz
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
from torch import Tensor, nn
from torch.distributions import Normal
from tqdm.auto import tqdm

from stk_common import ROOT
from stk_common.envs import MAX_EPISODE_STEPS, NUM_KARTS, all_tracks, make_env
from stk_common.evaluation import eval_races, evaluate, summarize, write_json

from .actors import MIN_STD, N_BUTTONS, RESCUE_INDEX, HybridSACActor, ObservationEncoder, RescueFallback, \
    denormalise
from .pystk_actor import env_name, player_name

MODULE_DIR = Path(__file__).resolve().parent
#: Race seeds of the online rollouts, apart from the other uses (100_000+ ... 900_000+)
ROLLOUT_SEED_OFFSET = 1_000_000
#: The 16 button combinations (brake, drift, fire, nitro)
COMBOS = torch.tensor([[(i >> b) & 1 for b in range(N_BUTTONS)] for i in range(2 ** N_BUTTONS)],
                      dtype=torch.float32)


# --- Data ------------------------------------------------------------------

class Buffer:
    """(c, d, a, r, c2, d2, terminated) arrays; a = [a_norm (2), buttons (4)]. FIFO when full."""

    def __init__(self, capacity, continuous_dim, discrete_dim, action_dim):
        self.capacity, self.size, self.ptr = capacity, 0, 0
        self.c = np.zeros((capacity, continuous_dim), np.float32)
        self.d = np.zeros((capacity, discrete_dim), np.int16)
        self.a = np.zeros((capacity, action_dim), np.float32)
        self.r = np.zeros((capacity, 1), np.float32)
        self.c2 = np.zeros((capacity, continuous_dim), np.float32)
        self.d2 = np.zeros((capacity, discrete_dim), np.int16)
        self.terminated = np.zeros((capacity, 1), np.float32)

    @classmethod
    def from_offline(cls, path: Path, overtake_bonus: float) -> "Buffer":
        data = np.load(path)
        buffer = cls(len(data["a"]), data["c"].shape[1], data["d"].shape[1], data["a"].shape[1])
        buffer.c[:], buffer.d[:], buffer.a[:] = data["c"], data["d"], data["a"]
        buffer.r[:, 0] = data["reward"] + overtake_bonus * data["gained"]
        buffer.c2[:], buffer.d2[:], buffer.terminated[:, 0] = data["c2"], data["d2"], data["terminated"]
        buffer.size = len(data["a"])
        return buffer

    def add(self, c, d, a, r, c2, d2, terminated):
        i = self.ptr
        self.c[i], self.d[i], self.a[i], self.r[i] = c, d, a, r
        self.c2[i], self.d2[i], self.terminated[i] = c2, d2, terminated
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n):
        ix = np.random.randint(0, self.size, n)
        f = lambda x: torch.as_tensor(x[ix], dtype=torch.float32)  # noqa: E731
        i = lambda x: torch.as_tensor(x[ix], dtype=torch.long)  # noqa: E731
        return f(self.c), i(self.d), f(self.a), f(self.r), f(self.c2), i(self.d2), f(self.terminated)


def mixed_batch(online: Buffer, offline: Buffer, batch_size: int):
    """Symmetric sampling: half online, half offline (RLPD)."""
    n_online = batch_size // 2
    return tuple(torch.cat(pair) for pair in zip(online.sample(n_online), offline.sample(batch_size - n_online)))


# --- Critic ensemble (LayerNorm, as dAgger-RLPD-STK models.py Critic, batched over the ensemble) ---

class EnsembleLinear(nn.Module):
    """E independent linear layers applied in one batched matmul; ``idx`` selects members."""

    def __init__(self, n: int, in_dim: int, out_dim: int):
        super().__init__()
        bound = 1 / math.sqrt(in_dim)  # nn.Linear's default initialisation
        self.weight = nn.Parameter(torch.empty(n, in_dim, out_dim).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(n, 1, out_dim).uniform_(-bound, bound))

    def forward(self, x: Tensor, idx: Tensor | None = None) -> Tensor:
        w, b = (self.weight, self.bias) if idx is None else (self.weight[idx], self.bias[idx])
        return torch.baddbmm(b, x, w)


class EnsembleNorm(nn.Module):
    """LayerNorm with its own gain / bias per ensemble member."""

    def __init__(self, n: int, dim: int):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(n, 1, dim))
        self.bias = nn.Parameter(torch.zeros(n, 1, dim))

    def forward(self, x: Tensor, idx: Tensor | None = None) -> Tensor:
        g, b = (self.gain, self.bias) if idx is None else (self.gain[idx], self.bias[idx])
        return F.layer_norm(x, x.shape[-1:]) * g + b


class CriticEnsemble(nn.Module):
    """E critics Q(s, a_cont, buttons): Linear, LayerNorm, ReLU, Linear, LayerNorm, ReLU, Linear."""

    def __init__(self, continuous_dim, discrete_nvec, action_dim, n=10, hidden=256):
        super().__init__()
        self.n = n
        self.encoder = ObservationEncoder(continuous_dim, discrete_nvec)
        in_dim = self.encoder.output_dim + action_dim
        self.l1, self.n1 = EnsembleLinear(n, in_dim, hidden), EnsembleNorm(n, hidden)
        self.l2, self.n2 = EnsembleLinear(n, hidden, hidden), EnsembleNorm(n, hidden)
        self.l3 = EnsembleLinear(n, hidden, 1)

    def q(self, features: Tensor, action: Tensor, idx: Tensor | None = None) -> Tensor:
        """(members, batch) Q-values from encoded observations and actions."""
        m = self.n if idx is None else len(idx)
        x = torch.cat([features, action], dim=1).unsqueeze(0).expand(m, -1, -1)
        h = F.relu(self.n1(self.l1(x, idx), idx))
        h = F.relu(self.n2(self.l2(h, idx), idx))
        return self.l3(h, idx).squeeze(-1)

    def q_combos(self, features: Tensor, a_cont: Tensor, idx: Tensor | None = None) -> Tensor:
        """(members, batch, 16): Q for the continuous action with each button combination."""
        batch = features.shape[0]
        f = features.repeat_interleave(len(COMBOS), dim=0)
        a = torch.cat([a_cont.repeat_interleave(len(COMBOS), dim=0), COMBOS.repeat(batch, 1)], dim=1)
        return self.q(f, a, idx).view(-1, batch, len(COMBOS))


# --- Policy distribution helpers ------------------------------------------

def sample_policy(actor: HybridSACActor, c: Tensor, d: Tensor):
    """Reparameterised a_cont, log pi(a_cont), button logits."""
    mean, std, logits = actor.dist(c, d)
    a, log_prob = actor.squash(mean, std)
    return a, log_prob, logits


def combo_log_probs(logits: Tensor) -> Tensor:
    """(batch, 16) log-probabilities of the button combinations (independent Bernoullis)."""
    on, off = F.logsigmoid(logits).unsqueeze(1), F.logsigmoid(-logits).unsqueeze(1)
    return (COMBOS * on + (1 - COMBOS) * off).sum(dim=-1)


class Temperatures(nn.Module):
    def __init__(self, init: float):
        super().__init__()
        self.log_cont = nn.Parameter(torch.tensor(math.log(init)))
        self.log_buttons = nn.Parameter(torch.tensor(math.log(init)))


# --- Updates ---------------------------------------------------------------

def critic_update(actor, critic, target, temps, critic_opt, batch, args):
    c, d, a, r, c2, d2, terminated = batch
    with torch.no_grad():
        a2, log_prob2, logits2 = sample_policy(actor, c2, d2)
        buttons2 = torch.bernoulli(torch.sigmoid(logits2))
        idx = torch.randperm(critic.n)[: args.num_min_qs]
        q2 = target.q(target.encoder(c2, d2), torch.cat([a2, buttons2], dim=1), idx).min(dim=0).values
        if args.backup_entropy:
            log_buttons2 = (buttons2 * F.logsigmoid(logits2) + (1 - buttons2) * F.logsigmoid(-logits2)).sum(1)
            q2 = q2 - temps.log_cont.exp() * log_prob2 - temps.log_buttons.exp() * log_buttons2
        y = r.squeeze(1) + args.discount * (1 - terminated.squeeze(1)) * q2
    q = critic.q(critic.encoder(c, d), a)
    loss = ((q - y.unsqueeze(0)) ** 2).mean(dim=1).sum()  # Sum of the critics' MSE
    critic_opt.zero_grad()
    loss.backward()
    critic_opt.step()
    with torch.no_grad():
        for p, tp in zip(critic.parameters(), target.parameters()):
            tp.mul_(1 - args.tau).add_(args.tau * p)
    return loss.item(), q.mean().item()


def actor_update(actor, critic, temps, actor_opt, temp_opt, c, d, args):
    a, log_prob, logits = sample_policy(actor, c, d)
    log_p = combo_log_probs(logits)
    p = log_p.exp()
    q = critic.q_combos(critic.encoder(c, d), a).mean(dim=0)  # Mean over the ensemble (RLPD)
    alpha_c, alpha_b = temps.log_cont.exp().detach(), temps.log_buttons.exp().detach()
    loss = (alpha_c * log_prob + (p * (alpha_b * log_p - q)).sum(dim=1)).mean()
    actor_opt.zero_grad()
    loss.backward()
    actor_opt.step()

    entropy_c = -log_prob.detach()
    entropy_b = -(p * log_p).sum(dim=1).detach()
    temp_loss = (temps.log_cont.exp() * (entropy_c - args.target_entropy).mean()
                 + temps.log_buttons.exp() * (entropy_b - args.button_target_entropy).mean())
    temp_opt.zero_grad()
    temp_loss.backward()
    temp_opt.step()
    return loss.item(), entropy_c.mean().item(), entropy_b.mean().item()


def warm_start(actor, offline: Buffer, steps: int, batch_size: int, lr: float) -> float:
    """Maximum likelihood of the teachers' actions: pre-tanh Gaussian NLL + button BCE."""
    optimizer = torch.optim.Adam(actor.parameters(), lr=lr)
    loss = torch.zeros(())
    for _ in tqdm(range(steps), desc="Warm start (BC)", mininterval=5):
        c, d, a, *_ = offline.sample(batch_size)
        mean, std, logits = actor.dist(c, d)
        u = torch.atanh(a[:, :2].clamp(-0.999, 0.999))
        loss = (-Normal(mean, std).log_prob(u).sum(dim=1).mean()
                + F.binary_cross_entropy_with_logits(logits, a[:, 2:], reduction="sum") / len(a))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


# --- Main ------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", type=Path, required=True, help="offline.npz from rlpd_hybrid.collect")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=250_000, help="Env steps (paper, locomotion: 250k)")
    # Paper / official repository (configs/rlpd_config.py, README locomotion command)
    parser.add_argument("--start-training", type=int, default=0, help="Random actions, no update, before")
    parser.add_argument("--utd", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-qs", type=int, default=10)
    parser.add_argument("--num-min-qs", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4, help="Actor, critic and temperature")
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--init-temperature", type=float, default=1.0)
    parser.add_argument("--target-entropy", type=float, default=-1.0, help="-|A|/2 for the 2 continuous actions")
    parser.add_argument("--no-backup-entropy", dest="backup_entropy", action="store_false")
    # Adaptations (see the docstring)
    parser.add_argument("--no-drift", dest="drift", action="store_false",
                        help="Never use drift (default: RLPD learns whether to drift; a fixed drift rule made the "
                             "DAgger baseline worse, results/dagger_eval/20261205-165952)")
    parser.add_argument("--button-target-entropy", type=float, default=None,
                        help="Nats over the learned buttons (default: 20%% of the max, 3 ln 2 without drift); our choice")
    parser.add_argument("--bc-steps", type=int, default=20_000, help="Warm start updates (0: from scratch)")
    parser.add_argument("--actor-delay", type=int, default=0,
                        help="Env steps during which only the critics train and the warm-started actor drives "
                             "unchanged (critic warm-up, as WSRL, Zhou et al. 2024; 0: the paper)")
    parser.add_argument("--min-std", type=float, default=1e-4, help="As dAgger-RLPD-STK SquashedGaussianActor")
    parser.add_argument("--overtake-bonus", type=float, default=1.0, help="Reward per position gained")
    parser.add_argument("--buffer", type=int, default=1_000_000, help="Online buffer size")
    parser.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=25_000)
    parser.add_argument("--eval-tracks", nargs="+", help="Default: the 17 tracks of ML-Arena")
    parser.add_argument("--threads", type=int, default=0, help="torch threads (0: torch's default)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "rlpd_hybrid")
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    (run_dir / "checkpoints").mkdir(parents=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)

    offline = Buffer.from_offline(args.offline.resolve(), args.overtake_bonus)
    env = make_env(env_name, player_name, args.max_steps)
    space = env.action_space["continuous"]
    low, high = torch.as_tensor(space.low, dtype=torch.float32), torch.as_tensor(space.high, dtype=torch.float32)
    continuous_dim = env.observation_space["continuous"].shape[0]
    nvec = [int(n) for n in env.observation_space["discrete"].nvec]
    if offline.c.shape[1] != continuous_dim or offline.d.shape[1] != len(nvec):
        raise ValueError("offline data does not match the env's observation")
    action_dim = 2 + N_BUTTONS
    if args.button_target_entropy is None:  # 20% of the maximum over the learned buttons
        args.button_target_entropy = 0.2 * (N_BUTTONS - (0 if args.drift else 1)) * math.log(2)

    # Normalisation from the offline data (as dAgger-RLPD-STK run_rlpd), saved inside the networks
    mean = torch.as_tensor(offline.c[: offline.size].mean(axis=0))
    std = torch.as_tensor(offline.c[: offline.size].std(axis=0)).clamp_min(MIN_STD)
    actor = HybridSACActor(continuous_dim, nvec, low.tolist(), high.tolist(), args.hidden, args.min_std, args.drift)
    critic = CriticEnsemble(continuous_dim, nvec, action_dim, args.num_qs, args.hidden)
    actor.encoder.set_statistics(mean, std)
    critic.encoder.set_statistics(mean, std)
    target = copy.deepcopy(critic)
    temps = Temperatures(args.init_temperature)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.lr)
    temp_opt = torch.optim.Adam(temps.parameters(), lr=args.lr)
    online = Buffer(args.buffer, continuous_dim, len(nvec), action_dim)

    races = eval_races(args.eval_tracks or all_tracks(env), 1, balanced=True)
    write_json(run_dir / "config.json", {**vars(args), "env_name": env_name, "num_karts": NUM_KARTS,
                                         "offline_transitions": offline.size, "eval_races": len(races),
                                         "actor_config": actor.config, "torch": torch.__version__})
    history_file = (run_dir / "history.csv").open("w", newline="")
    history = csv.DictWriter(history_file, fieldnames=[
        "env_steps", "races", "train_finish_rate", "train_mean_rank", "critic_loss", "q_mean", "actor_loss",
        "entropy_cont", "entropy_buttons", "alpha_cont", "alpha_buttons", "eval_finish_rate", "eval_mean_rank",
        "eval_mean_steps_finished", "seconds",
    ])
    history.writeheader()
    eval_file = (run_dir / "evaluations.csv").open("w", newline="")
    evaluations = csv.DictWriter(eval_file, fieldnames=[
        "env_steps", "track", "seed", "slot", "finished", "rank", "steps", "distance", "return"])
    evaluations.writeheader()

    fallback = RescueFallback()
    best_score = None

    def evaluate_and_keep(env_steps: int) -> dict:
        nonlocal best_score
        actor.eval()
        states = []
        results = evaluate(env, lambda obs: fallback(states[-1], obs, actor.act(obs)[0]), races,
                           on_reset=lambda: states.append(RescueFallback.new_state()))
        for r in results:
            evaluations.writerow({"env_steps": env_steps, **r})
        eval_file.flush()
        summary = summarize(results)
        actor.save(run_dir / "checkpoints" / f"steps_{env_steps:08d}.pth")
        score = (-summary["mean_rank"], summary["finish_rate"])
        if best_score is None or score > best_score:
            best_score = score
            actor.save(run_dir / "pystk_actor.pth")
            tqdm.write(f"  {env_steps} steps: new best {summary}")
        actor.train()
        return summary

    def eval_row(summary):
        return {"eval_finish_rate": round(summary["finish_rate"], 3), "eval_mean_rank": round(summary["mean_rank"], 3),
                "eval_mean_steps_finished": summary["mean_steps_finished"] or ""}

    try:
        if args.bc_steps:
            bc_loss = warm_start(actor, offline, args.bc_steps, args.batch_size, args.lr)
            tqdm.write(f"Warm start: {args.bc_steps} updates, final loss {bc_loss:.3f}")
        reference = evaluate_and_keep(0)
        tqdm.write(f"Step 0 (warm-started actor): {reference}")
        history.writerow({"env_steps": 0, **eval_row(reference)})
        history_file.flush()

        n_races, position, state = 0, None, RescueFallback.new_state()
        obs, _ = env.reset(seed=ROLLOUT_SEED_OFFSET + args.seed * 1_000_000)
        window = {"finished": [], "ranks": [], "critic": [], "actor": []}
        start = time.time()
        progress = tqdm(range(1, args.steps + 1), desc="RLPD", unit="step", mininterval=5)
        for step in progress:
            if step <= args.start_training:  # Uniform random actions (paper), rescue excluded
                a_store = np.concatenate([np.random.uniform(-1, 1, 2), np.random.randint(0, 2, N_BUTTONS) * actor.button_mask.numpy()])
                a_store = a_store.astype(np.float32)
                action = {"continuous": denormalise(torch.as_tensor(a_store[:2]), low, high).numpy(),
                          "discrete": np.array([*a_store[2:].astype(np.int64), 0], dtype=np.int64)}
            else:
                action, a_store = actor.act(obs, deterministic=False)
            action = fallback(state, obs, action)
            next_obs, reward, terminated, truncated, info = env.step(action)
            new_position = int(info.get("position", NUM_KARTS))
            gained = 0 if position is None else position - new_position
            position = new_position
            if not action["discrete"][RESCUE_INDEX]:  # Rescue steps are not stored (rule, not the network)
                online.add(obs["continuous"], obs["discrete"], a_store, float(reward) + args.overtake_bonus * gained,
                           next_obs["continuous"], next_obs["discrete"], float(terminated))
            obs = next_obs
            if terminated or truncated:
                window["finished"].append(bool(terminated))
                window["ranks"].append(position)
                n_races += 1
                obs, _ = env.reset(seed=ROLLOUT_SEED_OFFSET + args.seed * 1_000_000 + n_races)
                position, state = None, RescueFallback.new_state()

            if step > args.start_training and online.size >= args.batch_size // 2:
                for _ in range(args.utd):
                    batch = mixed_batch(online, offline, args.batch_size)
                    window["critic"].append(critic_update(actor, critic, target, temps, critic_opt, batch, args))
                if step > args.actor_delay:  # Before: critics only, the warm-started actor drives unchanged
                    window["actor"].append(actor_update(actor, critic, temps, actor_opt, temp_opt,
                                                        batch[0], batch[1], args))

            if step % args.log_every == 0 or step % args.eval_every == 0 or step == args.steps:
                mean_of = lambda rows, i: round(float(np.mean([r[i] for r in rows])), 4) if rows else ""  # noqa: E731
                row = {
                    "env_steps": step, "races": len(window["ranks"]),
                    "train_finish_rate": round(float(np.mean(window["finished"])), 3) if window["ranks"] else "",
                    "train_mean_rank": round(float(np.mean(window["ranks"])), 3) if window["ranks"] else "",
                    "critic_loss": mean_of(window["critic"], 0), "q_mean": mean_of(window["critic"], 1),
                    "actor_loss": mean_of(window["actor"], 0), "entropy_cont": mean_of(window["actor"], 1),
                    "entropy_buttons": mean_of(window["actor"], 2),
                    "alpha_cont": round(temps.log_cont.exp().item(), 4),
                    "alpha_buttons": round(temps.log_buttons.exp().item(), 4),
                }
                if step % args.eval_every == 0 or step == args.steps:
                    progress.set_postfix_str(f"evaluating {len(races)} races")
                    row.update(eval_row(evaluate_and_keep(step)))
                    n_races += 1  # The evaluation used the env: new rollout race
                    obs, _ = env.reset(seed=ROLLOUT_SEED_OFFSET + args.seed * 1_000_000 + n_races)
                    position, state = None, RescueFallback.new_state()
                row["seconds"] = round(time.time() - start, 1)
                history.writerow(row)
                history_file.flush()
                progress.set_postfix(rank=row["train_mean_rank"], q=row["q_mean"], alpha=row["alpha_cont"],
                                     best_eval=-best_score[0] if best_score else "")
                window = {"finished": [], "ranks": [], "critic": [], "actor": []}
    finally:
        history_file.close()
        eval_file.close()
        env.close()
        if (run_dir / "pystk_actor.pth").exists():  # Also after Ctrl-C
            shutil.copy(run_dir / "pystk_actor.pth", MODULE_DIR / "pystk_actor.pth")
            print(f"Run saved to {run_dir}; best actor copied to {MODULE_DIR / 'pystk_actor.pth'}")


if __name__ == "__main__":
    main()
