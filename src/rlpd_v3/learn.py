"""Residual RLPD on driver v3 (per-track settings): learn a correction of its acceleration / steer.

Copy of rlpd_residual.learn with driver v3 as the base driver (pystk_actor.create_state).

Residual policy learning (Silver et al. 2018; Johannink et al. 2019): the
executed action is the driver's plus scale * r, r in [-1, 1]^2 from a SAC
actor whose mean starts at 0, plus learned extra presses of --buttons
(default nitro, fire: pressed if the driver OR the network presses; they
start at p ~ 0.7%), so step 0 IS the driver (rank about 2.4) and RL only has
to find improvements. Brake, drift, rescue are the driver's. As in
rlpd_hybrid (Hybrid SAC), the actor loss takes the exact expectation over the
2^n press combinations; the critic target samples them.

Learning: RLPD as rlpd_hybrid/learn.py (same critic ensemble with LayerNorm,
min over --num-min-qs random target critics, symmetric 50/50 sampling,
--utd critic updates then one actor + temperature update per env step), on
the 2-dimensional correction. Offline data: rlpd_v3.collect (driver v3 alone,
correction 0). The networks read the flattened observation + the driver's
action (6 values).

Defaults are those that kept the current rlpd_hybrid run stable (not the
paper's 1.0 temperature / 5000 random steps, which destroyed the warm start):
--utd 2, no entropy in the target, temperature 0.01, actor updates only after
--actor-delay env steps (critic warm-up), no random-action phase. The target
entropy is the paper's -|A|/2 = -1 (a tanh-Gaussian std of about 0.15).

    PYTHONPATH=src uv run python -m rlpd_v3.learn --offline results/rlpd_v3/offline/<run>/offline.npz \\
        --steps 300 --actor-delay 100 --eval-every 300 --eval-tracks abyss     # smoke test
    PYTHONPATH=src uv run python -m rlpd_v3.learn --offline results/rlpd_v3/offline/<run>/offline.npz
"""

import argparse
import copy
import csv
import shutil
import time
from datetime import datetime
from pathlib import Path

import math

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from stk_common import ROOT
from stk_common.envs import MAX_EPISODE_STEPS, NUM_KARTS, all_tracks, make_env
from stk_common.evaluation import eval_races, evaluate, summarize, write_json
from rlpd_hybrid.learn import Buffer, CriticEnsemble, mixed_batch

from .actors import MIN_STD, ResidualActor, combine, make_flattener, network_input
from .pystk_actor import create_state, env_name, player_name

MODULE_DIR = Path(__file__).resolve().parent
#: Race seeds of the online rollouts, apart from the other uses
ROLLOUT_SEED_OFFSET = 3_000_000


def combos(n: int, device) -> torch.Tensor:
    """(2^n, n) all press combinations."""
    return torch.tensor([[(i >> b) & 1 for b in range(n)] for i in range(2 ** n)], dtype=torch.float32,
                        device=device)


def combo_log_probs(logits: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
    """(batch, 2^n) log-probabilities of the press combinations (independent Bernoullis)."""
    on, off = F.logsigmoid(logits).unsqueeze(1), F.logsigmoid(-logits).unsqueeze(1)
    return (table * on + (1 - table) * off).sum(dim=-1)


def q_all_combos(critic, features, a_cont, table, idx=None):
    """(members, batch, 2^n): Q of the correction with each press combination."""
    batch, n = features.shape[0], len(table)
    f = features.repeat_interleave(n, dim=0)
    a = torch.cat([a_cont.repeat_interleave(n, dim=0), table.repeat(batch, 1)], dim=1)
    return critic.q(f, a, idx).view(-1, batch, n)


def mixed_batch_mc(online, offline, offline_mc: np.ndarray, batch_size: int):
    """RLPD's 50/50 batch plus each row's Cal-QL bound: the MC return-to-go for offline rows,
    -inf (no bound: plain CQL) for online rows."""
    n_online = batch_size // 2
    on = online.sample(n_online)
    ix = np.random.randint(0, offline.size, batch_size - n_online)
    f = lambda x: torch.as_tensor(x[ix], dtype=torch.float32)  # noqa: E731
    i = lambda x: torch.as_tensor(x[ix], dtype=torch.long)  # noqa: E731
    off = (f(offline.c), i(offline.d), f(offline.a), f(offline.r), f(offline.c2), i(offline.d2), f(offline.terminated))
    mc = torch.cat([torch.full((n_online,), float("-inf")), torch.as_tensor(offline_mc[ix])])
    return tuple(torch.cat(pair) for pair in zip(on, off)) + (mc,)


def to_device(batch, device):
    return tuple(x.to(device) for x in batch)


def critic_update(actor, critic, target, log_alpha, log_alpha_b, critic_opt, batch, args):
    c, d, a, r, c2, d2, terminated = batch
    with torch.no_grad():
        mean2, std2, logits2 = actor.dist(c2, d2)
        a2, log_prob2 = actor.squash(mean2, std2)
        presses2 = torch.bernoulli(torch.sigmoid(logits2))
        idx = torch.randperm(critic.n, device=c.device)[: args.num_min_qs]
        q2 = target.q(target.encoder(c2, d2), torch.cat([a2, presses2], dim=1), idx).min(dim=0).values
        if args.backup_entropy:
            log_presses2 = (presses2 * F.logsigmoid(logits2) + (1 - presses2) * F.logsigmoid(-logits2)).sum(1)
            q2 = q2 - log_alpha.exp() * log_prob2 - log_alpha_b.exp() * log_presses2
        y = r.squeeze(1) + args.discount * (1 - terminated.squeeze(1)) * q2
    q = critic.q(critic.encoder(c, d), a)
    loss = ((q - y.unsqueeze(0)) ** 2).mean(dim=1).sum()
    critic_opt.zero_grad()
    loss.backward()
    critic_opt.step()
    with torch.no_grad():
        for p, tp in zip(critic.parameters(), target.parameters()):
            tp.mul_(1 - args.tau).add_(args.tau * p)
    return loss.item(), q.mean().item()


def actor_update(actor, critic, log_alpha, log_alpha_b, actor_opt, alpha_opt, c, d, table, args):
    mean, std, logits = actor.dist(c, d)
    a, log_prob = actor.squash(mean, std)
    log_p = combo_log_probs(logits, table)
    p = log_p.exp()
    q = q_all_combos(critic, critic.encoder(c, d), a, table).mean(dim=0)  # Mean over the ensemble (RLPD)
    alpha, alpha_b = log_alpha.exp().detach(), log_alpha_b.exp().detach()
    loss = (alpha * log_prob + (p * (alpha_b * log_p - q)).sum(dim=1)).mean()
    if args.correction_penalty:
        # Cost of leaving the driver (as TD3+BC's BC term): squared mean correction + expected extra presses,
        # scaled by the mean |Q| so that the coefficient does not depend on the reward scale
        moved = torch.tanh(mean).pow(2).sum(dim=1) + torch.sigmoid(logits).sum(dim=1)
        q_scale = (p * q).sum(dim=1).abs().mean().detach().clamp_min(1e-6)
        loss = loss + args.correction_penalty * q_scale * moved.mean()
    actor_opt.zero_grad()
    loss.backward()
    actor_opt.step()
    entropy = -log_prob.detach()
    entropy_b = -(p * log_p).sum(dim=1).detach()
    alpha_loss = (log_alpha.exp() * (entropy - args.target_entropy).mean()
                  + log_alpha_b.exp() * (entropy_b - args.button_target_entropy).mean())
    alpha_opt.zero_grad()
    alpha_loss.backward()
    alpha_opt.step()
    return (loss.item(), entropy.mean().item(), a.detach().abs().mean().item(), entropy_b.mean().item(),
            torch.sigmoid(logits).detach().mean().item() if logits.shape[1] else 0.0)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", type=Path, required=True, help="offline.npz from rlpd_v3.collect")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--scale", type=float, nargs=2, default=[0.1, 0.1],
                        help="Largest correction of acceleration and of steer (env units)")
    parser.add_argument("--init-std", type=float, default=0.3, help="Initial pre-tanh std of the correction")
    parser.add_argument("--buttons", nargs="*", default=["nitro", "fire"],
                        help="Learned extra presses (among brake, drift, fire, nitro; none: only the correction)")
    parser.add_argument("--button-target-entropy", type=float, default=None,
                        help="Nats over the learned presses (default: 10%% of the max, n ln 2)")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, cuda:1, mps (networks and updates)")
    parser.add_argument("--utd", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-qs", type=int, default=10)
    parser.add_argument("--num-min-qs", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4, help="Critic and temperature learning rate")
    parser.add_argument("--actor-lr", type=float, default=None, help="Actor learning rate (default: --lr)")
    parser.add_argument("--correction-penalty", type=float, default=0.0,
                        help="Actor loss + this x mean|Q| x (squared mean correction + expected extra presses): "
                             "leaving the driver must pay (0: off; TD3+BC's 2.5 corresponds to 0.4)")
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--init-temperature", type=float, default=0.01)
    parser.add_argument("--target-entropy", type=float, default=-1.0, help="-|A|/2 (paper)")
    parser.add_argument("--backup-entropy", action="store_true", help="Entropy in the critic target (paper default)")
    parser.add_argument("--actor-delay", type=int, default=10_000, help="Env steps with critics only (warm-up)")
    parser.add_argument("--init-pretrained", type=Path,
                        help="pretrained.pt from rlpd_v3.pretrain (Cal-QL): start from its actor and critics")
    parser.add_argument("--cql-alpha", type=float, default=0.0,
                        help="Keep the Cal-QL loss online (Cal-QL paper fine-tuning) with this weight; "
                             "0: plain RLPD critic update (WSRL style). Use the pretraining's value (5)")
    parser.add_argument("--cql-samples", type=int, default=10)
    parser.add_argument("--cql-temperature", type=float, default=1.0)
    parser.add_argument("--min-std", type=float, default=1e-4)
    parser.add_argument("--overtake-bonus", type=float, default=1.0)
    parser.add_argument("--buffer", type=int, default=1_000_000)
    parser.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=25_000)
    parser.add_argument("--eval-tracks", nargs="+", help="Default: the 17 tracks of ML-Arena")
    parser.add_argument("--eval-slots", choices=["rotate", "all"], default="rotate",
                        help="rotate: 1 race per track (17), start slots rotating across tracks (noise about "
                             "+-0.25 on the mean rank); all: the 4 start slots per track (68, about +-0.12)")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "rlpd_v3")
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    (run_dir / "checkpoints").mkdir(parents=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    n_buttons = len(args.buttons)
    if args.button_target_entropy is None:
        args.button_target_entropy = 0.1 * n_buttons * math.log(2)
    table = combos(n_buttons, device)

    offline = Buffer.from_offline(args.offline.resolve(), args.overtake_bonus)
    if offline.a.shape[1] == 2 and n_buttons:  # The driver made no extra press: zeros
        offline.a = np.concatenate([offline.a, np.zeros((offline.capacity, n_buttons), np.float32)], axis=1)
    env = make_env(env_name, player_name, args.max_steps)
    flatten = make_flattener(env.observation_space, env.action_space)
    obs, _ = env.reset(seed=ROLLOUT_SEED_OFFSET + args.seed * 1_000_000)
    c, d = network_input(flatten(obs), create_state().choose_action(obs))
    if offline.c.shape[1] != len(c) or offline.d.shape[1] != len(d):
        raise ValueError(f"offline data {offline.c.shape[1]}/{offline.d.shape[1]} != network input {len(c)}/{len(d)}")
    nvec = [int(n) for n in _discrete_nvec(env)]

    mean = torch.as_tensor(offline.c[: offline.size].mean(axis=0))
    std = torch.as_tensor(offline.c[: offline.size].std(axis=0)).clamp_min(MIN_STD)
    actor = ResidualActor(len(c), nvec, args.scale, args.hidden, args.init_std, args.min_std, args.buttons)
    critic = CriticEnsemble(len(c), nvec, 2 + n_buttons, args.num_qs, args.hidden)
    actor.encoder.set_statistics(mean, std)
    critic.encoder.set_statistics(mean, std)
    actor, critic = actor.to(device), critic.to(device)
    target = copy.deepcopy(critic)
    log_alpha = torch.tensor(np.log(args.init_temperature), dtype=torch.float32, device=device, requires_grad=True)
    log_alpha_b = torch.tensor(np.log(args.init_temperature), dtype=torch.float32, device=device,
                               requires_grad=True)
    if args.init_pretrained:  # Cal-QL pretraining (rlpd_v3.pretrain): actor, critics, targets, temperatures
        checkpoint = torch.load(args.init_pretrained, map_location=device, weights_only=True)
        for key in ("scale", "buttons", "continuous_dim", "hidden"):
            if checkpoint["actor_config"][key] != actor.config[key]:
                raise ValueError(f"--init-pretrained {key} {checkpoint['actor_config'][key]} != this run's "
                                 f"{actor.config[key]} (use the same --scale / --buttons / --hidden)")
        if checkpoint["num_qs"] != args.num_qs:
            raise ValueError(f"--init-pretrained has {checkpoint['num_qs']} critics, this run --num-qs {args.num_qs}")
        actor.load_state_dict(checkpoint["actor"])
        critic.load_state_dict(checkpoint["critic"])
        target.load_state_dict(checkpoint["target"])
        with torch.no_grad():
            log_alpha.copy_(checkpoint["log_alpha"])
            log_alpha_b.copy_(checkpoint["log_alpha_b"])
        tqdm.write(f"Loaded the Cal-QL pretrained agent {args.init_pretrained}")
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.actor_lr or args.lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.lr)
    alpha_opt = torch.optim.Adam([log_alpha, log_alpha_b], lr=args.lr)
    online = Buffer(args.buffer, len(c), len(d), 2 + n_buttons)
    offline_mc = None
    if args.cql_alpha > 0:  # Cal-QL online: offline rows bounded by their MC return-to-go (as in pretrain.py)
        from .pretrain import OfflineData, calql_critic_update
        args.calibrate = True
        offline_mc = OfflineData(args.offline.resolve(), n_buttons, args.overtake_bonus, args.discount,
                                 "cpu").mc.numpy()

    races = eval_races(args.eval_tracks or all_tracks(env), 1, balanced=True)
    if args.eval_slots == "rotate":  # 1 race per track, start slot 0, 1, 2, 3, 0, ... across tracks
        tracks = list(dict.fromkeys(r[0] for r in races))
        races = [r for r in races if r[2] == tracks.index(r[0]) % NUM_KARTS]
    write_json(run_dir / "config.json", {**vars(args), "env_name": env_name, "num_karts": NUM_KARTS,
                                         "offline_transitions": offline.size, "eval_races": len(races),
                                         "actor_config": actor.config, "torch": torch.__version__})
    history_file = (run_dir / "history.csv").open("w", newline="")
    history = csv.DictWriter(history_file, fieldnames=[
        "env_steps", "races", "train_finish_rate", "train_mean_rank", "critic_loss", "q_mean", "actor_loss",
        "entropy", "mean_abs_correction", "press_entropy", "press_prob", "alpha", "alpha_buttons",
        "eval_finish_rate", "eval_mean_rank", "eval_mean_steps_finished",
        "seconds",
    ])
    history.writeheader()
    eval_file = (run_dir / "evaluations.csv").open("w", newline="")
    evaluations = csv.DictWriter(eval_file, fieldnames=[
        "env_steps", "track", "seed", "slot", "finished", "rank", "steps", "distance", "return"])
    evaluations.writeheader()
    best_score = None

    def evaluate_and_keep(env_steps: int) -> dict:
        nonlocal best_score
        actor.eval()
        drivers = []

        def act(o):
            raw = drivers[-1].choose_action(o)
            cc, dd = network_input(flatten(o), raw)
            r, presses = actor.residual(cc, dd)
            return combine(raw, r, args.scale, args.buttons, presses)

        results = evaluate(env, act, races, on_reset=lambda: drivers.append(create_state()))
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

    def new_race(n):
        o, _ = env.reset(seed=ROLLOUT_SEED_OFFSET + args.seed * 1_000_000 + n)
        drv = create_state()
        rw = drv.choose_action(o)
        return drv, rw, *network_input(flatten(o), rw)

    try:
        reference = evaluate_and_keep(0)
        tqdm.write(f"Step 0 ({'Cal-QL pretrained actor' if args.init_pretrained else '= driver v3, correction 0'}): {reference}")
        history.writerow({"env_steps": 0, **eval_row(reference)})
        history_file.flush()

        n_races, position = 0, None
        driver, raw, c, d = new_race(0)
        window = {"finished": [], "ranks": [], "critic": [], "actor": []}
        start = time.time()
        progress = tqdm(range(1, args.steps + 1), desc="Residual RLPD", unit="step", mininterval=5)
        for step in progress:
            residual, presses = actor.residual(c, d, deterministic=False)
            action = combine(raw, residual, args.scale, args.buttons, presses)
            obs, reward, terminated, truncated, info = env.step(action)
            new_position = int(info.get("position", NUM_KARTS))
            gained = 0 if position is None else position - new_position
            position = new_position
            next_raw = driver.choose_action(obs)  # Once per observation (the driver keeps counters)
            c2, d2 = network_input(flatten(obs), next_raw)
            if not action["rescue"]:
                online.add(c, d, np.concatenate([residual, presses]), float(reward) + args.overtake_bonus * gained, c2, d2, float(terminated))
            raw, c, d = next_raw, c2, d2
            if terminated or truncated:
                window["finished"].append(bool(terminated))
                window["ranks"].append(position)
                n_races += 1
                position = None
                driver, raw, c, d = new_race(n_races)

            if online.size >= args.batch_size // 2:
                for _ in range(args.utd):
                    if offline_mc is not None:
                        batch = to_device(mixed_batch_mc(online, offline, offline_mc, args.batch_size), device)
                        td, _, q_data, _ = calql_critic_update(actor, critic, target, critic_opt, batch,
                                                               n_buttons, args)
                        window["critic"].append((td, q_data))
                    else:
                        batch = to_device(mixed_batch(online, offline, args.batch_size), device)
                        window["critic"].append(critic_update(actor, critic, target, log_alpha, log_alpha_b,
                                                              critic_opt, batch, args))
                if step > args.actor_delay:
                    window["actor"].append(actor_update(actor, critic, log_alpha, log_alpha_b, actor_opt, alpha_opt,
                                                        batch[0], batch[1], table, args))

            if step % args.log_every == 0 or step % args.eval_every == 0 or step == args.steps:
                mean_of = lambda rows, i: round(float(np.mean([r[i] for r in rows])), 4) if rows else ""  # noqa: E731
                row = {
                    "env_steps": step, "races": len(window["ranks"]),
                    "train_finish_rate": round(float(np.mean(window["finished"])), 3) if window["ranks"] else "",
                    "train_mean_rank": round(float(np.mean(window["ranks"])), 3) if window["ranks"] else "",
                    "critic_loss": mean_of(window["critic"], 0), "q_mean": mean_of(window["critic"], 1),
                    "actor_loss": mean_of(window["actor"], 0), "entropy": mean_of(window["actor"], 1),
                    "mean_abs_correction": mean_of(window["actor"], 2), "press_entropy": mean_of(window["actor"], 3),
                    "press_prob": mean_of(window["actor"], 4), "alpha": round(log_alpha.exp().item(), 5),
                    "alpha_buttons": round(log_alpha_b.exp().item(), 5),
                }
                if step % args.eval_every == 0 or step == args.steps:
                    progress.set_postfix_str(f"evaluating {len(races)} races")
                    row.update(eval_row(evaluate_and_keep(step)))
                    n_races += 1  # The evaluation used the env: new rollout race
                    position = None
                    driver, raw, c, d = new_race(n_races)
                row["seconds"] = round(time.time() - start, 1)
                history.writerow(row)
                history_file.flush()
                progress.set_postfix(rank=row["train_mean_rank"], q=row["q_mean"],
                                     best_eval=-best_score[0] if best_score else "")
                window = {"finished": [], "ranks": [], "critic": [], "actor": []}
    finally:
        history_file.close()
        eval_file.close()
        env.close()
        if (run_dir / "pystk_actor.pth").exists():  # Also after Ctrl-C
            shutil.copy(run_dir / "pystk_actor.pth", MODULE_DIR / "pystk_actor.pth")
            print(f"Run saved to {run_dir}; best actor copied to {MODULE_DIR / 'pystk_actor.pth'}")


def _discrete_nvec(env):
    """nvec of the flattened observation's discrete part (the flattener's space)."""
    from pystk2_gymnasium.stk_wrappers import ConstantSizedObservations, PolarObservations
    from pystk2_gymnasium.wrappers import FlattenerWrapper
    import gymnasium as gym

    class _Spaces(gym.Env):
        def __init__(self):
            self.observation_space, self.action_space = env.observation_space, env.action_space

    return FlattenerWrapper(PolarObservations(ConstantSizedObservations(_Spaces()))).observation_space["discrete"].nvec


if __name__ == "__main__":
    main()
