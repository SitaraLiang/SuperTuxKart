"""Cal-QL offline pretraining of the residual agent (Nakamoto et al. 2023), before online RLPD.

Why: online fine-tuning from v1 dipped (2.47 -> 3.16 at 25k) because the
critics, never trained on large corrections or extra presses, guessed high
values there and the actor jumped to them. Cal-QL trains the critics on the
offline data only, with a conservative penalty (CQL, Kumar et al. 2020) that
pushes Q down on actions absent from the data (here: any correction != 0,
any extra press) and up on the data's own actions, calibrated so that the
penalty never pushes Q below the data's Monte-Carlo return (which caused
CQL's own fine-tuning dip). The actor (SAC, as online) is trained at the same
time; it should stay at v1 (correction ~0), as the data has nothing better.

Then (WSRL, Zhou et al. 2024): rlpd_residual.learn --init-pretrained loads
actor, critics, targets and temperatures; its --actor-delay is the warm-up
(the frozen pretrained policy collects online data before the actor moves).

Per batch (offline data only, --batch-size), for each of the E critics:

    TD loss    : as learn.py (target = min over --num-min-qs random target critics)
    CQL term   : logsumexp over actions [Q(s, a_rand) - log u(a_rand),
                                         max(Q(s, a_pi(s)),  MC(s)) - log pi(a_pi(s)  | s),
                                         max(Q(s, a_pi(s')), MC(s)) - log pi(a_pi(s') | s')]
                 - Q(s, a_data)                         (--cql-samples of each kind)
    loss       = TD + --cql-alpha * CQL term            (summed over critics)

MC(s): discounted return-to-go of the offline race from s (reward + overtake
bonus, as online). Races are recovered from the stored order (next state of
row i == state of row i+1); a race cut by a time limit or by a skipped rescue
step gets a truncated (lower) return: the calibration is then weaker, never
wrong in the unsafe direction.

    PYTHONPATH=src uv run --no-sync python -u -m rlpd_residual.pretrain \\
        --offline results/rlpd_residual/offline/<run>/offline.npz --device cuda
    PYTHONPATH=src uv run python -m rlpd_residual.pretrain --offline ... --steps 200 --eval-tracks abyss   # smoke test

Output: results/rlpd_residual_calql/<timestamp>/pretrained.pt (for learn.py
--init-pretrained), pystk_actor.pth (the pretrained actor), history.csv,
evaluation.json (the pretrained actor on --eval races; it should be ~ v1).
"""

import argparse
import copy
import csv
import json
import math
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
from rlpd_hybrid.learn import CriticEnsemble

from .actors import MIN_STD, ResidualActor, combine, make_flattener, network_input
from .learn import _discrete_nvec, actor_update, combos
from .pystk_actor import create_state, env_name, player_name


class OfflineData:
    """The offline arrays on the device, with each row's Monte-Carlo return-to-go."""

    def __init__(self, path: Path, n_buttons: int, overtake_bonus: float, discount: float, device):
        data = np.load(path)
        c, c2 = data["c"].astype(np.float32), data["c2"].astype(np.float32)
        r = (data["reward"] + overtake_bonus * data["gained"]).astype(np.float32)
        terminated = data["terminated"].astype(np.float32)
        n = len(r)
        # Row i continues into row i+1 when its next state is row i+1's state (same race, no skipped step)
        continues = np.zeros(n, dtype=bool)
        continues[:-1] = np.all(np.isclose(c2[:-1], c[1:]), axis=1) & np.all(data["d2"][:-1] == data["d"][1:], axis=1)
        continues &= terminated == 0
        mc = np.zeros(n, np.float32)
        running = 0.0
        for i in range(n - 1, -1, -1):
            running = r[i] + (discount * running if continues[i] else 0.0)
            mc[i] = running
        self.size = n
        self.races_cut = int((~continues & (terminated == 0)).sum())
        a = data["a"].astype(np.float32)
        if a.shape[1] == 2 and n_buttons:  # The driver made no extra press
            a = np.concatenate([a, np.zeros((n, n_buttons), np.float32)], axis=1)
        to = lambda x, dtype=torch.float32: torch.as_tensor(x, dtype=dtype, device=device)  # noqa: E731
        self.c, self.d, self.a, self.r = to(c), to(data["d"], torch.long), to(a), to(r).unsqueeze(1)
        self.c2, self.d2, self.terminated = to(c2), to(data["d2"], torch.long), to(terminated).unsqueeze(1)
        self.mc = to(mc)
        self.device = device

    def sample(self, n: int):
        ix = torch.randint(0, self.size, (n,), device=self.device)
        return (self.c[ix], self.d[ix], self.a[ix], self.r[ix], self.c2[ix], self.d2[ix], self.terminated[ix],
                self.mc[ix])


def sample_actions(actor, c, d, n: int):
    """``n`` policy actions per state, flattened (batch * n, 2 + buttons), and their log-probabilities."""
    c, d = c.repeat_interleave(n, dim=0), d.repeat_interleave(n, dim=0)
    mean, std, logits = actor.dist(c, d)
    a, log_prob = actor.squash(mean, std)
    presses = torch.bernoulli(torch.sigmoid(logits))
    log_prob = log_prob + (presses * F.logsigmoid(logits) + (1 - presses) * F.logsigmoid(-logits)).sum(dim=1)
    return torch.cat([a, presses], dim=1), log_prob


def calql_critic_update(actor, critic, target, critic_opt, batch, n_buttons: int, args):
    c, d, a, r, c2, d2, terminated, mc = batch
    batch_size, n = len(r), args.cql_samples
    with torch.no_grad():
        # TD target, as learn.critic_update (no entropy in the target)
        mean2, std2, logits2 = actor.dist(c2, d2)
        a2, _ = actor.squash(mean2, std2)
        presses2 = torch.bernoulli(torch.sigmoid(logits2))
        idx = torch.randperm(critic.n, device=c.device)[: args.num_min_qs]
        q2 = target.q(target.encoder(c2, d2), torch.cat([a2, presses2], dim=1), idx).min(dim=0).values
        y = r.squeeze(1) + args.discount * (1 - terminated.squeeze(1)) * q2
        # Actions for the CQL term: uniform, policy at s, policy at s' (all evaluated at s)
        rand = torch.cat([torch.rand(batch_size * n, 2, device=c.device) * 2 - 1,
                          torch.bernoulli(torch.full((batch_size * n, n_buttons), 0.5, device=c.device))], dim=1)
        log_rand = (2 + n_buttons) * math.log(0.5)
        a_pi, log_pi = sample_actions(actor, c, d, n)
        a_next, log_next = sample_actions(actor, c2, d2, n)

    features = critic.encoder(c, d)
    q_data = critic.q(features, a)  # (E, B)
    td_loss = ((q_data - y.unsqueeze(0)) ** 2).mean(dim=1).sum()

    f_rep = features.repeat_interleave(n, dim=0)
    q_rand = critic.q(f_rep, rand).view(-1, batch_size, n)
    q_pi = critic.q(f_rep, a_pi).view(-1, batch_size, n)
    q_next = critic.q(f_rep, a_next).view(-1, batch_size, n)
    if args.calibrate:  # Cal-QL: the policy's Q is not pushed below the data's return
        bound = mc.view(1, batch_size, 1)
        q_pi, q_next = torch.maximum(q_pi, bound), torch.maximum(q_next, bound)
    cat = torch.cat([q_rand - log_rand,
                     q_pi - log_pi.view(1, batch_size, n),
                     q_next - log_next.view(1, batch_size, n)], dim=2)
    gap = torch.logsumexp(cat / args.cql_temperature, dim=2) * args.cql_temperature - q_data  # (E, B)
    cql_loss = args.cql_alpha * gap.mean(dim=1).sum()

    critic_opt.zero_grad()
    (td_loss + cql_loss).backward()
    critic_opt.step()
    with torch.no_grad():
        for p, tp in zip(critic.parameters(), target.parameters()):
            tp.mul_(1 - args.tau).add_(args.tau * p)
    return td_loss.item(), cql_loss.item(), q_data.mean().item(), gap.mean().item()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", type=Path, required=True, help="offline.npz from rlpd_residual.collect")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=100_000, help="Gradient steps (critics and actor)")
    parser.add_argument("--device", default="cpu")
    # Cal-QL / CQL
    parser.add_argument("--cql-alpha", type=float, default=5.0, help="Weight of the conservative term (CQL: 5)")
    parser.add_argument("--cql-samples", type=int, default=10, help="Actions of each kind per state (CQL: 10)")
    parser.add_argument("--cql-temperature", type=float, default=1.0)
    parser.add_argument("--no-calibrate", dest="calibrate", action="store_false", help="Plain CQL")
    # Same agent as learn.py (must match the online run)
    parser.add_argument("--scale", type=float, nargs=2, default=[0.3, 0.3])
    parser.add_argument("--buttons", nargs="*", default=["nitro", "fire"])
    parser.add_argument("--init-std", type=float, default=0.3)
    parser.add_argument("--min-std", type=float, default=1e-4)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--num-qs", type=int, default=10)
    parser.add_argument("--num-min-qs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--actor-lr", type=float, default=1e-4)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--init-temperature", type=float, default=0.01)
    parser.add_argument("--target-entropy", type=float, default=-1.0)
    parser.add_argument("--button-target-entropy", type=float, default=None)
    parser.add_argument("--correction-penalty", type=float, default=0.0, help="As learn.py (0: off)")
    parser.add_argument("--overtake-bonus", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--eval-tracks", nargs="+", help="Races of the final check (default: the 17 tracks)")
    parser.add_argument("--no-eval", dest="eval", action="store_false", help="Skip the final check races")
    parser.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "rlpd_residual_calql")
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    n_buttons = len(args.buttons)
    if args.button_target_entropy is None:
        args.button_target_entropy = 0.1 * n_buttons * math.log(2)
    table = combos(n_buttons, device)

    env = make_env(env_name, player_name, args.max_steps)
    nvec = [int(n) for n in _discrete_nvec(env)]
    data = OfflineData(args.offline.resolve(), n_buttons, args.overtake_bonus, args.discount, device)
    tqdm.write(f"{data.size} offline transitions; {data.races_cut} cut sequences (truncated MC returns); "
               f"MC return mean {data.mc.mean().item():.1f}")

    c_np = data.c.cpu().numpy()
    mean = torch.as_tensor(c_np.mean(axis=0))
    std = torch.as_tensor(c_np.std(axis=0)).clamp_min(MIN_STD)
    continuous_dim = data.c.shape[1]
    actor = ResidualActor(continuous_dim, nvec, args.scale, args.hidden, args.init_std, args.min_std, args.buttons)
    critic = CriticEnsemble(continuous_dim, nvec, 2 + n_buttons, args.num_qs, args.hidden)
    actor.encoder.set_statistics(mean, std)
    critic.encoder.set_statistics(mean, std)
    actor, critic = actor.to(device), critic.to(device)
    target = copy.deepcopy(critic)
    log_alpha = torch.tensor(np.log(args.init_temperature), dtype=torch.float32, device=device, requires_grad=True)
    log_alpha_b = torch.tensor(np.log(args.init_temperature), dtype=torch.float32, device=device,
                               requires_grad=True)
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.actor_lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.lr)
    alpha_opt = torch.optim.Adam([log_alpha, log_alpha_b], lr=args.lr)
    write_json(run_dir / "config.json", {**vars(args), "offline_transitions": data.size,
                                         "actor_config": actor.config, "torch": torch.__version__})

    history_file = (run_dir / "history.csv").open("w", newline="")
    history = csv.DictWriter(history_file, fieldnames=[
        "step", "td_loss", "cql_loss", "q_data", "cql_gap", "mc_return", "actor_loss", "entropy",
        "mean_abs_correction", "press_prob", "alpha", "seconds"])
    history.writeheader()
    start = time.time()
    window = {"critic": [], "actor": []}
    step = 0
    try:
        for step in tqdm(range(1, args.steps + 1), desc="Cal-QL pretraining", mininterval=10):
            batch = data.sample(args.batch_size)
            window["critic"].append(calql_critic_update(actor, critic, target, critic_opt, batch, n_buttons, args))
            window["actor"].append(actor_update(actor, critic, log_alpha, log_alpha_b, actor_opt, alpha_opt,
                                                batch[0], batch[1], table, args))
            if step % args.log_every == 0 or step == args.steps:
                m = lambda rows, i: round(float(np.mean([r[i] for r in rows])), 4)  # noqa: E731
                history.writerow({
                    "step": step, "td_loss": m(window["critic"], 0), "cql_loss": m(window["critic"], 1),
                    "q_data": m(window["critic"], 2), "cql_gap": m(window["critic"], 3),
                    "mc_return": round(batch[7].mean().item(), 3), "actor_loss": m(window["actor"], 0),
                    "entropy": m(window["actor"], 1), "mean_abs_correction": m(window["actor"], 2),
                    "press_prob": m(window["actor"], 4), "alpha": round(log_alpha.exp().item(), 5),
                    "seconds": round(time.time() - start, 1)})
                history_file.flush()
                window = {"critic": [], "actor": []}
    finally:
        history_file.close()
        torch.save({"actor_config": actor.config, "actor": actor.state_dict(), "critic": critic.state_dict(),
                    "target": target.state_dict(), "log_alpha": log_alpha.detach().cpu(),
                    "log_alpha_b": log_alpha_b.detach().cpu(), "num_qs": args.num_qs, "hidden": args.hidden,
                    "steps_done": step}, run_dir / "pretrained.pt")
        actor.cpu().save(run_dir / "pystk_actor.pth")
        print(f"Saved {run_dir / 'pretrained.pt'} (for rlpd_residual.learn --init-pretrained)")

    if args.eval:  # The pretrained actor on 17 races (start slots rotating): it should be about v1
        actor.eval()
        flatten = make_flattener(env.observation_space, env.action_space)
        races = eval_races(args.eval_tracks or all_tracks(env), 1, balanced=True)
        tracks = list(dict.fromkeys(r[0] for r in races))
        races = [r for r in races if r[2] == tracks.index(r[0]) % NUM_KARTS]
        drivers = []

        def act(o):
            raw = drivers[-1].choose_action(o)
            cc, dd = network_input(flatten(o), raw)
            r, presses = actor.residual(cc, dd)
            return combine(raw, r, args.scale, args.buttons, presses)

        results = evaluate(env, act, races, on_reset=lambda: drivers.append(create_state()))
        summary = summarize(results)
        write_json(run_dir / "evaluation.json", {"summary": summary, "races": results})
        print(f"Pretrained actor on {len(races)} races: {json.dumps(summary)}")
    env.close()


if __name__ == "__main__":
    main()
