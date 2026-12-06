"""Which observation does the game AI's reported action belong to?

``AgentSpec(use_ai=True)``: after each step, ``get_observation(ix, True)``
returns the kart's observation *and* ``action`` = ``get_kart_action(ix)``
("the current action", pystk_process.py), without saying from which state
the AI computed it. bc_ai_actor/learn.py assumes a one-step shift (the
action read after step t+1 belongs to the observation read after step t).

Test: the AI's steering is a function of what it sees. For every kart of
races driven by the AI, the observation read after step i is paired with the
action read after step i + k, for k in --shifts; for each k, a ridge
regression and a small MLP predict steer and acceleration from the
observation, trained on some races and scored (R^2) on the other races. The
right pairing is the one the observation predicts best.

Also printed: the lag-1 autocorrelation of the steering. If it is close to 1,
a one-step error in the pairing barely changes the labels (and cannot by
itself explain the BC results).

Run from the repository root (local only):

    uv run python scripts/check_ai_alignment.py --races 2 --tracks abyss    # smoke test
    uv run python scripts/check_ai_alignment.py                              # 12 races, ~4 x 1300 labels each

Outputs in results/ai_alignment/<timestamp>/: summary.json.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stk_common.envs import all_tracks, make_env, observation_transform, set_track  # noqa: E402
from stk_common.evaluation import write_json  # noqa: E402

ENV_NAME = "supertuxkart/flattened_multidiscrete-v0"
#: Race seeds, apart from the other uses (100_000+ ... 500_000+)
SEED_OFFSET = 600_000
TARGETS = ("steer", "acceleration")


def collect(races: int, tracks: list[str] | None, max_steps: int):
    """Per kart and race: observations [T+1] and AI actions [T+1], read together after each step."""
    env = make_env(ENV_NAME, "alignment", max_steps, use_ai=True)
    native = env.unwrapped
    transform = observation_transform(env)
    nvec = env.observation_space["discrete"].nvec
    sequences = []  # (race index, features [T+1, D], actions [T+1, 2])
    try:
        track_list = tracks or all_tracks(env)
        for r in range(races):
            track = track_list[r % len(track_list)]
            set_track(env, track)
            env.reset(seed=SEED_OFFSET + r)
            obs = {ix: [] for ix in range(native.num_kart)}
            act = {ix: [] for ix in range(native.num_kart)}
            done = {ix: False for ix in range(native.num_kart)}

            def read():
                for ix in range(native.num_kart):
                    if done[ix]:
                        continue
                    raw = native.get_observation(ix, True)
                    o = transform(raw)
                    obs[ix].append(features(o, nvec))
                    a = raw["action"]
                    act[ix].append([float(np.asarray(a[k]).item()) for k in TARGETS])
                    done[ix] = bool(native.world.karts[ix].has_finished_race)

            read()  # After the reset (warm-up)
            terminated = truncated = False
            steps = 0
            while not (terminated or truncated) and not all(done.values()):
                _, _, terminated, truncated, _ = env.step(np.zeros(7, dtype=np.int64))  # Ignored: AI drives
                steps += 1
                read()
            for ix in obs:
                sequences.append((r, np.array(obs[ix], np.float32), np.array(act[ix], np.float32)))
            print(f"race {r + 1}/{races} {track}: {steps} steps, "
                  f"{sum(len(a) for _, _, a in sequences[-native.num_kart:])} kart-steps", flush=True)
    finally:
        set_track(env, None)
        env.close()
    return sequences


def features(o: dict, nvec) -> np.ndarray:
    one_hot = [np.eye(int(n), dtype=np.float32)[min(int(v), int(n) - 1)] for v, n in zip(o["discrete"], nvec)]
    return np.concatenate([np.asarray(o["continuous"], np.float32), *one_hot])


def pairs(sequences, shift: int, races: set):
    """Observation read after step i with the action read after step i + shift."""
    xs, ys = [], []
    for r, x, y in sequences:
        if r not in races:
            continue
        n = len(x)
        i = np.arange(max(0, -shift), min(n, n - shift))
        xs.append(x[i])
        ys.append(y[i + shift])
    return np.concatenate(xs), np.concatenate(ys)


def r2(y, p):
    return 1.0 - ((y - p) ** 2).sum(axis=0) / ((y - y.mean(axis=0)) ** 2).sum(axis=0)


def ridge(xtr, ytr, xte, alpha=1.0):
    mean, std = xtr.mean(axis=0), xtr.std(axis=0) + 1e-6
    a, b = (xtr - mean) / std, (xte - mean) / std
    a = np.c_[a, np.ones(len(a))]
    b = np.c_[b, np.ones(len(b))]
    w = np.linalg.solve(a.T @ a + alpha * np.eye(a.shape[1]), a.T @ ytr)
    return b @ w


def mlp(xtr, ytr, xte, epochs=30, seed=0):
    torch.manual_seed(seed)
    mean, std = xtr.mean(axis=0), xtr.std(axis=0) + 1e-6
    a = torch.as_tensor((xtr - mean) / std)
    b = torch.as_tensor((xte - mean) / std)
    y = torch.as_tensor(ytr)
    net = nn.Sequential(nn.Linear(a.shape[1], 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                        nn.Linear(128, y.shape[1]))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    for _ in range(epochs):
        for ix in torch.randperm(len(a)).split(256):
            loss = ((net(a[ix]) - y[ix]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        return net(b).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--races", type=int, default=12)
    parser.add_argument("--tracks", nargs="+", help="Default: the arena's tracks, in turn")
    parser.add_argument("--shifts", type=int, nargs="+", default=[-1, 0, 1, 2])
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "ai_alignment")
    args = parser.parse_args()
    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True)

    sequences = collect(args.races, args.tracks, args.max_steps)
    all_races = sorted({r for r, _, _ in sequences})
    test = set(all_races[::4]) if len(all_races) >= 2 else set(all_races)  # 1 race in 4 held out
    train = set(all_races) - test or set(all_races)

    steer = np.concatenate([a[:, 0] for _, _, a in sequences])
    lagged = [(a[1:, 0], a[:-1, 0]) for _, _, a in sequences if len(a) > 1]
    autocorr = float(np.corrcoef(np.concatenate([x for x, _ in lagged]),
                                 np.concatenate([y for _, y in lagged]))[0, 1])
    print(f"\nsteer: mean {steer.mean():.3f}, std {steer.std():.3f}, "
          f"share at full lock {np.mean(np.abs(steer) > 0.99):.3f}, lag-1 autocorrelation {autocorr:.3f}")

    results = {}
    print(f"\nHeld-out R^2 (train races {sorted(train)}, test races {sorted(test)}); higher = better pairing")
    print(f"{'shift':>6}{'ridge steer':>13}{'ridge accel':>13}{'mlp steer':>11}{'mlp accel':>11}")
    for k in args.shifts:
        xtr, ytr = pairs(sequences, k, train)
        xte, yte = pairs(sequences, k, test)
        rr, mr = r2(yte, ridge(xtr, ytr, xte)), r2(yte, mlp(xtr, ytr, xte))
        results[k] = {"ridge_steer": float(rr[0]), "ridge_acceleration": float(rr[1]),
                      "mlp_steer": float(mr[0]), "mlp_acceleration": float(mr[1]),
                      "train_pairs": len(xtr), "test_pairs": len(xte)}
        print(f"{k:>6}{rr[0]:>13.3f}{rr[1]:>13.3f}{mr[0]:>11.3f}{mr[1]:>11.3f}", flush=True)

    best = max(results, key=lambda k: results[k]["mlp_steer"])
    print(f"\nBest steering prediction: shift {best} "
          f"(bc_ai_actor/learn.py uses shift 1: observation after step t, action read after step t+1)")
    write_json(run_dir / "summary.json", {
        "races": args.races, "tracks": args.tracks, "steer_lag1_autocorrelation": autocorr,
        "steer_share_full_lock": float(np.mean(np.abs(steer) > 0.99)), "by_shift": results, "best_shift": best,
    })
    print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()
