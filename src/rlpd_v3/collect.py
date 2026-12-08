"""Offline dataset for residual RLPD on driver v3: driver v3 alone (correction 0) on all 17 tracks.

Copy of rlpd_residual.collect; the base driver (pystk_actor.create_state) is
driver v3, which recognises the track and loads its settings from
per_track_params.json (merged CEM / CMA-ES table, results/per_track_compare/20261208-203056). The networks read the flattened observation plus the
driver's action, so both are stored for each state and next state.

Stored: c = flattened continuous observation + driver features (6), d,
a = correction (0, 0), env reward, positions gained, c2 / d2 (next state, with
the driver's action there), terminated. Rescue steps are not stored.

    PYTHONPATH=src uv run python -m rlpd_v3.collect --transitions 2000 --workers 1   # smoke test
    PYTHONPATH=src uv run python -m rlpd_v3.collect                                 # 200k transitions

Exploration (--explore-frac > 0): in that fraction of the races, corrections
r ~ N(0, --explore-std) clipped to [-1, 1], held for --hold steps (so their
effect shows in the return), and extra presses of --buttons with probability
--press-prob per step. Then a = (r0, r1, presses...) with the actor's scale
(--scale, must match pretrain/learn); pure driver races store r = 0 and no press.
"""

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from tqdm.auto import tqdm

from stk_common import ROOT
from stk_common.envs import MAX_EPISODE_STEPS, NUM_KARTS, all_tracks, make_env, set_track
from stk_common.evaluation import write_json

from .actors import combine, make_flattener, network_input
from .pystk_actor import create_state, env_name

#: Race seeds, apart from the other uses (100_000+ ... 1_000_000+)
COLLECT_SEED_OFFSET = 2_000_000


def collect_worker(worker: int, n_workers: int, n_transitions: int, max_steps: int, explore=None):
    """explore: None (pure driver) or dict(frac, std, hold, press_prob, scale, buttons)."""
    rng = np.random.default_rng(COLLECT_SEED_OFFSET + worker)
    buttons = tuple(explore["buttons"]) if explore else ()
    scale = tuple(explore["scale"]) if explore else (0.0, 0.0)
    env = make_env(env_name, "rlpd-residual-collect", max_steps)
    flatten = make_flattener(env.observation_space, env.action_space)
    tracks = sorted(all_tracks(env))
    rows = {k: [] for k in ("c", "d", "a", "reward", "gained", "c2", "d2", "terminated", "track")}
    races = []
    k = worker
    zero = np.zeros(2 + len(buttons), np.float32)
    try:
        with tqdm(total=n_transitions, desc=f"worker {worker}", position=worker, unit="step") as progress:
            while len(rows["a"]) < n_transitions:
                track = tracks[k % len(tracks)]
                set_track(env, track)
                obs, _ = env.reset(seed=COLLECT_SEED_OFFSET + k)
                driver = create_state()
                raw = driver.choose_action(obs)
                c, d = network_input(flatten(obs), raw)
                terminated = truncated = False
                position, steps, rescues = None, 0, 0
                exploring = explore is not None and rng.random() < explore["frac"]
                r = np.zeros(2, np.float32)
                while not (terminated or truncated):
                    if exploring:
                        if steps % explore["hold"] == 0:
                            r = np.clip(rng.normal(0, explore["std"], 2), -1, 1).astype(np.float32)
                        presses = (rng.random(len(buttons)) < explore["press_prob"]).astype(np.float32)
                        a = np.concatenate([r, presses]).astype(np.float32)
                    else:
                        a = zero
                    action = combine(raw, a[:2], scale, buttons, a[2:])
                    obs, reward, terminated, truncated, info = env.step(action)
                    steps += 1
                    new_position = int(info.get("position", NUM_KARTS))
                    gained = 0 if position is None else position - new_position
                    position = new_position
                    next_raw = driver.choose_action(obs)  # Once per observation (the driver keeps counters)
                    c2, d2 = network_input(flatten(obs), next_raw)
                    if action["rescue"]:
                        rescues += 1
                    elif len(rows["a"]) < n_transitions:
                        for key, value in (("c", c), ("d", d.astype(np.int16)), ("a", a), ("reward", float(reward)),
                                           ("gained", gained), ("c2", c2), ("d2", d2.astype(np.int16)),
                                           ("terminated", float(terminated)), ("track", track)):
                            rows[key].append(value)
                        progress.update()
                    raw, c, d = next_raw, c2, d2
                races.append({"track": track, "seed": COLLECT_SEED_OFFSET + k, "finished": bool(terminated),
                              "rank": position, "steps": steps, "rescues": rescues, "explore": bool(exploring)})
                k += n_workers
    finally:
        env.close()
    return {key: np.stack(v) if key in ("c", "d", "a", "c2", "d2") else np.asarray(v)
            for key, v in rows.items()}, races


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--transitions", type=int, default=200_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "rlpd_v3" / "offline")
    parser.add_argument("--explore-frac", type=float, default=0.0, help="Fraction of races with exploration")
    parser.add_argument("--explore-std", type=float, default=0.5, help="Std of the correction r (before scale)")
    parser.add_argument("--hold", type=int, default=10, help="Steps each sampled correction is held")
    parser.add_argument("--press-prob", type=float, default=0.05, help="Per-step probability of each extra press")
    parser.add_argument("--scale", type=float, nargs=2, default=[0.1, 0.1], help="Must match pretrain/learn")
    parser.add_argument("--buttons", nargs="*", default=["nitro", "fire"], help="Must match pretrain/learn")
    args = parser.parse_args()
    explore = None if args.explore_frac <= 0 else {
        "frac": args.explore_frac, "std": args.explore_std, "hold": args.hold,
        "press_prob": args.press_prob, "scale": args.scale, "buttons": args.buttons}
    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True)

    per_worker = -(-args.transitions // args.workers)
    jobs = [(w, args.workers, per_worker, args.max_steps, explore) for w in range(args.workers)]
    if args.workers == 1:
        results = [collect_worker(*jobs[0])]
    else:
        # Not multiprocessing.Pool: its workers are daemonic, and pystk starts its own child process
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(collect_worker, *zip(*jobs)))

    data = {key: np.concatenate([r[0][key] for r in results]) for key in results[0][0]}
    races = [race for r in results for race in r[1]]
    np.savez_compressed(run_dir / "offline.npz", **data)
    write_json(run_dir / "meta.json", {**vars(args), "transitions": int(len(data["a"])), "races": len(races),
                                       "finish_rate": float(np.mean([r["finished"] for r in races])),
                                       "mean_rank": float(np.mean([r["rank"] for r in races])),
                                       "race_list": races})
    print(f"{len(data['a'])} transitions from {len(races)} races "
          f"(finish {np.mean([r['finished'] for r in races]):.2f}, rank {np.mean([r['rank'] for r in races]):.2f}) "
          f"saved to {run_dir / 'offline.npz'}")


if __name__ == "__main__":
    main()
