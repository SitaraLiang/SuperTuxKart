"""How often does a policy use nitro, fire and drift, compared with what it has?

Drives a checkpoint (read only, rescue fallback on as on ML-Arena) against 3
AI karts on the test races and logs, per race, from the kart's raw state
(``get_observation(kart_ix, False)``: ``energy``, ``powerup_count``):

- nitro: steps pressing nitro / steps with nitro energy available
- fire: steps pressing fire / steps holding an item, items never used
- drift: steps pressing drift

Large "available but unused" counts mean a rule could add them.

Run from the repository root:

    uv run python scripts/measure_actions.py --tracks abyss --seeds 1     # smoke test
    uv run python scripts/measure_actions.py                              # DAgger baseline, 17 tracks x 1

Outputs in results/action_usage/<timestamp>/: races.csv, summary.json.
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dagger_baseline.actors import RescueFallback, make_dagger_actor  # noqa: E402
from dagger_baseline.pystk_actor import env_name, player_name  # noqa: E402
from stk_common import ROOT  # noqa: E402
from stk_common.envs import ACTION_KEYS, MAX_EPISODE_STEPS, NUM_KARTS, all_tracks, make_env, set_track  # noqa: E402
from stk_common.evaluation import TEST_SEED_OFFSET, eval_races, write_json  # noqa: E402

NITRO, FIRE, DRIFT = (ACTION_KEYS.index(k) for k in ("nitro", "fire", "drift"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "src" / "dagger_baseline" / "pystk_actor.pth")
    parser.add_argument("--tracks", nargs="+", help="Default: the 17 tracks of ML-Arena")
    parser.add_argument("--seeds", type=int, default=1, help="Races per track")
    parser.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "action_usage")
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    run_dir = (args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    run_dir.mkdir(parents=True)

    env = make_env(env_name, player_name, args.max_steps)
    native = env.unwrapped
    actor = make_dagger_actor(checkpoint.parent, env.observation_space, env.action_space,
                              rescue=True, checkpoint=checkpoint)
    races = eval_races(args.tracks or all_tracks(env), args.seeds, TEST_SEED_OFFSET)
    rows = []
    try:
        for track, seed in races:
            set_track(env, track)
            obs, _ = env.reset(seed=seed)
            state = RescueFallback.new_state()
            c = dict(steps=0, energy_steps=0, nitro=0, nitro_with_energy=0, item_steps=0, fire=0,
                     fire_with_item=0, items_received=0, drift=0)
            energy_sum, last_count = 0.0, 0
            terminated = truncated = False
            info = {}
            while not (terminated or truncated):
                raw = native.get_observation(native.kart_ix, False)
                energy = float(np.asarray(raw["energy"]).item())
                count = int(raw["powerup_count"])
                action = actor(state, obs)
                c["steps"] += 1
                energy_sum += energy
                c["energy_steps"] += energy > 0
                c["nitro"] += int(action[NITRO])
                c["nitro_with_energy"] += int(action[NITRO]) and energy > 0
                c["item_steps"] += count > 0
                c["fire"] += int(action[FIRE])
                c["fire_with_item"] += int(action[FIRE]) and count > 0
                c["items_received"] += max(count - last_count, 0)
                c["drift"] += int(action[DRIFT])
                last_count = count
                obs, _, terminated, truncated, info = env.step(action)
            rows.append({"track": track, "seed": seed, "finished": bool(terminated),
                         "rank": int(info.get("position", NUM_KARTS)), **c,
                         "mean_energy": round(energy_sum / max(c["steps"], 1), 3),
                         "final_energy": round(energy, 3), "rescues": state["rescues"]})
            r = rows[-1]
            print(f"{track:<22} rank {r['rank']}  nitro {r['nitro']}/{r['energy_steps']} steps with energy  "
                  f"fire {r['fire']} (items received {r['items_received']}, held {r['item_steps']} steps)  "
                  f"drift {r['drift']}", flush=True)
    finally:
        set_track(env, None)
        env.close()

    with (run_dir / "races.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    total = {k: int(sum(r[k] for r in rows)) for k in
             ("steps", "energy_steps", "nitro", "nitro_with_energy", "item_steps", "fire",
              "fire_with_item", "items_received", "drift")}
    summary = {
        "checkpoint": str(checkpoint), "races": len(rows), **total,
        "share_steps_with_energy": round(total["energy_steps"] / total["steps"], 3),
        "share_energy_steps_pressing_nitro": round(total["nitro_with_energy"] / max(total["energy_steps"], 1), 3),
        "share_item_steps_pressing_fire": round(total["fire_with_item"] / max(total["item_steps"], 1), 3),
        "mean_final_energy": round(float(np.mean([r["final_energy"] for r in rows])), 3),
        "mean_rank": round(float(np.mean([r["rank"] for r in rows])), 3),
    }
    write_json(run_dir / "summary.json", summary)
    print("\n" + "\n".join(f"{k}: {v}" for k, v in summary.items()))
    print(f"\nSaved to {run_dir}")


if __name__ == "__main__":
    main()
