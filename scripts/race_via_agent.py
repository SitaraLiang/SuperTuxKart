"""Full races through the ML-Arena pipeline: agent.py on supertuxkart/multi-full-v0.

check_submission.py only times a few steps; this drives whole races exactly
as the platform calls the submission (agent.py -> wrapper adapter -> actor),
against 3 game-AI karts, with max_paths=20 as on the arena, and reports
finish / position / steps, to compare with scripts/evaluate_dagger.py
(which uses our own flattened env).

    uv run python scripts/race_via_agent.py src/dagger_baseline --tracks hacienda abyss --seeds 1
"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from check_submission import copy_files, load_agent  # noqa: E402
from stk_common.envs import EXCLUDED_TRACKS, MAX_PATHS, NUM_KARTS  # noqa: E402
from stk_common.evaluation import TEST_SEED_OFFSET  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tracks", nargs="+", default=["hacienda", "black_forest", "abyss"])
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=1500)
    args = parser.parse_args()

    import gymnasium as gym
    from pystk2_gymnasium import AgentSpec

    with tempfile.TemporaryDirectory() as tmp:
        upload_dir = Path(tmp)
        copy_files(args.folder.resolve(), upload_dir)
        module = load_agent(upload_dir)
        for track in args.tracks:
            assert track not in EXCLUDED_TRACKS
            for s in range(args.seeds):
                agent = module.Agent()
                info = agent.setup({"protocol": module.PROTOCOL, "env_id": module.ENV_ID,
                                    "pystk2_gymnasium_version": "0.10.0"})
                env = gym.make(module.ENV_ID, agents=[AgentSpec(name=info["player_name"])],
                               num_kart=NUM_KARTS, track=track, max_paths=MAX_PATHS)
                try:
                    obs, _ = env.reset(seed=TEST_SEED_OFFSET + s)
                    steps, terminated, truncated, inf = 0, False, False, {}
                    while not (terminated or truncated) and steps < args.max_steps:
                        action = agent.act(obs["0"])
                        obs, _, terminated, truncated, inf = env.step({"0": action})
                        steps += 1
                    kart = env.unwrapped.world.karts[env.unwrapped.kart_indices[0]]
                    print(f"{track:<14} seed {TEST_SEED_OFFSET + s}: finished {kart.has_finished_race}, "
                          f"position {kart.position}, steps {steps}, "
                          f"distance {kart.distance_down_track:.0f}", flush=True)
                finally:
                    env.close()


if __name__ == "__main__":
    main()
