"""Watch one race in a game window: a policy or the team 4 expert driving.

Same race for every driver (track + seed, 3 game-AI karts), so you can
compare where each one leaves the track. Prints the step, position and
distance every 100 steps, and each rescue, to locate the moments to watch.

    uv run python scripts/render_race.py --driver dagger --track black_forest
    uv run python scripts/render_race.py --driver team4  --track black_forest
    uv run python scripts/render_race.py --driver hybrid --track black_forest --checkpoint results/dagger_hybrid/20261205-171505/pystk_actor.pth
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from stk_common import DEFAULT_COURSE_SRC  # noqa: E402
from stk_common.envs import MAX_EPISODE_STEPS, make_env, set_track  # noqa: E402
from stk_common.evaluation import TEST_SEED_OFFSET  # noqa: E402

DISCRETE_ENV = "supertuxkart/flattened_multidiscrete-v0"
HYBRID_ENV = "supertuxkart/flattened-v0"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--driver", choices=["dagger", "hybrid", "team4"], default="dagger")
    parser.add_argument("--checkpoint", type=Path, help="Default: the actor folder's pystk_actor.pth")
    parser.add_argument("--track", default="black_forest")
    parser.add_argument("--seed", type=int, default=TEST_SEED_OFFSET)
    parser.add_argument("--no-rescue", action="store_true", help="Without the rescue fallback")
    parser.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    rescue = not args.no_rescue

    env = make_env(HYBRID_ENV if args.driver == "hybrid" else DISCRETE_ENV, args.driver,
                   args.max_steps, render_mode="human")
    native = env.unwrapped
    state = None
    if args.driver == "dagger":
        from dagger_baseline.actors import RescueFallback, make_dagger_actor
        actor = make_dagger_actor(ROOT / "src" / "dagger_baseline", env.observation_space, env.action_space,
                                  rescue=rescue, checkpoint=checkpoint)
        state = RescueFallback.new_state() if rescue else None
    elif args.driver == "hybrid":
        from dagger_hybrid.actors import RescueFallback, make_hybrid_actor
        actor = make_hybrid_actor(ROOT / "src" / "dagger_hybrid", env.observation_space, env.action_space,
                                  rescue=rescue, checkpoint=checkpoint)
        state = RescueFallback.new_state() if rescue else None
    else:
        from stk_common.experts import Expert, load_expert_class, use_course_agents
        use_course_agents(DEFAULT_COURSE_SRC)  # Changes the working directory (team 2 needs it)
        expert = Expert(env, load_expert_class(4))

    try:
        set_track(env, args.track)
        obs, _ = env.reset(seed=args.seed)
        if args.driver == "team4":
            expert.reset()
        print(f"{args.driver} on {args.track} (seed {args.seed}), start slot {native.kart_ix} "
              f"(0 = front of the grid)")
        rescues = 0
        terminated = truncated = False
        steps, info = 0, {}
        while not (terminated or truncated):
            action = expert() if args.driver == "team4" else actor(state, obs)
            if state is not None and state["rescues"] > rescues:
                rescues = state["rescues"]
                print(f"  step {steps}: rescue")
            obs, _, terminated, truncated, info = env.step(action)
            steps += 1
            if steps % 100 == 0:
                raw = native.get_observation(native.kart_ix, False)
                print(f"  step {steps}: position {info.get('position')}, "
                      f"distance {float(np.asarray(raw['distance_down_track']).item()):.0f} m", flush=True)
        print(f"finished {bool(terminated)}, position {info.get('position')}, steps {steps}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
