"""team4new: the course's team 4 expert, with speed control before turns.

Team 4 (agents/team4, course repository) drives at full throttle almost
everywhere and never brakes: ``speed.py`` returns
``clip(2.5 / sqrt(1 + k), 0, 1), False`` with ``k`` the curvature of path
nodes 1-4 (utils/track_utils.compute_curvature: mean change of direction x10),
so the throttle drops below 1 only for k > 5.25 (a 90 degree turn over those
nodes gives k ~ 7.9 -> throttle 0.84). It enters turns at full speed and,
too fast to make them, goes straight off the track (replays of the arena).

Change 1 (this file): a target speed from the sharpest turn *ahead* (path
nodes 1 .. LOOKAHEAD_NODES, sliding windows of 4 nodes), and

- speed above target + BRAKE_MARGIN: no throttle, brake;
- speed above target: no throttle (coast);
- otherwise team 4's own throttle.

Everything else (pure-pursuit steering, items, banana / opponent dodging,
rescue) is team 4's, unchanged. The parameters are class attributes, to test
variants (scripts/evaluate_expert.py).

Needs the course's ``agents`` package importable (stk_common.experts.use_course_agents).
"""

import numpy as np
from agents.team4.agent4 import Agent4
from utils.track_utils import compute_curvature


class TurnSpeedController:
    """Team 4's SpeedController, with a target speed from the turns ahead."""

    #: Path nodes ahead in which turns are looked for
    LOOKAHEAD_NODES = 9
    #: Nodes per curvature window (as team 4: points[1:5])
    WINDOW = 4
    #: Target speed (m/s, norm of the kart's velocity) on a straight, and its
    #: decrease with the curvature: V_STRAIGHT / sqrt(1 + CURVE_FACTOR * k)
    V_STRAIGHT = 30.0
    CURVE_FACTOR = 0.5
    V_MIN = 8.0
    #: Brake only when this much above the target (m/s), and above BRAKE_MIN_SPEED
    BRAKE_MARGIN = 3.0
    BRAKE_MIN_SPEED = 6.0

    def __init__(self, team4_controller):
        self.team4 = team4_controller  # Team 4's throttle, used below the target speed
        self.last = {}

    def reset(self):
        self.team4.reset()

    def curvature_ahead(self, points) -> float:
        nodes = list(points[1 : self.LOOKAHEAD_NODES + 1])
        if len(nodes) < self.WINDOW:
            return 0.0
        return max(abs(float(compute_curvature(nodes[i : i + self.WINDOW])))
                   for i in range(len(nodes) - self.WINDOW + 1))

    def target_speed(self, k: float) -> float:
        return max(self.V_MIN, self.V_STRAIGHT / np.sqrt(1.0 + self.CURVE_FACTOR * k))

    def manage_speed(self, obs: dict) -> tuple[float, bool]:
        acceleration, brake = self.team4.manage_speed(obs)
        speed = float(np.linalg.norm(np.asarray(obs["velocity"], dtype=np.float32)))
        k = self.curvature_ahead(obs.get("paths_start", []))
        target = self.target_speed(k)
        if speed > target + self.BRAKE_MARGIN and speed > self.BRAKE_MIN_SPEED:
            acceleration, brake = 0.0, True
        elif speed > target:
            acceleration, brake = 0.0, False
        self.last = {"speed": speed, "curvature_ahead": k, "target": target, "brake": brake}
        return acceleration, brake


class Agent4New(Agent4):
    """Team 4 with TurnSpeedController in every module that sets the throttle."""

    def __init__(self, env, path_lookahead=2):
        super().__init__(env, path_lookahead)
        self.name = "team4new"
        pilot = self.expert_pilot
        pilot.speedcontroller = TurnSpeedController(pilot.speedcontroller)
        # The dodging modules set the throttle with their own controller
        self.expert_banana_dodge.speedController = TurnSpeedController(self.expert_banana_dodge.speedController)
        self.expert_esquive_adv.speedController = TurnSpeedController(self.expert_esquive_adv.speedController)
