"""Hybrid DAgger policy: continuous acceleration / steer, discrete buttons.

This file is uploaded to ML-Arena: only torch and numpy.

Environment ``supertuxkart/flattened-v0``: the observation is the same as in
``flattened_multidiscrete-v0`` (92 continuous values, discrete part); the
action is a dict:

- ``continuous``: [acceleration in [0, 1], steer in [-1, 1]] (exact values,
  instead of 5 / 7 choices);
- ``discrete``: [brake, drift, fire, nitro, rescue], each 0 / 1.

Same body as the DAgger baseline (dagger_baseline/actors.py), with a
regression head for the continuous part and one classification head per
button.

Continuous head (config ``squash``):

- ``"clip"`` (default): a plain linear output, trained on the raw value and
  clipped to its bounds only when acting. Full lock (steer = +-1) is then an
  ordinary target.
- ``"sigmoid"``: low + (high - low) * sigmoid(x), as the first hybrid run
  (results/dagger_hybrid/20261205-171505): +-1 needs an infinite input and the
  gradient vanishes there. Kept so that checkpoints saved without ``squash``
  load and act as they were trained.
"""

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

#: Below this std, a feature is (nearly) constant: it is only centred
MIN_STD = 1e-3


class ObservationEncoder(nn.Module):
    """Standardised continuous part + one-hot discrete part, as one vector."""

    def __init__(self, continuous_dim: int, discrete_nvec):
        super().__init__()
        self.register_buffer("mean", torch.zeros(continuous_dim))
        self.register_buffer("std", torch.ones(continuous_dim))
        self.register_buffer("nvec", torch.as_tensor(discrete_nvec, dtype=torch.long))
        offsets = np.concatenate(([0], np.cumsum(discrete_nvec)[:-1]))
        self.register_buffer("offsets", torch.as_tensor(offsets, dtype=torch.long))
        self.output_dim = continuous_dim + int(np.sum(discrete_nvec))

    def set_statistics(self, mean, std):
        """Fixed normalisation, computed once on expert data (stk_common.normalization)."""
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.std.copy_(torch.clamp(torch.as_tensor(std, dtype=torch.float32), min=MIN_STD))

    def forward(self, continuous: Tensor, discrete: Tensor) -> Tensor:
        x = (continuous - self.mean) / self.std
        one_hot = torch.zeros(discrete.shape[0], self.output_dim - x.shape[1], device=x.device)
        index = torch.clamp(discrete.long(), min=0) + self.offsets
        index = torch.minimum(index, self.offsets + self.nvec - 1)
        one_hot.scatter_(1, index, 1.0)
        return torch.cat([x, one_hot], dim=1)


class HybridPolicy(nn.Module):
    """Shared MLP body; continuous head in [low, high]; one head per button."""

    def __init__(self, continuous_dim, discrete_nvec, action_low, action_high, button_nvec, hidden=256,
                 squash="clip"):
        super().__init__()
        if squash not in ("clip", "sigmoid"):
            raise ValueError(f"unknown squash {squash!r}")
        self.squash = squash
        self.config = {
            "kind": "hybrid",
            "continuous_dim": int(continuous_dim),
            "discrete_nvec": [int(n) for n in discrete_nvec],
            "action_low": [float(x) for x in action_low],
            "action_high": [float(x) for x in action_high],
            "button_nvec": [int(n) for n in button_nvec],
            "hidden": int(hidden),
            "squash": squash,
        }
        self.encoder = ObservationEncoder(continuous_dim, discrete_nvec)
        self.body = nn.Sequential(
            nn.Linear(self.encoder.output_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.register_buffer("low", torch.as_tensor(action_low, dtype=torch.float32))
        self.register_buffer("high", torch.as_tensor(action_high, dtype=torch.float32))
        self.continuous_head = nn.Linear(hidden, len(action_low))
        self.button_heads = nn.ModuleList(nn.Linear(hidden, int(n)) for n in button_nvec)

    def forward(self, continuous: Tensor, discrete: Tensor):
        """(continuous actions (batch, 2), list of button logits).

        With ``squash="clip"`` the continuous actions are unbounded here (the
        training target is the raw value); ``act`` clips them.
        """
        h = self.body(self.encoder(continuous, discrete))
        out = self.continuous_head(h)
        if self.squash == "sigmoid":
            out = self.low + (self.high - self.low) * torch.sigmoid(out)
        return out, [head(h) for head in self.button_heads]

    @torch.no_grad()
    def act(self, obs: dict) -> dict:
        """Deterministic action for one flattened observation."""
        continuous = torch.as_tensor(np.asarray(obs["continuous"], dtype=np.float32)).unsqueeze(0)
        discrete = torch.as_tensor(np.asarray(obs["discrete"], dtype=np.int64)).unsqueeze(0)
        actions, logits = self(continuous, discrete)
        actions = torch.minimum(torch.maximum(actions, self.low), self.high)
        return {
            "continuous": actions[0].numpy().astype(np.float32),
            "discrete": np.array([int(l.argmax(dim=1).item()) for l in logits], dtype=np.int64),
        }

    # --- Checkpoint (pystk_actor.pth) ---

    def save(self, path: Path):
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path: Path) -> "HybridPolicy":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = {k: v for k, v in checkpoint["config"].items() if k != "kind"}
        config.setdefault("squash", "sigmoid")  # Saved before the option existed
        policy = cls(**config)
        policy.load_state_dict(checkpoint["state_dict"])
        policy.eval()
        return policy


class RescueFallback:
    """Press rescue when the kart makes no progress (as dagger_baseline/actors.py).

    Stuck: over the last ``window`` steps, ``distance_down_track`` moved less
    than ``min_progress`` metres, past the first ``min_distance`` metres; then
    rescue for one step and no new rescue for ``cooldown`` steps.
    """

    #: Index of distance_down_track in the 92 continuous values (same
    #: observation as flattened_multidiscrete-v0)
    DISTANCE_INDEX = 6
    #: Index of rescue in the discrete part of the action (brake, drift,
    #: fire, nitro, rescue)
    RESCUE_INDEX = 4

    def __init__(self, window=40, min_progress=0.5, cooldown=60, min_distance=5.0):
        self.window = window
        self.min_progress = min_progress
        self.cooldown = cooldown
        self.min_distance = min_distance

    @staticmethod
    def new_state() -> dict:
        return {"distances": [], "cooldown": 0, "rescues": 0}

    def __call__(self, state: dict, obs: dict, action: dict) -> dict:
        distance = float(np.asarray(obs["continuous"])[self.DISTANCE_INDEX])
        distances = state["distances"]
        distances.append(distance)
        if len(distances) > self.window:
            del distances[0]
        if state["cooldown"] > 0:
            state["cooldown"] -= 1
            return action
        stuck = (
            len(distances) == self.window
            and distance > self.min_distance
            and max(distances) - min(distances) < self.min_progress
        )
        if stuck:
            buttons = action["discrete"].copy()
            buttons[self.RESCUE_INDEX] = 1
            action = {"continuous": action["continuous"], "discrete": buttons}
            state["cooldown"] = self.cooldown
            state["rescues"] += 1
            distances.clear()
        return action


class SafetyRules:
    """Keep the kart on the road (arena replay: it left the road on
    black_forest and never came back). Two rules on top of the policy, both
    off unless enabled in pystk_actor.py:

    - ``offroad``: the kart's lateral distance to the current path segment is
      above ``offroad_factor`` x half the track width for ``offroad_steps``
      steps in a row -> rescue (puts the kart back on the road), then no rule
      for ``cooldown`` steps. The progress-based RescueFallback misses this
      case: off-road the kart still crawls forward.
    - ``turns``: target speed from the sharpest turn among the path nodes
      ahead, ``v_straight / sqrt(1 + curve_factor * angle)`` (angle in
      radians); above it the throttle is capped at ``turn_throttle`` (no
      brake: team4new's braking made it much slower).

    Flattened observation (supertuxkart/flattened-v0, 92 continuous values,
    keys sorted): paths_end 52:67, paths_start 67:82 (5 nodes x (x, y, z),
    kart frame, z ahead), paths_width 82:87, velocity 89:92.
    """

    PATHS_END = slice(52, 67)
    PATHS_START = slice(67, 82)
    PATHS_WIDTH = slice(82, 87)
    VELOCITY = slice(89, 92)
    RESCUE_INDEX = 4  # In the discrete action: brake, drift, fire, nitro, rescue
    ACCELERATION_INDEX = 0  # In the continuous action: acceleration, steer

    def __init__(self, offroad=True, turns=True, offroad_factor=1.3, offroad_steps=15,
                 cooldown=60, v_straight=28.0, curve_factor=2.0, v_min=10.0, turn_throttle=0.3):
        self.offroad, self.turns = offroad, turns
        self.offroad_factor, self.offroad_steps, self.cooldown = offroad_factor, offroad_steps, cooldown
        self.v_straight, self.curve_factor, self.v_min = v_straight, curve_factor, v_min
        self.turn_throttle = turn_throttle

    @staticmethod
    def new_state() -> dict:
        return {"offroad_steps": 0, "cooldown": 0, "rescues": 0, "capped_steps": 0}

    # --- Geometry, in the kart frame (x right, z ahead) ---

    @classmethod
    def lateral_offset(cls, c: np.ndarray) -> tuple[float, float]:
        """(distance from the kart to the line of the current path segment, its half width)."""
        start = c[cls.PATHS_START].reshape(5, 3)[0][[0, 2]]
        end = c[cls.PATHS_END].reshape(5, 3)[0][[0, 2]]
        direction = end - start
        length = float(np.linalg.norm(direction))
        if length < 1e-3:
            return 0.0, float("inf")
        # |cross(direction, kart - start)| / |direction|, the kart at the origin
        distance = abs(direction[0] * -start[1] - direction[1] * -start[0]) / length
        return float(distance), float(c[cls.PATHS_WIDTH][0]) / 2.0

    @classmethod
    def sharpest_turn(cls, c: np.ndarray) -> float:
        """Largest change of direction (radians) between consecutive path nodes ahead."""
        nodes = c[cls.PATHS_START].reshape(5, 3)[:, [0, 2]]
        segments = np.diff(nodes, axis=0)
        norms = np.linalg.norm(segments, axis=1)
        angles = [0.0]
        for a, b, na, nb in zip(segments[:-1], segments[1:], norms[:-1], norms[1:]):
            if na > 1e-3 and nb > 1e-3:
                angles.append(float(np.arccos(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))))
        return max(angles)

    def target_speed(self, angle: float) -> float:
        return max(self.v_min, self.v_straight / np.sqrt(1.0 + self.curve_factor * angle))

    def __call__(self, state: dict, obs: dict, action: dict) -> dict:
        c = np.asarray(obs["continuous"], dtype=np.float32)
        continuous, buttons = action["continuous"].copy(), action["discrete"].copy()
        if state["cooldown"] > 0:
            state["cooldown"] -= 1
        elif self.offroad:
            distance, half_width = self.lateral_offset(c)
            state["offroad_steps"] = state["offroad_steps"] + 1 if distance > self.offroad_factor * half_width else 0
            if state["offroad_steps"] >= self.offroad_steps:
                buttons[self.RESCUE_INDEX] = 1
                state["offroad_steps"], state["cooldown"] = 0, self.cooldown
                state["rescues"] += 1
        if self.turns:
            speed = float(np.linalg.norm(c[self.VELOCITY]))
            if speed > self.target_speed(self.sharpest_turn(c)):
                continuous[self.ACCELERATION_INDEX] = min(continuous[self.ACCELERATION_INDEX], self.turn_throttle)
                state["capped_steps"] += 1
        return {"continuous": continuous, "discrete": buttons}


def new_actor_state(rescue: bool, safety: bool):
    """Per-race state for make_hybrid_actor (None when no rule is on)."""
    if not (rescue or safety):
        return None
    return {"rescue": RescueFallback.new_state() if rescue else None,
            "safety": SafetyRules.new_state() if safety else None}


def make_hybrid_actor(module_dir, observation_space, action_space, rescue: bool = False,
                      checkpoint: Path | None = None, safety: dict | None = None):
    """Actor loading ``pystk_actor.pth`` next to this file (or ``checkpoint``).

    ``safety``: None (off) or SafetyRules keyword arguments. With ``safety``,
    the state must come from ``new_actor_state``; with ``rescue`` alone, from
    ``RescueFallback.new_state()`` or ``new_actor_state`` (see create_state).
    """
    policy = HybridPolicy.load(Path(checkpoint or Path(module_dir) / "pystk_actor.pth"))
    buttons = [int(n) for n in action_space["discrete"].nvec]
    if policy.config["button_nvec"] != buttons:
        raise ValueError(f"checkpoint buttons {policy.config['button_nvec']} != env buttons {buttons}")
    fallback = RescueFallback() if rescue else None
    rules = SafetyRules(**safety) if safety is not None else None

    def actor(state, obs):
        action = policy.act(obs)
        # A combined state (new_actor_state) or, as before, the rescue state alone
        combined = isinstance(state, dict) and "safety" in state
        if rules is not None:
            action = rules(state["safety"], obs, action)
        if fallback is not None:
            action = fallback(state["rescue"] if combined else state, obs, action)
        return action

    return actor
