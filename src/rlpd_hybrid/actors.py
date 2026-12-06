"""RLPD hybrid actor: the network uploaded to ML-Arena (only torch and numpy).

Environment ``supertuxkart/flattened-v0``: flattened observation (continuous +
discrete parts); hybrid action ``{"continuous": [acceleration, steer],
"discrete": [brake, drift, fire, nitro, rescue]}``.

The policy (hybrid SAC actor, trained by RLPD, src/rlpd_hybrid/learn.py):

- continuous part: tanh-Gaussian over (acceleration, steer) normalised to
  [-1, 1] (as dAgger-RLPD-STK models.py ``SquashedGaussianActor``);
- buttons brake, drift, fire, nitro: one Bernoulli each;
- rescue: never chosen by the network, pressed by ``RescueFallback`` (rule).

``ObservationEncoder`` and ``RescueFallback`` are copied from
dagger_hybrid/actors.py (an upload must be self-contained).
"""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import Normal

#: Below this std, a feature is (nearly) constant: it is only centred
MIN_STD = 1e-3
#: Buttons learned by the network (order of the env's discrete action); rescue (index 4) is a rule
N_BUTTONS = 4
#: Index of drift among the 4 learned buttons
DRIFT_INDEX = 1
#: Logit of a disabled button (probability ~1e-13: never pressed, ~0 log-probability)
DISABLED_LOGIT = -30.0
RESCUE_INDEX = 4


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


def normalise(action: Tensor, low: Tensor, high: Tensor) -> Tensor:
    return 2 * (action - low) / (high - low) - 1


def denormalise(action: Tensor, low: Tensor, high: Tensor) -> Tensor:
    return low + (action + 1) * (high - low) / 2


class HybridSACActor(nn.Module):
    """Observation -> tanh-Gaussian (acceleration, steer) in [-1, 1] + 4 Bernoulli buttons."""

    def __init__(self, continuous_dim, discrete_nvec, action_low, action_high, hidden=256, min_std=1e-4,
                 drift: bool = True):
        super().__init__()
        self.config = {
            "continuous_dim": int(continuous_dim),
            "discrete_nvec": [int(n) for n in discrete_nvec],
            "action_low": [float(x) for x in action_low],
            "action_high": [float(x) for x in action_high],
            "hidden": int(hidden),
            "min_std": float(min_std),
            "drift": bool(drift),
        }
        self.encoder = ObservationEncoder(continuous_dim, discrete_nvec)
        self.body = nn.Sequential(
            nn.Linear(self.encoder.output_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        n = len(action_low)
        self.mean = nn.Linear(hidden, n)
        self.std = nn.Linear(hidden, n)
        self.buttons = nn.Linear(hidden, N_BUTTONS)
        self.min_std = min_std
        # drift=False: drift never pressed (option --no-drift of learn.py)
        mask = torch.ones(N_BUTTONS, dtype=torch.bool)
        mask[DRIFT_INDEX] = bool(drift)
        self.register_buffer("button_mask", mask)
        self.register_buffer("low", torch.as_tensor(action_low, dtype=torch.float32))
        self.register_buffer("high", torch.as_tensor(action_high, dtype=torch.float32))

    def dist(self, continuous: Tensor, discrete: Tensor):
        """(mean, std) of the pre-tanh Gaussian, button logits."""
        h = self.body(self.encoder(continuous, discrete))
        logits = self.buttons(h).masked_fill(~self.button_mask, DISABLED_LOGIT)  # Disabled buttons: always off
        return self.mean(h), F.softplus(self.std(h)) + self.min_std, logits

    @staticmethod
    def squash(mean: Tensor, std: Tensor):
        """Reparameterised tanh-Gaussian sample and its log-probability (tanh correction)."""
        u = mean + std * torch.randn_like(mean)
        log_prob = Normal(mean, std).log_prob(u).sum(dim=1)
        log_prob = log_prob - (2 * (math.log(2) - u - F.softplus(-2 * u))).sum(dim=1)
        return torch.tanh(u), log_prob

    @torch.no_grad()
    def act(self, obs: dict, deterministic: bool = True) -> tuple[dict, np.ndarray]:
        """(env action, stored action [a_norm (2), buttons (4)]) for one flattened observation."""
        c = torch.as_tensor(np.asarray(obs["continuous"], dtype=np.float32)).unsqueeze(0)
        d = torch.as_tensor(np.asarray(obs["discrete"], dtype=np.int64)).unsqueeze(0)
        mean, std, logits = self.dist(c, d)
        if deterministic:
            a, bits = torch.tanh(mean), (logits > 0).float()
        else:
            a, _ = self.squash(mean, std)
            bits = torch.bernoulli(torch.sigmoid(logits))
        env_action = {
            "continuous": denormalise(a, self.low, self.high)[0].numpy().astype(np.float32),
            "discrete": np.array([*bits[0].long().tolist(), 0], dtype=np.int64),
        }
        return env_action, torch.cat([a, bits], dim=1)[0].numpy()

    def save(self, path: Path):
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path: Path) -> "HybridSACActor":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        actor = cls(**checkpoint["config"])
        actor.load_state_dict(checkpoint["state_dict"])
        actor.eval()
        return actor


def make_rlpd_actor(module_dir, observation_space, action_space, rescue: bool = True,
                    checkpoint: Path | None = None):
    """Deterministic actor from ``pystk_actor.pth`` next to this file (or ``checkpoint``)."""
    actor = HybridSACActor.load(Path(checkpoint or Path(module_dir) / "pystk_actor.pth"))
    buttons = [int(n) for n in action_space["discrete"].nvec]
    if len(buttons) != N_BUTTONS + 1:
        raise ValueError(f"expected 5 buttons (brake, drift, fire, nitro, rescue), got {buttons}")
    fallback = RescueFallback() if rescue else None

    def act(state, obs):
        action, _ = actor.act(obs)
        return fallback(state, obs, action) if fallback is not None else action

    return act
