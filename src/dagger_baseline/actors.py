"""DAgger policy: multi-head MLP over the flattened observation.

This file is uploaded to ML-Arena: only torch and numpy (no gymnasium at
inference time, no course code).

Observation (supertuxkart/flattened_multidiscrete-v0): a dict with
``continuous`` (92 floats), ``discrete`` (MultiDiscrete) and ``kart_type``
(text, ignored). Continuous values are standardised with statistics saved in
the checkpoint; discrete values are one-hot encoded (as gymnasium's flatten,
reused from dAgger-RLPD-STK ``MixedObservationEncoder``).

Action: MultiDiscrete, one head per component, in the flattener's order
(acceleration, brake, drift, fire, nitro, rescue, steer).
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
        one_hot = torch.zeros(
            discrete.shape[0], self.output_dim - x.shape[1], device=x.device
        )
        index = torch.clamp(discrete.long(), min=0) + self.offsets
        index = torch.minimum(index, self.offsets + self.nvec - 1)
        one_hot.scatter_(1, index, 1.0)
        return torch.cat([x, one_hot], dim=1)


class MultiHeadPolicy(nn.Module):
    """Shared MLP body, one classification head per action component."""

    def __init__(self, continuous_dim, discrete_nvec, action_nvec, hidden=256):
        super().__init__()
        self.config = {
            "continuous_dim": int(continuous_dim),
            "discrete_nvec": [int(n) for n in discrete_nvec],
            "action_nvec": [int(n) for n in action_nvec],
            "hidden": int(hidden),
        }
        self.encoder = ObservationEncoder(continuous_dim, discrete_nvec)
        self.body = nn.Sequential(
            nn.Linear(self.encoder.output_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.heads = nn.ModuleList(nn.Linear(hidden, int(n)) for n in action_nvec)

    def forward(self, continuous: Tensor, discrete: Tensor) -> list[Tensor]:
        """Logits of each head, each of shape (batch, n_choices)."""
        h = self.body(self.encoder(continuous, discrete))
        return [head(h) for head in self.heads]

    @torch.no_grad()
    def act(self, obs: dict) -> np.ndarray:
        """Greedy action for one flattened observation."""
        continuous = torch.as_tensor(
            np.asarray(obs["continuous"], dtype=np.float32)
        ).unsqueeze(0)
        discrete = torch.as_tensor(np.asarray(obs["discrete"], dtype=np.int64)).unsqueeze(0)
        logits = self(continuous, discrete)
        return np.array([int(l.argmax(dim=1).item()) for l in logits], dtype=np.int64)

    # --- Checkpoint (pystk_actor.pth) ---

    def save(self, path: Path):
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path: Path) -> "MultiHeadPolicy":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        policy = cls(**checkpoint["config"])
        policy.load_state_dict(checkpoint["state_dict"])
        policy.eval()
        return policy


class RescueFallback:
    """Press rescue when the kart makes no progress along the track.

    The expert (team 4) never presses rescue (its "rescue" module brakes and
    reverses instead), so the policy never learned it. This rule, applied on
    top of the policy's action, needs a per-race state (``new_state()``):

    - stuck: over the last ``window`` steps, ``distance_down_track`` moved
      less than ``min_progress`` metres, past the first ``min_distance`` metres
      of the track;
    - then rescue for one step, and no new rescue for ``cooldown`` steps
      (the kart is put back on the track meanwhile).
    """

    #: Index of distance_down_track in the 92 continuous values (checked
    #: with FlattenerWrapper.observation_flattener: keys sorted, offset 6)
    DISTANCE_INDEX = 6
    #: Index of rescue in the MultiDiscrete action (keys sorted: acceleration,
    #: brake, drift, fire, nitro, rescue, steer)
    RESCUE_INDEX = 5

    def __init__(self, window=40, min_progress=0.5, cooldown=60, min_distance=5.0):
        self.window = window
        self.min_progress = min_progress
        self.cooldown = cooldown
        self.min_distance = min_distance

    @staticmethod
    def new_state() -> dict:
        return {"distances": [], "cooldown": 0, "rescues": 0}

    def __call__(self, state: dict, obs: dict, action: np.ndarray) -> np.ndarray:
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
            action = action.copy()
            action[self.RESCUE_INDEX] = 1
            state["cooldown"] = self.cooldown
            state["rescues"] += 1
            distances.clear()
        return action


class NitroRule:
    """Press nitro when there is energy and the kart is going straight.

    scripts/measure_actions.py (17 test races): the kart had nitro energy on
    51% of the steps but pressed nitro on 2.4% of them. Stateless, applied on
    top of the policy's action (as team 4's AgentNitro: energy threshold,
    small steering):

    - energy (raw ``energy``) of at least ``min_energy``;
    - steering choice within ``max_steer_offset`` of the centre choice;
    - the policy is not braking and accelerates at least ``min_acceleration``.
    """

    #: Index of energy in the 92 continuous values (FlattenerWrapper: Box keys
    #: sorted, attachment_time_left 0, aux_ticks 1, center_path 2-4,
    #: center_path_distance 5, distance_down_track 6, energy 7)
    ENERGY_INDEX = 7
    #: MultiDiscrete action indices (keys sorted)
    ACCELERATION_INDEX, BRAKE_INDEX, NITRO_INDEX, STEER_INDEX = 0, 1, 4, 6

    def __init__(self, min_energy=0.5, max_steer_offset=1, min_acceleration=3, steer_choices=7):
        self.min_energy = min_energy
        self.max_steer_offset = max_steer_offset
        self.min_acceleration = min_acceleration
        self.steer_centre = (steer_choices - 1) // 2

    def __call__(self, obs: dict, action: np.ndarray) -> np.ndarray:
        energy = float(np.asarray(obs["continuous"])[self.ENERGY_INDEX])
        straight = abs(int(action[self.STEER_INDEX]) - self.steer_centre) <= self.max_steer_offset
        if (energy >= self.min_energy and straight and action[self.BRAKE_INDEX] == 0
                and action[self.ACCELERATION_INDEX] >= self.min_acceleration):
            action = action.copy()
            action[self.NITRO_INDEX] = 1
        return action


class DriftRule:
    """Drift in sharp turns: the policy never drifts (team 4 hard-codes it off).

    Stateless, applied on top of the policy's action: drift when the steering
    choice is an extreme one (full left / right), the policy accelerates at
    least ``min_acceleration`` and does not brake.
    """

    ACCELERATION_INDEX, BRAKE_INDEX, DRIFT_INDEX, STEER_INDEX = 0, 1, 2, 6

    def __init__(self, min_acceleration=3, steer_choices=7):
        self.min_acceleration = min_acceleration
        self.extremes = (0, steer_choices - 1)

    def __call__(self, obs: dict, action: np.ndarray) -> np.ndarray:
        if (int(action[self.STEER_INDEX]) in self.extremes and action[self.BRAKE_INDEX] == 0
                and action[self.ACCELERATION_INDEX] >= self.min_acceleration):
            action = action.copy()
            action[self.DRIFT_INDEX] = 1
        return action


class FireRule:
    """Use an item as soon as one is held.

    scripts/measure_actions.py: items were held 1449 steps for 60 received;
    evaluate_dagger.py --force-off fire: without fire, rank 3.57 -> 3.73 and
    16 more steps to finish (some items, e.g. the zipper, speed up the kart).
    Stateless: fire whenever ``powerup_count`` > 0.
    """

    #: Index of powerup_count in the discrete observation (FlattenerWrapper:
    #: keys sorted, attachment 0, items_type 1-5, jumping 6, phase 7,
    #: powerup_count 8, powerup_type 9)
    POWERUP_COUNT_INDEX = 8
    FIRE_INDEX = 3

    def __call__(self, obs: dict, action: np.ndarray) -> np.ndarray:
        if int(np.asarray(obs["discrete"])[self.POWERUP_COUNT_INDEX]) > 0:
            action = action.copy()
            action[self.FIRE_INDEX] = 1
        return action


#: Flattened MultiDiscrete action order (keys sorted by the flattener)
ACTION_KEYS = ("acceleration", "brake", "drift", "fire", "nitro", "rescue", "steer")


def make_dagger_actor(module_dir, observation_space, action_space, rescue: bool = False,
                      checkpoint: Path | None = None, nitro: bool = False, drift: bool = False,
                      fire: bool = False, force_off=()):
    """Actor loading ``pystk_actor.pth`` next to this file (or ``checkpoint``).

    With ``rescue``, a RescueFallback is applied: the state given to the actor
    must then come from ``RescueFallback.new_state()`` (see create_state).
    With ``nitro`` / ``drift`` / ``fire``, a NitroRule / DriftRule / FireRule is
    applied (stateless).
    ``force_off``: action keys always set to 0 (ablation tests, e.g. "fire"),
    applied after the rules, before the rescue fallback.
    """
    off = [ACTION_KEYS.index(k) for k in force_off]
    policy = MultiHeadPolicy.load(Path(checkpoint or Path(module_dir) / "pystk_actor.pth"))
    expected = list(action_space.nvec)
    if policy.config["action_nvec"] != [int(n) for n in expected]:
        raise ValueError(
            f"checkpoint actions {policy.config['action_nvec']} != env actions {expected}"
        )
    fallback = RescueFallback() if rescue else None
    steer_choices = int(expected[NitroRule.STEER_INDEX])
    nitro_rule = NitroRule(steer_choices=steer_choices) if nitro else None
    drift_rule = DriftRule(steer_choices=steer_choices) if drift else None
    fire_rule = FireRule() if fire else None

    def actor(state, obs):
        action = policy.act(obs)
        if nitro_rule is not None:
            action = nitro_rule(obs, action)
        if drift_rule is not None:
            action = drift_rule(obs, action)
        if fire_rule is not None:
            action = fire_rule(obs, action)
        if off:
            action = action.copy()
            action[off] = 0
        if fallback is not None:
            action = fallback(state, obs, action)
        return action

    return actor
