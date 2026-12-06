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


def make_hybrid_actor(module_dir, observation_space, action_space, rescue: bool = False,
                      checkpoint: Path | None = None):
    """Actor loading ``pystk_actor.pth`` next to this file (or ``checkpoint``).

    With ``rescue``, the state given to the actor must come from
    ``RescueFallback.new_state()`` (see create_state).
    """
    policy = HybridPolicy.load(Path(checkpoint or Path(module_dir) / "pystk_actor.pth"))
    buttons = [int(n) for n in action_space["discrete"].nvec]
    if policy.config["button_nvec"] != buttons:
        raise ValueError(f"checkpoint buttons {policy.config['button_nvec']} != env buttons {buttons}")
    fallback = RescueFallback() if rescue else None

    def actor(state, obs):
        action = policy.act(obs)
        if fallback is not None:
            action = fallback(state, obs, action)
        return action

    return actor


# --- IBRL (Imitation Bootstrapped RL, Hu et al. 2023) ---------------------
#
# The frozen imitation policy (HybridPolicy, hybrid DAgger v1) and an RL actor
# both propose acceleration / steer; the critic ensemble picks the one with the
# higher value. The buttons always come from the imitation policy.
# Continuous actions are handled normalised to [-1, 1] inside these networks.


def normalise(action: Tensor, low: Tensor, high: Tensor) -> Tensor:
    return 2 * (action - low) / (high - low) - 1


def denormalise(action: Tensor, low: Tensor, high: Tensor) -> Tensor:
    return low + (action + 1) * (high - low) / 2


class RLActor(nn.Module):
    """Deterministic TD3 actor: observation -> normalised (acceleration, steer)."""

    def __init__(self, continuous_dim, discrete_nvec, action_dim, hidden=256):
        super().__init__()
        self.encoder = ObservationEncoder(continuous_dim, discrete_nvec)
        self.body = nn.Sequential(
            nn.Linear(self.encoder.output_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, action_dim), nn.Tanh(),
        )

    def forward(self, continuous: Tensor, discrete: Tensor) -> Tensor:
        return self.body(self.encoder(continuous, discrete))


class CriticEnsemble(nn.Module):
    """``n`` Q-networks Q(observation, normalised action); returns (n, batch)."""

    def __init__(self, continuous_dim, discrete_nvec, action_dim, hidden=256, n=2):
        super().__init__()
        self.encoder = ObservationEncoder(continuous_dim, discrete_nvec)
        self.qs = nn.ModuleList(
            nn.Sequential(
                nn.Linear(self.encoder.output_dim + action_dim, hidden), nn.ReLU(),
                nn.Linear(hidden, hidden), nn.ReLU(),
                nn.Linear(hidden, 1),
            )
            for _ in range(n)
        )

    def forward(self, continuous: Tensor, discrete: Tensor, action: Tensor) -> Tensor:
        x = torch.cat([self.encoder(continuous, discrete), action], dim=1)
        return torch.stack([q(x).squeeze(-1) for q in self.qs])


class IBRLPolicy(nn.Module):
    """Imitation policy + RL actor + critics; acts with the better proposal."""

    def __init__(self, il_config: dict, hidden=256, n_critics=2, margin=0.0):
        super().__init__()
        #: The RL action is used only if its min-Q exceeds the imitation's by this much
        self.margin = float(margin)
        il_config = {k: v for k, v in il_config.items() if k != "kind"}
        il_config.setdefault("squash", "sigmoid")  # As HybridPolicy.load
        self.il = HybridPolicy(**il_config)
        for p in self.il.parameters():
            p.requires_grad_(False)
        continuous_dim, nvec = il_config["continuous_dim"], il_config["discrete_nvec"]
        action_dim = len(il_config["action_low"])
        self.actor = RLActor(continuous_dim, nvec, action_dim, hidden)
        self.critic = CriticEnsemble(continuous_dim, nvec, action_dim, hidden, n_critics)
        self.config = {"kind": "ibrl", "il_config": dict(il_config), "hidden": int(hidden),
                       "n_critics": int(n_critics), "margin": self.margin}

    def set_statistics(self, mean, std):
        for encoder in (self.actor.encoder, self.critic.encoder):
            encoder.set_statistics(mean, std)

    def il_action(self, continuous: Tensor, discrete: Tensor):
        """(normalised continuous action of the imitation policy, button logits)."""
        actions, logits = self.il(continuous, discrete)
        actions = torch.minimum(torch.maximum(actions, self.il.low), self.il.high)
        return normalise(actions, self.il.low, self.il.high), logits

    def choose(self, continuous: Tensor, discrete: Tensor, rl_action: Tensor):
        """Per row: the RL action if its min-Q exceeds the imitation's by ``margin``, else the imitation's."""
        il_action, logits = self.il_action(continuous, discrete)
        q_il = self.critic(continuous, discrete, il_action).min(dim=0).values
        q_rl = self.critic(continuous, discrete, rl_action).min(dim=0).values
        use_rl = q_rl > q_il + self.margin
        action = torch.where(use_rl.unsqueeze(1), rl_action, il_action)
        return action, logits, use_rl

    @torch.no_grad()
    def act(self, obs: dict) -> dict:
        """Greedy action for one flattened observation (as submitted)."""
        continuous = torch.as_tensor(np.asarray(obs["continuous"], dtype=np.float32)).unsqueeze(0)
        discrete = torch.as_tensor(np.asarray(obs["discrete"], dtype=np.int64)).unsqueeze(0)
        action, logits, _ = self.choose(continuous, discrete, self.actor(continuous, discrete))
        action = denormalise(action, self.il.low, self.il.high)
        return {
            "continuous": action[0].numpy().astype(np.float32),
            "discrete": np.array([int(l.argmax(dim=1).item()) for l in logits], dtype=np.int64),
        }

    # --- Checkpoint (pystk_actor.pth): all the networks in one file ---

    def save(self, path: Path):
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path: Path) -> "IBRLPolicy":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        policy = cls(config["il_config"], config["hidden"], config["n_critics"], config.get("margin", 0.0))
        policy.load_state_dict(checkpoint["state_dict"])
        policy.eval()
        return policy


def make_ibrl_actor(module_dir, observation_space, action_space, rescue: bool = False,
                    checkpoint: Path | None = None):
    """Actor loading the IBRL ``pystk_actor.pth`` next to this file (or ``checkpoint``)."""
    policy = IBRLPolicy.load(Path(checkpoint or Path(module_dir) / "pystk_actor.pth"))
    buttons = [int(n) for n in action_space["discrete"].nvec]
    if policy.il.config["button_nvec"] != buttons:
        raise ValueError(f"checkpoint buttons {policy.il.config['button_nvec']} != env buttons {buttons}")
    fallback = RescueFallback() if rescue else None

    def actor(state, obs):
        action = policy.act(obs)
        if fallback is not None:
            action = fallback(state, obs, action)
        return action

    return actor
