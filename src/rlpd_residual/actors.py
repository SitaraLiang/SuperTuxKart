"""Residual RL actor (uploaded to ML-Arena: torch, numpy, gymnasium, pystk2_gymnasium).

action = new driver v1 (driver.py, best_params.json) + learned correction:

    acceleration = clip(driver_acceleration + scale[0] * r[0], 0, 1)
    steer        = clip(driver_steer        + scale[1] * r[1], -1, 1)

r in [-1, 1]^2 comes from a tanh-Gaussian policy (SAC actor, trained by RLPD,
src/rlpd_residual/learn.py) whose mean head starts at zero. The learned
buttons (config ``buttons``, default nitro and fire) are extra presses:
pressed = driver's press OR the network's (Bernoulli, starting at p ~ 0.7%).
At the start the agent IS the driver. Brake, drift, rescue: the driver's.

The environment is ``supertuxkart/full-v0`` (the driver reads the raw
observation); the network reads the observation of ``flattened-v0``, rebuilt
here with the same pystk2_gymnasium wrappers (ConstantSizedObservations,
PolarObservations, FlattenerWrapper), plus the driver's action (6 values).

``ObservationEncoder`` is copied from dagger_hybrid/actors.py (an upload must be
self-contained).
"""

import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions import Normal

#: Below this std, a feature is (nearly) constant: it is only centred
MIN_STD = 1e-3
#: Driver features given to the networks: acceleration, steer (normalised to [-1, 1]), brake, drift, fire, nitro
BASE_DIM = 6
BUTTONS = ("brake", "drift", "fire", "nitro", "rescue")
#: Initial logit of a learned extra press (sigmoid(-5) = 0.7%): starts as the driver
PRESS_INIT_LOGIT = -5.0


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


def make_flattener(observation_space: gym.spaces.Space, action_space: gym.spaces.Space):
    """raw full-v0 observation -> flattened-v0 observation, with the env's own wrappers."""
    from pystk2_gymnasium.stk_wrappers import ConstantSizedObservations, PolarObservations
    from pystk2_gymnasium.wrappers import FlattenerWrapper

    class _Spaces(gym.Env):
        def __init__(self):
            self.observation_space, self.action_space = observation_space, action_space

    constant = ConstantSizedObservations(_Spaces())
    polar = PolarObservations(constant)
    flat = FlattenerWrapper(polar)
    return lambda obs: flat.observation(polar.observation(constant.observation(obs)))


def driver_features(raw: dict) -> np.ndarray:
    """The driver's action as 6 network inputs: acceleration and steer in [-1, 1], 4 buttons."""
    acc = float(np.clip(np.asarray(raw["acceleration"]).item(), 0.0, 1.0))
    steer = float(np.clip(np.asarray(raw["steer"]).item(), -1.0, 1.0))
    buttons = [float(bool(np.asarray(raw[k]).item())) for k in BUTTONS[:4]]
    return np.array([2 * acc - 1, steer, *buttons], dtype=np.float32)


def network_input(flat_obs: dict, raw_action: dict) -> tuple[np.ndarray, np.ndarray]:
    """(continuous + driver features, discrete) for the networks."""
    c = np.concatenate([np.asarray(flat_obs["continuous"], np.float32), driver_features(raw_action)])
    return c, np.asarray(flat_obs["discrete"], np.int64)


def combine(raw_action: dict, residual: np.ndarray, scale, buttons=(), presses=None) -> dict:
    """full-v0 action: the driver's action, correction added to acceleration and steer,
    learned ``buttons`` pressed if the driver OR ``presses`` (0/1, same order) press them."""
    acc = np.asarray(raw_action["acceleration"]).item() + scale[0] * float(residual[0])
    steer = np.asarray(raw_action["steer"]).item() + scale[1] * float(residual[1])
    return {
        "acceleration": np.array([float(np.clip(acc, 0.0, 1.0))], dtype=np.float32),
        "steer": np.array([float(np.clip(steer, -1.0, 1.0))], dtype=np.float32),
        **{k: int(bool(np.asarray(raw_action[k]).item())
                  or (presses is not None and k in buttons and presses[list(buttons).index(k)] > 0))
           for k in BUTTONS},
    }


class ResidualActor(nn.Module):
    """(observation, driver action) -> tanh-Gaussian correction r in [-1, 1]^2; mean starts at 0."""

    def __init__(self, continuous_dim, discrete_nvec, scale=(0.3, 0.3), hidden=256, init_std=0.3, min_std=1e-4,
                 buttons=("nitro", "fire")):
        super().__init__()
        self.config = {
            "continuous_dim": int(continuous_dim),
            "discrete_nvec": [int(n) for n in discrete_nvec],
            "scale": [float(s) for s in scale],
            "hidden": int(hidden),
            "init_std": float(init_std),
            "min_std": float(min_std),
            "buttons": [str(b) for b in buttons],
        }
        if any(b not in BUTTONS[:4] for b in buttons):
            raise ValueError(f"learned buttons must be among {BUTTONS[:4]}, got {buttons}")
        self.buttons = list(buttons)
        self.encoder = ObservationEncoder(continuous_dim, discrete_nvec)
        self.body = nn.Sequential(
            nn.Linear(self.encoder.output_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.mean = nn.Linear(hidden, 2)
        self.std = nn.Linear(hidden, 2)
        self.press = nn.Linear(hidden, len(self.buttons)) if self.buttons else None
        self.min_std = min_std
        with torch.no_grad():  # Start as the driver: zero mean, small constant std
            self.mean.weight.zero_()
            self.mean.bias.zero_()
            self.std.weight.zero_()
            self.std.bias.fill_(math.log(math.expm1(init_std - min_std)))  # softplus^-1
            if self.press is not None:
                self.press.weight.zero_()
                self.press.bias.fill_(PRESS_INIT_LOGIT)

    def dist(self, continuous: Tensor, discrete: Tensor):
        """(mean, std) of the pre-tanh correction, logits of the extra presses (batch, n_buttons)."""
        h = self.body(self.encoder(continuous, discrete))
        logits = self.press(h) if self.press is not None else h.new_zeros(h.shape[0], 0)
        return self.mean(h), F.softplus(self.std(h)) + self.min_std, logits

    @staticmethod
    def squash(mean: Tensor, std: Tensor):
        """Reparameterised tanh-Gaussian sample and its log-probability (as dAgger-RLPD-STK models.py)."""
        u = mean + std * torch.randn_like(mean)
        log_prob = Normal(mean, std).log_prob(u).sum(dim=1)
        log_prob = log_prob - (2 * (math.log(2) - u - F.softplus(-2 * u))).sum(dim=1)
        return torch.tanh(u), log_prob

    @torch.no_grad()
    def residual(self, c: np.ndarray, d: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """(correction r (2), extra presses (n_buttons, 0/1)) for one state."""
        device = self.mean.weight.device
        ct, dt = torch.as_tensor(c).unsqueeze(0).to(device), torch.as_tensor(d).unsqueeze(0).to(device)
        mean, std, logits = self.dist(ct, dt)
        if deterministic:
            r, presses = torch.tanh(mean), (logits > 0).float()
        else:
            r, presses = self.squash(mean, std)[0], torch.bernoulli(torch.sigmoid(logits))
        return r[0].cpu().numpy(), presses[0].cpu().numpy()

    def save(self, path: Path):
        torch.save({"config": self.config, "state_dict": self.state_dict()}, path)

    @classmethod
    def load(cls, path: Path) -> "ResidualActor":
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = dict(checkpoint["config"])
        config.setdefault("buttons", [])  # Saved before learned buttons existed
        actor = cls(**config)
        actor.load_state_dict(checkpoint["state_dict"])
        actor.eval()
        return actor


def make_residual_actor(module_dir, observation_space, action_space, new_driver, checkpoint: Path | None = None):
    """Deterministic actor(state, raw_obs); ``state`` = a fresh driver per race (pystk_actor.create_state)."""
    policy = ResidualActor.load(Path(checkpoint or Path(module_dir) / "pystk_actor.pth"))
    flatten = make_flattener(observation_space, action_space)
    scale, buttons = policy.config["scale"], policy.config["buttons"]

    def actor(driver, obs):
        raw = driver.choose_action(obs)
        c, d = network_input(flatten(obs), raw)
        r, presses = policy.residual(c, d)
        return combine(raw, r, scale, buttons, presses)

    return actor
