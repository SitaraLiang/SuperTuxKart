"""Supervised training of a multi-head policy on (observation, label) pairs.

Shared by DAgger (labels from a course expert) and behaviour cloning from the
game's AI. ``policy(continuous, discrete)`` returns one logits tensor per
action component (ACTION_KEYS order).
"""

import torch
import torch.nn.functional as F

from stk_common.buffers import LabelDataset
from stk_common.envs import ACTION_KEYS, HYBRID_CONTINUOUS_KEYS, HYBRID_DISCRETE_KEYS


def train_classifier(policy, optimizer, dataset: LabelDataset, epochs: int, batch_size: int):
    """Sum of the per-head cross-entropies; returns the last epoch's metrics."""
    continuous, discrete, labels = dataset.tensors()
    n = len(labels)
    policy.train()
    total_loss = 0.0
    correct = torch.zeros(labels.shape[1])
    for _ in range(epochs):
        permutation = torch.randperm(n)
        total_loss = 0.0
        correct = torch.zeros(labels.shape[1])
        for start in range(0, n, batch_size):
            ix = permutation[start : start + batch_size]
            logits = policy(continuous[ix], discrete[ix])
            loss = sum(F.cross_entropy(l, labels[ix, h]) for h, l in enumerate(logits))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(ix)
            for h, l in enumerate(logits):
                correct[h] += (l.argmax(dim=1) == labels[ix, h]).sum().item()
    policy.eval()
    accuracy = {key: float(c / n) for key, c in zip(ACTION_KEYS, correct)}
    return total_loss / n, accuracy


def train_hybrid(policy, optimizer, dataset, epochs: int, batch_size: int, mse_weight: float = 1.0,
                 loss_type: str = "mse", huber_beta: float = 0.1):
    """Regression on the continuous actions + summed cross-entropy on the buttons.

    ``policy(continuous, discrete)`` returns (continuous actions (batch, 2),
    list of button logits). ``loss_type``: "mse", or "huber" (smooth L1 with
    ``huber_beta``: quadratic below it, linear above, so rare large
    corrections weigh less). Returns the last epoch's loss and metrics: mean
    absolute error per continuous action (of the action as applied, clipped
    to the bounds), accuracy per button.
    """
    continuous, discrete, targets, buttons = dataset.tensors()
    n = len(targets)
    policy.train()
    for _ in range(epochs):
        permutation = torch.randperm(n)
        total_loss = 0.0
        abs_error = torch.zeros(targets.shape[1])
        correct = torch.zeros(buttons.shape[1])
        for start in range(0, n, batch_size):
            ix = permutation[start : start + batch_size]
            predicted, logits = policy(continuous[ix], discrete[ix])
            if loss_type == "huber":
                regression = F.smooth_l1_loss(predicted, targets[ix], beta=huber_beta)
            else:
                regression = F.mse_loss(predicted, targets[ix])
            loss = mse_weight * regression + sum(
                F.cross_entropy(l, buttons[ix, h]) for h, l in enumerate(logits))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(ix)
            applied = torch.minimum(torch.maximum(predicted.detach(), policy.low), policy.high)
            abs_error += (applied - targets[ix]).abs().sum(dim=0)
            for h, l in enumerate(logits):
                correct[h] += (l.argmax(dim=1) == buttons[ix, h]).sum().item()
    policy.eval()
    metrics = {f"mae_{k}": float(e / n) for k, e in zip(HYBRID_CONTINUOUS_KEYS, abs_error)}
    metrics.update({f"acc_{k}": float(c / n) for k, c in zip(HYBRID_DISCRETE_KEYS, correct)})
    return total_loss / n, metrics
