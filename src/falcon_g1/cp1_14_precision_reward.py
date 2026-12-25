"""Bounded native lower precision reward helpers for CP1.14."""
from __future__ import annotations
import torch

def reset_segment_integral(integral: torch.Tensor, reset_mask: torch.Tensor) -> torch.Tensor:
    out = integral.clone()
    out[reset_mask] = 0.0
    return out

def precision_reward_terms(actual, command, integral, dt=0.02, weights=None):
    if actual.shape[-1] != 3 or command.shape != actual.shape or integral.shape != actual.shape:
        raise ValueError("actual, command, integral must have shape [...,3]")
    w = {"twist": 1.0, "cross_axis": 0.5, "drift": 0.25, "wrong_sign": 0.5, "stand": 1.0}
    if weights: w.update(weights)
    scale = actual.new_tensor([0.10, 0.10, 0.10])
    error = (actual - command) / scale
    ae = error.abs()
    huber = torch.where(ae <= 1.0, 0.5 * error.square(), ae - 0.5)
    twist = torch.exp(-huber.mean(-1))
    active = command.abs() > 1e-6
    cross = torch.tanh(((actual / scale).square() * (~active).float()).sum(-1))
    next_integral = (integral * 0.98 + (actual - command) * dt).clamp(-0.5, 0.5)
    drift = torch.tanh((next_integral / scale).square().sum(-1))
    wrong = torch.tanh((torch.relu(-actual * command) / 0.01).sum(-1))
    stand_mask = (~active.any(-1)).float()
    stand = torch.exp(-((actual / scale).square().sum(-1))) * stand_mask
    terms = {
        "twist": w["twist"] * twist,
        "cross_axis": -w["cross_axis"] * cross,
        "drift": -w["drift"] * drift,
        "wrong_sign": -w["wrong_sign"] * wrong,
        "stand": w["stand"] * stand,
    }
    return sum(terms.values()), terms, next_integral
