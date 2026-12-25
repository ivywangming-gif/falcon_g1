"""Pure bounded CP1.13 precision reward terms."""
from __future__ import annotations
import torch

def precision_reward_terms(actual: torch.Tensor, command: torch.Tensor, integral: torch.Tensor, dt: float = 0.005, physical_scale: float = 0.10, weights=None):
    if actual.shape[-1] != 3 or command.shape != actual.shape or integral.shape != actual.shape:
        raise ValueError("actual, command, integral must have shape [...,3]")
    w = {"precision_twist":1.0,"cross_axis":0.5,"integrated_error":0.25,"wrong_sign":0.5,"stand":1.0}
    if weights: w.update(weights)
    error = (actual-command)/physical_scale
    ae = error.abs()
    huber = torch.where(ae <= 1.0, 0.5*error.square(), ae-0.5)
    precision = torch.exp(-huber.mean(-1))
    active = command.abs() > 1e-6
    cross = torch.tanh(((actual/physical_scale).square()*(~active).float()).sum(-1))
    next_integral = (integral*0.98 + (actual-command)*dt).clamp(-0.5,0.5)
    integrated = torch.tanh((next_integral/physical_scale).square().sum(-1))
    wrong = torch.tanh((torch.relu(-actual*command)/0.01).sum(-1))
    stand = (~active.any(-1)).float()
    stand_reward = torch.exp(-((actual/physical_scale).square().sum(-1))) * stand
    terms={"precision_twist":w["precision_twist"]*precision,"cross_axis":-w["cross_axis"]*cross,"integrated_error":-w["integrated_error"]*integrated,"wrong_sign":-w["wrong_sign"]*wrong,"stand":w["stand"]*stand_reward}
    total=sum(terms.values())
    return total, terms, next_integral
