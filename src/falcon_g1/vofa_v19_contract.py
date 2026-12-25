"""S2X V19 teacher/action contract.

This module is intentionally simulator independent.  It records the actual
11-D teacher boundary and provides a bounded local action adapter.  The
adapter returns both the action used by the environment and the values used
for PPO likelihoods; callers must never silently substitute a different
clipped action.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn


ACTOR_DIM = 53
CRITIC_DIM = 67
ACTION_DIM = 11
ACTIVE_ACTION_INDICES = (0, 2, 3, 4, 5, 6, 7, 8, 9, 10)
VY_ACTION_INDEX = 1
PROXIMAL_INDICES = (0, 1, 2, 3, 7, 8, 9, 10)


@dataclass(frozen=True)
class V19PPOConfig:
    actor_lr: float = 2e-5
    critic_lr: float = 2e-5
    gamma: float = 0.995
    gae_lambda: float = 0.95
    entropy_coef: float = 0.0
    initial_logstd: float = -1.72
    horizon: int = 32
    mini_epochs: int = 10
    mini_batches: int = 4
    clip_param: float = 0.2
    bound_coef: float = 0.0

    def as_dict(self):
        return asdict(self)


class V19Actor(nn.Module):
    """53 -> 256 -> 128 -> 128 -> 11, with a tanh-normal boundary."""

    def __init__(self, logstd: float | None = None):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(53, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 128), nn.ELU(),
            nn.Linear(128, 11),
        )
        self.log_std = nn.Parameter(torch.full((11,), V19PPOConfig().initial_logstd if logstd is None else logstd))

    def forward(self, obs):
        return self.network(obs)

    @staticmethod
    def _atanh(x):
        x = x.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        return 0.5 * (torch.log1p(x) - torch.log1p(-x))

    def distribution(self, obs):
        mean = self(obs)
        std = self.log_std.exp().expand_as(mean)
        return torch.distributions.Normal(mean, std)

    def sample(self, obs):
        dist = self.distribution(obs)
        z = dist.rsample()
        action = torch.tanh(z)
        log_prob = dist.log_prob(z) - torch.log(1.0 - action.square() + 1e-6)
        return action, log_prob[:, ACTIVE_ACTION_INDICES].sum(-1)

    def deterministic(self, obs):
        return torch.tanh(self(obs))

    def log_prob(self, obs, action):
        dist = self.distribution(obs)
        z = self._atanh(action)
        log_prob = dist.log_prob(z) - torch.log(1.0 - action.square() + 1e-6)
        return log_prob[:, ACTIVE_ACTION_INDICES].sum(-1)

    def entropy(self, obs):
        return self.distribution(obs).entropy()[:, ACTIVE_ACTION_INDICES].sum(-1)


class V19Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(67, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )

    def forward(self, obs):
        return self.network(obs).squeeze(-1)


def local_action_to_physical(raw, calibrated_wz, upper_scale, calibrated_upper, q_lower=None, q_upper=None):
    """Map bounded normalized action to V19 local physical command.

    ``raw`` is already in [-1, 1] (the tanh distribution is the contract).
    The returned command is in the units consumed by the trusted G1 FALCON
    adapter: m/s, m/s, rad/s and radians.
    """
    if raw.shape[-1] != ACTION_DIM:
        raise ValueError(f"V19 action shape {tuple(raw.shape)}")
    a = raw.clamp(-1.0, 1.0)
    vx = (0.30 + 0.10 * a[..., 0]).clamp(0.20, 0.40)
    wz = calibrated_wz + 0.10 * a[..., 2]
    command = torch.stack((vx, torch.zeros_like(vx), wz), dim=-1)
    delta = upper_scale * a[..., 3:]
    qref = calibrated_upper.expand(*a.shape[:-1], 14).clone()
    ix = torch.as_tensor(PROXIMAL_INDICES, device=a.device, dtype=torch.long)
    qref[..., ix] = qref[..., ix] - delta
    clipped = torch.zeros(a.shape[:-1], dtype=torch.bool, device=a.device)
    if q_lower is not None or q_upper is not None:
        if q_lower is None or q_upper is None:
            raise ValueError("both q bounds are required")
        qclipped = qref.clamp(q_lower, q_upper)
        clipped = torch.any(qclipped != qref, dim=-1)
        qref = qclipped
    physical = torch.cat((command, delta), dim=-1)
    return {"bounded_action": a, "physical_command": command, "delta_upper": delta,
            "q_ref_upper": qref, "q_ref_clipped": clipped}


def contract_snapshot(*, selected_upper_scale: float, calibrated_wz: float, num_envs: int, updates: int):
    return {
        "campaign": "S2X_VOFA_G1_V19_BILATERAL_POSITIVE_BASIN",
        "fresh_initialization": True,
        "actor": {"obs_dim": 53, "mlp": [53, 256, 128, 128, 11], "action_dim": 11,
                  "active_indices": list(ACTIVE_ACTION_INDICES), "vy_masked": True},
        "critic": {"obs_dim": 67, "mlp": [67, 256, 256, 128, 1]},
        "action": {"fields": ["vx", "vy(masked)", "wz", "upper8"],
                   "local_vx": "0.30+0.10*a_vx, clipped [0.20,0.40] m/s",
                   "local_wz": f"{calibrated_wz:.9g}+0.10*a_wz rad/s",
                   "upper": f"qref=calibrated_bilateral_reference-{selected_upper_scale:.9g}*a_upper8",
                   "distribution": "tanh-normal; executed action and log_prob share bounded action",
                   "vy": "zero and excluded from PPO likelihood/entropy/gradient"},
        "timing": {"physics_hz": 200, "falcon_hz": 50, "high_level_hz": 50, "horizon": 32, "episode_length_s": 30.0},
        "ppo": V19PPOConfig().as_dict(),
        "reset": {"box_mass_kg": 5.0, "box_friction": 0.15, "front_fixed": True},
        "curriculum_terms": {"pre_contact_face_patch_bilateral_progress": 0.25,
                             "true_bilateral_persistence": 0.25,
                             "contact_only_box_goal_progress": 0.5,
                             "anneal_after_bilateral_and_goal_progress": True},
        "metrics": "full rollout horizon mean, not final-frame snapshot",
        "timeout_bootstrap": "pre-reset terminal observation captured in _get_dones",
        "symmetric_coef_10": "UNRESOLVED unless official source semantics recovered",
        "num_envs": num_envs, "updates": updates,
    }
