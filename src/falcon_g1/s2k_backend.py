"""S2K frozen-FALCON lower residual adaptation.

Only a small lower-body residual is trainable.  The recovered FALCON lower and
upper actors are kept as immutable submodules; the effective lower action is
exactly ``clip(a_falcon + beta*tanh(delta), -1, 1)``.  The task-space reference
path is inherited from S2J, but no S2J checkpoint or S2J reward is used.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Sequence

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

from falcon_g1.s2j_backend import S2JDualAgentPushPoseTask
from falcon_g1.stage_a_falcon_backend import StageAFreshPPOMultiActorCritic


class S2KResidualMLP(nn.Module):
    """Zero-output residual network with an explicit normalized action cap."""

    def __init__(self, obs_dim: int, action_dim: int, beta: float | Sequence[float]):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, action_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        b = torch.as_tensor(beta, dtype=torch.float32).flatten()
        if b.numel() == 1:
            b = b.expand(action_dim).clone()
        if tuple(b.shape) != (action_dim,) or bool(torch.any(b < 0)):
            raise ValueError("S2K_RESIDUAL_BETA_SHAPE_OR_SIGN")
        self.register_buffer("beta", b)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs)) * self.beta


class S2KLowerResidualActor(nn.Module):
    """PPO-compatible frozen-base + trainable lower residual actor."""

    def __init__(self, recovered_actor: nn.Module, beta: float | Sequence[float]):
        super().__init__()
        self.base_actor = deepcopy(recovered_actor).eval()
        for p in self.base_actor.parameters():
            p.requires_grad_(False)
        self.residual = S2KResidualMLP(575, 15, beta)
        self.distribution: Normal | None = None
        Normal.set_default_validate_args = False
        self._last_base_action: torch.Tensor | None = None
        self._last_delta_action: torch.Tensor | None = None

    @property
    def actor(self):
        return self.residual

    @property
    def std(self):
        return self.base_actor.std

    @property
    def action_mean(self):
        if self.distribution is None:
            raise RuntimeError("S2K distribution not initialized")
        return self.distribution.mean

    @property
    def action_std(self):
        if self.distribution is None:
            raise RuntimeError("S2K distribution not initialized")
        return self.distribution.stddev

    @property
    def entropy(self):
        if self.distribution is None:
            raise RuntimeError("S2K distribution not initialized")
        return self.distribution.entropy().sum(dim=-1)

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_actor.eval()
        return self

    def reset(self, dones=None):
        del dones

    def component_actions(self, obs: torch.Tensor):
        with torch.no_grad():
            base = self.base_actor.act_inference(obs)
        delta = self.residual(obs)
        self._last_base_action = base
        self._last_delta_action = delta
        return base, delta

    def effective_actions(self, obs: torch.Tensor, base=None, delta=None):
        if base is None or delta is None:
            base, delta = self.component_actions(obs)
        # The simulator's official action contract is [-1, 1].  Clipping here
        # makes beta=0 equivalent to the action actually sent to the plant.
        return torch.clamp(base + delta, -1.0, 1.0)

    def update_distribution(self, obs: torch.Tensor):
        base, delta = self.component_actions(obs)
        mean = self.effective_actions(obs, base, delta)
        std = mean * 0.0 + self.std.to(device=mean.device, dtype=mean.dtype)
        self.distribution = Normal(mean, std)

    def act(self, obs: torch.Tensor, **kwargs):
        del kwargs
        self.update_distribution(obs)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions: torch.Tensor):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, obs: torch.Tensor):
        base, delta = self.component_actions(obs)
        return self.effective_actions(obs, base, delta)


class S2KPushTask(S2JDualAgentPushPoseTask):
    """S2J task-space reference mechanics with a fixed full push target.

    No S2J reward or checkpoint is involved.  The inherited task only supplies
    the already-validated collision-aware, rate-limited task-space q reference.
    """

    def _s2j_assign(self, env_ids):
        if getattr(self, "_s2j_bootstrap", False) or env_ids.numel() == 0:
            return
        self.s2j_rho_target[env_ids] = 1.0
        self.s2j_rho[env_ids] = 0.0
        self.s2j_rho_effective[env_ids] = 0.0

    def stage_a_distribution(self):
        return {"S2K_fixed_push_reference": int(self.num_envs), "rho_max": 1.0, "rho_mean": 1.0}

    def stage_a_command_summary(self):
        return {"count": int(self.num_envs), "command_vx_mps": 0.3, "walking_flag": 1,
                "reference": "fixed symmetric task-space push target, rate-limited"}


class S2KResidualPPO(StageAFreshPPOMultiActorCritic):
    """Dual-agent PPO with only the lower residual actor trainable."""

    def install_s2k_lower_residual(self, beta: float | Sequence[float]):
        if getattr(self, "s2k_installed", False):
            raise RuntimeError("S2K_RESIDUAL_ALREADY_INSTALLED")
        self.actors["lower_body"] = S2KLowerResidualActor(self.actors["lower_body"], beta).to(self.device)
        # Upper is the recovered actor itself, not a trainable residual branch.
        for p in self.actors["upper_body"].parameters():
            p.requires_grad_(False)
        self.s2k_installed = True
        self.s2k_beta = torch.as_tensor(beta, dtype=torch.float32, device=self.device).flatten().detach().clone()
        self._rebuild_s2k_lower_optimizer()
        self.set_actor_branch_updates_enabled(True, False)

    def _rebuild_s2k_lower_optimizer(self):
        lower = self.actors["lower_body"]
        params = [p for p in lower.residual.parameters() if p.requires_grad]
        if not params:
            raise RuntimeError("S2K_NO_TRAINABLE_RESIDUAL_PARAMETERS")
        self.actor_optimizers["lower_body"] = optim.AdamW(
            params, lr=self.actor_learning_rates["lower_body"],
            weight_decay=float(self.config.get("weight_decay", 0.01)),
        )

    def set_actor_branch_updates_enabled(self, lower_body: bool, upper_body: bool):
        self.actor_updates_by_key = {"lower_body": bool(lower_body), "upper_body": bool(upper_body)}
        self.actor_updates_enabled = bool(lower_body or upper_body)
        if not getattr(self, "s2k_installed", False):
            return super().set_actor_branch_updates_enabled(lower_body, upper_body)
        lower = self.actors["lower_body"]
        for p in lower.base_actor.parameters():
            p.requires_grad_(False)
        for p in lower.residual.parameters():
            p.requires_grad_(bool(lower_body))
        for p in self.actors["upper_body"].parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def residual_summary(self, obs):
        actor = self.actors["lower_body"]
        base, delta = actor.component_actions(obs)
        return {
            "mean_abs": float(delta.abs().mean().item()),
            "max_abs": float(delta.abs().max().item()),
            "base_mean_abs": float(base.abs().mean().item()),
            "beta_max": float(actor.residual.beta.max().item()),
        }


__all__ = ["S2KPushTask", "S2KResidualPPO", "S2KLowerResidualActor"]
