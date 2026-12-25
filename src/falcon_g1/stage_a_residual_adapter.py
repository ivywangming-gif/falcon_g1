"""Frozen FALCON actor plus a zero-initialized Stage-A residual adapter.

The adapter consumes the normal Stage-A (pushing) observation, while the
frozen actor is evaluated on a field-level neutralized copy of that same
observation.  This keeps the official 575-D/29-D contract intact and makes
the reference shift explicit instead of relying on an out-of-distribution
residual action to discover an absolute posture.
"""

from __future__ import annotations

from copy import deepcopy
from collections.abc import Sequence

import torch
import torch.nn as nn
from torch.distributions import Normal


FRAME_DIM = 115
HISTORY_LENGTH = 5
OBSERVATION_DIM = FRAME_DIM * HISTORY_LENGTH
ACTION_DIM = 29
LOWER_ACTION_DIM = 15
UPPER_ACTION_DIM = 14
ACTION_SCALE = 0.25
CUSTOM_ADAPTER_ACTION_STD = 0.20

# The deployment/training frame is concatenated in sorted observation-key
# order.  Keep these offsets derived from the contract rather than relying on
# an incidental slice from one runner.
_FIELD_DIMS = {
    "actions": 29,
    "base_ang_vel": 3,
    "command_ang_vel": 1,
    "command_base_height": 1,
    "command_lin_vel": 2,
    "command_stand": 1,
    "command_waist_dofs": 3,
    "dof_pos": 29,
    "dof_vel": 29,
    "projected_gravity": 3,
    "ref_upper_dof_pos": 14,
}
_FIELD_ORDER = tuple(sorted(_FIELD_DIMS))
_FIELD_OFFSETS: dict[str, tuple[int, int]] = {}
_cursor = 0
for _name in _FIELD_ORDER:
    _FIELD_OFFSETS[_name] = (_cursor, _cursor + _FIELD_DIMS[_name])
    _cursor += _FIELD_DIMS[_name]
if _cursor != FRAME_DIM:
    raise AssertionError(f"unexpected FALCON frame dimension: {_cursor}")


def neutralize_reference_observation(actor_obs: torch.Tensor) -> torch.Tensor:
    """Return a copy with only waist/upper references replaced by q0 values.

    Velocity commands, true proprioception, gravity, and action history are
    deliberately preserved.  All five history frames are changed so the
    frozen actor cannot see a stale custom reference during the transition.
    """

    if actor_obs.shape[-1] != OBSERVATION_DIM:
        raise ValueError(f"expected (..., {OBSERVATION_DIM}) actor observation, got {tuple(actor_obs.shape)}")
    neutral = actor_obs.clone()
    waist_start, waist_end = _FIELD_OFFSETS["command_waist_dofs"]
    upper_start, upper_end = _FIELD_OFFSETS["ref_upper_dof_pos"]
    for frame in range(HISTORY_LENGTH):
        base = frame * FRAME_DIM
        neutral[..., base + waist_start:base + waist_end] = 0.0
        neutral[..., base + upper_start:base + upper_end] = 0.0
    return neutral


def custom_reference_mask(actor_obs: torch.Tensor) -> torch.Tensor:
    """Identify adaptation observations without adding a schema field.

    RESIDUAL_ADAPTER anchor environments deliberately carry q0/zero references;
    adaptation environments carry a nonzero waist or upper reference.  The
    mask is used only to choose whether the frozen base action remains active
    on absolute-reference channels.  It is intentionally derived from the
    existing observation contract rather than appended to the observation.
    """

    if actor_obs.shape[-1] != OBSERVATION_DIM:
        raise ValueError(f"expected (..., {OBSERVATION_DIM}) actor observation")
    base = (HISTORY_LENGTH - 1) * FRAME_DIM
    waist_start, waist_end = _FIELD_OFFSETS["command_waist_dofs"]
    upper_start, upper_end = _FIELD_OFFSETS["ref_upper_dof_pos"]
    waist_pitch = actor_obs[..., base + waist_start + 2]
    upper = actor_obs[..., base + upper_start:base + upper_end]
    return (waist_pitch.abs() > 1.0e-5) | (upper.square().sum(dim=-1) > 1.0e-10)


class ZeroInitializedResidualAdapter(nn.Module):
    """Small bounded MLP whose output is exactly zero at initialization."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        output_mask: torch.Tensor,
        hidden_dims: tuple[int, int] = (256, 128),
        max_action: float | Sequence[float] | torch.Tensor = 2.0,
    ) -> None:
        super().__init__()
        if tuple(output_mask.shape) != (action_dim,):
            raise ValueError(f"output mask must have shape ({action_dim},)")
        bounds = torch.as_tensor(max_action, dtype=torch.float32).flatten()
        if bounds.numel() == 1:
            bounds = bounds.expand(action_dim).clone()
        if tuple(bounds.shape) != (action_dim,):
            raise ValueError(
                f"max_action must be scalar or have shape ({action_dim},), got {tuple(bounds.shape)}"
            )
        if torch.any(bounds < 0.0):
            raise ValueError("max_action bounds must be non-negative")
        if not torch.any(bounds * output_mask.to(dtype=torch.float32) > 0.0):
            raise ValueError("at least one enabled adapter output requires a positive bound")
        self.net = nn.Sequential(
            nn.Linear(observation_dim, hidden_dims[0]),
            nn.ELU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ELU(),
            nn.Linear(hidden_dims[1], action_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer("output_mask", output_mask.to(dtype=torch.float32))
        self.register_buffer("max_action", bounds)

    def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
        raw = self.net(actor_obs)
        return self.max_action * torch.tanh(raw) * self.output_mask


class FrozenBaseResidualAdapterActor(nn.Module):
    """PPO-compatible actor with a frozen official base and trainable delta."""

    def __init__(
        self,
        recovered_actor: nn.Module,
        action_dim: int,
        allowed_indices: tuple[int, ...] | list[int],
        hidden_dims: tuple[int, int] = (256, 128),
        max_adapter_action: float | Sequence[float] | torch.Tensor = 2.0,
        custom_action_std: float = CUSTOM_ADAPTER_ACTION_STD,
        cancel_base_reference_channels: bool = True,
        freeze_custom_reference_output: bool = False,
    ) -> None:
        super().__init__()
        if action_dim not in (LOWER_ACTION_DIM, UPPER_ACTION_DIM):
            raise ValueError(f"unsupported branch action dimension: {action_dim}")
        allowed = sorted({int(index) for index in allowed_indices})
        if not allowed or min(allowed) < 0 or max(allowed) >= action_dim:
            raise ValueError(f"invalid adapter output indices: {allowed}")
        self.action_dim = int(action_dim)
        self.base_actor = deepcopy(recovered_actor).eval()
        for parameter in self.base_actor.parameters():
            parameter.requires_grad_(False)
        mask = torch.zeros(action_dim, dtype=torch.float32)
        mask[allowed] = 1.0
        self.adapter = ZeroInitializedResidualAdapter(
            OBSERVATION_DIM,
            action_dim,
            mask,
            hidden_dims=hidden_dims,
            max_action=max_adapter_action,
        )
        if custom_action_std <= 0.0:
            raise ValueError("custom_action_std must be positive")
        self.register_buffer("custom_action_std", torch.tensor(float(custom_action_std)))
        self.cancel_base_reference_channels = bool(cancel_base_reference_channels)
        # V4 keeps the custom upper PD reference exact while the upper adapter
        # is intentionally frozen.  The q0 anchor path still uses the
        # recovered official upper actor unchanged.
        self.freeze_custom_reference_output = bool(freeze_custom_reference_output)
        # Default Stage-A operation is a frozen official base.  The V4
        # PARTIAL_LOWER_FINETUNE fallback opts in only for the lower base's
        # final hidden/output layers; this flag keeps the default no-grad
        # behavior explicit and protects every earlier adapter experiment.
        self.train_base_actor = False
        self.register_buffer("frozen_custom_reference_std", torch.tensor(1.0e-6))
        self.distribution: Normal | None = None
        self._last_base_action: torch.Tensor | None = None
        self._last_delta_action: torch.Tensor | None = None
        Normal.set_default_validate_args = False

    @property
    def actor(self):
        """Compatibility accessor used by existing FALCON diagnostics."""
        return self.adapter

    @property
    def std(self):
        # The official exploration scale is frozen along with the actor.
        return self.base_actor.std

    @property
    def action_mean(self) -> torch.Tensor:
        if self.distribution is None:
            raise RuntimeError("distribution has not been initialized")
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        if self.distribution is None:
            raise RuntimeError("distribution has not been initialized")
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        if self.distribution is None:
            raise RuntimeError("distribution has not been initialized")
        return self.distribution.entropy().sum(dim=-1)

    def train(self, mode: bool = True):
        # Keep the frozen base deterministic even when PPO puts the wrapper in
        # train mode.  The official network has no intended training-time
        # stochastic layers, but this also protects future config changes.
        super().train(mode)
        self.base_actor.eval()
        return self

    def reset(self, dones=None) -> None:
        """Match the upstream PPOActor lifecycle hook; the adapter is stateless."""

        del dones

    def component_actions(self, actor_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if actor_obs.shape[-1] != OBSERVATION_DIM:
            raise ValueError(f"expected (..., {OBSERVATION_DIM}) actor observation")
        neutral = neutralize_reference_observation(actor_obs)
        if self.train_base_actor:
            base_action = self.base_actor.act_inference(neutral)
        else:
            with torch.no_grad():
                base_action = self.base_actor.act_inference(neutral)
        delta_action = self.adapter(actor_obs)
        if self.freeze_custom_reference_output and self.action_dim == UPPER_ACTION_DIM:
            custom = custom_reference_mask(actor_obs)
            delta_action = torch.where(custom.unsqueeze(-1), torch.zeros_like(delta_action), delta_action)
        self._last_base_action = base_action
        self._last_delta_action = delta_action
        return base_action, delta_action

    def effective_actions(
        self,
        actor_obs: torch.Tensor,
        base_action: torch.Tensor,
        delta_action: torch.Tensor,
    ) -> torch.Tensor:
        """Combine actions while preserving absolute custom references.

        The official actor remains the complete lower-body locomotion teacher.
        On custom absolute-reference channels its output is canceled, so a
        zero adapter means exactly ``q_reference`` rather than an OOD offset
        from the frozen actor.  q0/anchor observations retain the complete
        official action, including upper-body residual behavior.
        """

        combined = base_action + delta_action
        if not self.cancel_base_reference_channels:
            return combined
        custom = custom_reference_mask(actor_obs)
        if self.action_dim == LOWER_ACTION_DIM:
            waist = 14
            combined = combined.clone()
            combined[..., waist] = torch.where(custom, delta_action[..., waist], combined[..., waist])
            return combined
        if self.action_dim == UPPER_ACTION_DIM:
            if self.freeze_custom_reference_output:
                return torch.where(custom.unsqueeze(-1), torch.zeros_like(delta_action), combined)
            return torch.where(custom.unsqueeze(-1), delta_action, combined)
        raise AssertionError(f"unexpected action dimension {self.action_dim}")

    def update_distribution(self, actor_obs: torch.Tensor) -> None:
        base_action, delta_action = self.component_actions(actor_obs)
        mean = self.effective_actions(actor_obs, base_action, delta_action)
        base_std = self.std.to(dtype=mean.dtype, device=mean.device)
        std = mean * 0.0 + base_std
        if self.cancel_base_reference_channels:
            custom = custom_reference_mask(actor_obs)
            adapter_std = mean * 0.0 + self.custom_action_std.to(dtype=mean.dtype, device=mean.device)
            if self.action_dim == LOWER_ACTION_DIM:
                std = std.clone()
                std[..., 14] = torch.where(custom, adapter_std[..., 14], std[..., 14])
            else:
                custom_std = (
                    mean * 0.0 + self.frozen_custom_reference_std.to(dtype=mean.dtype, device=mean.device)
                    if self.freeze_custom_reference_output
                    else adapter_std
                )
                std = torch.where(custom.unsqueeze(-1), custom_std, std)
        self.distribution = Normal(mean, std)

    def act(self, actor_obs: torch.Tensor, **kwargs) -> torch.Tensor:
        self.update_distribution(actor_obs)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        if self.distribution is None:
            raise RuntimeError("distribution has not been initialized")
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, actor_obs: torch.Tensor) -> torch.Tensor:
        base_action, delta_action = self.component_actions(actor_obs)
        return self.effective_actions(actor_obs, base_action, delta_action)

    @torch.no_grad()
    def zero_output_audit(self, actor_obs: torch.Tensor) -> dict[str, float]:
        base_action, delta_action = self.component_actions(actor_obs)
        effective = self.effective_actions(actor_obs, base_action, delta_action)
        return {
            "delta_mae": float(delta_action.abs().mean().item()),
            "delta_max_abs": float(delta_action.abs().max().item()),
            "effective_action_mae_from_base": float((effective - base_action).abs().mean().item()),
            "custom_reference_fraction": float(custom_reference_mask(actor_obs).float().mean().item()),
        }


class CombinedResidualAdapterPolicy(nn.Module):
    """Deployment wrapper producing the official 29-D concatenated action."""

    def __init__(self, lower: FrozenBaseResidualAdapterActor, upper: FrozenBaseResidualAdapterActor):
        super().__init__()
        if lower.action_dim != LOWER_ACTION_DIM or upper.action_dim != UPPER_ACTION_DIM:
            raise ValueError("combined adapter branches must be 15-D and 14-D")
        self.lower = lower
        self.upper = upper

    def forward(self, actor_obs: torch.Tensor) -> torch.Tensor:
        return torch.cat((self.lower.act_inference(actor_obs), self.upper.act_inference(actor_obs)), dim=-1)


def adaptation_target_from_action(
    action_29: torch.Tensor,
    upper_reference_14: torch.Tensor,
    waist_reference: torch.Tensor,
    default_joint_pos_29: torch.Tensor,
    action_scale: float = ACTION_SCALE,
) -> torch.Tensor:
    """Build no-box adaptation PD targets from the combined residual action.

    Legs retain the official ``default + scale * action`` mapping.  The
    custom waist and upper references explicitly subtract the *signed target
    residual*.  Under the pinned FALCON action convention that signed
    residual is ``-0.25 * action``; consequently the raw action appears with
    a plus sign here.  This keeps the formula faithful while avoiding an
    accidental sign inversion of the official PD target.
    """

    if action_29.shape[-1] != ACTION_DIM:
        raise ValueError("action must be 29-D")
    target = default_joint_pos_29.to(device=action_29.device, dtype=action_29.dtype) + action_scale * action_29
    target = target.clone()
    target[..., 14] = waist_reference.to(action_29) + action_scale * action_29[..., 14]
    target[..., 15:] = upper_reference_14.to(action_29) + action_scale * action_29[..., 15:]
    return target


__all__ = [
    "ACTION_DIM",
    "ACTION_SCALE",
    "CUSTOM_ADAPTER_ACTION_STD",
    "CombinedResidualAdapterPolicy",
    "FrozenBaseResidualAdapterActor",
    "FRAME_DIM",
    "HISTORY_LENGTH",
    "LOWER_ACTION_DIM",
    "OBSERVATION_DIM",
    "UPPER_ACTION_DIM",
    "ZeroInitializedResidualAdapter",
    "adaptation_target_from_action",
    "neutralize_reference_observation",
    "custom_reference_mask",
]
