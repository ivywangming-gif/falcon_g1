"""S2M fixed-upper 12/17 Push-FALCON diagnostic.

This module is intentionally a small, self-contained migration layer over the
trusted humanoidverse FALCON task.  The physical controller still receives one
29-D action in official policy order, but the policy branch split is changed to
12 leg actions and a fixed 17-D waist/arm reference.  No historical S2J/S2K/S2L
checkpoint is imported here.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

from isaacgym.torch_utils import quat_apply, quat_rotate_inverse
from isaac_utils.rotations import quat_rotate
from humanoidverse.agents.decouple.ppo_decoupled_wbc_ma import PPOMultiActorCritic
from humanoidverse.envs.decoupled_locomotion.decoupled_locomotion_stand_height_waist_wbc_ma_diff_force import (
    LeggedRobotDecoupledLocomotionStanceHeightWBCForce,
)

from falcon_g1.cp1_7_training import build_actor_frame_torch
from falcon_g1.cp1_policy import OFFICIAL_POLICY_JOINT_ORDER
from falcon_g1.s1_push_training import recovered_actor_branch
from falcon_g1.stage_a_falcon_backend import StageAFreshPPOMultiActorCritic


OFFICIAL_ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
OFFICIAL_FALCON_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
OFFICIAL_ACTOR_OBS_DIM = 575
LEGACY_FRAME_DIM = 115
HISTORY_LENGTH = 5
LOWER_DIM = 12
UPPER_DIM = 17
ACTION_DIM = 29
S2M_EXTRA_DIM = 17 + 17 + 6 + 6
S2M_OBS_DIM = OFFICIAL_ACTOR_OBS_DIM + S2M_EXTRA_DIM

LEG_JOINT_NAMES = tuple(OFFICIAL_POLICY_JOINT_ORDER[:12])
UPPER_JOINT_NAMES = tuple(OFFICIAL_POLICY_JOINT_ORDER[12:])

# Registered static-pass S2H-Z2 posture.  The waist is deliberately neutral;
# the 14 arm values are the audited push reference and are not a neural upper
# action.  Values are absolute joint targets in the official joint-name order.
PUSH_QREF_ARM14 = torch.tensor(
    [
        -2.23556501, 0.46446710, 0.58222280, 1.41658301, 1.84728962, 0.00945506, 0.56644409,
        -2.23511835, -0.46498878, -0.57979952, 1.41673286, -1.84494585, 0.00895320, -0.56663642,
    ], dtype=torch.float32,
)
FIXED_UPPER_TARGET = torch.cat((torch.zeros(3), PUSH_QREF_ARM14), dim=0)


def module_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        tensor = value.detach().contiguous().cpu()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _linear_layers(module: nn.Module) -> list[nn.Linear]:
    return [layer for layer in module.layers if isinstance(layer, nn.Linear)]


class S2MLowerActorNet(nn.Module):
    """621-D task-aware actor with an explicit official trunk warm-start."""

    def __init__(self, input_dim: int = S2M_OBS_DIM, output_dim: int = LOWER_DIM):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Linear(input_dim, 512), nn.ELU(),
                nn.Linear(512, 256), nn.ELU(),
                nn.Linear(256, 128), nn.ELU(),
                nn.Linear(128, output_dim),
            ]
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.shape[-1] != S2M_OBS_DIM:
            raise ValueError(f"S2M lower observation must end in {S2M_OBS_DIM}, got {tuple(observation.shape)}")
        value = observation
        for layer in self.layers:
            value = layer(value)
        return value


class S2MGaussianLowerActor(nn.Module):
    """PPO-compatible Gaussian wrapper around the 12-D lower actor."""

    def __init__(self, network: S2MLowerActorNet, initial_std: torch.Tensor):
        super().__init__()
        self.actor = network
        std = torch.as_tensor(initial_std, dtype=torch.float32).flatten()
        if tuple(std.shape) != (LOWER_DIM,):
            raise ValueError(f"S2M lower std shape must be {(LOWER_DIM,)}, got {tuple(std.shape)}")
        self.std = nn.Parameter(std.clamp_min(1.0e-4).clone())
        self.distribution: Normal | None = None
        Normal.set_default_validate_args = False

    def reset(self, dones=None):
        del dones

    def update_distribution(self, observation: torch.Tensor):
        mean = self.actor(observation)
        self.distribution = Normal(mean, mean * 0.0 + self.std.clamp(1.0e-4, 1.0))

    def act(self, observation: torch.Tensor, **kwargs) -> torch.Tensor:
        del kwargs
        self.update_distribution(observation)
        assert self.distribution is not None
        return self.distribution.sample()

    def act_inference(self, observation: torch.Tensor) -> torch.Tensor:
        return self.actor(observation)

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.log_prob(actions).sum(dim=-1)

    @property
    def action_mean(self) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.entropy().sum(dim=-1)


class S2MFixedUpperActor(nn.Module):
    """A deterministic non-neural upper branch (17 zero residuals)."""

    def __init__(self, action_dim: int = UPPER_DIM, std: float = 0.6):
        super().__init__()
        # An inert, non-trainable scalar keeps the upstream optimizer/checkpoint
        # schema usable; it is not connected to the action or loss.
        self.register_parameter("contract_token", nn.Parameter(torch.zeros(1), requires_grad=False))
        self.register_buffer("std_buffer", torch.full((action_dim,), float(std)))
        self.action_dim = int(action_dim)
        self.distribution: Normal | None = None
        Normal.set_default_validate_args = False

    @property
    def std(self):
        return self.std_buffer

    def reset(self, dones=None):
        del dones

    def update_distribution(self, observation: torch.Tensor):
        mean = torch.zeros(observation.shape[0], self.action_dim, device=observation.device, dtype=observation.dtype)
        self.distribution = Normal(mean, mean * 0.0 + self.std_buffer.to(observation))

    def act(self, observation: torch.Tensor, **kwargs) -> torch.Tensor:
        del kwargs
        self.update_distribution(observation)
        # Upper action is always zero: the fixed 17-D absolute reference is
        # applied once by the official residual-upper PD path.
        return torch.zeros(observation.shape[0], self.action_dim, device=observation.device, dtype=observation.dtype)

    def act_inference(self, observation: torch.Tensor) -> torch.Tensor:
        return torch.zeros(observation.shape[0], self.action_dim, device=observation.device, dtype=observation.dtype)

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        assert self.distribution is not None
        return self.distribution.log_prob(actions).sum(dim=-1)

    @property
    def action_mean(self):
        assert self.distribution is not None
        return self.distribution.mean

    @property
    def action_std(self):
        assert self.distribution is not None
        return self.distribution.stddev

    @property
    def entropy(self):
        assert self.distribution is not None
        return self.distribution.entropy().sum(dim=-1)


class S2MCritic(nn.Module):
    def __init__(self, input_dim: int = S2M_OBS_DIM):
        super().__init__()
        self.critic = nn.Sequential(
            nn.Linear(input_dim, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 1),
        )

    def reset(self, dones=None):
        del dones

    def evaluate(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.shape[-1] != S2M_OBS_DIM:
            raise ValueError(f"S2M critic observation must end in {S2M_OBS_DIM}")
        return self.critic(observation)


def _payload_std(payload: dict[str, Any], dim: int) -> torch.Tensor:
    value = payload.get("actor_state_dict", {}).get("std")
    if value is None:
        raise RuntimeError("S2M_OFFICIAL_STD_MISSING")
    value = torch.as_tensor(value, dtype=torch.float32).flatten()
    if value.numel() < dim:
        raise RuntimeError("S2M_OFFICIAL_STD_DIMENSION_MISMATCH")
    return value[:dim].clone()


def build_warmstarted_lower(payload: dict[str, Any], device: str | torch.device) -> tuple[S2MLowerActorNet, dict[str, Any]]:
    """Copy official trunk and leg output rows only; reject silent partial loads."""
    if payload.get("official_onnx_sha256") != OFFICIAL_ONNX_SHA256:
        raise RuntimeError("S2M_OFFICIAL_ONNX_PROVENANCE_MISMATCH")
    if payload.get("body_key") != "lower_body" or int(payload.get("action_dim", -1)) != 15:
        raise RuntimeError("S2M_OFFICIAL_LOWER_DIMENSION_MISMATCH")
    if int(payload.get("actor_observation_dim", -1)) != OFFICIAL_ACTOR_OBS_DIM:
        raise RuntimeError("S2M_OFFICIAL_OBSERVATION_DIMENSION_MISMATCH")
    old = recovered_actor_branch(payload)
    new = S2MLowerActorNet().to(device)
    old_layers = _linear_layers(old)
    new_layers = _linear_layers(new)
    expected_old = [(512, 575), (256, 512), (128, 256), (15, 128)]
    expected_new = [(512, S2M_OBS_DIM), (256, 512), (128, 256), (12, 128)]
    if [tuple(x.weight.shape) for x in old_layers] != expected_old:
        raise RuntimeError("S2M_OFFICIAL_LOWER_ARCHITECTURE_MISMATCH")
    if [tuple(x.weight.shape) for x in new_layers] != expected_new:
        raise RuntimeError("S2M_NEW_LOWER_ARCHITECTURE_MISMATCH")
    with torch.no_grad():
        new_layers[0].weight.zero_()
        new_layers[0].weight[:, :OFFICIAL_ACTOR_OBS_DIM].copy_(old_layers[0].weight)
        new_layers[0].bias.copy_(old_layers[0].bias)
        for old_layer, new_layer in zip(old_layers[1:3], new_layers[1:3]):
            new_layer.weight.copy_(old_layer.weight)
            new_layer.bias.copy_(old_layer.bias)
        # Explicitly retain rows 0:12 (both legs) and discard old waist rows
        # 12:15.  This is a named, audited migration—not strict=False loading.
        new_layers[3].weight.copy_(old_layers[3].weight[:LOWER_DIM])
        new_layers[3].bias.copy_(old_layers[3].bias[:LOWER_DIM])
    probe = torch.randn(17, OFFICIAL_ACTOR_OBS_DIM, device=device)
    extended = torch.cat((probe, torch.zeros(17, S2M_OBS_DIM - OFFICIAL_ACTOR_OBS_DIM, device=device)), dim=-1)
    with torch.no_grad():
        expected = old.to(device)(probe)[:, :LOWER_DIM]
        actual = new(extended)
    max_delta = float((expected - actual).abs().max().item())
    if max_delta > 1.0e-5:
        raise RuntimeError(f"S2M_WARMSTART_REGRESSION:{max_delta}")
    metadata = {
        "mode": "explicit_official_trunk_plus_output_rows_0_11",
        "discarded_output_rows": [12, 13, 14],
        "discarded_output_semantics": "waist_yaw_roll_pitch",
        "input_prefix_copied": OFFICIAL_ACTOR_OBS_DIM,
        "input_extra_columns_zero_initialized": S2M_OBS_DIM - OFFICIAL_ACTOR_OBS_DIM,
        "probe_max_abs_delta": max_delta,
        "official_actor_file_sha256": None,
    }
    return new, metadata


class S2MFixedPushTask(LeggedRobotDecoupledLocomotionStanceHeightWBCForce):
    """Official FALCON physics with a fixed 17-D upper push target."""

    def __init__(self, config, device):
        self._s2m_bootstrap = True
        super().__init__(config, device)
        self.fixed_upper_target = FIXED_UPPER_TARGET.to(self.device)
        self._s2m_set_commands(torch.arange(self.num_envs, device=self.device))
        self.ref_upper_dof_pos.copy_(self.fixed_upper_target.unsqueeze(0).expand(self.num_envs, -1))
        self._s2m_bootstrap = False

    def _init_buffers(self):
        super()._init_buffers()
        # The parent creates ref_upper_dof_pos using upper_body_actions_dim;
        # config has already been changed to 17 before construction.
        if tuple(self.ref_upper_dof_pos.shape) != (self.num_envs, UPPER_DIM):
            raise RuntimeError(f"S2M_UPPER_REFERENCE_SHAPE:{tuple(self.ref_upper_dof_pos.shape)}")
        self.s2m_current_action_official = torch.zeros(self.num_envs, ACTION_DIM, device=self.device)
        self.s2m_previous_action_official = torch.zeros_like(self.s2m_current_action_official)
        self.s2m_legacy_history = torch.zeros(self.num_envs, OFFICIAL_ACTOR_OBS_DIM, device=self.device)
        self.s2m_target_palm_pos_body = torch.zeros(self.num_envs, 2, 3, device=self.device)
        self.s2m_target_palm_normal_body = torch.zeros(self.num_envs, 2, 3, device=self.device)
        self.s2m_target_initialized = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.s2m_trace_vx = torch.zeros(self.num_envs, 150, device=self.device)
        self.s2m_trace_roll = torch.zeros_like(self.s2m_trace_vx)
        self.s2m_trace_pitch = torch.zeros_like(self.s2m_trace_vx)
        self.s2m_trace_pos = torch.zeros(self.num_envs, 150, device=self.device)
        self.s2m_trace_normal = torch.zeros_like(self.s2m_trace_pos)
        self.s2m_trace_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.s2m_fall_events = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.s2m_last_palm_pos_error = torch.zeros(self.num_envs, device=self.device)
        self.s2m_last_palm_normal_error_deg = torch.zeros(self.num_envs, device=self.device)
        self.s2m_last_palm_quality = torch.zeros(self.num_envs, device=self.device)
        # Derive all action/state permutations from runtime joint names.
        runtime_names = tuple(str(x) for x in self.dof_names)
        if set(runtime_names) != set(OFFICIAL_POLICY_JOINT_ORDER) or len(runtime_names) != ACTION_DIM:
            raise RuntimeError("S2M_RUNTIME_JOINT_NAME_SET_MISMATCH")
        self.s2m_sim_to_official = torch.tensor(
            [OFFICIAL_POLICY_JOINT_ORDER.index(name) for name in runtime_names], dtype=torch.long, device=self.device
        )
        inverse = torch.empty(ACTION_DIM, dtype=torch.long, device=self.device)
        inverse[self.s2m_sim_to_official] = torch.arange(ACTION_DIM, device=self.device)
        self.s2m_official_to_sim = inverse
        if tuple(self.lower_dof_names) != LEG_JOINT_NAMES:
            raise RuntimeError("S2M_LOWER_NAME_ORDER_MISMATCH")
        if tuple(self.upper_dof_names) != UPPER_JOINT_NAMES:
            raise RuntimeError("S2M_UPPER_NAME_ORDER_MISMATCH")
        if set(self.lower_dof_indices) & set(self.waist_dof_indices):
            raise RuntimeError("S2M_WAIST_LEAKED_INTO_LOWER")
        self.s2m_palm_link_indices = (int(self.left_hand_link_index), int(self.right_hand_link_index))

    def _s2m_set_commands(self, env_ids: torch.Tensor):
        if env_ids.numel() == 0:
            return
        self.commands[env_ids, 0] = 0.3
        self.commands[env_ids, 1:4] = 0.0
        self.commands[env_ids, 4] = 1.0
        self.tapping_in_place[env_ids, 0] = 1.0
        self.commands[env_ids, 5:8] = 0.0
        self.commands[env_ids, 8] = float(self.config.rewards.desired_base_height)

    def _resample_commands(self, env_ids):
        self._s2m_set_commands(env_ids)

    def _update_tasks_callback(self):
        # Run official task callback first (for counters/standard bookkeeping),
        # then restore the fixed command contract after its heading/scaling code.
        super()._update_tasks_callback()
        self._s2m_set_commands(torch.arange(self.num_envs, device=self.device))

    def _pre_compute_observations_callback(self, debug=False):
        # The trusted diff-force task's terminal callback has no debug
        # parameter; its intermediate stand-task callback does.  Call the
        # resolved parent contract without forwarding the optional argument.
        del debug
        super()._pre_compute_observations_callback()
        self.ref_upper_dof_pos.copy_(self.fixed_upper_target.unsqueeze(0).expand(self.num_envs, -1))

    def _pre_physics_step(self, actions):
        if actions.shape[-1] == LOWER_DIM:
            official = torch.cat((actions, torch.zeros(actions.shape[0], UPPER_DIM, device=actions.device, dtype=actions.dtype)), dim=-1)
        elif actions.shape[-1] == ACTION_DIM:
            official = actions
            # A fixed upper target is not an action.  Reject accidental nonzero
            # upper residuals instead of silently changing the experiment.
            if bool(torch.any(torch.abs(official[:, LOWER_DIM:]) > 1.0e-7)):
                raise RuntimeError("S2M_FIXED_UPPER_RECEIVED_NONZERO_RESIDUAL")
        else:
            raise ValueError(f"S2M_ACTION_SHAPE:{tuple(actions.shape)}")
        official = torch.nan_to_num(official)
        self.s2m_current_action_official.copy_(official.detach())
        # Parent WBC expects simulator/articulation order; convert by names.
        simulator_actions = official[:, self.s2m_sim_to_official]
        super()._pre_physics_step(simulator_actions)

    def _reset_dofs(self, env_ids, target_state=None):
        super()._reset_dofs(env_ids, target_state)
        if env_ids.numel() == 0:
            return
        upper_idx = torch.as_tensor(self.upper_dof_indices, dtype=torch.long, device=self.device)
        target = self.fixed_upper_target.unsqueeze(0).expand(env_ids.numel(), -1)
        self.simulator.dof_pos[env_ids.unsqueeze(1), upper_idx.unsqueeze(0)] = target
        self.simulator.dof_vel[env_ids.unsqueeze(1), upper_idx.unsqueeze(0)] = 0.0

    def reset_envs_idx(self, env_ids, target_states=None, target_buf=None):
        if len(env_ids) == 0:
            return
        super().reset_envs_idx(env_ids, target_states=target_states, target_buf=target_buf)
        self.s2m_current_action_official[env_ids] = 0.0
        self.s2m_previous_action_official[env_ids] = 0.0
        self.s2m_legacy_history[env_ids] = 0.0
        self.s2m_target_initialized[env_ids] = False
        self.s2m_trace_vx[env_ids] = 0.0
        self.s2m_trace_roll[env_ids] = 0.0
        self.s2m_trace_pitch[env_ids] = 0.0
        self.s2m_trace_pos[env_ids] = 0.0
        self.s2m_trace_normal[env_ids] = 0.0
        self.s2m_trace_count[env_ids] = 0

    def _palm_body_state(self):
        root = self.simulator.robot_root_states[:, :3]
        anchors = []
        normals = []
        unit_x = torch.zeros(self.num_envs, 3, device=self.device)
        unit_x[:, 0] = 1.0
        for index in self.s2m_palm_link_indices:
            pos_w = self.simulator._rigid_body_pos[:, index, :3]
            quat = self.simulator._rigid_body_rot[:, index, :]
            anchors.append(quat_rotate_inverse(self.base_quat, pos_w - root))
            normal_w = quat_apply(quat, unit_x)
            normals.append(quat_rotate_inverse(self.base_quat, normal_w))
        return torch.stack(anchors, dim=1), torch.nn.functional.normalize(torch.stack(normals, dim=1), dim=-1)

    def _compute_observations(self):
        # Preserve the exact official 575-D prefix (five 115-D frames), then
        # append target17 + actual17 + bilateral position/normal errors.
        dof_pos_official = self.simulator.dof_pos[:, self.s2m_official_to_sim]
        dof_vel_official = self.simulator.dof_vel[:, self.s2m_official_to_sim]
        default_official = self.default_dof_pos[:, self.s2m_official_to_sim].expand(self.num_envs, -1)
        legacy_fields = {
            "actions": self.s2m_current_action_official,
            "base_ang_vel": self.base_ang_vel,
            "command_ang_vel": self.commands[:, 2:3],
            "command_base_height": self.commands[:, 8:9],
            "command_lin_vel": self.commands[:, :2],
            "command_stand": self.commands[:, 4:5],
            "command_waist_dofs": self.commands[:, 5:8],
            "dof_pos": dof_pos_official - default_official,
            "dof_vel": dof_vel_official,
            "projected_gravity": self.projected_gravity,
            # The old official 575-D branch saw arms only.  Full waist+arms is
            # appended explicitly below, so old input columns remain exact.
            "ref_upper_dof_pos": self.fixed_upper_target[3:].unsqueeze(0).expand(self.num_envs, -1),
        }
        legacy_frame = build_actor_frame_torch(legacy_fields)
        self.s2m_legacy_history = torch.cat((self.s2m_legacy_history[:, LEGACY_FRAME_DIM:], legacy_frame), dim=-1)

        palm_pos, palm_normal = self._palm_body_state()
        fresh = ~self.s2m_target_initialized
        if torch.any(fresh):
            self.s2m_target_palm_pos_body[fresh] = palm_pos[fresh].detach()
            self.s2m_target_palm_normal_body[fresh] = palm_normal[fresh].detach()
            self.s2m_target_initialized[fresh] = True
        pos_error = palm_pos - self.s2m_target_palm_pos_body
        normal_error = palm_normal - self.s2m_target_palm_normal_body
        pos_norm = torch.linalg.vector_norm(pos_error, dim=-1).mean(dim=-1)
        normal_cos = torch.clamp((palm_normal * self.s2m_target_palm_normal_body).sum(dim=-1), -1.0, 1.0)
        normal_deg = torch.rad2deg(torch.acos(normal_cos)).mean(dim=-1)
        quality = torch.exp(-pos_norm / 0.05) * torch.exp(-normal_deg / 15.0)
        self.s2m_last_palm_pos_error.copy_(pos_norm.detach())
        self.s2m_last_palm_normal_error_deg.copy_(normal_deg.detach())
        self.s2m_last_palm_quality.copy_(quality.detach())

        target17 = self.fixed_upper_target.unsqueeze(0).expand(self.num_envs, -1)
        actual17 = self.simulator.dof_pos[:, self.upper_dof_indices]
        extras = torch.cat((target17, actual17, pos_error.reshape(self.num_envs, -1), normal_error.reshape(self.num_envs, -1)), dim=-1)
        obs = torch.cat((self.s2m_legacy_history, extras), dim=-1)
        if tuple(obs.shape) != (self.num_envs, S2M_OBS_DIM) or not bool(torch.isfinite(obs).all()):
            raise RuntimeError(f"S2M_OBSERVATION_CONTRACT:{tuple(obs.shape)}")
        self.obs_buf_dict["actor_obs"] = obs
        self.obs_buf_dict["critic_obs"] = obs

        # Rolling canary telemetry is updated after every physical control step.
        self.s2m_trace_vx = torch.cat((self.s2m_trace_vx[:, 1:], self.base_lin_vel[:, 0:1]), dim=-1)
        self.s2m_trace_roll = torch.cat((self.s2m_trace_roll[:, 1:], self.rpy[:, 0:1]), dim=-1)
        self.s2m_trace_pitch = torch.cat((self.s2m_trace_pitch[:, 1:], self.rpy[:, 1:2]), dim=-1)
        self.s2m_trace_pos = torch.cat((self.s2m_trace_pos[:, 1:], pos_norm[:, None]), dim=-1)
        self.s2m_trace_normal = torch.cat((self.s2m_trace_normal[:, 1:], normal_deg[:, None]), dim=-1)
        self.s2m_trace_count.clamp_(max=self.s2m_trace_vx.shape[1])
        self.s2m_trace_count += 1
        self.log_dict["s2m_palm_position_error_m"] = pos_norm
        self.log_dict["s2m_palm_normal_error_deg"] = normal_deg
        self.log_dict["s2m_palm_quality_raw"] = quality
        self.log_dict["s2m_upper_target_actual_error_rad"] = torch.linalg.vector_norm(actual17 - target17, dim=-1)

    def _reward_s2m_palm_geometry(self):
        # Weak shared term: scale is configured to 0.15 before the parent
        # dt multiplication, so its weighted contribution is bounded and
        # remains a small fraction of locomotion reward.
        self.log_dict["s2m_reward_raw_palm_geometry"] = self.s2m_last_palm_quality
        self.log_dict["s2m_reward_weighted_palm_geometry"] = self.s2m_last_palm_quality * self.reward_scales.get("s2m_palm_geometry", 0.0)
        return self.s2m_last_palm_quality

    def _check_termination(self):
        super()._check_termination()
        if hasattr(self, "s2m_fall_events"):
            self.s2m_fall_events += (self.reset_buf.bool() & ~self.time_out_buf).long()

    def s2m_canary_metrics(self) -> dict[str, Any]:
        count = self.s2m_trace_count.clamp_min(1).to(torch.float32)
        tail = min(100, self.s2m_trace_vx.shape[1])
        vx = self.s2m_trace_vx[:, -tail:]
        roll = self.s2m_trace_roll[:, -tail:]
        pitch = self.s2m_trace_pitch[:, -tail:]
        pos = self.s2m_trace_pos[:, -tail:]
        normal = self.s2m_trace_normal[:, -tail:]
        return {
            "root_vx_last_window_mps": float(vx.mean().item()),
            "base_roll_peak_deg": float(torch.rad2deg(roll).abs().max().item()),
            "base_pitch_peak_deg": float(torch.rad2deg(pitch).abs().max().item()),
            "palm_position_error_m": float(pos.mean().item()),
            "palm_normal_error_deg": float(normal.mean().item()),
            "fall_events": int(self.s2m_fall_events.sum().item()),
            "fixed_upper_target_dim": UPPER_DIM,
            "upper_residual_max_abs": 0.0,
            "palm_quality_raw": float(self.s2m_last_palm_quality.mean().item()),
            "pass": bool(
                int(self.s2m_fall_events.sum().item()) == 0
                and 0.24 <= float(vx.mean().item()) <= 0.36
                and float(pos.mean().item()) <= 0.05
                and float(normal.mean().item()) <= 15.0
            ),
        }

    def compose_full_action(self, lower_action: torch.Tensor) -> torch.Tensor:
        """Compose the physical 29-D action without any upper neural output."""
        if tuple(lower_action.shape) != (self.num_envs, LOWER_DIM):
            raise ValueError(f"S2M_LOWER_ACTION_SHAPE:{tuple(lower_action.shape)}")
        return torch.cat((lower_action, torch.zeros(self.num_envs, UPPER_DIM, device=lower_action.device, dtype=lower_action.dtype)), dim=-1)

    def s2m_contract_snapshot(self) -> dict[str, Any]:
        lower = [str(x) for x in self.lower_dof_names]
        upper = [str(x) for x in self.upper_dof_names]
        return {
            "status": "PASS" if lower == list(LEG_JOINT_NAMES) and upper == list(UPPER_JOINT_NAMES) and not (set(lower) & set(("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"))) else "FAIL",
            "lower_dim": LOWER_DIM,
            "upper_dim": UPPER_DIM,
            "physical_action_dim": ACTION_DIM,
            "lower_joint_names": lower,
            "upper_joint_names": upper,
            "lower_sim_indices": [int(x) for x in self.lower_dof_indices],
            "upper_sim_indices": [int(x) for x in self.upper_dof_indices],
            "waist_sim_indices": [int(x) for x in self.waist_dof_indices],
            # These are the underlying Isaac articulation ids.  simulator.dof_pos
            # is already sliced into config order; retaining both lists makes
            # the physical permutation auditable rather than implying identity.
            "physical_articulation_ids": [int(x) for x in self.simulator.dof_ids],
            "physical_articulation_names": [str(x) for x in self.simulator.dof_names],
            "waist_in_lower": bool(set(self.lower_dof_indices) & set(self.waist_dof_indices)),
            "sim_to_official": [int(x) for x in self.s2m_sim_to_official.detach().cpu()],
            "official_to_sim": [int(x) for x in self.s2m_official_to_sim.detach().cpu()],
            "fixed_upper_target": self.fixed_upper_target.detach().cpu().tolist(),
            "upper_action_semantics": "17-D zero residual; fixed absolute ref_upper_dof_pos drives PD once",
            "command": [0.3, 0.0, 0.0],
            "walking_flag": 1,
            "box": False,
            "contact": False,
            "force": False,
            "observation_dim": S2M_OBS_DIM,
            "observation_extra": "upper17 target + actual upper17 + bilateral palm position/normal error",
        }

    def stage_a_distribution(self):
        return {"S2M_fixed_push_upper": int(self.num_envs), "upper_target_in_training_distribution": True}

    def stage_a_command_summary(self):
        return {"count": int(self.num_envs), "command_vx_mps": 0.3, "walking_flag": 1, "upper_mode": "fixed_17D"}


class S2MFixedUpperPPO(StageAFreshPPOMultiActorCritic):
    """Lower PPO + fixed upper branch, retaining separate critics/storage."""

    def _setup_models_and_optimizer(self):
        self.actors = nn.ModuleDict({
            "lower_body": S2MGaussianLowerActor(S2MLowerActorNet(), torch.full((LOWER_DIM,), float(self.config.init_noise_std.lower_body))).to(self.device),
            "upper_body": S2MFixedUpperActor(UPPER_DIM, float(self.config.init_noise_std.upper_body)).to(self.device),
        })
        self.critics = nn.ModuleDict({"lower_body": S2MCritic().to(self.device), "upper_body": S2MCritic().to(self.device)})
        self.actor_learning_rates = {"lower_body": float(self.actor_learning_rate), "upper_body": 0.0}
        self.critic_learning_rates = {"lower_body": float(self.critic_learning_rate), "upper_body": float(self.critic_learning_rate)}
        self.actor_optimizers = {
            "lower_body": optim.AdamW(self.actors["lower_body"].parameters(), lr=self.actor_learning_rates["lower_body"], weight_decay=float(self.config.get("weight_decay", 0.01))),
            # Keep an inert optimizer entry so the upstream checkpoint schema is
            # complete; the fixed actor has no trainable parameters.
            "upper_body": optim.AdamW([self.actors["upper_body"].contract_token], lr=1.0e-12, weight_decay=0.0),
        }
        self.critic_optimizers = {
            key: optim.AdamW(self.critics[key].parameters(), lr=self.critic_learning_rates[key], weight_decay=float(self.config.get("weight_decay", 0.01)))
            for key in ("lower_body", "upper_body")
        }

    def set_actor_branch_updates_enabled(self, lower_body: bool, upper_body: bool):
        super().set_actor_branch_updates_enabled(bool(lower_body), False)
        for parameter in self.actors["upper_body"].parameters():
            parameter.requires_grad_(False)

    def _update_ppo(self, policy_state_dict, loss_dict, key):
        if key != "upper_body":
            return super()._update_ppo(policy_state_dict, loss_dict, key)
        # The fixed upper branch contributes a separate critic but no actor
        # gradient/update.  Its action/log-prob contract remains observable.
        actor_loss, critic_loss, value_loss, surrogate_loss, entropy_loss, kl_mean = self._compute_ppo_loss(policy_state_dict, key)
        self.critic_optimizers[key].zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_grad = float(nn.utils.clip_grad_norm_(self.critics[key].parameters(), self.max_grad_norm).item())
        self.critic_optimizers[key].step()
        self.last_grad_norm[key] = {"actor": 0.0, "critic": critic_grad}
        loss_dict["Value_" + key] += float(value_loss.detach())
        loss_dict["Surrogate_" + key] += float(surrogate_loss.detach())
        loss_dict["Entropy_" + key] += float(entropy_loss.detach())
        loss_dict["KL_" + key] += float(kl_mean.detach())
        return loss_dict

    def load_official_lower(self, payload: dict[str, Any], source_path: Path | None = None) -> dict[str, Any]:
        network, metadata = build_warmstarted_lower(payload, self.device)
        self.actors["lower_body"].actor.load_state_dict(network.state_dict(), strict=True)
        self.actors["lower_body"].std.data.copy_(_payload_std(payload, LOWER_DIM).to(self.device))
        metadata["official_actor_file_sha256"] = file_sha256(source_path) if source_path is not None else None
        metadata["official_onnx_sha256"] = OFFICIAL_ONNX_SHA256
        metadata["falcon_commit"] = OFFICIAL_FALCON_COMMIT
        return metadata


__all__ = [
    "ACTION_DIM", "LOWER_DIM", "UPPER_DIM", "S2M_OBS_DIM", "S2MFixedPushTask",
    "S2MFixedUpperPPO", "S2MFixedUpperActor", "S2MLowerActorNet", "build_warmstarted_lower",
    "FIXED_UPPER_TARGET", "LEG_JOINT_NAMES", "UPPER_JOINT_NAMES", "module_sha256",
]
