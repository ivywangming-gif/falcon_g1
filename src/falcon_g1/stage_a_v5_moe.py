"""Stage-A V5 hard-routed pushing-locomotion experts.

V5 deliberately does not fine-tune the recovered official FALCON lower
actor.  q0/default observations are routed to an immutable exact expert;
the complete copied lower network is trainable only on the direct-final
pushing task.  The push branch receives an extra 11-D live stability state,
but the frozen 575-D FALCON actor interface is never altered.
"""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

from falcon_g1.cp1_policy import OFFICIAL_POLICY_JOINT_ORDER
from falcon_g1.stage_a_falcon_backend import StageAFreshPPOMultiActorCritic, StageANoBoxTask
from falcon_g1.stage_a_residual_adapter import (
    LOWER_ACTION_DIM,
    OBSERVATION_DIM,
    UPPER_ACTION_DIM,
    custom_reference_mask,
)


V5_STABILITY_DIM = 11
V5_BANK_DEFAULT = Path(
    "/root/autodl-tmp/robotics/runs/"
    "stage_a_v3b_sim_native_dynamics_fast_policy_prep_20260810_152500/"
    "q0_official_raw_physx_raw_physx_trace.npz"
)


def _finite(value: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(value, nan=0.0, posinf=5.0, neginf=-5.0)


def _quat_wxyz_to_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    """Vectorized scalar-first quaternion to world rotation matrix."""

    q = quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True).clamp_min(1.0e-8)
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack(
        (
            1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w),
            2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w),
            2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*q.shape[:-1], 3, 3)


class StageAV5MoEPushTask(StageANoBoxTask):
    """Direct-final-reset V5 task with q0 gait-phase initialization.

    It reuses Stage-A's calibrated palm FK, native FALCON PD/action mapping,
    no-force setup, and persistent reference callback.  The only new reset
    distribution is a stored, verified q0 vx=.3 gait phase: lower/root state
    comes from that trace; waist and arms are then overwritten with the
    immutable V5 final target for push environments.
    """

    def __init__(self, config, device):
        if not bool(config.get("stage_a", {}).get("v5_moe_enabled", False)):
            raise ValueError("V5_MOE_TASK_REQUIRES_EXPLICIT_ENABLE")
        if bool(config.get("stage_a", {}).get("v4_constrained_forward", False)):
            raise ValueError("V5_MOE_MUST_NOT_ENABLE_V4_CONSTRAINTS")
        super().__init__(config, device)
        stage = config.stage_a
        if self.stage_a_mode != "RESIDUAL_ADAPTER":
            raise ValueError("V5_MOE_REQUIRES_RESIDUAL_ADAPTER_TARGET_SEMANTICS")
        if self._stage_a_transition_enabled:
            raise ValueError("V5_MOE_REQUIRES_DIRECT_FINAL_RESET_NO_TRANSITION")
        if not self._stage_a_palm_aux_enabled:
            raise ValueError("V5_MOE_REQUIRES_CALIBRATED_PHYSICAL_PALM_TARGET")
        self._v5_bank_path = Path(stage.get("v5_q0_gait_bank", V5_BANK_DEFAULT)).resolve()
        self._v5_bank_min_s = float(stage.get("v5_q0_gait_bank_min_s", 5.0))
        self._v5_bank_max_s = float(stage.get("v5_q0_gait_bank_max_s", 9.0))
        self._v5_load_q0_gait_bank()
        self.stage_a_v5_bank_index = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.stage_a_v5_initial_root_x = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.stage_a_v5_previous_contact = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
        self.stage_a_v5_previous_ref_contact = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
        self._stage_a_v5_state_cache = None
        self._stage_a_v5_gait_cache = None
        self.stage_a_v5_state_provenance = "not_computed"

    def _stage_a_assign(self, env_ids: torch.Tensor) -> None:
        """Fixed direct-final 70/30 push/q0 routing distribution."""

        if env_ids.numel() == 0:
            return
        draw = torch.rand(len(env_ids), device=self.device)
        kinds = torch.full(
            (len(env_ids),), self._RESIDUAL_ADAPTER_ADAPTATION, dtype=torch.long, device=self.device
        )
        kinds[draw < self.stage_a_anchor_total] = self._Q0_VX03
        self.stage_a_kind[env_ids] = kinds
        self.stage_a_adaptation_mask[env_ids] = kinds == self._RESIDUAL_ADAPTER_ADAPTATION
        self.stage_a_alpha[env_ids] = 1.0
        self.stage_a_waist_fraction[env_ids] = 1.0
        self.stage_a_velocity_level[env_ids] = 0.3
        self.stage_a_transition_progress[env_ids] = 1.0
        self.stage_a_resample_count += 1
        self._stage_a_refresh_target_buffers()

    def _stage_a_apply_persistent_commands(self) -> None:
        """Keep V5's direct-final refs and vx=.3 every control step."""

        super()._stage_a_apply_persistent_commands()
        if not hasattr(self, "stage_a_kind"):
            return
        custom = self.stage_a_adaptation_mask | (self.stage_a_kind == self._Q0_VX03)
        if torch.any(custom):
            self.commands[custom, 0] = 0.3
            self.commands[custom, 1:3] = 0.0
            self.commands[custom, 4] = 1.0
            self.commands[custom, 5:7] = 0.0
            self.commands[custom, 8] = self.config.rewards.desired_base_height
            self.tapping_in_place[custom, 0] = 1.0
        if torch.any(self.stage_a_adaptation_mask):
            self.commands[self.stage_a_adaptation_mask, 7] = self.stage_a_adapter_waist_pitch
        q0 = self.stage_a_kind == self._Q0_VX03
        if torch.any(q0):
            self.commands[q0, 7] = 0.0
        self._stage_a_apply_persistent_ref()
        self.stage_a_waist_after_override.copy_(self.commands[:, 5:8])

    def _v5_load_q0_gait_bank(self) -> None:
        if not self._v5_bank_path.is_file():
            raise RuntimeError(f"V5_Q0_GAIT_BANK_MISSING:{self._v5_bank_path}")
        with np.load(self._v5_bank_path, allow_pickle=False) as payload:
            required = (
                "state__time_s", "state__q29_official", "state__dq29_official",
                "state__root_pos_w", "state__root_quat_w", "state__root_lin_vel_w",
                "state__root_ang_vel_w", "state__body_pos_w",
                "left__contact_count", "right__contact_count",
            )
            missing = [key for key in required if key not in payload]
            if missing:
                raise RuntimeError(f"V5_Q0_GAIT_BANK_FIELDS_MISSING:{missing}")
            time_s = np.asarray(payload["state__time_s"], dtype=np.float32)
            valid = (time_s >= self._v5_bank_min_s) & (time_s <= self._v5_bank_max_s)
            if int(valid.sum()) < 32:
                raise RuntimeError("V5_Q0_GAIT_BANK_VALID_PHASE_TOO_SHORT")
            q = np.asarray(payload["state__q29_official"], dtype=np.float32)[valid]
            dq = np.asarray(payload["state__dq29_official"], dtype=np.float32)[valid]
            root_pos = np.asarray(payload["state__root_pos_w"], dtype=np.float32)[valid]
            root_quat = np.asarray(payload["state__root_quat_w"], dtype=np.float32)[valid]
            root_lin = np.asarray(payload["state__root_lin_vel_w"], dtype=np.float32)[valid]
            root_ang = np.asarray(payload["state__root_ang_vel_w"], dtype=np.float32)[valid]
            body_pos = np.asarray(payload["state__body_pos_w"], dtype=np.float32)[valid]
            left_contact = np.asarray(payload["left__contact_count"], dtype=np.int32)[valid].reshape(int(valid.sum()), -1).max(axis=1) > 0
            right_contact = np.asarray(payload["right__contact_count"], dtype=np.int32)[valid].reshape(int(valid.sum()), -1).max(axis=1) > 0
        # The verified trace records the documented IsaacLab body ordering.
        # ankle-roll indices 18/19 are stable in that raw-trace contract.
        if body_pos.ndim != 3 or body_pos.shape[1] <= 19:
            raise RuntimeError("V5_Q0_GAIT_BANK_BODY_LAYOUT_INVALID")
        rel_foot = body_pos[:, (18, 19), :] - root_pos[:, None, :]
        self._v5_bank_q = torch.as_tensor(q, dtype=torch.float32, device=self.device)
        self._v5_bank_dq = torch.as_tensor(dq, dtype=torch.float32, device=self.device)
        self._v5_bank_root_pos = torch.as_tensor(root_pos, dtype=torch.float32, device=self.device)
        self._v5_bank_root_quat = torch.as_tensor(root_quat, dtype=torch.float32, device=self.device)
        self._v5_bank_root_lin = torch.as_tensor(root_lin, dtype=torch.float32, device=self.device)
        self._v5_bank_root_ang = torch.as_tensor(root_ang, dtype=torch.float32, device=self.device)
        self._v5_bank_foot_rel = torch.as_tensor(rel_foot, dtype=torch.float32, device=self.device)
        self._v5_bank_contact = torch.as_tensor(
            np.stack((left_contact, right_contact), axis=-1), dtype=torch.bool, device=self.device
        )
        self._v5_bank_time_s = torch.as_tensor(time_s[valid], dtype=torch.float32, device=self.device)
        self._v5_bank_origin_xy = self._v5_bank_root_pos[0, :2].clone()
        self.stage_a_v5_bank_provenance = {
            "path": str(self._v5_bank_path),
            "window_s": [self._v5_bank_min_s, self._v5_bank_max_s],
            "frames": int(self._v5_bank_q.shape[0]),
            "source": "verified official q0 vx=.3 IsaacLab/PhysX raw trace; lower/root phase state only",
            "override": "push resets replace q0 waist+upper with immutable waist6/Z072_BETA06 and set upper dq=0",
        }

    def reset_envs_idx(self, env_ids, target_states=None, target_buf=None):
        result = super().reset_envs_idx(env_ids, target_states=target_states, target_buf=target_buf)
        if len(env_ids) == 0 or not hasattr(self, "_v5_bank_q"):
            return result
        count = len(env_ids)
        selection = torch.randint(int(self._v5_bank_q.shape[0]), (count,), device=self.device)
        self.stage_a_v5_bank_index[env_ids] = selection
        q_official = self._v5_bank_q[selection].clone()
        dq_official = self._v5_bank_dq[selection].clone()
        # Both routes begin at a trusted walking gait phase. The q0 route
        # preserves its original q0 upper; only push replaces the static
        # accepted waist/upper target and upper velocity.
        push = self.stage_a_adaptation_mask[env_ids]
        if torch.any(push):
            q_official[push, 14] = self.stage_a_adapter_waist_pitch
            q_official[push, 15:] = self.stage_a_adapter_upper_target
            dq_official[push, 14:] = 0.0
        names = tuple(self.dof_names)
        if len(names) != len(OFFICIAL_POLICY_JOINT_ORDER) or set(names) != set(OFFICIAL_POLICY_JOINT_ORDER):
            raise RuntimeError("V5_SIMULATOR_JOINT_NAME_MAPPING_INVALID")
        official_to_sim = torch.as_tensor(
            [OFFICIAL_POLICY_JOINT_ORDER.index(name) for name in names], dtype=torch.long, device=self.device
        )
        self.simulator.dof_pos[env_ids] = q_official[:, official_to_sim]
        self.simulator.dof_vel[env_ids] = dq_official[:, official_to_sim]
        root = self.simulator.robot_root_states
        root[env_ids, :2] = self.env_origins[env_ids, :2] + (
            self._v5_bank_root_pos[selection, :2] - self._v5_bank_origin_xy
        )
        root[env_ids, 2] = self._v5_bank_root_pos[selection, 2]
        root[env_ids, 3:7] = self._v5_bank_root_quat[selection]
        root[env_ids, 7:10] = self._v5_bank_root_lin[selection]
        root[env_ids, 10:13] = self._v5_bank_root_ang[selection]
        self.stage_a_v5_initial_root_x[env_ids] = root[env_ids, 0]
        self.actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        self.actions_after_delay[env_ids] = 0.0
        self.last_dof_pos[env_ids] = self.simulator.dof_pos[env_ids]
        self.last_dof_vel[env_ids] = self.simulator.dof_vel[env_ids]
        self.stage_a_v5_previous_contact[env_ids] = self._v5_bank_contact[selection]
        self.stage_a_v5_previous_ref_contact[env_ids] = self._v5_bank_contact[selection]
        # In the native task loop a terminal reset happens *after* the
        # per-step persistent-reference callback, but before the next actor
        # observation is assembled.  Without this immediate reapplication a
        # just-reset q0 environment can carry the previous push upper
        # reference for one observation frame (or vice versa).  Besides
        # violating the hard MoE route contract, that would mix q0/push reward
        # attribution.  Reapply the existing Stage-A command/ref callback
        # after the new route has been assigned so reset mode, PD reference,
        # and the latest 575-D observation are atomic.
        self._stage_a_apply_persistent_commands()
        self.need_to_refresh_envs[env_ids] = True
        return result

    def _stage_a_v5_state(self) -> dict[str, torch.Tensor]:
        if self._stage_a_v5_state_cache is not None:
            return self._stage_a_v5_state_cache
        data = self.simulator._robot.data
        root = self.simulator.robot_root_states
        body_com = getattr(data, "body_com_pos_w", None)
        masses = getattr(data, "default_mass", None)
        if body_com is None or masses is None:
            # Do not hide this as a full centroidal measurement. It remains a
            # finite fallback only so a diagnostic report can expose failure.
            com = root[:, :3]
            dcom = root[:, 7:10]
            momentum = torch.zeros(self.num_envs, 3, dtype=torch.float32, device=self.device)
            self.stage_a_v5_state_provenance = "FALLBACK_ROOT_ONLY_MISSING_ArticulationData_body_com_or_mass"
        else:
            # IsaacLab keeps articulation defaults on CPU even when the live
            # body state lives on CUDA.  The stability branch must be derived
            # from the live simulated state, so explicitly materialize the
            # immutable mass constants on that state tensor's device.
            masses = masses.to(device=body_com.device, dtype=body_com.dtype)
            if masses.ndim == 1:
                masses = masses.unsqueeze(0).expand(body_com.shape[0], -1)
            total_mass = masses.sum(dim=1).clamp_min(1.0e-6)
            com = (body_com * masses.unsqueeze(-1)).sum(dim=1) / total_mass.unsqueeze(-1)
            body_vel = getattr(data, "body_com_vel_w", None)
            if body_vel is None:
                body_vel = getattr(data, "body_lin_vel_w", None)
            if body_vel is None:
                body_vel = root[:, None, 7:10].expand_as(body_com)
            # ``body_com_vel_w`` is a 6-D spatial velocity in IsaacLab
            # (linear then angular).  Centroidal translational momentum only
            # uses its linear part; ``body_lin_vel_w`` is already 3-D.
            if body_vel.shape[-1] != 3:
                body_vel = body_vel[..., :3]
            dcom = (body_vel * masses.unsqueeze(-1)).sum(dim=1) / total_mass.unsqueeze(-1)
            rel = body_com - com[:, None, :]
            momentum = torch.sum(torch.cross(rel, masses.unsqueeze(-1) * body_vel, dim=-1), dim=1)
            inertia = getattr(data, "default_inertia", None)
            angular = getattr(data, "body_ang_vel_w", None)
            quat = getattr(data, "body_quat_w", None)
            if inertia is not None and angular is not None and quat is not None:
                inertia = inertia.to(device=body_com.device, dtype=body_com.dtype)
                if angular.shape[-1] != 3:
                    angular = angular[..., -3:]
                # ArticulationData stores inertia as flattened 3x3 matrices:
                # (env, body, 9), in the body actor frame.  It is not a
                # body-indexed matrix array yet.  Reconstruct the actual
                # matrices before rotating them into world coordinates.
                if (
                    inertia.ndim == 3
                    and tuple(inertia.shape[:2]) == tuple(body_com.shape[:2])
                    and inertia.shape[-1] == 9
                ):
                    inertia = inertia.reshape(*inertia.shape[:2], 3, 3)
                expected_inertia = (*body_com.shape[:2], 3, 3)
                if tuple(inertia.shape) == expected_inertia and tuple(angular.shape) == tuple(body_com.shape):
                    rotation = _quat_wxyz_to_matrix(quat)
                    inertia_world = rotation @ inertia @ rotation.transpose(-1, -2)
                    spin = torch.matmul(inertia_world, angular.unsqueeze(-1)).squeeze(-1)
                    momentum = momentum + spin.sum(dim=1)
                    self.stage_a_v5_state_provenance = (
                        "IsaacLab ArticulationData body_com_pos_w/default_mass + "
                        "body_com_vel_w/body_ang_vel_w/default_inertia(flat9->3x3)"
                    )
                else:
                    self.stage_a_v5_state_provenance = (
                        "IsaacLab ArticulationData COM/mass velocity; translational centroidal angular momentum only "
                        f"(spin shape mismatch inertia={tuple(inertia.shape)} angular={tuple(angular.shape)})"
                    )
            else:
                self.stage_a_v5_state_provenance = (
                    "IsaacLab ArticulationData COM/mass velocity; translational centroidal angular momentum only "
                    "(spin inertia field unavailable)"
                )
        feet_pos = self.simulator._rigid_body_pos[:, self.feet_indices, :3]
        feet_vel = self.simulator._rigid_body_vel[:, self.feet_indices, :3]
        forces = self.simulator.contact_forces[:, self.feet_indices, :3]
        force_norm = torch.linalg.vector_norm(forces, dim=-1)
        contact = force_norm > 1.0
        normal = torch.clamp(forces[..., 2], min=0.0)
        normal_total = normal.sum(dim=1)
        midpoint = feet_pos.mean(dim=1)
        cop = torch.where(
            normal_total[:, None] > 1.0e-5,
            (feet_pos * normal.unsqueeze(-1)).sum(dim=1) / normal_total[:, None].clamp_min(1.0e-5),
            midpoint,
        )
        half_width = 0.5 * torch.abs(feet_pos[:, 0, 1] - feet_pos[:, 1, 1])
        support_margin = half_width - torch.abs(com[:, 1] - midpoint[:, 1])
        active = contact.sum(dim=1).to(dtype=torch.float32).clamp_min(1.0)
        slip = (torch.linalg.vector_norm(feet_vel[:, :, :2], dim=-1) * contact).sum(dim=1) / active
        state = {
            "com_world": _finite(com),
            "dcom_world": _finite(dcom),
            "cam_world": _finite(momentum),
            "cop_proxy_world": _finite(cop),
            "feet_pos_world": _finite(feet_pos),
            "feet_vel_world": _finite(feet_vel),
            "contact": contact,
            "support_margin_proxy_m": _finite(support_margin),
            "foot_slip_mps": _finite(slip),
        }
        self._stage_a_v5_state_cache = state
        return state

    def _get_obs_stage_a_v5_stability(self):
        """11-D actual live stability state for the push expert only."""

        state = self._stage_a_v5_state()
        support_center = state["feet_pos_world"].mean(dim=1)
        com_relative = state["com_world"] - support_center
        features = torch.cat(
            (
                com_relative,
                state["dcom_world"][:, :2],
                state["cam_world"],
                state["contact"].to(dtype=torch.float32),
                state["support_margin_proxy_m"].unsqueeze(-1),
            ),
            dim=-1,
        )
        if tuple(features.shape) != (self.num_envs, V5_STABILITY_DIM):
            raise RuntimeError(f"V5_STABILITY_SHAPE_INVALID:{tuple(features.shape)}")
        return _finite(features).clamp(-10.0, 10.0)

    def _stage_a_v5_gait_features(self) -> dict[str, torch.Tensor]:
        if self._stage_a_v5_gait_cache is not None:
            return self._stage_a_v5_gait_cache
        state = self._stage_a_v5_state()
        index = self.stage_a_v5_bank_index
        reference_contact = self._v5_bank_contact[index]
        root = self.simulator.robot_root_states[:, :3]
        actual_rel = state["feet_pos_world"] - root[:, None, :]
        reference_rel = self._v5_bank_foot_rel[index]
        contact_error = torch.abs(state["contact"].to(torch.float32) - reference_contact.to(torch.float32)).mean(dim=1)
        actual_switch = state["contact"] != self.stage_a_v5_previous_contact
        reference_switch = reference_contact != self.stage_a_v5_previous_ref_contact
        frequency_error = torch.abs(
            actual_switch.to(torch.float32).mean(dim=1) - reference_switch.to(torch.float32).mean(dim=1)
        )
        swing_error = torch.abs(actual_rel[:, :, 2] - reference_rel[:, :, 2]).mean(dim=1)
        placement_error = torch.abs(actual_rel[:, :, 0] - reference_rel[:, :, 0]).mean(dim=1)
        symmetry_actual = actual_rel[:, 0, 1] + actual_rel[:, 1, 1]
        symmetry_ref = reference_rel[:, 0, 1] + reference_rel[:, 1, 1]
        symmetry_error = torch.abs(symmetry_actual - symmetry_ref)
        adaptation = self.stage_a_adaptation_mask.to(dtype=torch.float32)
        self.stage_a_v5_previous_contact.copy_(state["contact"])
        self.stage_a_v5_previous_ref_contact.copy_(reference_contact)
        self._stage_a_v5_gait_cache = {
            "contact_phase": torch.exp(-contact_error / 0.50) * adaptation,
            "step_frequency": torch.exp(-frequency_error / 0.50) * adaptation,
            "swing_height": torch.exp(-swing_error / 0.06) * adaptation,
            "forward_placement": torch.exp(-placement_error / 0.12) * adaptation,
            "symmetry": torch.exp(-symmetry_error / 0.08) * adaptation,
        }
        return self._stage_a_v5_gait_cache

    def _reward_stage_a_v5_contact_phase_prior(self):
        return self._stage_a_v5_gait_features()["contact_phase"]

    def _reward_stage_a_v5_step_frequency_prior(self):
        return self._stage_a_v5_gait_features()["step_frequency"]

    def _reward_stage_a_v5_swing_height_prior(self):
        return self._stage_a_v5_gait_features()["swing_height"]

    def _reward_stage_a_v5_forward_placement_prior(self):
        return self._stage_a_v5_gait_features()["forward_placement"]

    def _reward_stage_a_v5_symmetry_prior(self):
        return self._stage_a_v5_gait_features()["symmetry"]

    def _reward_stage_a_v5_com_support(self):
        state = self._stage_a_v5_state()
        error = torch.linalg.vector_norm(state["com_world"][:, :2] - state["cop_proxy_world"][:, :2], dim=1)
        return torch.exp(-torch.square(error / 0.15))

    def _reward_stage_a_v5_cam(self):
        state = self._stage_a_v5_state()
        return torch.exp(-torch.square(torch.linalg.vector_norm(state["cam_world"][:, :2], dim=1) / 3.0))

    def _reward_stage_a_v5_foot_slip(self):
        return self._stage_a_v5_state()["foot_slip_mps"].clamp(0.0, 5.0)

    def _reward_stage_a_v5_net_progress(self):
        elapsed = self.episode_length_buf.to(dtype=torch.float32) * float(self.dt)
        duration = torch.clamp(elapsed, min=1.5, max=2.0)
        displacement = self.simulator.robot_root_states[:, 0] - self.stage_a_v5_initial_root_x
        score = torch.tanh(displacement / (0.3 * duration).clamp_min(0.05))
        return torch.where(elapsed >= 1.5, score * self.stage_a_adaptation_mask.to(score.dtype), torch.zeros_like(score))

    def _compute_reward(self):
        self._stage_a_v5_state_cache = None
        self._stage_a_v5_gait_cache = None
        return super()._compute_reward()

    def stage_a_v5_state_summary(self) -> dict[str, object]:
        state = self._stage_a_v5_state()
        return {
            "provenance": self.stage_a_v5_state_provenance,
            "mean_com_world_m": state["com_world"].mean(dim=0).detach().cpu().tolist(),
            "mean_cam_world_Nms": state["cam_world"].mean(dim=0).detach().cpu().tolist(),
            "mean_support_margin_proxy_m": float(state["support_margin_proxy_m"].mean().item()),
            "mean_foot_slip_mps": float(state["foot_slip_mps"].mean().item()),
        }


class HardRoutedMoELowerActor(nn.Module):
    """Exact q0 expert plus a complete trainable push lower actor."""

    def __init__(self, recovered_actor: nn.Module, stability_dim: int = V5_STABILITY_DIM):
        super().__init__()
        self.q0_actor = deepcopy(recovered_actor).eval()
        self.push_actor = deepcopy(recovered_actor)
        for parameter in self.q0_actor.parameters():
            parameter.requires_grad_(False)
        # The official MLP intentionally reuses the same ELU module instance
        # at several Sequential indices.  ``children()`` deduplicates shared
        # modules, so it does *not* describe the executed layer sequence.
        # Iterate the Sequential itself to preserve all seven operations.
        layers = list(self.push_actor.actor.module)
        if len(layers) != 7 or not all(isinstance(layers[index], nn.Linear) for index in (0, 2, 4, 6)):
            raise RuntimeError("V5_PUSH_EXPERT_EXPECTS_OFFICIAL_4_LINEAR_ELU_TOPOLOGY")
        if self.push_actor.actor.input_dim != OBSERVATION_DIM or self.push_actor.actor.output_dim != LOWER_ACTION_DIM:
            raise RuntimeError("V5_PUSH_EXPERT_ACTOR_DIMENSION_MISMATCH")
        # Keep these modules owned exactly once by the copied PPO actor.  The
        # tuple is only an execution view, avoiding duplicate parameters in
        # the PPO optimizer/state dict while still fusing before its final
        # official output layer.
        self._push_layers = tuple(layers)
        hidden_dim = int(layers[-1].in_features)
        self.stability_branch = nn.Sequential(
            nn.Linear(int(stability_dim), 64), nn.ELU(), nn.Linear(64, hidden_dim),
        )
        nn.init.zeros_(self.stability_branch[-1].weight)
        nn.init.zeros_(self.stability_branch[-1].bias)
        self.distribution: Normal | None = None
        self._last_route_push: torch.Tensor | None = None
        self._last_stability: torch.Tensor | None = None
        Normal.set_default_validate_args = False

    @property
    def actor(self):
        return self.push_actor.actor

    @property
    def std(self):
        return self.push_actor.std

    @property
    def action_mean(self):
        if self.distribution is None:
            raise RuntimeError("V5_MOE_DISTRIBUTION_UNINITIALIZED")
        return self.distribution.mean

    @property
    def action_std(self):
        if self.distribution is None:
            raise RuntimeError("V5_MOE_DISTRIBUTION_UNINITIALIZED")
        return self.distribution.stddev

    @property
    def entropy(self):
        if self.distribution is None:
            raise RuntimeError("V5_MOE_DISTRIBUTION_UNINITIALIZED")
        return self.distribution.entropy().sum(dim=-1)

    def train(self, mode: bool = True):
        super().train(mode)
        self.q0_actor.eval()
        return self

    def reset(self, dones=None):
        del dones

    def _push_mean(self, actor_obs: torch.Tensor, stability_state: torch.Tensor) -> torch.Tensor:
        if tuple(stability_state.shape) != (actor_obs.shape[0], V5_STABILITY_DIM):
            raise ValueError(f"V5_STABILITY_INPUT_SHAPE_INVALID:{tuple(stability_state.shape)}")
        hidden = actor_obs
        for layer in self._push_layers[:-1]:
            hidden = layer(hidden)
        return self._push_layers[-1](hidden + self.stability_branch(stability_state))

    def _means_stds(self, actor_obs: torch.Tensor, stability_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        route_push = custom_reference_mask(actor_obs)
        with torch.no_grad():
            q0_mean = self.q0_actor.act_inference(actor_obs)
        push_mean = self._push_mean(actor_obs, stability_state)
        mean = torch.where(route_push.unsqueeze(-1), push_mean, q0_mean)
        q0_std = self.q0_actor.std.to(dtype=mean.dtype, device=mean.device)
        push_std = self.push_actor.std.to(dtype=mean.dtype, device=mean.device)
        std = torch.where(route_push.unsqueeze(-1), mean * 0.0 + push_std, mean * 0.0 + q0_std)
        self._last_route_push = route_push.detach()
        self._last_stability = stability_state.detach()
        return mean, std.clamp_min(1.0e-6), route_push

    def update_distribution(self, actor_obs: torch.Tensor, stability_state: torch.Tensor | None = None):
        if stability_state is None:
            stability_state = torch.zeros(actor_obs.shape[0], V5_STABILITY_DIM, dtype=actor_obs.dtype, device=actor_obs.device)
        mean, std, _ = self._means_stds(actor_obs, stability_state)
        self.distribution = Normal(mean, std)

    def act(self, actor_obs: torch.Tensor, stability_state: torch.Tensor | None = None, **kwargs):
        self.update_distribution(actor_obs, stability_state)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions: torch.Tensor):
        if self.distribution is None:
            raise RuntimeError("V5_MOE_DISTRIBUTION_UNINITIALIZED")
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, actor_obs: torch.Tensor, stability_state: torch.Tensor | None = None):
        if stability_state is None:
            stability_state = torch.zeros(actor_obs.shape[0], V5_STABILITY_DIM, dtype=actor_obs.dtype, device=actor_obs.device)
        mean, _, _ = self._means_stds(actor_obs, stability_state)
        return mean

    @torch.no_grad()
    def routing_audit(self, actor_obs: torch.Tensor, stability_state: torch.Tensor) -> dict[str, float]:
        moe = self.act_inference(actor_obs, stability_state)
        official = self.q0_actor.act_inference(actor_obs)
        route = custom_reference_mask(actor_obs)
        q0 = ~route
        delta = (moe[q0] - official[q0]).abs() if torch.any(q0) else torch.zeros(1, device=actor_obs.device)
        return {
            "push_route_fraction": float(route.float().mean().item()),
            "q0_route_count": int(q0.sum().item()),
            "q0_mae_vs_exact_recovered": float(delta.mean().item()),
            "q0_max_abs_vs_exact_recovered": float(delta.max().item()),
            "hard_gate": "custom 575-D waist/upper reference nonzero => PUSH; q0 refs => Q0",
        }


class HardRoutedV5UpperActor(nn.Module):
    """Exact q0 upper expert plus a zero-initialized PUSH-only residual.

    The initial V5 lower-gait phase deliberately keeps ``push_residual``
    frozen and identically zero: the calibrated Z072_BETA06 reference is
    therefore the complete upper PD target.  Once the lower expert has
    demonstrated stable forward gait, only this small residual is enabled.
    The recovered q0 actor never contributes to a PUSH action and remains
    bit-for-bit isolated from training.
    """

    def __init__(self, recovered_actor: nn.Module):
        super().__init__()
        self.q0_actor = deepcopy(recovered_actor).eval()
        for parameter in self.q0_actor.parameters():
            parameter.requires_grad_(False)
        # A residual, rather than a copied OOD upper policy, preserves the
        # direct physical-palm reference as the principal target.  Its final
        # layer is zero so an untrained expert is exactly the prior V5
        # zero-residual controller.  The hidden layer is intentionally small:
        # it may correct palm geometry but cannot replace the frozen q0 actor.
        self.push_residual = nn.Sequential(
            nn.Linear(OBSERVATION_DIM, 128), nn.ELU(), nn.Linear(128, UPPER_ACTION_DIM),
        )
        nn.init.zeros_(self.push_residual[-1].weight)
        nn.init.zeros_(self.push_residual[-1].bias)
        for parameter in self.push_residual.parameters():
            parameter.requires_grad_(False)
        # This stays at epsilon while the branch is frozen, so the pre-upper
        # audit proves exact zero residual.  Enabling upper training replaces
        # it with a deliberately small fixed exploration scale.
        self.register_buffer("push_std", torch.full((UPPER_ACTION_DIM,), 1.0e-6))
        self.push_training_enabled = False
        self.distribution: Normal | None = None
        Normal.set_default_validate_args = False

    @property
    def actor(self):
        return self.push_residual

    @property
    def std(self):
        return self.q0_actor.std

    @property
    def action_mean(self):
        if self.distribution is None:
            raise RuntimeError("V5_UPPER_DISTRIBUTION_UNINITIALIZED")
        return self.distribution.mean

    @property
    def action_std(self):
        if self.distribution is None:
            raise RuntimeError("V5_UPPER_DISTRIBUTION_UNINITIALIZED")
        return self.distribution.stddev

    @property
    def entropy(self):
        if self.distribution is None:
            raise RuntimeError("V5_UPPER_DISTRIBUTION_UNINITIALIZED")
        return self.distribution.entropy().sum(dim=-1)

    def train(self, mode: bool = True):
        super().train(mode)
        self.q0_actor.eval()
        return self

    def reset(self, dones=None):
        del dones

    def set_push_training_enabled(self, enabled: bool, exploration_std: float = 0.10) -> None:
        """Enable only the PUSH residual after a lower-gait phase boundary."""

        enabled = bool(enabled)
        if enabled and exploration_std <= 0.0:
            raise ValueError("V5_UPPER_EXPLORATION_STD_MUST_BE_POSITIVE")
        self.push_training_enabled = enabled
        for parameter in self.push_residual.parameters():
            parameter.requires_grad_(enabled)
        value = float(exploration_std) if enabled else 1.0e-6
        self.push_std.fill_(value)

    def _mean_std(self, actor_obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        route = custom_reference_mask(actor_obs)
        with torch.no_grad():
            q0_mean = self.q0_actor.act_inference(actor_obs)
        push_mean = self.push_residual(actor_obs)
        mean = torch.where(route.unsqueeze(-1), push_mean, q0_mean)
        q0_std = self.q0_actor.std.to(dtype=mean.dtype, device=mean.device)
        std = torch.where(route.unsqueeze(-1), mean * 0.0 + self.push_std.to(mean), mean * 0.0 + q0_std)
        return mean, std, route

    def update_distribution(self, actor_obs: torch.Tensor):
        mean, std, _ = self._mean_std(actor_obs)
        self.distribution = Normal(mean, std)

    def act(self, actor_obs: torch.Tensor, **kwargs):
        self.update_distribution(actor_obs)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions: torch.Tensor):
        if self.distribution is None:
            raise RuntimeError("V5_UPPER_DISTRIBUTION_UNINITIALIZED")
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, actor_obs: torch.Tensor):
        mean, _, _ = self._mean_std(actor_obs)
        return mean


class StageAV5MoEPPOMultiActorCritic(StageAFreshPPOMultiActorCritic):
    """PPO wrapper for V5's hard-routed lower and two normalized critics."""

    def __init__(self, *args, **kwargs):
        self.v5_moe_installed = False
        self.v5_advantage_weights = (0.75, 0.25)
        self.last_v5_multi_critic: dict[str, float] = {}
        self.last_v5_routing: dict[str, float] = {}
        self._v5_stability_slice: tuple[int, int] | None = None
        super().__init__(*args, **kwargs)

    def _v5_locate_stability_slice(self) -> tuple[int, int]:
        if self._v5_stability_slice is not None:
            return self._v5_stability_slice
        keys = sorted(self.env.config.obs.obs_dict.critic_obs)
        cursor = 0
        for name in keys:
            dim = int(self.env.config.obs.obs_dims[name])
            history = int(self.env.config.obs.history_length.get("critic_obs", 1))
            width = dim * history
            if name == "stage_a_v5_stability":
                self._v5_stability_slice = (cursor, cursor + width)
                if width != V5_STABILITY_DIM:
                    raise RuntimeError(f"V5_STABILITY_CRITIC_WIDTH_INVALID:{width}")
                return self._v5_stability_slice
            cursor += width
        raise RuntimeError("V5_STABILITY_NOT_PRESENT_IN_CRITIC_OBS")

    def _v5_stability_from_critic(self, critic_obs: torch.Tensor) -> torch.Tensor:
        start, end = self._v5_locate_stability_slice()
        return critic_obs[:, start:end]

    def install_v5_moe(self) -> None:
        if self.v5_moe_installed:
            raise RuntimeError("V5_MOE_ALREADY_INSTALLED")
        lower = self.actors["lower_body"]
        upper = self.actors["upper_body"]
        self.actors["lower_body"] = HardRoutedMoELowerActor(lower).to(self.device)
        self.actors["upper_body"] = HardRoutedV5UpperActor(upper).to(self.device)
        self.v5_moe_installed = True
        self.v5_advantage_weights = (
            float(self.env.config.stage_a.get("v5_locomotion_advantage_weight", 0.75)),
            float(self.env.config.stage_a.get("v5_posture_advantage_weight", 0.25)),
        )
        if min(self.v5_advantage_weights) < 0.0 or sum(self.v5_advantage_weights) <= 0.0:
            raise RuntimeError("V5_ADVANTAGE_WEIGHT_INVALID")
        total = sum(self.v5_advantage_weights)
        self.v5_advantage_weights = tuple(value / total for value in self.v5_advantage_weights)
        trainable = [p for p in self.actors["lower_body"].parameters() if p.requires_grad]
        if not trainable:
            raise RuntimeError("V5_PUSH_EXPERT_HAS_NO_TRAINABLE_PARAMETERS")
        self.actor_optimizers["lower_body"] = optim.AdamW(
            trainable, lr=self.actor_learning_rates["lower_body"], weight_decay=float(self.config.get("weight_decay", 0.01))
        )
        # Keep a dedicated optimizer for the dormant residual.  Its only
        # parameter tensors are the PUSH residual, not the frozen q0 expert;
        # this lets a later analyzed phase boundary activate upper correction
        # without ever creating an optimizer path into q0.
        upper_trainable = list(self.actors["upper_body"].push_residual.parameters())
        self.actor_optimizers["upper_body"] = optim.AdamW(
            upper_trainable, lr=self.actor_learning_rates["upper_body"], weight_decay=float(self.config.get("weight_decay", 0.01))
        )
        self.set_actor_branch_updates_enabled(True, False)

    def set_actor_branch_updates_enabled(self, lower_body: bool, upper_body: bool) -> None:
        self.actor_updates_by_key = {"lower_body": bool(lower_body), "upper_body": bool(upper_body)}
        self.actor_updates_enabled = bool(lower_body) or bool(upper_body)
        if not self.v5_moe_installed:
            return super().set_actor_branch_updates_enabled(lower_body, upper_body)
        lower = self.actors["lower_body"]
        for parameter in lower.q0_actor.parameters():
            parameter.requires_grad_(False)
        for parameter in lower.push_actor.parameters():
            parameter.requires_grad_(bool(lower_body))
        for parameter in lower.stability_branch.parameters():
            parameter.requires_grad_(bool(lower_body))
        upper = self.actors["upper_body"]
        for parameter in upper.q0_actor.parameters():
            parameter.requires_grad_(False)
        upper.set_push_training_enabled(bool(upper_body))

    def enable_v5_upper_push_training(self, exploration_std: float = 0.10) -> None:
        """Turn on the PUSH-only upper residual after lower-gait PASS."""

        if not self.v5_moe_installed:
            raise RuntimeError("V5_MOE_NOT_INSTALLED")
        if exploration_std <= 0.0 or exploration_std > 0.25:
            raise ValueError("V5_UPPER_EXPLORATION_STD_OUT_OF_SAFE_RANGE")
        lower_enabled = bool(self.actor_updates_by_key.get("lower_body", False))
        self.set_actor_branch_updates_enabled(lower_enabled, True)
        self.actors["upper_body"].set_push_training_enabled(True, exploration_std=float(exploration_std))

    def _multi_actor_critic_rollout_step(self, obs_dict):
        if not self.v5_moe_installed:
            return super()._multi_actor_critic_rollout_step(obs_dict)
        actions_dict = {}
        stability = self._v5_stability_from_critic(obs_dict["critic_obs"])
        for key in self.keys:
            transition = getattr(self.multi_transitions, "transition_" + key)
            if key == "lower_body":
                actions = self.actors[key].act(obs_dict["actor_obs"], stability_state=stability)
            else:
                actions = self.actors[key].act(obs_dict["actor_obs"])
            actions_dict[key] = actions
            transition.actions = actions
            transition.actions_log_prob = self.actors[key].get_actions_log_prob(actions).detach().unsqueeze(1)
            transition.action_mean = self.actors[key].action_mean.detach()
            transition.action_sigma = self.actors[key].action_std.detach()
            transition.values = self.critic_evaluation(obs_dict["critic_obs"], key)
            transition.actor_obs = obs_dict["actor_obs"]
            transition.critic_obs = obs_dict["critic_obs"]
        self.last_v5_routing = self.actors["lower_body"].routing_audit(obs_dict["actor_obs"], stability)
        return actions_dict

    def _compute_ppo_loss(self, policy_state_dict, key):
        if not self.v5_moe_installed or key != "lower_body":
            return super()._compute_ppo_loss(policy_state_dict, key)
        actions = policy_state_dict["actions_lower_body"]
        target_values = policy_state_dict["values_lower_body"]
        locomotion_adv = torch.squeeze(policy_state_dict["advantages_lower_body"])
        posture_adv = torch.squeeze(policy_state_dict["advantages_upper_body"])
        returns = policy_state_dict["returns_lower_body"]
        old_log_prob = policy_state_dict["actions_log_prob_lower_body"]
        old_mu = policy_state_dict["action_mean_lower_body"]
        old_sigma = policy_state_dict["action_sigma_lower_body"]
        actor_obs = policy_state_dict["actor_obs"]
        critic_obs = policy_state_dict["critic_obs"]
        stability = self._v5_stability_from_critic(critic_obs)
        actor = self.actors["lower_body"]
        actor.act(actor_obs, stability_state=stability)
        log_prob = actor.get_actions_log_prob(actions)
        value = self.critics["lower_body"].evaluate(critic_obs)
        mu, sigma = actor.action_mean, actor.action_std
        entropy = actor.entropy
        with torch.no_grad():
            kl = torch.sum(
                torch.log(sigma / old_sigma + 1.0e-5)
                + (torch.square(old_sigma) + torch.square(old_mu - mu)) / (2.0 * torch.square(sigma) + 1.0e-5)
                - 0.5,
                dim=-1,
            ).mean()
        loc_weight, posture_weight = self.v5_advantage_weights
        combined_adv = loc_weight * locomotion_adv + posture_weight * posture_adv
        ratio = torch.exp(log_prob - torch.squeeze(old_log_prob))
        surrogate = -combined_adv * ratio
        surrogate_clipped = -combined_adv * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
        surrogate_loss = torch.maximum(surrogate, surrogate_clipped).mean()
        if self.use_clipped_value_loss:
            value_clipped = target_values + (value - target_values).clamp(-self.clip_param, self.clip_param)
            value_loss = torch.maximum((value - returns).pow(2), (value_clipped - returns).pow(2)).mean()
        else:
            value_loss = (returns - value).pow(2).mean()
        entropy_loss = entropy.mean()
        actor_loss = surrogate_loss - self.entropy_coef * entropy_loss
        cosine = torch.dot(locomotion_adv, posture_adv) / (
            torch.linalg.vector_norm(locomotion_adv).clamp_min(1.0e-8)
            * torch.linalg.vector_norm(posture_adv).clamp_min(1.0e-8)
        )
        self.last_v5_multi_critic = {
            "locomotion_adv_mean": float(locomotion_adv.detach().mean().item()),
            "locomotion_adv_std": float(locomotion_adv.detach().std(unbiased=False).item()),
            "posture_adv_mean": float(posture_adv.detach().mean().item()),
            "posture_adv_std": float(posture_adv.detach().std(unbiased=False).item()),
            "advantage_cosine_similarity": float(cosine.detach().item()),
            "combined_adv_std": float(combined_adv.detach().std(unbiased=False).item()),
            "locomotion_advantage_weight": float(loc_weight),
            "posture_advantage_weight": float(posture_weight),
        }
        return actor_loss, self.value_loss_coef * value_loss, value_loss, surrogate_loss, entropy_loss, kl

    def learn_bounded(self, iterations: int, deadline_epoch_s: float, on_iteration: Callable[[int, dict], None] | None = None) -> bool:
        def callback(iteration: int, stat: dict) -> None:
            if self.v5_moe_installed:
                stat["v5_multi_critic"] = dict(self.last_v5_multi_critic)
                stat["v5_routing"] = dict(self.last_v5_routing)
                if hasattr(self.env, "stage_a_v5_state_summary"):
                    stat["v5_stability_state"] = self.env.stage_a_v5_state_summary()
            if on_iteration is not None:
                on_iteration(iteration, stat)
        return super().learn_bounded(iterations, deadline_epoch_s, on_iteration=callback)

    @torch.no_grad()
    def act_inference(self, actor_obs: torch.Tensor, critic_obs: torch.Tensor | None = None):
        if not self.v5_moe_installed:
            return super().act_inference(actor_obs)
        if critic_obs is None:
            stability = torch.zeros(actor_obs.shape[0], V5_STABILITY_DIM, dtype=actor_obs.dtype, device=actor_obs.device)
        else:
            stability = self._v5_stability_from_critic(critic_obs)
        return torch.cat(
            (
                self.actors["lower_body"].act_inference(actor_obs, stability_state=stability),
                self.actors["upper_body"].act_inference(actor_obs),
            ),
            dim=-1,
        )


class V5CombinedDeploymentPolicy(nn.Module):
    """Two-input deployment wrapper: frozen 575-D actor input + stability 11-D."""

    def __init__(self, lower: HardRoutedMoELowerActor, upper: HardRoutedV5UpperActor):
        super().__init__()
        self.lower = lower
        self.upper = upper

    def forward(self, actor_obs: torch.Tensor, stability_state: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            (self.lower.act_inference(actor_obs, stability_state=stability_state), self.upper.act_inference(actor_obs)),
            dim=-1,
        )


__all__ = [
    "HardRoutedMoELowerActor",
    "HardRoutedV5UpperActor",
    "StageAV5MoEPushTask",
    "StageAV5MoEPPOMultiActorCritic",
    "V5CombinedDeploymentPolicy",
    "V5_STABILITY_DIM",
]
