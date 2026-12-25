"""V6S straight-gait reward repair on the unchanged V6R joint architecture.

V6S deliberately inherits the exact 200-Hz/50-Hz hard-routed V6R container:
the immutable q0 lower+upper pair, both 575-D actor inputs, the 29-D action
mapping, PD path, USD, and dual critics are unchanged.  The only scoped
change is a PUSH-only lower reward repair informed by a measured q0 vs V6R
WALK-window gait forensic.  It never instantiates a box or external force.
"""

from __future__ import annotations

import math

import torch

from isaac_utils.rotations import get_euler_xyz_in_tensor

from falcon_g1.stage_a_v5_moe import StageAV5MoEPushTask
from falcon_g1.stage_a_v6r_joint import StageAV6RFalconJointPPO, StageAV6RFalconJointTask


class StageAV6SStraightGaitTask(StageAV6RFalconJointTask):
    """Keep V6R mechanics; add bounded PUSH-only straight-gait shaping."""

    _PAIR_NAMES = (
        ("left_hip_pitch_joint", "right_hip_pitch_joint"),
        ("left_hip_roll_joint", "right_hip_roll_joint"),
        ("left_knee_joint", "right_knee_joint"),
        ("left_ankle_pitch_joint", "right_ankle_pitch_joint"),
        ("left_ankle_roll_joint", "right_ankle_roll_joint"),
    )

    def __init__(self, config, device):
        stage = config.get("stage_a", {})
        if not bool(stage.get("v6s_straight_gait_enabled", False)):
            raise ValueError("V6S_STRAIGHT_GAIT_TASK_REQUIRES_EXPLICIT_ENABLE")
        super().__init__(config, device)
        self._v6s_fixed_vx_sigma = float(stage.get("v6s_fixed_vx_sigma", 0.01))
        self._v6s_heading_sigma = float(stage.get("v6s_heading_sigma_rad", 0.20))
        self._v6s_line_sigma = float(stage.get("v6s_lateral_line_sigma_m", 0.25))
        self._v6s_root_roll_sigma = float(stage.get("v6s_root_roll_sigma_rad", 0.045))
        self._v6s_root_pitch_sigma = float(stage.get("v6s_root_pitch_sigma_rad", 0.045))
        self._v6s_root_pitch_target = float(stage.get("v6s_q0_root_pitch_target_rad", 0.0))
        self._v6s_symmetry_stance_sigma = float(stage.get("v6s_symmetry_stance_sigma", 0.10))
        self._v6s_symmetry_step_sigma = float(stage.get("v6s_symmetry_step_sigma_m", 0.06))
        self._v6s_symmetry_swing_sigma = float(stage.get("v6s_symmetry_swing_sigma_m", 0.025))
        self._v6s_symmetry_rom_sigma = float(stage.get("v6s_symmetry_rom_sigma_rad", 0.12))
        self._v6s_symmetry_stance_target = float(stage.get("v6s_symmetry_stance_target_abs", 0.0))
        self._v6s_touchdown_target = torch.as_tensor(
            stage.get("v6s_q0_touchdown_x_relative_root_m", (0.0, 0.0)), dtype=torch.float32, device=self.device
        )
        self._v6s_step_length_target = torch.as_tensor(
            stage.get("v6s_q0_step_length_proxy_m", (0.0, 0.0)), dtype=torch.float32, device=self.device
        )
        if tuple(self._v6s_touchdown_target.shape) != (2,) or tuple(self._v6s_step_length_target.shape) != (2,):
            raise ValueError("V6S_Q0_GAIT_REFERENCE_SHAPE_INVALID")
        if min(
            self._v6s_fixed_vx_sigma,
            self._v6s_heading_sigma,
            self._v6s_line_sigma,
            self._v6s_root_roll_sigma,
            self._v6s_root_pitch_sigma,
            self._v6s_symmetry_stance_sigma,
            self._v6s_symmetry_step_sigma,
            self._v6s_symmetry_swing_sigma,
            self._v6s_symmetry_rom_sigma,
        ) <= 0.0:
            raise ValueError("V6S_STRAIGHT_GAIT_SCALE_INVALID")
        self._v6s_symmetry_enabled = bool(stage.get("v6s_symmetry_enabled", False))
        names = tuple(self.dof_names)
        try:
            pair_indices = [[names.index(left), names.index(right)] for left, right in self._PAIR_NAMES]
        except ValueError as exc:
            raise RuntimeError("V6S_LOWER_JOINT_PAIR_MAPPING_INVALID") from exc
        self._v6s_pair_indices = torch.as_tensor(pair_indices, dtype=torch.long, device=self.device)
        self._v6s_initialize_state()

    def _v6s_initialize_state(self) -> None:
        """Allocate reward-only episode summaries; no actor observation changes."""

        count = self.num_envs
        device = self.device
        pairs = len(self._PAIR_NAMES)
        self._v6s_start_xy = torch.zeros(count, 2, dtype=torch.float32, device=device)
        self._v6s_start_yaw = torch.zeros(count, dtype=torch.float32, device=device)
        self._v6s_previous_contact = torch.zeros(count, 2, dtype=torch.bool, device=device)
        self._v6s_ticks = torch.zeros(count, dtype=torch.float32, device=device)
        self._v6s_stance_ticks = torch.zeros(count, 2, dtype=torch.float32, device=device)
        self._v6s_last_touchdown_x = torch.zeros(count, 2, dtype=torch.float32, device=device)
        self._v6s_last_touchdown_relative_x = torch.zeros(count, 2, dtype=torch.float32, device=device)
        self._v6s_has_touchdown = torch.zeros(count, 2, dtype=torch.bool, device=device)
        self._v6s_last_step_length = torch.zeros(count, 2, dtype=torch.float32, device=device)
        self._v6s_has_step = torch.zeros(count, 2, dtype=torch.bool, device=device)
        self._v6s_ground_z = torch.zeros(count, 2, dtype=torch.float32, device=device)
        self._v6s_swing_peak = torch.zeros(count, 2, dtype=torch.float32, device=device)
        self._v6s_last_swing_height = torch.zeros(count, 2, dtype=torch.float32, device=device)
        self._v6s_has_swing = torch.zeros(count, 2, dtype=torch.bool, device=device)
        self._v6s_joint_min = torch.zeros(count, pairs, 2, dtype=torch.float32, device=device)
        self._v6s_joint_max = torch.zeros(count, pairs, 2, dtype=torch.float32, device=device)
        self._v6s_gait_cache = None

    @staticmethod
    def _wrap(values: torch.Tensor) -> torch.Tensor:
        return torch.atan2(torch.sin(values), torch.cos(values))

    def _v6s_root_rpy(self) -> torch.Tensor:
        # IsaacLab stores ``robot_root_states[..., 3:7]`` as wxyz, while the
        # pinned FALCON utility accepts xyzw.  The simulator's ``base_quat``
        # is the already-normalized xyzw compatibility view used by the
        # original FALCON reward path.  Using it keeps the V6S heading and
        # root-orientation terms in the same physical quaternion convention.
        return get_euler_xyz_in_tensor(self.simulator.base_quat)

    def reset_envs_idx(self, env_ids, target_states=None, target_buf=None):
        result = super().reset_envs_idx(env_ids, target_states=target_states, target_buf=target_buf)
        if len(env_ids) == 0 or not hasattr(self, "_v6s_start_xy"):
            return result
        root = self.simulator.robot_root_states
        rpy = self._v6s_root_rpy()
        state = self._stage_a_v5_state()
        feet = state["feet_pos_world"]
        contacts = state["contact"]
        joints = self.simulator.dof_pos[:, self._v6s_pair_indices]
        self._v6s_start_xy[env_ids] = root[env_ids, :2]
        self._v6s_start_yaw[env_ids] = rpy[env_ids, 2]
        self._v6s_previous_contact[env_ids] = contacts[env_ids]
        self._v6s_ticks[env_ids] = 0.0
        self._v6s_stance_ticks[env_ids] = 0.0
        self._v6s_last_touchdown_x[env_ids] = feet[env_ids, :, 0]
        self._v6s_last_touchdown_relative_x[env_ids] = feet[env_ids, :, 0] - root[env_ids, None, 0]
        self._v6s_has_touchdown[env_ids] = False
        self._v6s_last_step_length[env_ids] = 0.0
        self._v6s_has_step[env_ids] = False
        self._v6s_ground_z[env_ids] = feet[env_ids, :, 2]
        self._v6s_swing_peak[env_ids] = 0.0
        self._v6s_last_swing_height[env_ids] = 0.0
        self._v6s_has_swing[env_ids] = False
        self._v6s_joint_min[env_ids] = joints[env_ids]
        self._v6s_joint_max[env_ids] = joints[env_ids]
        self._v6s_gait_cache = None
        return result

    def _reward_tracking_lin_vel_x(self):
        """Restore the exact official vx term for both q0 and PUSH routes.

        V6R used a PUSH-only replacement with sigma=.01.  V6S follows the
        requested contract: retain the official sigma=.25 term and add a
        separate narrow fixed-speed reward below.  Calling the V5 ancestor
        explicitly skips only the V6R replacement, not any native FALCON
        simulator, mapping, or command semantics.
        """

        return StageAV5MoEPushTask._reward_tracking_lin_vel_x(self)

    def _v6s_push_mask(self, values: torch.Tensor) -> torch.Tensor:
        return values * self.stage_a_adaptation_mask.to(dtype=values.dtype)

    def _reward_stage_a_v6s_fixed_vx(self):
        error_sq = torch.square(self.commands[:, 0] - self.base_lin_vel[:, 0])
        raw = torch.exp(-error_sq / self._v6s_fixed_vx_sigma)
        return self._v6s_push_mask(raw)

    def _reward_stage_a_v6s_heading(self):
        yaw = self._v6s_root_rpy()[:, 2]
        error = self._wrap(yaw - self._v6s_start_yaw)
        return self._v6s_push_mask(torch.exp(-torch.square(error / self._v6s_heading_sigma)))

    def _reward_stage_a_v6s_lateral_line(self):
        displacement = self.simulator.robot_root_states[:, :2] - self._v6s_start_xy
        lateral = -torch.sin(self._v6s_start_yaw) * displacement[:, 0] + torch.cos(self._v6s_start_yaw) * displacement[:, 1]
        return self._v6s_push_mask(torch.exp(-torch.square(lateral / self._v6s_line_sigma)))

    def _reward_stage_a_v6s_root_orientation(self):
        rpy = self._v6s_root_rpy()
        error_sq = torch.square(rpy[:, 0] / self._v6s_root_roll_sigma) + torch.square(
            self._wrap(rpy[:, 1] - self._v6s_root_pitch_target) / self._v6s_root_pitch_sigma
        )
        return self._v6s_push_mask(torch.exp(-error_sq))

    def _v6s_gait_symmetry(self) -> dict[str, torch.Tensor]:
        """Reward aggregate gait *properties*, never a q0 action trace.

        The forensic showed major left/right stance and touchdown asymmetry.
        This summary therefore uses episode-local measured contact durations,
        consecutive touchdown placement, swing clearance, and lower-joint
        ROM.  It compares only left/right properties and is gated off until
        each property has enough observed events; q0 actions are not read or
        imitated in this reward.
        """

        if self._v6s_gait_cache is not None:
            return self._v6s_gait_cache
        state = self._stage_a_v5_state()
        contact = state["contact"]
        feet = state["feet_pos_world"]
        joints = self.simulator.dof_pos[:, self._v6s_pair_indices]
        self._v6s_ticks += 1.0
        self._v6s_stance_ticks += contact.to(dtype=torch.float32)
        self._v6s_ground_z = torch.minimum(self._v6s_ground_z, feet[:, :, 2])
        swing = ~contact
        swing_height = torch.clamp(feet[:, :, 2] - self._v6s_ground_z, min=0.0)
        self._v6s_swing_peak = torch.where(swing, torch.maximum(self._v6s_swing_peak, swing_height), self._v6s_swing_peak)
        touchdown = contact & ~self._v6s_previous_contact
        # A touchdown after a genuine swing finalizes that foot's measured
        # swing clearance.  On reset no foot has a valid swing yet.
        self._v6s_last_swing_height = torch.where(touchdown, self._v6s_swing_peak, self._v6s_last_swing_height)
        self._v6s_has_swing |= touchdown
        self._v6s_swing_peak = torch.where(touchdown, torch.zeros_like(self._v6s_swing_peak), self._v6s_swing_peak)
        current_x = feet[:, :, 0]
        root_x = self.simulator.robot_root_states[:, 0:1]
        current_x_relative_root = current_x - root_x
        step = torch.abs(current_x - self._v6s_last_touchdown_x)
        valid_step = touchdown & self._v6s_has_touchdown
        self._v6s_last_step_length = torch.where(valid_step, step, self._v6s_last_step_length)
        self._v6s_has_step |= valid_step
        self._v6s_last_touchdown_x = torch.where(touchdown, current_x, self._v6s_last_touchdown_x)
        self._v6s_last_touchdown_relative_x = torch.where(
            touchdown, current_x_relative_root, self._v6s_last_touchdown_relative_x
        )
        self._v6s_has_touchdown |= touchdown
        self._v6s_joint_min = torch.minimum(self._v6s_joint_min, joints)
        self._v6s_joint_max = torch.maximum(self._v6s_joint_max, joints)
        self._v6s_previous_contact.copy_(contact)
        tick = self._v6s_ticks.clamp_min(1.0)
        stance_fraction = self._v6s_stance_ticks / tick[:, None]
        stance_error = torch.abs(torch.abs(stance_fraction[:, 0] - stance_fraction[:, 1]) - self._v6s_symmetry_stance_target)
        stance_valid = self._v6s_ticks >= 10.0
        step_length_error = torch.mean(torch.abs(self._v6s_last_step_length - self._v6s_step_length_target[None, :]), dim=1)
        placement_error = torch.mean(
            torch.abs(self._v6s_last_touchdown_relative_x - self._v6s_touchdown_target[None, :]), dim=1
        )
        step_error = 0.5 * (step_length_error + placement_error)
        step_valid = self._v6s_has_step.all(dim=1)
        swing_error = torch.abs(self._v6s_last_swing_height[:, 0] - self._v6s_last_swing_height[:, 1])
        swing_valid = self._v6s_has_swing.all(dim=1)
        rom = self._v6s_joint_max - self._v6s_joint_min
        rom_error = torch.abs(rom[:, :, 0] - rom[:, :, 1]).mean(dim=1)
        rom_valid = self._v6s_ticks >= 25.0

        def score(error: torch.Tensor, sigma: float, valid: torch.Tensor) -> torch.Tensor:
            value = torch.exp(-torch.square(error / sigma))
            return torch.where(valid, value, torch.zeros_like(value))

        self._v6s_gait_cache = {
            "stance_duration": self._v6s_push_mask(score(stance_error, self._v6s_symmetry_stance_sigma, stance_valid)),
            "step_length": self._v6s_push_mask(score(step_error, self._v6s_symmetry_step_sigma, step_valid)),
            "swing_height": self._v6s_push_mask(score(swing_error, self._v6s_symmetry_swing_sigma, swing_valid)),
            "lower_rom": self._v6s_push_mask(score(rom_error, self._v6s_symmetry_rom_sigma, rom_valid)),
            "stance_fraction_abs": stance_error.detach(),
            "step_length_abs_m": step_error.detach(),
            "swing_height_abs_m": swing_error.detach(),
            "lower_rom_abs_rad": rom_error.detach(),
            "valid_fraction": torch.stack((stance_valid, step_valid, swing_valid, rom_valid), dim=-1).float().mean(dim=-1),
        }
        return self._v6s_gait_cache

    def _reward_stage_a_v6s_symmetry_stance_duration(self):
        return self._v6s_gait_symmetry()["stance_duration"]

    def _reward_stage_a_v6s_symmetry_step_length(self):
        return self._v6s_gait_symmetry()["step_length"]

    def _reward_stage_a_v6s_symmetry_swing_height(self):
        return self._v6s_gait_symmetry()["swing_height"]

    def _reward_stage_a_v6s_symmetry_lower_rom(self):
        return self._v6s_gait_symmetry()["lower_rom"]

    def _compute_reward(self):
        self._v6s_gait_cache = None
        result = super()._compute_reward()
        if self.stage_a_reward_logging_enabled and self._v6s_symmetry_enabled:
            symmetry = self._v6s_gait_symmetry()
            self.log_dict["stage_a_v6s_symmetry_stance_fraction_abs"] = symmetry["stance_fraction_abs"]
            self.log_dict["stage_a_v6s_symmetry_step_length_abs_m"] = symmetry["step_length_abs_m"]
            self.log_dict["stage_a_v6s_symmetry_swing_height_abs_m"] = symmetry["swing_height_abs_m"]
            self.log_dict["stage_a_v6s_symmetry_lower_rom_abs_rad"] = symmetry["lower_rom_abs_rad"]
            self.log_dict["stage_a_v6s_symmetry_valid_fraction"] = symmetry["valid_fraction"]
        return result


class StageAV6SStraightGaitPPO(StageAV6RFalconJointPPO):
    """No new policy architecture; semantic alias for V6S provenance."""


__all__ = ["StageAV6SStraightGaitTask", "StageAV6SStraightGaitPPO"]
