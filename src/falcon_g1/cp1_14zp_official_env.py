"""Official-teacher evaluation environment with no force or command rewriting."""
from __future__ import annotations

import torch

from humanoidverse.envs.decoupled_locomotion.decoupled_locomotion_stand_height_waist_wbc_ma_diff_force import (
    LeggedRobotDecoupledLocomotionStanceHeightWBCForce,
)
from humanoidverse.envs.legged_base_task.legged_robot_base_ma import LeggedRobotBase


class OfficialTeacherNoForceTask(LeggedRobotDecoupledLocomotionStanceHeightWBCForce):
    """Keep the official WBC task while freezing the evaluation contract."""

    def __init__(self, config, device):
        self.official_requested_command = None
        self.official_fixed_upper_target = None
        self.official_route_rows = []
        self.official_upper_target_resample_count = 0
        super().__init__(config, device)

    def _calculate_ee_forces(self):
        self.left_ee_apply_force.zero_()
        self.right_ee_apply_force.zero_()
        self.apply_force_tensor.zero_()
        self.apply_force_pos_tensor.zero_()

    def _apply_force_in_physics_step(self):
        self.torques = self._compute_torques(self.actions_after_delay).view(self.torques.shape)
        self.simulator.apply_torques_at_dof(self.torques)

    def _check_termination(self):
        super()._check_termination()
        self.cp1_14zp_last_timeout = (self.reset_buf.bool() & self.time_out_buf.bool()).clone()

    def _apply_exact_command(self):
        if self.official_requested_command is None:
            return
        requested = self.official_requested_command
        moving = torch.any(requested.abs() > 1.0e-7, dim=-1).to(self.commands.dtype)
        self.commands[:, :3] = requested
        self.commands[:, 3] = 0.0
        self.commands[:, 4] = moving
        self.tapping_in_place[:, 0] = moving
        self.commands[:, 5:8] = 0.0
        self.commands[:, 8] = float(self.config.rewards.desired_base_height)

    def set_is_evaluating(self, command=None):
        super().set_is_evaluating(command=command)
        if command is None:
            raise ValueError("official evaluation requires an explicit command")
        requested = torch.as_tensor(command, device=self.device, dtype=self.commands.dtype).view(1, 3)
        self.official_requested_command = requested.expand(self.num_envs, -1).clone()
        self._apply_exact_command()

    def set_fixed_upper_target(self, target):
        target = torch.as_tensor(target, device=self.device, dtype=self.ref_upper_dof_pos.dtype)
        if target.ndim == 1:
            target = target.view(1, -1)
        if tuple(target.shape) != (self.num_envs, 14):
            raise ValueError(f"official upper target must be ({self.num_envs}, 14), got {tuple(target.shape)}")
        if not torch.isfinite(target).all():
            raise ValueError("official upper target must be finite")
        self.official_fixed_upper_target = target.clone()
        self.ref_upper_dof_pos[:] = self.official_fixed_upper_target

    def _pre_compute_observations_callback(self):
        # Use the official base-state update, then restore the frozen upper reference.
        LeggedRobotBase._pre_compute_observations_callback(self)
        if self.official_fixed_upper_target is not None:
            self.ref_upper_dof_pos[:] = self.official_fixed_upper_target

    def _update_tasks_callback(self):
        # The base callback handles only generic physics-side maintenance.  Calling
        # the locomotion callback would rewrite direct yaw through a heading target.
        LeggedRobotBase._update_tasks_callback(self)
        before = self.commands[:, :3].detach().clone()
        self._apply_exact_command()
        after = self.commands[:, :3].detach().clone()
        self.official_route_rows.append(
            {
                "requested_command": self.official_requested_command.detach().cpu().tolist(),
                "effective_command": before.cpu().tolist(),
                "post_callback_command": after.cpu().tolist(),
                "command_stand": self.commands[:, 4].detach().cpu().tolist(),
                "tapping": self.tapping_in_place.detach().cpu().tolist(),
            }
        )

    def _reset_tasks_callback(self, env_ids):
        super()._reset_tasks_callback(env_ids)
        self._apply_exact_command()

    def _reset_robot_states_callback(self, env_ids, target_states=None):
        super()._reset_robot_states_callback(env_ids, target_states)
        if self.official_fixed_upper_target is None or len(env_ids) == 0:
            return
        self.simulator.dof_pos[env_ids.unsqueeze(1), self.upper_dof_indices] = self.official_fixed_upper_target[env_ids]
        self.simulator.dof_vel[env_ids.unsqueeze(1), self.upper_dof_indices] = 0.0
        self.ref_upper_dof_pos[env_ids] = self.official_fixed_upper_target[env_ids]

