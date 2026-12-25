"""Clean Stage-A no-box adapter for the pinned FALCON IsaacSim backend.

This module intentionally does not import any CP1.14, student, adapter, or
legacy checkpoint code.  It retains the upstream 575-D actor observation and
29-action FALCON task, disables only the external hand-force path, and makes
the Stage-A posture/anchor distribution explicit.
"""

from __future__ import annotations

import math
import time
from copy import deepcopy
from collections.abc import Callable, Mapping

import torch
import torch.nn as nn
import torch.optim as optim

from isaac_utils.rotations import get_euler_xyz_in_tensor
from humanoidverse.agents.decouple.ppo_decoupled_wbc_ma import PPOMultiActorCritic
from humanoidverse.envs.decoupled_locomotion.decoupled_locomotion_stand_height_waist_wbc_ma_diff_force import (
    LeggedRobotDecoupledLocomotionStanceHeightWBCForce,
)
from falcon_g1.stage_a_residual_adapter import (
    FrozenBaseResidualAdapterActor,
    custom_reference_mask,
    neutralize_reference_observation,
)


class StageANoBoxTask(LeggedRobotDecoupledLocomotionStanceHeightWBCForce):
    """Pinned FALCON locomotion task with no external EE force or box.

    The source task otherwise keeps its native reward, motion library, PD
    torque path, terrain, observation builder, and 29-DoF joint mapping.
    """

    _NATIVE = 0
    _Q0_VX03 = 1
    _Z074_BETA08 = 2
    _Z074_BETA06 = 3
    _Z072_BETA08 = 4
    _A1_ADAPTATION = 5
    _A2_ADAPTATION = 6
    _A1B_ADAPTATION = 7
    _SAGITTAL_ADAPTATION = 8
    _A1D_ADAPTATION = 9
    _RESIDUAL_ADAPTER_ADAPTATION = 10

    def __init__(self, config, device):
        if bool(config.get("apply_force_in_physics_step", True)):
            raise ValueError("Stage A is no-box/no-contact: apply_force_in_physics_step must be false")
        if float(config.get("random_force_prob", 0.0)) != 0.0:
            raise ValueError("Stage A is no-box/no-contact: random_force_prob must be zero")
        if not bool(config.get("residual_upper_body_action", False)):
            raise ValueError("Stage A must retain the official FALCON residual upper-target mapping")
        stage_mode = str(config.get("stage_a", {}).get("mode", "POSTURE")).upper()
        if bool(config.get("stage_a", {}).get("physical_palm_aux_enabled", False)) and stage_mode not in {"RESIDUAL_ADAPTER", "RESIDUAL_ADAPTER_V2"}:
            raise ValueError("The Stage-A palm auxiliary reward requires a residual-adapter mode")
        self._stage_a_waist_reference_residual = bool(
            config.get("stage_a_waist_reference_residual", False)
        )
        self._stage_a_command_relative_torso_reward = bool(
            config.get("stage_a", {}).get("command_relative_torso_orientation", False)
        )
        self._stage_a_residual_adapter_target_semantics = bool(
            config.get("stage_a_adapter_target_semantics", False)
        )
        self._stage_a_fast_inspired = bool(
            config.get("stage_a", {}).get("fast_inspired_objective", False)
        )
        self._stage_a_v4_constrained_forward = bool(
            config.get("stage_a", {}).get("v4_constrained_forward", False)
        )
        if self._stage_a_fast_inspired and stage_mode not in {"RESIDUAL_ADAPTER", "RESIDUAL_ADAPTER_V2"}:
            raise ValueError("FAST_INSPIRED_OBJECTIVE_REQUIRES_RESIDUAL_ADAPTER")
        super().__init__(config, device)

        stage = config.stage_a
        self.stage_a_mode = str(stage.get("mode", "POSTURE")).upper()
        if self.stage_a_mode not in {"POSTURE", "A1", "A1B", "SAGITTAL", "A1D", "A2", "RESIDUAL_ADAPTER", "RESIDUAL_ADAPTER_V2"}:
            raise ValueError(f"unsupported Stage-A curriculum mode: {self.stage_a_mode}")
        self._stage_a_v2 = self.stage_a_mode == "RESIDUAL_ADAPTER_V2"
        # This opt-in is deliberately narrower than the reusable adapter
        # mode: it is the fixed V3 final task, not another velocity/alpha
        # curriculum. Keeping it explicit prevents a future campaign from
        # accidentally inheriting the old 0.1/0.2 m/s sampler.
        self._stage_a_final_task = bool(stage.get("final_task_training", False))
        if self._stage_a_final_task:
            if self.stage_a_mode != "RESIDUAL_ADAPTER":
                raise ValueError("FINAL_TASK_TRAINING_REQUIRES_RESIDUAL_ADAPTER")
            if not self._stage_a_fast_inspired:
                raise ValueError("FINAL_TASK_TRAINING_REQUIRES_FAST_INSPIRED_OBJECTIVE")
        if self._stage_a_v4_constrained_forward:
            if not self._stage_a_final_task or not self._stage_a_fast_inspired:
                raise ValueError("V4_CONSTRAINED_FORWARD_REQUIRES_FINAL_FAST_ADAPTER_TASK")
            if bool(self.config.rewards.only_positive_rewards):
                raise ValueError("V4_CONSTRAINT_PENALTIES_REQUIRE_SIGNED_REWARDS")
            if str(stage.get("v4_constraint_label", "")) != "PPO_LAGRANGIAN_ENGINEERING_CONSTRAINT":
                raise ValueError("V4_CONSTRAINT_LABEL_MISMATCH")
        self.stage_a_global_iteration = int(stage.get("curriculum_iteration_start", 0))
        self.stage_a_v2_level = int(stage.get("v2_curriculum_level", 1))
        if self._stage_a_v2 and self.stage_a_v2_level not in (1, 2, 3, 4):
            raise ValueError("V2 curriculum level must be one of 1, 2, 3, or 4")
        self._stage_a_transition_enabled = self._stage_a_v2 or self._stage_a_final_task
        self.stage_a_transition_s = float(stage.get("transition_s", 2.0)) if self._stage_a_transition_enabled else 0.0
        if self._stage_a_transition_enabled and self.stage_a_transition_s <= 0.0:
            raise ValueError("custom posture transition must be positive")
        if self._stage_a_final_task and abs(self.stage_a_transition_s - 2.5) > 1.0e-6:
            raise ValueError("FINAL_TASK_TRANSITION_MUST_BE_2P5_SECONDS")
        raw_a1d_waist_schedule = stage.get("a1d_waist_schedule_deg", ((0, 2.0), (15, 4.0), (30, 6.0)))
        self.stage_a_a1d_waist_schedule = tuple(
            (int(item[0]), float(item[1])) for item in raw_a1d_waist_schedule
        )
        if not self.stage_a_a1d_waist_schedule or self.stage_a_a1d_waist_schedule[0][0] != 0:
            raise ValueError("A1D waist schedule must start at iteration 0")
        if any(first >= second for (first, _), (second, _) in zip(self.stage_a_a1d_waist_schedule, self.stage_a_a1d_waist_schedule[1:])):
            raise ValueError("A1D waist schedule iterations must be strictly increasing")
        raw_a1d_velocity_levels = stage.get("a1d_velocity_levels", (0.0, 0.1, 0.2, 0.3))
        raw_a1d_velocity_starts = stage.get("a1d_velocity_starts", (50, 70, 100))
        self.stage_a_a1d_velocity_levels = torch.as_tensor(
            [float(value) for value in raw_a1d_velocity_levels], dtype=torch.float32, device=self.device
        )
        self.stage_a_a1d_velocity_starts = tuple(int(value) for value in raw_a1d_velocity_starts)
        if tuple(self.stage_a_a1d_velocity_levels.shape) != (4,) or tuple(self.stage_a_a1d_velocity_starts) != (50, 70, 100):
            raise ValueError("A1D velocity curriculum must be [0,.1,.2,.3] at starts [50,70,100]")
        if not torch.all(self.stage_a_a1d_velocity_levels[1:] > self.stage_a_a1d_velocity_levels[:-1]):
            raise ValueError("A1D velocity levels must be strictly increasing")
        self.stage_a_a1d_target_waist_pitch = float(stage.get("a1d_target_waist_pitch_rad", math.radians(6.0)))
        self.stage_a_a1d_force_stance = bool(stage.get("a1d_force_stance", False))
        names = ("Z074_BETA08", "Z074_BETA06", "Z072_BETA08")
        targets = []
        waist_pitch = []
        for name in names:
            posture = stage.postures[name]
            q = torch.as_tensor(posture.upper14, dtype=torch.float32, device=self.device)
            if tuple(q.shape) != (14,):
                raise ValueError(f"{name}.upper14 must contain 14 values, got {tuple(q.shape)}")
            targets.append(q)
            waist_pitch.append(float(posture.waist_pitch_rad))
        self.stage_a_upper_targets = torch.stack(targets, dim=0)
        self.stage_a_waist_pitch = torch.tensor(waist_pitch, dtype=torch.float32, device=self.device)
        a2_upper = stage.get("a2_upper14", None)
        if a2_upper is None:
            a2_upper = targets[0]
        self.stage_a_a2_upper_target = torch.as_tensor(a2_upper, dtype=torch.float32, device=self.device)
        if tuple(self.stage_a_a2_upper_target.shape) != (14,):
            raise ValueError("stage_a.a2_upper14 must contain 14 values")
        self.stage_a_a2_waist_pitch = torch.tensor(
            float(stage.get("a2_waist_pitch_rad", waist_pitch[0])), dtype=torch.float32, device=self.device
        )
        adapter_upper = stage.get("adapter_upper14", stage.get("a2_upper14", targets[0]))
        self.stage_a_adapter_upper_target = torch.as_tensor(
            adapter_upper, dtype=torch.float32, device=self.device
        )
        if tuple(self.stage_a_adapter_upper_target.shape) != (14,):
            raise ValueError("stage_a.adapter_upper14 must contain 14 values")
        self.stage_a_adapter_waist_pitch = torch.tensor(
            float(stage.get("adapter_waist_pitch_rad", math.radians(6.0))),
            dtype=torch.float32,
            device=self.device,
        )
        self._stage_a_palm_aux_enabled = bool(stage.get("physical_palm_aux_enabled", False))
        if self._stage_a_palm_aux_enabled:
            palm_cfg = stage.get("physical_palm", None)
            if palm_cfg is None:
                raise ValueError("RESIDUAL_ADAPTER_REQUIRES_CALIBRATED_PHYSICAL_PALM_CONFIG")
            target_xyz = palm_cfg.get("target_xyz_world", palm_cfg.get("target_xyz_local", None))
            if target_xyz is None:
                raise ValueError("physical_palm.target_xyz_world is required")
            self.stage_a_palm_target_world = torch.as_tensor(
                target_xyz, dtype=torch.float32, device=self.device
            )
            # Keep the old attribute name as a compatibility alias, but the
            # reward path below treats z as an absolute world coordinate.
            self.stage_a_palm_target_local = self.stage_a_palm_target_world.clone()
            self.stage_a_palm_offset_local = torch.as_tensor(
                palm_cfg.offset_local, dtype=torch.float32, device=self.device
            )
            self.stage_a_palm_frame_local = torch.as_tensor(
                palm_cfg.frame_from_link, dtype=torch.float32, device=self.device
            )
            if tuple(self.stage_a_palm_target_world.shape) != (2, 3):
                raise ValueError("physical_palm.target_xyz_world must be [2,3]")
            if tuple(self.stage_a_palm_offset_local.shape) != (2, 3):
                raise ValueError("physical_palm.offset_local must be [2,3]")
            if tuple(self.stage_a_palm_frame_local.shape) != (2, 3, 3):
                raise ValueError("physical_palm.frame_from_link must be [2,3,3]")
            self.stage_a_palm_target_normal_local = torch.tensor(
                [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32, device=self.device
            )
            self.stage_a_palm_target_distal_local = torch.tensor(
                [[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=torch.float32, device=self.device
            )
            if self._stage_a_v2:
                alpha_cfg = palm_cfg.get("alpha_fk_targets", None)
                if not isinstance(alpha_cfg, Mapping):
                    raise ValueError("RESIDUAL_ADAPTER_V2_REQUIRES_ALPHA_FK_TARGETS")
                self.stage_a_palm_alpha_grid = torch.as_tensor(
                    alpha_cfg["alpha_grid"], dtype=torch.float32, device=self.device
                )
                self.stage_a_palm_alpha_xyz = torch.as_tensor(
                    alpha_cfg["target_xyz_world"], dtype=torch.float32, device=self.device
                )
                self.stage_a_palm_alpha_normal = torch.as_tensor(
                    alpha_cfg["target_normal_world"], dtype=torch.float32, device=self.device
                )
                self.stage_a_palm_alpha_distal = torch.as_tensor(
                    alpha_cfg["target_distal_world"], dtype=torch.float32, device=self.device
                )
                expected = (int(self.stage_a_palm_alpha_grid.numel()), 2, 3)
                if tuple(self.stage_a_palm_alpha_xyz.shape) != expected or tuple(self.stage_a_palm_alpha_normal.shape) != expected or tuple(self.stage_a_palm_alpha_distal.shape) != expected:
                    raise ValueError("ALPHA_FK_TARGET_SHAPE_MISMATCH")
                if abs(float(self.stage_a_palm_alpha_grid[-1].item()) - 1.0) > 1.0e-6:
                    raise ValueError("ALPHA_FK_TARGET_GRID_MUST_END_AT_ONE")
        else:
            self.stage_a_palm_target_world = None
            self.stage_a_palm_target_local = None
            self.stage_a_palm_offset_local = None
            self.stage_a_palm_frame_local = None
        self.stage_a_anchor_total = float(stage.get("anchor_total", 0.30))
        if self.stage_a_anchor_total not in (0.25, 0.30, 0.40, 0.50):
            raise ValueError("Stage A anchor_total must be 0.25, 0.30, 0.40, or the 0.50 forgetting fallback")
        if self._stage_a_final_task and abs(self.stage_a_anchor_total - 0.30) > 1.0e-6:
            raise ValueError("FINAL_TASK_REQUIRES_70_30_ADAPTATION_Q0_MIX")
        self.stage_a_kind = torch.full((self.num_envs,), self._NATIVE, dtype=torch.long, device=self.device)
        self.stage_a_adaptation_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.stage_a_alpha = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.stage_a_waist_fraction = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.stage_a_velocity_level = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.stage_a_desired_velocity = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.stage_a_target_upper_dof_pos = torch.zeros(
            self.num_envs, self.config.robot.upper_body_actions_dim, dtype=torch.float32, device=self.device
        )
        self.stage_a_desired_upper_dof_pos = torch.zeros(
            self.num_envs, self.config.robot.upper_body_actions_dim, dtype=torch.float32, device=self.device
        )
        self.stage_a_desired_waist_pitch = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.stage_a_transition_progress = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
        self.stage_a_target_alpha_effective = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.stage_a_tracking_scale = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
        self.stage_a_ref_before_override = torch.zeros_like(self.stage_a_desired_upper_dof_pos)
        self.stage_a_ref_after_override = torch.zeros_like(self.stage_a_desired_upper_dof_pos)
        self.stage_a_waist_before_override = torch.zeros(self.num_envs, 3, dtype=torch.float32, device=self.device)
        self.stage_a_waist_after_override = torch.zeros_like(self.stage_a_waist_before_override)
        self.stage_a_override_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.stage_a_resample_count = 0
        self.stage_a_current_adapter_delta = torch.zeros(
            self.num_envs, int(self.config.robot.actions_dim), dtype=torch.float32, device=self.device
        )
        self.stage_a_previous_adapter_delta = torch.zeros_like(self.stage_a_current_adapter_delta)
        self._stage_a_fast_delta_difference = torch.zeros_like(self.stage_a_current_adapter_delta)
        self._stage_a_fast_stability_cache = None
        self._stage_a_fast_state_source = "not_computed"
        self.stage_a_reward_logging_enabled = bool(stage.get("independent_reward_logging", False))
        self._stage_a_v4_init_constraints(stage)
        self._stage_a_assign(torch.arange(self.num_envs, device=self.device))

    def _calculate_ee_forces(self):
        """Keep inherited force telemetry deterministic zero; never use Jacobians."""
        self.left_ee_apply_force.zero_()
        self.right_ee_apply_force.zero_()
        self.apply_force_tensor.zero_()
        self.apply_force_pos_tensor.zero_()

    def _stage_a_v4_init_constraints(self, stage) -> None:
        """Initialize the explicit V4 forward/stability engineering constraint.

        This is intentionally a PPO-Lagrangian-style shaping implementation,
        not a claim of CPO.  The raw costs retain the exact requested units;
        their independently bounded duals supply the unit conversion in the
        lower-body reward only.  q0 anchor environments always carry zero V4
        cost and retain the recovered FALCON behavior.
        """
        self.stage_a_v4_constraint_names = ("reverse", "root", "support", "slip")
        self.stage_a_v4_costs = torch.zeros(self.num_envs, 4, dtype=torch.float32, device=self.device)
        self.stage_a_v4_constraint_penalty = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.stage_a_v4_rolling_vx = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.stage_a_v4_reverse_termination = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.stage_a_v4_upstream_termination = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.stage_a_v4_root_height_termination = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.stage_a_v4_reverse_streak = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.stage_a_v4_full_target_root_x = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.stage_a_v4_full_target_seen = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.stage_a_v4_vx_history = torch.zeros(self.num_envs, 1, dtype=torch.float32, device=self.device)
        self.stage_a_v4_vx_history_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.stage_a_v4_window_steps = 1
        self.stage_a_v4_reverse_guard_hold_steps = 1
        self.stage_a_v4_reverse_guard_grace_s = 0.0
        self.stage_a_v4_root_floor_m = 0.0
        self.stage_a_v4_slip_threshold_mps = 0.0
        self.stage_a_v4_dual_lambdas = torch.zeros(4, dtype=torch.float32, device=self.device)
        self.stage_a_v4_dual_lambdas_applied = torch.zeros(4, dtype=torch.float32, device=self.device)
        self.stage_a_v4_dual_lambda_max = torch.zeros(4, dtype=torch.float32, device=self.device)
        self.stage_a_v4_dual_update_per_s = torch.zeros(4, dtype=torch.float32, device=self.device)
        if not self._stage_a_v4_constrained_forward:
            return

        rolling_window_s = float(stage.get("v4_rolling_window_s", 0.50))
        self.stage_a_v4_window_steps = max(1, int(round(rolling_window_s / float(self.dt))))
        self.stage_a_v4_reverse_guard_hold_steps = max(
            1, int(math.ceil(float(stage.get("v4_reverse_guard_hold_s", 0.50)) / float(self.dt)))
        )
        self.stage_a_v4_reverse_guard_grace_s = float(stage.get("v4_reverse_guard_grace_s", 0.25))
        self.stage_a_v4_root_floor_m = float(stage["v4_root_floor_m"])
        self.stage_a_v4_slip_threshold_mps = float(stage["v4_slip_threshold_mps"])
        if not (0.0 < self.stage_a_v4_root_floor_m < 1.50):
            raise ValueError("V4_ROOT_FLOOR_INVALID")
        if self.stage_a_v4_slip_threshold_mps < 0.0:
            raise ValueError("V4_SLIP_THRESHOLD_INVALID")
        initial = torch.as_tensor(stage.get("v4_dual_lambda_init"), dtype=torch.float32, device=self.device)
        maximum = torch.as_tensor(stage.get("v4_dual_lambda_max"), dtype=torch.float32, device=self.device)
        update = torch.as_tensor(stage.get("v4_dual_update_per_s"), dtype=torch.float32, device=self.device)
        if tuple(initial.shape) != (4,) or tuple(maximum.shape) != (4,) or tuple(update.shape) != (4,):
            raise ValueError("V4_DUAL_VECTOR_MUST_HAVE_FOUR_ENTRIES")
        if torch.any(initial < 0.0) or torch.any(maximum < initial) or torch.any(update < 0.0):
            raise ValueError("V4_DUAL_VECTOR_INVALID")
        self.stage_a_v4_dual_lambdas.copy_(initial)
        self.stage_a_v4_dual_lambdas_applied.copy_(initial)
        self.stage_a_v4_dual_lambda_max.copy_(maximum)
        self.stage_a_v4_dual_update_per_s.copy_(update)
        self.stage_a_v4_vx_history = torch.zeros(
            self.num_envs, self.stage_a_v4_window_steps, dtype=torch.float32, device=self.device
        )

    def _stage_a_v4_reset_constraints(self, env_ids) -> None:
        if not self._stage_a_v4_constrained_forward or len(env_ids) == 0:
            return
        self.stage_a_v4_costs[env_ids] = 0.0
        self.stage_a_v4_constraint_penalty[env_ids] = 0.0
        self.stage_a_v4_rolling_vx[env_ids] = 0.0
        self.stage_a_v4_reverse_termination[env_ids] = False
        self.stage_a_v4_upstream_termination[env_ids] = False
        self.stage_a_v4_root_height_termination[env_ids] = False
        self.stage_a_v4_reverse_streak[env_ids] = 0
        self.stage_a_v4_full_target_root_x[env_ids] = 0.0
        self.stage_a_v4_full_target_seen[env_ids] = False
        self.stage_a_v4_vx_history[env_ids] = 0.0
        self.stage_a_v4_vx_history_count[env_ids] = 0

    def _stage_a_v4_update_constraint_state(self) -> None:
        """Update calibrated costs and the continuous reverse-gait guard."""
        if not self._stage_a_v4_constrained_forward:
            return
        # This hook is called after PhysX refresh, before reward aggregation.
        # Do not reuse the previous control-step stability cache.
        self._stage_a_fast_stability_cache = None
        velocity_x = torch.nan_to_num(self.base_lin_vel[:, 0])
        if self.stage_a_v4_window_steps > 1:
            self.stage_a_v4_vx_history[:, :-1].copy_(self.stage_a_v4_vx_history[:, 1:].clone())
        self.stage_a_v4_vx_history[:, -1] = velocity_x
        self.stage_a_v4_vx_history_count.clamp_(max=self.stage_a_v4_window_steps)
        self.stage_a_v4_vx_history_count.add_(1).clamp_(max=self.stage_a_v4_window_steps)
        self.stage_a_v4_rolling_vx.copy_(
            self.stage_a_v4_vx_history.sum(dim=1) / self.stage_a_v4_vx_history_count.clamp_min(1)
        )

        elapsed = self.episode_length_buf.to(dtype=torch.float32) * float(self.dt)
        full_target = self.stage_a_adaptation_mask & (elapsed >= self.stage_a_transition_s)
        root_x = self.simulator.robot_root_states[:, 0]
        newly_full_target = full_target & ~self.stage_a_v4_full_target_seen
        if torch.any(newly_full_target):
            self.stage_a_v4_full_target_root_x[newly_full_target] = root_x[newly_full_target]
        self.stage_a_v4_full_target_seen |= full_target

        stability = self._stage_a_fast_stability_state()
        root_z = self.simulator.robot_root_states[:, 2]
        costs = torch.stack(
            (
                torch.square(torch.relu(-self.stage_a_v4_rolling_vx)),
                torch.square(torch.relu(self.stage_a_v4_root_floor_m - root_z)),
                torch.square(torch.relu(-stability["support_margin_proxy_m"])),
                torch.square(torch.relu(stability["foot_slip_mps"] - self.stage_a_v4_slip_threshold_mps)),
            ),
            dim=-1,
        )
        costs = costs * full_target.unsqueeze(-1).to(dtype=costs.dtype)
        self.stage_a_v4_costs.copy_(costs)
        self.stage_a_v4_dual_lambdas_applied.copy_(self.stage_a_v4_dual_lambdas)
        self.stage_a_v4_constraint_penalty.copy_(
            (costs * self.stage_a_v4_dual_lambdas_applied).sum(dim=-1)
        )
        if torch.any(full_target):
            mean_cost = costs[full_target].mean(dim=0)
            updated = self.stage_a_v4_dual_lambdas + (
                self.stage_a_v4_dual_update_per_s * mean_cost * float(self.dt)
            )
            self.stage_a_v4_dual_lambdas.copy_(torch.minimum(updated, self.stage_a_v4_dual_lambda_max))

        guard_ready = full_target & (
            elapsed >= self.stage_a_transition_s + self.stage_a_v4_reverse_guard_grace_s
        )
        relative_forward_displacement = root_x - self.stage_a_v4_full_target_root_x
        reverse_condition = guard_ready & self.stage_a_v4_full_target_seen & (
            relative_forward_displacement < 0.0
        ) & (self.stage_a_v4_rolling_vx < 0.0)
        self.stage_a_v4_reverse_streak.copy_(torch.where(
            reverse_condition,
            self.stage_a_v4_reverse_streak + 1,
            torch.zeros_like(self.stage_a_v4_reverse_streak),
        ))
        self.stage_a_v4_reverse_termination.copy_(
            reverse_condition & (self.stage_a_v4_reverse_streak >= self.stage_a_v4_reverse_guard_hold_steps)
        )

    def _check_termination(self):
        """Keep upstream fall rules and add V4's sustained reverse guard."""
        super()._check_termination()
        if not self._stage_a_v4_constrained_forward:
            return
        self.stage_a_v4_upstream_termination.copy_(self.reset_buf.bool())
        root_low = self.simulator.robot_root_states[:, 2] < float(
            self.config.termination_scales.termination_min_base_height
        )
        self.stage_a_v4_root_height_termination.copy_(root_low & self.reset_buf.bool())
        self._stage_a_v4_update_constraint_state()
        self.reset_buf |= self.stage_a_v4_reverse_termination

    def reset_envs_idx(self, env_ids, target_states=None, target_buf=None):
        result = super().reset_envs_idx(env_ids, target_states=target_states, target_buf=target_buf)
        if hasattr(self, "stage_a_current_adapter_delta"):
            self.stage_a_current_adapter_delta[env_ids] = 0.0
            self.stage_a_previous_adapter_delta[env_ids] = 0.0
            self._stage_a_fast_delta_difference[env_ids] = 0.0
            self.stage_a_tracking_scale[env_ids] = 1.0
        if hasattr(self, "stage_a_v4_costs"):
            self._stage_a_v4_reset_constraints(env_ids)
        return result

    def set_stage_a_adapter_delta(self, delta: torch.Tensor | None) -> None:
        """Publish the sampled adapter delta before the simulator step.

        The value is telemetry/reward state only; it never changes the frozen
        575-D actor observation or the official 29-D action contract.
        """
        if not self._stage_a_fast_inspired:
            return
        if delta is None:
            self.stage_a_current_adapter_delta.zero_()
            return
        if tuple(delta.shape) != tuple(self.stage_a_current_adapter_delta.shape):
            raise ValueError(
                "FAST_ADAPTER_DELTA_SHAPE_MISMATCH: "
                f"expected {tuple(self.stage_a_current_adapter_delta.shape)}, got {tuple(delta.shape)}"
            )
        self.stage_a_current_adapter_delta.copy_(delta.detach())

    def _stage_a_fast_stability_state(self) -> dict[str, torch.Tensor]:
        """Return CoM/CoP/support/slip telemetry from the live simulator.

        IsaacLab exposes exact body COM locations and masses. The simulator's
        foot force is still a net body force, so the CoP/support quantity here
        is explicitly a foot-center/net-force proxy, not a contact-patch CoP.
        """
        if self._stage_a_fast_stability_cache is not None:
            return self._stage_a_fast_stability_cache
        root = self.simulator.robot_root_states[:, :3]
        com = root.clone()
        source = "root_proxy_fallback"
        try:
            robot_data = self.simulator._robot.data
            body_com = getattr(robot_data, "body_com_pos_w", None)
            masses = getattr(robot_data, "default_mass", None)
            if body_com is not None and masses is not None:
                if masses.ndim == 1:
                    masses = masses.unsqueeze(0).expand(body_com.shape[0], -1)
                total_mass = masses.sum(dim=1).clamp_min(1.0e-6)
                if body_com.shape[:2] == masses.shape[:2]:
                    com = (body_com * masses.unsqueeze(-1)).sum(dim=1) / total_mass.unsqueeze(-1)
                    source = "IsaacLab ArticulationData.body_com_pos_w weighted by default_mass"
        except Exception:
            # A critic/reward diagnostic must remain usable on older snapshots;
            # the source is recorded so the fallback is visible in the report.
            pass
        feet_pos = self.simulator._rigid_body_pos[:, self.feet_indices, :3]
        feet_vel = self.simulator._rigid_body_vel[:, self.feet_indices, :3]
        foot_forces = self.simulator.contact_forces[:, self.feet_indices, :3]
        force_norm = torch.linalg.vector_norm(foot_forces, dim=-1)
        contact = force_norm > 1.0
        normal = torch.clamp(foot_forces[..., 2], min=0.0)
        normal_total = normal.sum(dim=1)
        weighted_cop = (feet_pos * normal.unsqueeze(-1)).sum(dim=1)
        midpoint = feet_pos.mean(dim=1)
        cop = torch.where(
            normal_total[:, None] > 1.0e-5,
            weighted_cop / normal_total[:, None].clamp_min(1.0e-5),
            midpoint,
        )
        support_half_width = 0.5 * torch.abs(feet_pos[:, 0, 1] - feet_pos[:, 1, 1])
        support_margin = support_half_width - torch.abs(com[:, 1] - midpoint[:, 1])
        active_count = contact.sum(dim=1).to(dtype=torch.float32)
        slip = (torch.linalg.vector_norm(feet_vel, dim=-1) * contact).sum(dim=1) / active_count.clamp_min(1.0)
        state = {
            "com_world": torch.nan_to_num(com),
            "cop_proxy_world": torch.nan_to_num(cop),
            "com_minus_cop_xy": torch.nan_to_num(com[:, :2] - cop[:, :2]),
            "support_margin_proxy_m": torch.nan_to_num(support_margin),
            "foot_slip_mps": torch.nan_to_num(slip),
            "contact_ratio": contact.to(dtype=torch.float32).mean(dim=1),
            "foot_force_norm": torch.nan_to_num(force_norm),
            "foot_contact": contact,
        }
        self._stage_a_fast_state_source = source
        self._stage_a_fast_stability_cache = state
        return state

    def _get_obs_stage_a_fast_privileged(self):
        """8-D critic-only stability signal; actor remains exactly 575-D."""
        if not self._stage_a_fast_inspired:
            return torch.zeros(self.num_envs, 8, dtype=torch.float32, device=self.device)
        state = self._stage_a_fast_stability_state()
        root_xy = self.simulator.robot_root_states[:, :2]
        com_rel = state["com_world"][:, :2] - root_xy
        cop_rel = state["cop_proxy_world"][:, :2] - root_xy
        privileged = torch.cat(
            (
                com_rel,
                cop_rel,
                state["com_minus_cop_xy"],
                state["support_margin_proxy_m"].unsqueeze(-1),
                state["foot_slip_mps"].unsqueeze(-1),
            ),
            dim=-1,
        )
        return torch.nan_to_num(privileged, nan=0.0, posinf=5.0, neginf=-5.0).clamp(-5.0, 5.0)

    def _stage_a_update_tracking_scale(self) -> None:
        """Adapt only posture/palm reward weight when support deteriorates.

        Locomotion and stability rewards keep their nominal weights.  q0
        retention environments stay at one, while final-task environments
        smoothly recover from the configured floor as their live support
        proxy improves.
        """
        self.stage_a_tracking_scale.fill_(1.0)
        if not (self._stage_a_final_task and self._stage_a_fast_inspired):
            return
        stability = self._stage_a_fast_stability_state()
        low = float(self.config.stage_a.get("fast_tracking_margin_low_m", 0.02))
        high = float(self.config.stage_a.get("fast_tracking_margin_high_m", 0.08))
        floor = float(self.config.stage_a.get("fast_tracking_min_scale", 0.50))
        if not (0.0 < floor <= 1.0 and high > low):
            raise ValueError("INVALID_FAST_ADAPTIVE_TRACKING_CONFIG")
        normalized = (stability["support_margin_proxy_m"] - low) / (high - low)
        scale = floor + (1.0 - floor) * normalized.clamp(0.0, 1.0)
        self.stage_a_tracking_scale.copy_(
            torch.where(self.stage_a_adaptation_mask, scale, torch.ones_like(scale))
        )

    def _reward_stage_a_adapter_delta_action_rate_lower(self):
        if not self._stage_a_fast_inspired:
            return torch.zeros(self.num_envs, device=self.device)
        return torch.sum(torch.square(self._stage_a_fast_delta_difference[:, :15]), dim=1)

    def _reward_stage_a_adapter_delta_action_rate_upper(self):
        if not self._stage_a_fast_inspired:
            return torch.zeros(self.num_envs, device=self.device)
        return torch.sum(torch.square(self._stage_a_fast_delta_difference[:, 15:]), dim=1)

    def _reward_stage_a_com_support(self):
        if not self._stage_a_fast_inspired:
            return torch.zeros(self.num_envs, device=self.device)
        state = self._stage_a_fast_stability_state()
        distance = torch.linalg.vector_norm(state["com_minus_cop_xy"], dim=1)
        return torch.exp(-torch.square(distance / 0.15))

    def _reward_stage_a_foot_slip(self):
        if not self._stage_a_fast_inspired:
            return torch.zeros(self.num_envs, device=self.device)
        state = self._stage_a_fast_stability_state()
        return state["foot_slip_mps"].clamp(0.0, 5.0)

    def _compute_torques(self, actions):
        """Apply an absolute waist reference only in custom adaptation envs.

        The upstream position controller interprets lower-body actions as
        ``default_dof_pos + action_scale * action``.  Adding the command
        offset in action space is algebraically equivalent to
        ``command + action_scale * residual`` while preserving the upstream
        PD, clipping, and joint mapping implementation.  Native and q0
        anchor envs retain the original lower-body semantics.
        """
        enabled = (
            self._stage_a_waist_reference_residual
            and hasattr(self, "stage_a_adaptation_mask")
            and hasattr(self, "commands")
            and self.waist_pitch_dof_indice is not None
        )
        if not enabled:
            return super()._compute_torques(actions)
        action_scale = float(self.config.robot.control.action_scale)
        if action_scale <= 0.0:
            raise ValueError("stage_a waist-reference residual requires positive action_scale")
        effective_actions = actions.clone()
        waist_index = int(self.waist_pitch_dof_indice)
        adaptation = self.stage_a_adaptation_mask
        if self._stage_a_residual_adapter_target_semantics:
            # In adaptation envs the actor output is the sum of the frozen
            # neutral residual and the trainable delta.  FALCON's signed
            # target residual is ``reference - target = -scale * action``;
            # subtracting that signed residual therefore uses the official
            # plus-action PD mapping.  q0 anchors retain upstream semantics.
            if torch.any(adaptation):
                default_waist = self.default_dof_pos[0, waist_index]
                effective_actions[adaptation, waist_index] = (
                    self.commands[adaptation, 7] - default_waist
                ) / action_scale + actions[adaptation, waist_index]
                upper_width = int(self.config.robot.upper_body_actions_dim)
                effective_actions[adaptation, -upper_width:] = actions[adaptation, -upper_width:]
            return super()._compute_torques(effective_actions)
        if torch.any(adaptation):
            default_waist = self.default_dof_pos[0, waist_index]
            waist_command = self.commands[:, 7]
            effective_actions[adaptation, waist_index] += (
                waist_command[adaptation] - default_waist
            ) / action_scale
        return super()._compute_torques(effective_actions)

    def _apply_force_in_physics_step(self):
        """Use the upstream PD torque calculation with no rigid-body force call."""
        self.torques = self._compute_torques(self.actions_after_delay).view(self.torques.shape)
        self.simulator.apply_torques_at_dof(self.torques)

    def _stage_a_assign(self, env_ids: torch.Tensor) -> None:
        if env_ids.numel() == 0:
            return
        if self.stage_a_mode in {"RESIDUAL_ADAPTER", "RESIDUAL_ADAPTER_V2"}:
            # The final-task mode is a fixed 70/30 mix.  Its only alpha is
            # the within-episode transition progress below; it never samples
            # partial skills as independent training targets.
            draw = torch.rand(len(env_ids), device=self.device)
            kinds = torch.full(
                (len(env_ids),), self._RESIDUAL_ADAPTER_ADAPTATION,
                dtype=torch.long, device=self.device,
            )
            kinds[draw < self.stage_a_anchor_total] = self._Q0_VX03
            self.stage_a_kind[env_ids] = kinds
            self.stage_a_adaptation_mask[env_ids] = kinds == self._RESIDUAL_ADAPTER_ADAPTATION
            if self._stage_a_v2:
                values, probabilities = self._stage_a_v2_alpha_schedule()
                values = torch.as_tensor(values, dtype=torch.float32, device=self.device)
                probabilities = torch.as_tensor(probabilities, dtype=torch.float32, device=self.device)
                sample = torch.multinomial(probabilities, len(env_ids), replacement=True)
                self.stage_a_alpha[env_ids] = values[sample]
                self.stage_a_waist_fraction[env_ids] = self.stage_a_alpha[env_ids]
                self.stage_a_velocity_level[env_ids] = 0.3
            else:
                self.stage_a_alpha[env_ids] = 1.0
                self.stage_a_waist_fraction[env_ids] = 1.0
                self.stage_a_velocity_level[env_ids] = self._stage_a_sample_velocity_level(len(env_ids))
            self.stage_a_transition_progress[env_ids] = 0.0 if self._stage_a_transition_enabled else 1.0
            self.stage_a_resample_count += 1
            self._stage_a_refresh_target_buffers()
            return
        if self.stage_a_mode in {"A1", "A1B", "SAGITTAL", "A1D"}:
            draw = torch.rand(len(env_ids), device=self.device)
            anchor_each = self.stage_a_anchor_total / 2.0
            adaptation_kind = (
                self._A1B_ADAPTATION if self.stage_a_mode == "A1B"
                else self._SAGITTAL_ADAPTATION if self.stage_a_mode == "SAGITTAL"
                else self._A1_ADAPTATION if self.stage_a_mode != "A1D" else self._A1D_ADAPTATION
            )
            kinds = torch.full((len(env_ids),), adaptation_kind, dtype=torch.long, device=self.device)
            kinds[draw < anchor_each] = self._NATIVE
            kinds[(draw >= anchor_each) & (draw < self.stage_a_anchor_total)] = self._Q0_VX03
            self.stage_a_kind[env_ids] = kinds
            self.stage_a_adaptation_mask[env_ids] = kinds == adaptation_kind
            self.stage_a_alpha[env_ids] = 0.0
            self.stage_a_waist_fraction[env_ids] = self._stage_a_sample_waist_fraction(len(env_ids))
            if self.stage_a_mode == "A1D":
                self.stage_a_velocity_level[env_ids] = self._stage_a_sample_velocity_level(len(env_ids))
            else:
                self.stage_a_velocity_level[env_ids] = 0.0
            self.stage_a_resample_count += 1
            self._stage_a_refresh_target_buffers()
            return
        if self.stage_a_mode == "A2":
            draw = torch.rand(len(env_ids), device=self.device)
            anchor_each = self.stage_a_anchor_total / 2.0
            kinds = torch.full((len(env_ids),), self._A2_ADAPTATION, dtype=torch.long, device=self.device)
            kinds[draw < anchor_each] = self._NATIVE
            kinds[(draw >= anchor_each) & (draw < self.stage_a_anchor_total)] = self._Q0_VX03
            self.stage_a_kind[env_ids] = kinds
            self.stage_a_adaptation_mask[env_ids] = kinds == self._A2_ADAPTATION
            self.stage_a_waist_fraction[env_ids] = 1.0
            alpha_values, alpha_probs = self._stage_a_alpha_schedule()
            values = torch.as_tensor(alpha_values, dtype=torch.float32, device=self.device)
            probs = torch.as_tensor(alpha_probs, dtype=torch.float32, device=self.device)
            sample = torch.multinomial(probs, len(env_ids), replacement=True)
            self.stage_a_alpha[env_ids] = values[sample]
            self.stage_a_resample_count += 1
            self._stage_a_refresh_target_buffers()
            return
        # Initial exact global mix: 15% native FALCON anchor, 15% q0/vx=.3
        # anchor, 50% nominal, 10% each neighbour. The only allowed
        # forgetting fallback raises total anchors to 50%, preserving the
        # original 5:1:1 adaptation-relative posture ratio.
        draw = torch.rand(len(env_ids), device=self.device)
        anchor_each = self.stage_a_anchor_total / 2.0
        adaptation_total = 1.0 - self.stage_a_anchor_total
        nominal_end = self.stage_a_anchor_total + adaptation_total * (5.0 / 7.0)
        beta06_end = nominal_end + adaptation_total * (1.0 / 7.0)
        kinds = torch.full((len(env_ids),), self._Z072_BETA08, dtype=torch.long, device=self.device)
        kinds[draw < anchor_each] = self._NATIVE
        kinds[(draw >= anchor_each) & (draw < self.stage_a_anchor_total)] = self._Q0_VX03
        kinds[(draw >= self.stage_a_anchor_total) & (draw < nominal_end)] = self._Z074_BETA08
        kinds[(draw >= nominal_end) & (draw < beta06_end)] = self._Z074_BETA06
        self.stage_a_kind[env_ids] = kinds
        self.stage_a_adaptation_mask[env_ids] = kinds >= self._Z074_BETA08
        self.stage_a_alpha[env_ids] = 1.0
        self.stage_a_waist_fraction[env_ids] = 1.0
        self.stage_a_resample_count += 1
        self._stage_a_refresh_target_buffers()

    def _stage_a_sample_waist_fraction(self, count: int) -> torch.Tensor:
        """Sample the bounded A1B forward-pitch curriculum."""
        if self.stage_a_mode == "A1D":
            values = torch.rand(count, device=self.device)
            endpoint = torch.rand(count, device=self.device) < 0.50
            values[endpoint] = 1.0
            return values
        if self.stage_a_mode not in {"A1B", "SAGITTAL"}:
            return torch.rand(count, device=self.device)
        uniform = torch.rand(count, device=self.device)
        if self.stage_a_mode == "SAGITTAL":
            return uniform
        if self.stage_a_global_iteration < 50:
            return uniform
        if self.stage_a_global_iteration < 100:
            focused = torch.rand(count, device=self.device) < 0.60
            uniform[focused] = 1.0
            return uniform
        # Retain a uniform workspace component while over-sampling the three
        # requested evaluation angles, with 6 degrees as the nominal point.
        focused = torch.rand(count, device=self.device) >= 0.30
        if torch.any(focused):
            values = torch.tensor((0.50, 0.75, 1.00), dtype=torch.float32, device=self.device)
            probabilities = torch.tensor((0.20, 0.55, 0.25), dtype=torch.float32, device=self.device)
            draws = torch.multinomial(probabilities, int(torch.count_nonzero(focused).item()), replacement=True)
            uniform[focused] = values[draws]
        return uniform

    def _stage_a_sample_velocity_level(self, count: int) -> torch.Tensor:
        """Sample the currently unlocked A1D speeds while retaining anchors."""
        if self._stage_a_final_task:
            return torch.full((count,), 0.3, dtype=torch.float32, device=self.device)
        if self.stage_a_mode == "RESIDUAL_ADAPTER":
            levels = torch.tensor((0.1, 0.2, 0.3), dtype=torch.float32, device=self.device)
            probabilities = torch.tensor((0.15, 0.20, 0.65), dtype=torch.float32, device=self.device)
            return levels[torch.multinomial(probabilities, count, replacement=True)]
        if self.stage_a_mode != "A1D":
            return torch.zeros(count, device=self.device)
        if self.stage_a_a1d_force_stance:
            return torch.zeros(count, device=self.device)
        available = 0
        for start in self.stage_a_a1d_velocity_starts:
            if self.stage_a_global_iteration >= start:
                available += 1
        available = min(available, int(self.stage_a_a1d_velocity_levels.numel() - 1))
        levels = self.stage_a_a1d_velocity_levels[: available + 1]
        probabilities = torch.ones(available + 1, dtype=torch.float32, device=self.device)
        if available == 3:
            probabilities = torch.tensor((0.20, 0.20, 0.25, 0.35), dtype=torch.float32, device=self.device)
        elif available == 2:
            probabilities = torch.tensor((0.25, 0.30, 0.45), dtype=torch.float32, device=self.device)
        elif available == 1:
            probabilities = torch.tensor((0.40, 0.60), dtype=torch.float32, device=self.device)
        probabilities = probabilities / probabilities.sum()
        return levels[torch.multinomial(probabilities, count, replacement=True)]

    def _stage_a_alpha_schedule(self) -> tuple[tuple[float, float], tuple[float, float]]:
        if self.stage_a_global_iteration < 25:
            return (0.25, 0.50), (0.50, 0.50)
        if self.stage_a_global_iteration < 50:
            return (0.50, 0.75), (0.50, 0.50)
        return (0.75, 1.00), (0.25, 0.75)

    def _stage_a_waist_max(self) -> float:
        if self.stage_a_mode == "A1D":
            current = self.stage_a_a1d_waist_schedule[0][1]
            for start, maximum in self.stage_a_a1d_waist_schedule:
                if self.stage_a_global_iteration >= start:
                    current = maximum
            return math.radians(current)
        if self.stage_a_mode == "SAGITTAL":
            return math.radians(3.0 if self.stage_a_global_iteration < 20 else 6.0)
        if self.stage_a_mode == "A1B":
            if self.stage_a_global_iteration < 25:
                return math.radians(2.0)
            if self.stage_a_global_iteration < 50:
                return math.radians(4.0)
            if self.stage_a_global_iteration < 100:
                return math.radians(6.0)
            return math.radians(8.0)
        if self.stage_a_global_iteration < 20:
            return math.radians(4.0)
        if self.stage_a_global_iteration < 40:
            return math.radians(6.0)
        return math.radians(8.0)

    def _stage_a_refresh_target_buffers(self) -> None:
        """Materialize the current curriculum target used by ref and command hooks."""
        self.stage_a_target_upper_dof_pos.zero_()
        q0 = self.stage_a_kind == self._Q0_VX03
        if self.stage_a_mode in {"RESIDUAL_ADAPTER", "RESIDUAL_ADAPTER_V2"}:
            adaptation = self.stage_a_kind == self._RESIDUAL_ADAPTER_ADAPTATION
            if torch.any(adaptation):
                if self._stage_a_v2:
                    self.stage_a_target_upper_dof_pos[adaptation] = (
                        self.stage_a_alpha[adaptation, None] * self.stage_a_adapter_upper_target
                    )
                else:
                    self.stage_a_target_upper_dof_pos[adaptation] = self.stage_a_adapter_upper_target
        elif self.stage_a_mode in {"A1", "A1B", "SAGITTAL", "A1D"}:
            # A1 adapts the lower actor while keeping every custom upper ref at q0.
            self.stage_a_target_upper_dof_pos[self.stage_a_adaptation_mask | q0] = 0.0
        elif self.stage_a_mode == "A2":
            adaptation = self.stage_a_kind == self._A2_ADAPTATION
            if torch.any(adaptation):
                self.stage_a_target_upper_dof_pos[adaptation] = (
                    self.stage_a_alpha[adaptation, None] * self.stage_a_a2_upper_target
                )
        else:
            for kind, posture_index in (
                (self._Z074_BETA08, 0),
                (self._Z074_BETA06, 1),
                (self._Z072_BETA08, 2),
            ):
                mask = self.stage_a_kind == kind
                if torch.any(mask):
                    self.stage_a_target_upper_dof_pos[mask] = self.stage_a_upper_targets[posture_index]

    def set_stage_a_iteration(self, iteration: int) -> None:
        """Update curriculum state at a PPO rollout boundary."""
        self.stage_a_global_iteration = int(iteration)
        if self.stage_a_mode in {"A1", "A1B", "SAGITTAL", "A1D"}:
            adaptation = self.stage_a_adaptation_mask
            if torch.any(adaptation):
                self.stage_a_desired_waist_pitch[adaptation] = (
                    self.stage_a_waist_fraction[adaptation] * self._stage_a_waist_max()
                )
        self._stage_a_refresh_target_buffers()

    def _stage_a_v2_alpha_schedule(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        schedules = {
            1: ((0.10, 0.25, 1.00), (0.45, 0.45, 0.10)),
            2: ((0.25, 0.50, 1.00), (0.425, 0.425, 0.15)),
            3: ((0.50, 0.75, 1.00), (0.40, 0.40, 0.20)),
            4: ((0.75, 1.00), (0.25, 0.75)),
        }
        return schedules[self.stage_a_v2_level]

    @staticmethod
    def _stage_a_smoothstep(value: torch.Tensor) -> torch.Tensor:
        value = value.clamp(0.0, 1.0)
        return value * value * (3.0 - 2.0 * value)

    def _stage_a_update_transition_progress(self) -> None:
        if not self._stage_a_transition_enabled:
            self.stage_a_transition_progress.fill_(1.0)
            self.stage_a_target_alpha_effective.copy_(self.stage_a_alpha)
            return
        elapsed = self.episode_length_buf.to(dtype=torch.float32) * float(self.dt)
        progress = self._stage_a_smoothstep(elapsed / max(self.stage_a_transition_s, 1.0e-6))
        progress = torch.where(self.stage_a_adaptation_mask, progress, torch.ones_like(progress))
        self.stage_a_transition_progress.copy_(progress)
        self.stage_a_target_alpha_effective.copy_(self.stage_a_alpha * progress)

    def _resample_commands(self, env_ids):
        super()._resample_commands(env_ids)
        if not hasattr(self, "stage_a_kind") or len(env_ids) == 0:
            return
        self._stage_a_assign(env_ids)
        kinds = self.stage_a_kind[env_ids]
        q0 = kinds == self._Q0_VX03
        adaptation = self.stage_a_adaptation_mask[env_ids]
        fixed_walk = q0 | adaptation
        if torch.any(fixed_walk):
            ids = env_ids[fixed_walk]
            self.commands[ids, 0] = 0.3
            self.commands[ids, 1] = 0.0
            self.commands[ids, 2] = 0.0
            self.commands[ids, 4] = 1.0
            self.tapping_in_place[ids, 0] = 1.0
            self.commands[ids, 5] = 0.0
            self.commands[ids, 6] = 0.0
            self.commands[ids, 8] = self.config.rewards.desired_base_height
        if self.stage_a_mode in {"RESIDUAL_ADAPTER", "RESIDUAL_ADAPTER_V2"}:
            adapter = kinds == self._RESIDUAL_ADAPTER_ADAPTATION
            if torch.any(adapter):
                ids = env_ids[adapter]
                velocity = self.stage_a_velocity_level[ids]
                self.commands[ids, 0] = velocity
                self.commands[ids, 1] = 0.0
                self.commands[ids, 2] = 0.0
                self.commands[ids, 4] = 1.0
                self.tapping_in_place[ids, 0] = 1.0
                self.commands[ids, 5:7] = 0.0
                self.commands[ids, 7] = 0.0 if self._stage_a_transition_enabled else self.stage_a_adapter_waist_pitch
                self.commands[ids, 8] = self.config.rewards.desired_base_height
            if torch.any(q0):
                self.commands[env_ids[q0], 7] = 0.0
            return
        for kind, posture_index in ((self._Z074_BETA08, 0), (self._Z074_BETA06, 1), (self._Z072_BETA08, 2)):
            ids = env_ids[kinds == kind]
            if ids.numel():
                self.commands[ids, 7] = self.stage_a_waist_pitch[posture_index]
        a1 = (kinds == self._A1_ADAPTATION) | (kinds == self._A1B_ADAPTATION) | (kinds == self._SAGITTAL_ADAPTATION) | (kinds == self._A1D_ADAPTATION)
        if torch.any(a1):
            ids = env_ids[a1]
            self.commands[ids, 7] = self.stage_a_waist_fraction[ids] * self._stage_a_waist_max()
        a1d = kinds == self._A1D_ADAPTATION
        if torch.any(a1d):
            ids = env_ids[a1d]
            velocity = self.stage_a_velocity_level[ids]
            self.commands[ids, 0] = velocity
            self.commands[ids, 1] = 0.0
            self.commands[ids, 2] = 0.0
            self.commands[ids, 4] = (velocity > 1.0e-6).float()
            self.tapping_in_place[ids, 0] = 1.0
            self.commands[ids, 5:7] = 0.0
            self.commands[ids, 8] = self.config.rewards.desired_base_height
        a2 = kinds == self._A2_ADAPTATION
        if torch.any(a2):
            self.commands[env_ids[a2], 7] = self.stage_a_a2_waist_pitch
        if torch.any(q0):
            self.commands[env_ids[q0], 7] = 0.0

    def _stage_a_apply_persistent_commands(self) -> None:
        """Re-apply adaptation commands after every upstream task callback.

        The upstream callback is allowed to resample command fields.  A
        posture-specific adaptation target must not depend on the resampling
        interval, while native anchor environments keep their upstream
        command sampler unchanged.
        """
        if not hasattr(self, "stage_a_kind") or not hasattr(self, "stage_a_waist_before_override"):
            return
        self._stage_a_update_transition_progress()
        self.stage_a_waist_before_override.copy_(self.commands[:, 5:8])
        self.stage_a_desired_waist_pitch.zero_()
        q0 = self.stage_a_kind == self._Q0_VX03
        adaptation = self.stage_a_adaptation_mask
        for kind, posture_index in (
            (self._Z074_BETA08, 0),
            (self._Z074_BETA06, 1),
            (self._Z072_BETA08, 2),
        ):
            mask = self.stage_a_kind == kind
            if torch.any(mask):
                self.stage_a_desired_waist_pitch[mask] = self.stage_a_waist_pitch[posture_index]
        a1 = (self.stage_a_kind == self._A1_ADAPTATION) | (self.stage_a_kind == self._A1B_ADAPTATION) | (self.stage_a_kind == self._SAGITTAL_ADAPTATION) | (self.stage_a_kind == self._A1D_ADAPTATION)
        if torch.any(a1):
            self.stage_a_desired_waist_pitch[a1] = self.stage_a_waist_fraction[a1] * self._stage_a_waist_max()
        a2 = self.stage_a_kind == self._A2_ADAPTATION
        if torch.any(a2):
            self.stage_a_desired_waist_pitch[a2] = self.stage_a_a2_waist_pitch
        adapter = self.stage_a_kind == self._RESIDUAL_ADAPTER_ADAPTATION
        if torch.any(adapter):
            self.stage_a_desired_waist_pitch[adapter] = (
                self.stage_a_alpha[adapter] * self.stage_a_adapter_waist_pitch * self.stage_a_transition_progress[adapter]
                if self._stage_a_transition_enabled else self.stage_a_adapter_waist_pitch
            )
        if torch.any(q0):
            self.stage_a_desired_waist_pitch[q0] = 0.0
        if torch.any(adaptation):
            self.commands[adaptation, 7] = self.stage_a_desired_waist_pitch[adaptation]
        if self.stage_a_mode in {"RESIDUAL_ADAPTER", "RESIDUAL_ADAPTER_V2"}:
            adapter = self.stage_a_kind == self._RESIDUAL_ADAPTER_ADAPTATION
            if torch.any(adapter):
                velocity = self.stage_a_velocity_level[adapter]
                self.commands[adapter, 0] = velocity
                self.commands[adapter, 1] = 0.0
                self.commands[adapter, 2] = 0.0
                self.commands[adapter, 4] = 1.0
                self.tapping_in_place[adapter, 0] = 1.0
                self.commands[adapter, 5:7] = 0.0
                self.commands[adapter, 7] = self.stage_a_desired_waist_pitch[adapter]
                self.commands[adapter, 8] = self.config.rewards.desired_base_height
            if torch.any(q0):
                self.commands[q0, 0] = 0.3
                self.commands[q0, 1:3] = 0.0
                self.commands[q0, 4] = 1.0
                self.tapping_in_place[q0, 0] = 1.0
                self.commands[q0, 5:8] = 0.0
                self.commands[q0, 8] = self.config.rewards.desired_base_height
            # Advance the custom transition clock in the command callback, after
            # the upstream motion callback. Re-apply the ref here so the
            # current target reaches the observation/PD path in this control
            # step instead of lagging one callback behind.
            self._stage_a_apply_persistent_ref()
            self.stage_a_waist_after_override.copy_(self.commands[:, 5:8])
            return
        if self.stage_a_mode == "A1D":
            q0_ids = q0
            if torch.any(q0_ids):
                self.commands[q0_ids, 0] = 0.3
                self.commands[q0_ids, 1:3] = 0.0
                self.commands[q0_ids, 4] = 1.0
                self.tapping_in_place[q0_ids, 0] = 1.0
                self.commands[q0_ids, 5:8] = 0.0
                self.commands[q0_ids, 8] = self.config.rewards.desired_base_height
            a1d = self.stage_a_kind == self._A1D_ADAPTATION
            if torch.any(a1d):
                velocity = self.stage_a_velocity_level[a1d]
                self.stage_a_desired_velocity[a1d] = velocity
                self.commands[a1d, 0] = velocity
                self.commands[a1d, 1] = 0.0
                self.commands[a1d, 2] = 0.0
                self.commands[a1d, 4] = (velocity > 1.0e-6).float()
                self.tapping_in_place[a1d, 0] = 1.0
                self.commands[a1d, 5:7] = 0.0
                self.commands[a1d, 8] = self.config.rewards.desired_base_height
        self._stage_a_apply_persistent_ref()
        self.stage_a_waist_after_override.copy_(self.commands[:, 5:8])

    def _stage_a_apply_persistent_ref(self) -> None:
        """Override motion-library refs after the official motion callback.

        This is deliberately adaptation-only.  Native FALCON anchor envs are
        left with the reference produced by the motion library.
        """
        if not hasattr(self, "stage_a_kind") or not hasattr(self, "stage_a_ref_before_override"):
            return
        self.stage_a_ref_before_override.copy_(self.ref_upper_dof_pos)
        self.stage_a_desired_upper_dof_pos.copy_(self.ref_upper_dof_pos)
        self.stage_a_override_mask.zero_()
        custom = self.stage_a_adaptation_mask | (self.stage_a_kind == self._Q0_VX03)
        if self.stage_a_mode == "POSTURE":
            custom |= self.stage_a_kind >= self._Z074_BETA08
        if torch.any(custom):
            self.stage_a_override_mask[custom] = True
            target = self.stage_a_target_upper_dof_pos
            if self._stage_a_transition_enabled:
                target = target * self.stage_a_transition_progress[:, None]
            self.stage_a_desired_upper_dof_pos[custom] = target[custom]
            self.ref_upper_dof_pos[custom] = target[custom]
        self.stage_a_ref_after_override.copy_(self.ref_upper_dof_pos)

    def _update_tasks_callback(self):
        super()._update_tasks_callback()
        self._stage_a_apply_persistent_commands()

    def _pre_compute_observations_callback(self, debug=False):
        super()._pre_compute_observations_callback()
        if not hasattr(self, "stage_a_kind"):
            return
        self._stage_a_apply_persistent_ref()

    def stage_a_distribution(self) -> dict[str, int]:
        names = ("native_anchor", "q0_vx03_anchor", "Z074_BETA08", "Z074_BETA06", "Z072_BETA08", "A1_adaptation", "A2_adaptation", "A1B_adaptation", "sagittal_adaptation", "A1D_adaptation", "residual_adapter_adaptation")
        return {name: int(torch.count_nonzero(self.stage_a_kind == index).item()) for index, name in enumerate(names)}

    def stage_a_command_summary(self) -> dict[str, float | int]:
        """Expose the actual sampled custom waist command at rollout boundaries."""
        if not hasattr(self, "stage_a_desired_waist_pitch"):
            return {}
        custom = self.stage_a_adaptation_mask | (self.stage_a_kind == self._Q0_VX03)
        values = self.stage_a_desired_waist_pitch[custom]
        if values.numel() == 0:
            return {"count": 0}
        return {
            "count": int(values.numel()),
            "min_rad": float(values.min().item()),
            "max_rad": float(values.max().item()),
            "mean_rad": float(values.mean().item()),
            "median_rad": float(values.median().item()),
            "phase_max_rad": float(self._stage_a_waist_max()) if self.stage_a_mode in {"A1", "A1B", "SAGITTAL", "A1D"} else 0.0,
            "alpha_min": float(self.stage_a_alpha[custom].min().item()),
            "alpha_max": float(self.stage_a_alpha[custom].max().item()),
            "alpha_mean": float(self.stage_a_alpha[custom].mean().item()),
            "transition_progress_mean": float(self.stage_a_transition_progress[custom].mean().item()),
            "target_waist_pitch_rad": float(self.stage_a_a1d_target_waist_pitch) if self.stage_a_mode == "A1D" else None,
            "velocity_min_mps": float(self.stage_a_velocity_level[self.stage_a_adaptation_mask].min().item()) if self.stage_a_mode in {"A1D", "RESIDUAL_ADAPTER", "RESIDUAL_ADAPTER_V2"} and torch.any(self.stage_a_adaptation_mask) else 0.0,
            "velocity_max_mps": float(self.stage_a_velocity_level[self.stage_a_adaptation_mask].max().item()) if self.stage_a_mode in {"A1D", "RESIDUAL_ADAPTER", "RESIDUAL_ADAPTER_V2"} and torch.any(self.stage_a_adaptation_mask) else 0.0,
            "velocity_median_mps": float(self.stage_a_velocity_level[self.stage_a_adaptation_mask].median().item()) if self.stage_a_mode in {"A1D", "RESIDUAL_ADAPTER", "RESIDUAL_ADAPTER_V2"} and torch.any(self.stage_a_adaptation_mask) else 0.0,
        }

    def _reward_penalty_torso_orientation(self):
        """Use command-relative pitch while retaining a zero-roll penalty in A1B."""
        if not self._stage_a_command_relative_torso_reward:
            return super()._reward_penalty_torso_orientation()
        torso_quat = self.simulator._rigid_body_rot[:, self.torso_index]
        torso_rpy = get_euler_xyz_in_tensor(torso_quat)
        pitch_error = torso_rpy[:, 1] - self.commands[:, 7]
        pitch_error = torch.atan2(torch.sin(pitch_error), torch.cos(pitch_error))
        roll_error = torch.atan2(torch.sin(torso_rpy[:, 0]), torch.cos(torso_rpy[:, 0]))
        return torch.abs(pitch_error) + torch.abs(roll_error)

    def _stage_a_palm_state(self):
        """Compute the calibrated physical-palm FK used by the adaptation reward."""
        if not self._stage_a_palm_aux_enabled:
            return None
        if getattr(self, "_stage_a_palm_cache", None) is not None:
            return self._stage_a_palm_cache
        hand_indices = (self.left_hand_link_index, self.right_hand_link_index)
        hand_pos = torch.stack(
            [self.simulator._rigid_body_pos[:, index, :] for index in hand_indices], dim=1
        )
        hand_quat = torch.stack(
            [self.simulator._rigid_body_rot[:, index, :] for index in hand_indices], dim=1
        )
        from isaac_utils.rotations import quat_apply

        offsets = self.stage_a_palm_offset_local.unsqueeze(0).expand(self.num_envs, -1, -1)
        anchors = torch.stack(
            [hand_pos[:, side] + quat_apply(hand_quat[:, side], offsets[:, side], True) for side in range(2)],
            dim=1,
        )
        local_frame = self.stage_a_palm_frame_local.unsqueeze(0).expand(self.num_envs, -1, -1, -1)
        normals = torch.stack(
            [quat_apply(hand_quat[:, side], local_frame[:, side, :, 0], True) for side in range(2)], dim=1
        )
        distals = torch.stack(
            [quat_apply(hand_quat[:, side], local_frame[:, side, :, 2], True) for side in range(2)], dim=1
        )
        pelvis_pos = self.simulator._rigid_body_pos[:, self.pelvis_id, :]
        pelvis_rpy = get_euler_xyz_in_tensor(self.simulator._rigid_body_rot[:, self.pelvis_id, :])
        yaw = pelvis_rpy[:, 2]
        cos_yaw, sin_yaw = torch.cos(yaw), torch.sin(yaw)
        if self._stage_a_v2:
            target_xyz = self._stage_a_interp_alpha_values(
                self.stage_a_palm_alpha_xyz, self.stage_a_target_alpha_effective
            )
            target_normal_local = self._stage_a_interp_alpha_values(
                self.stage_a_palm_alpha_normal, self.stage_a_target_alpha_effective
            )
            target_distal_local = self._stage_a_interp_alpha_values(
                self.stage_a_palm_alpha_distal, self.stage_a_target_alpha_effective
            )
        else:
            target_xyz = self.stage_a_palm_target_world.unsqueeze(0).expand(self.num_envs, -1, -1)
            target_normal_local = self.stage_a_palm_target_normal_local.unsqueeze(0).expand(self.num_envs, -1, -1)
            target_distal_local = self.stage_a_palm_target_distal_local.unsqueeze(0).expand(self.num_envs, -1, -1)
        target = target_xyz.clone()
        # x/y follow the pelvis in its heading frame; z is explicitly a world
        # coordinate. This prevents the old pelvis_z-0.03 ambiguity during
        # locomotion and keeps the final alpha=1 target at world z=0.72 m.
        target[..., 0] = pelvis_pos[:, None, 0] + cos_yaw[:, None] * target_xyz[..., 0] - sin_yaw[:, None] * target_xyz[..., 1]
        target[..., 1] = pelvis_pos[:, None, 1] + sin_yaw[:, None] * target_xyz[..., 0] + cos_yaw[:, None] * target_xyz[..., 1]
        target_normal = target_normal_local.clone()
        local_x = target_normal_local[..., 0].clone()
        local_y = target_normal_local[..., 1].clone()
        target_normal[..., 0] = cos_yaw[:, None] * local_x - sin_yaw[:, None] * local_y
        target_normal[..., 1] = sin_yaw[:, None] * local_x + cos_yaw[:, None] * local_y
        target_distal = target_distal_local.clone()
        local_x = target_distal_local[..., 0].clone()
        local_y = target_distal_local[..., 1].clone()
        target_distal[..., 0] = cos_yaw[:, None] * local_x - sin_yaw[:, None] * local_y
        target_distal[..., 1] = sin_yaw[:, None] * local_x + cos_yaw[:, None] * local_y
        self._stage_a_palm_cache = {
            "anchors": anchors,
            "normals": normals,
            "distals": distals,
            "target": target,
            "target_normal": target_normal,
            "target_distal": target_distal,
            "pelvis_pos": pelvis_pos,
            "yaw": yaw,
            "target_alpha": self.stage_a_target_alpha_effective.clone(),
        }
        return self._stage_a_palm_cache

    def _stage_a_interp_alpha_values(self, values: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        """Linearly interpolate calibrated FK targets on the fixed alpha grid."""
        if values.ndim != 3 or values.shape[1:] != (2, 3):
            raise ValueError(f"alpha FK target tensor must be [N,2,3], got {tuple(values.shape)}")
        grid = self.stage_a_palm_alpha_grid
        high = torch.bucketize(alpha.clamp(grid[0], grid[-1]), grid).clamp(1, grid.numel() - 1)
        low = high - 1
        denominator = (grid[high] - grid[low]).clamp_min(1.0e-8)
        fraction = ((alpha - grid[low]) / denominator).clamp(0.0, 1.0)
        low_values = values[low]
        high_values = values[high]
        return low_values + (high_values - low_values) * fraction[:, None, None]

    @staticmethod
    def _stage_a_angle_error(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        first = torch.nn.functional.normalize(first, dim=-1)
        second = torch.nn.functional.normalize(second, dim=-1)
        return torch.acos(torch.clamp(torch.sum(first * second, dim=-1), -1.0 + 1.0e-6, 1.0 - 1.0e-6))

    def _reward_stage_a_palm_xyz(self):
        state = self._stage_a_palm_state()
        if state is None:
            return torch.zeros(self.num_envs, device=self.device)
        error = torch.linalg.vector_norm(state["anchors"] - state["target"], dim=-1).mean(dim=1)
        return torch.exp(-torch.square(error / 0.08))

    def _reward_stage_a_palm_normal(self):
        state = self._stage_a_palm_state()
        if state is None:
            return torch.zeros(self.num_envs, device=self.device)
        error = self._stage_a_angle_error(state["normals"], state["target_normal"]).mean(dim=1)
        return torch.exp(-torch.square(error / math.radians(15.0)))

    def _reward_stage_a_palm_distal(self):
        state = self._stage_a_palm_state()
        if state is None:
            return torch.zeros(self.num_envs, device=self.device)
        error = self._stage_a_angle_error(state["distals"], state["target_distal"]).mean(dim=1)
        return torch.exp(-torch.square(error / math.radians(15.0)))

    def _reward_stage_a_heading_drift(self):
        state = self._stage_a_palm_state()
        if state is None:
            return torch.zeros(self.num_envs, device=self.device)
        return torch.exp(-torch.square(torch.atan2(torch.sin(state["yaw"]), torch.cos(state["yaw"])) / 0.35))

    def _reward_stage_a_lateral_line(self):
        state = self._stage_a_palm_state()
        if state is None:
            return torch.zeros(self.num_envs, device=self.device)
        origin_y = self.env_origins[:, 1] if hasattr(self, "env_origins") else torch.zeros_like(state["pelvis_pos"][:, 1])
        error = torch.abs(state["pelvis_pos"][:, 1] - origin_y)
        return torch.exp(-torch.square(error / 0.25))

    def _reward_stage_a_waist_tracking(self):
        """Small independent waist diagnostic/reward for the V2 adapter."""
        if self.waist_pitch_dof_indice is None:
            return torch.zeros(self.num_envs, device=self.device)
        error = torch.abs(self.simulator.dof_pos[:, self.waist_pitch_dof_indice] - self.commands[:, 7])
        return torch.exp(-torch.square(error / math.radians(6.0)))

    def _reward_stage_a_upper_q_weak(self):
        """Weak q regularizer; calibrated palm terms remain the task objective."""
        error = self.simulator.dof_pos[:, self.upper_dof_indices] - self.ref_upper_dof_pos
        return torch.exp(-torch.mean(torch.square(error), dim=1) / (0.35 ** 2))

    def _reward_stage_a_forward_progress(self):
        """Signed forward diagnostic, enabled only after a measured reverse gait."""
        return torch.tanh(self.base_lin_vel[:, 0] / 0.30)

    def _compute_reward(self):
        """Native reward aggregation plus auditable raw/weighted term streams."""
        self._stage_a_palm_cache = None
        self._stage_a_fast_stability_cache = None
        if self._stage_a_fast_inspired:
            self._stage_a_fast_delta_difference.copy_(
                self.stage_a_current_adapter_delta - self.stage_a_previous_adapter_delta
            )
            self.stage_a_previous_adapter_delta.copy_(self.stage_a_current_adapter_delta)
            self._stage_a_update_tracking_scale()
        self.rew_buf = {
            key: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
            for key in self.reward_group_names
        }
        raw_terms, weighted_terms = {}, {}
        for index in range(len(self.reward_functions)):
            name = self.reward_names[index]
            raw = self.reward_functions[index]()
            weighted = raw * self.reward_scales[name]
            if self._stage_a_fast_inspired and name in {
                "penalty_lower_body_action_rate", "penalty_upper_body_action_rate",
            }:
                # V2 accidentally penalized changes in the combined frozen
                # FALCON+adapter action. Fast-style adaptation penalizes only
                # the trainable delta via the two explicit reward terms below.
                weighted = torch.zeros_like(weighted)
            if self._stage_a_final_task and name in {
                "stage_a_palm_xyz",
                "stage_a_palm_normal",
                "stage_a_palm_distal",
                "stage_a_upper_q_weak",
            }:
                weighted = weighted * self.stage_a_tracking_scale
            if name in self.config.rewards.reward_penalty_reward_names and self.config.rewards.reward_penalty_curriculum:
                weighted = weighted * self.reward_penalty_scale
            self.rew_buf[self.reward_groups[name]] += weighted
            self.episode_sums[name] += weighted
            raw_terms[name] = raw.detach()
            weighted_terms[name] = weighted.detach()
        if self._stage_a_v4_constrained_forward:
            # PPO-Lagrangian engineering constraint: raw cost definitions are
            # deliberately separate from the native FALCON reward terms and
            # are applied only to the lower body. The upper adapter is frozen
            # zero for the custom-reference path in V4.
            penalty = self.stage_a_v4_constraint_penalty
            self.rew_buf["lower_body"] -= penalty
            for index, name in enumerate(self.stage_a_v4_constraint_names):
                raw_terms[f"stage_a_v4_cost_{name}"] = self.stage_a_v4_costs[:, index].detach()
                weighted_terms[f"stage_a_v4_cost_{name}"] = (
                    -self.stage_a_v4_costs[:, index] * self.stage_a_v4_dual_lambdas_applied[index]
                ).detach()
            raw_terms["stage_a_v4_constraint_penalty"] = penalty.detach()
            weighted_terms["stage_a_v4_constraint_penalty"] = (-penalty).detach()
        if self.config.rewards.only_positive_rewards:
            self.rew_buf = {key: torch.clamp(value, min=0.0) for key, value in self.rew_buf.items()}
        if "termination" in self.reward_scales:
            raw = self._reward_termination()
            weighted = raw * self.reward_scales["termination"]
            self.rew_buf[self.reward_groups["termination"]] += weighted
            self.episode_sums["termination"] += weighted
            raw_terms["termination"] = raw.detach()
            weighted_terms["termination"] = weighted.detach()
        if self.stage_a_reward_logging_enabled:
            aliases = {
                "tracking_lin_vel_x": "vx",
                "tracking_lin_vel_y": "vy",
                "tracking_ang_vel": "yaw",
                "tracking_waist_dofs_tapping": "waist",
                "tracking_upper_body_dofs": "upper_q",
                "penalty_lower_body_torques": "torque",
                "penalty_upper_body_torques": "torque_upper",
                "penalty_lower_body_action_rate": "action_rate",
                "penalty_upper_body_action_rate": "action_rate_upper",
                "stage_a_palm_xyz": "palm_xyz",
                "stage_a_palm_normal": "palm_normal",
                "stage_a_palm_distal": "palm_distal",
                "stage_a_heading_drift": "heading",
                "stage_a_lateral_line": "lateral",
                "stage_a_waist_tracking": "waist_custom",
                "stage_a_upper_q_weak": "upper_q_weak",
                "stage_a_forward_progress": "forward_progress",
                "stage_a_adapter_delta_action_rate_lower": "adapter_delta_action_rate_lower",
                "stage_a_adapter_delta_action_rate_upper": "adapter_delta_action_rate_upper",
                "stage_a_com_support": "com_support",
                "stage_a_foot_slip": "foot_slip",
            }
            for name, value in raw_terms.items():
                self.log_dict[f"stage_a_reward_raw_{name}"] = value
                self.log_dict[f"stage_a_reward_weighted_{name}"] = weighted_terms[name]
            for source, alias in aliases.items():
                if source in raw_terms:
                    self.log_dict[f"stage_a_reward_raw_{alias}"] = raw_terms[source]
                    self.log_dict[f"stage_a_reward_weighted_{alias}"] = weighted_terms[source]
            if self._stage_a_v4_constrained_forward:
                for name in self.stage_a_v4_constraint_names:
                    source = f"stage_a_v4_cost_{name}"
                    self.log_dict[f"stage_a_reward_raw_v4_{name}"] = raw_terms[source]
                    self.log_dict[f"stage_a_reward_weighted_v4_{name}"] = weighted_terms[source]
                self.log_dict["stage_a_reward_raw_v4_constraint_penalty"] = raw_terms[
                    "stage_a_v4_constraint_penalty"
                ]
                self.log_dict["stage_a_reward_weighted_v4_constraint_penalty"] = weighted_terms[
                    "stage_a_v4_constraint_penalty"
                ]
        if self._stage_a_fast_inspired:
            stability = self._stage_a_fast_stability_state()
            self.log_dict["stage_a_fast_com_cop_distance_m"] = torch.linalg.vector_norm(
                stability["com_minus_cop_xy"], dim=1
            )
            self.log_dict["stage_a_fast_support_margin_proxy_m"] = stability["support_margin_proxy_m"]
            self.log_dict["stage_a_fast_foot_slip_mps"] = stability["foot_slip_mps"]
            self.log_dict["stage_a_fast_contact_ratio"] = stability["contact_ratio"]
            self.log_dict["stage_a_fast_tracking_scale"] = self.stage_a_tracking_scale
            self.log_dict["stage_a_fast_combined_action_rate_suppressed"] = torch.ones(
                self.num_envs, dtype=torch.float32, device=self.device
            )
        if self._stage_a_v4_constrained_forward:
            for index, name in enumerate(self.stage_a_v4_constraint_names):
                costs = self.stage_a_v4_costs[:, index]
                self.log_dict[f"stage_a_v4_cost_{name}_mean"] = costs
                self.log_dict[f"stage_a_v4_cost_{name}_p95"] = torch.full_like(
                    costs, torch.quantile(costs, 0.95)
                )
                self.log_dict[f"stage_a_v4_lambda_{name}"] = torch.ones_like(costs) * self.stage_a_v4_dual_lambdas[index]
                self.log_dict[f"stage_a_v4_lambda_applied_{name}"] = torch.ones_like(costs) * self.stage_a_v4_dual_lambdas_applied[index]
            self.log_dict["stage_a_v4_rolling_vx_mps"] = self.stage_a_v4_rolling_vx
            self.log_dict["stage_a_v4_reverse_termination"] = self.stage_a_v4_reverse_termination.float()
            self.log_dict["stage_a_v4_upstream_termination"] = self.stage_a_v4_upstream_termination.float()
            self.log_dict["stage_a_v4_root_height_termination"] = self.stage_a_v4_root_height_termination.float()
        if self.use_reward_penalty_curriculum:
            self.log_dict["penalty_scale"] = torch.tensor(self.reward_penalty_scale, dtype=torch.float)
        self.log_dict["average_episode_length"] = self.average_episode_length
        # The upstream termination term can be an integer reset tensor. PPO's
        # TensorAverageMeter concatenates log values and calls mean() without
        # promotion, so keep the Stage-A logging contract explicitly floating.
        for key, value in tuple(self.log_dict.items()):
            if torch.is_tensor(value) and not (value.is_floating_point() or value.is_complex()):
                self.log_dict[key] = value.float()


class StageAFreshPPOMultiActorCritic(PPOMultiActorCritic):
    """Upstream two-actor PPO with fresh critics and a bounded actor warm-up."""

    def __init__(self, *args, **kwargs):
        self.actor_updates_enabled = True
        self.actor_updates_by_key = {"lower_body": True, "upper_body": True}
        self.lower_update_contract = None
        self.stage_a_teachers = {}
        self.last_teacher_mse = {}
        self.stage_a_iteration_stats: list[dict] = []
        self.last_grad_norm: dict[str, dict[str, float]] = {}
        self.fast_inspired_objective = False
        self.last_fast_objective: dict[str, dict[str, float]] = {}
        self._last_fast_weighted_loss = {
            "parseval": 0.0,
            "teacher": 0.0,
        }
        self._last_fast_teacher_partition: dict[str, float] = {}
        self.v4_partial_lower_base_finetune = False
        self.v4_partial_lower_base_contract: dict[str, object] = {}
        # The upstream rollout owns simulator stepping under inference_mode.
        # Do not reset the simulator between bounded calls in one Kit process:
        # a reset after such a rollout attempts an in-place write to an
        # inference tensor. Keeping this returned observation is equivalent
        # to continuing upstream learning and matters only for the two-phase
        # smoke (critic-only, then actor-enabled).
        self._stage_a_obs_dict = None
        super().__init__(*args, **kwargs)
        self.fast_inspired_objective = bool(getattr(self.env, "_stage_a_fast_inspired", False))

    def _multi_actor_critic_rollout_step(self, obs_dict):
        actions = super()._multi_actor_critic_rollout_step(obs_dict)
        if self.fast_inspired_objective and hasattr(self.env, "set_stage_a_adapter_delta"):
            deltas = []
            for key in self.keys:
                actor = self.actors[key]
                delta = getattr(actor, "_last_delta_action", None)
                if delta is None:
                    delta = torch.zeros_like(actions[key])
                deltas.append(delta)
            self.env.set_stage_a_adapter_delta(torch.cat(deltas, dim=-1))
        return actions

    def set_actor_updates_enabled(self, enabled: bool) -> None:
        self.set_actor_branch_updates_enabled(enabled, enabled)

    def set_actor_branch_updates_enabled(self, lower_body: bool, upper_body: bool) -> None:
        requested = {"lower_body": bool(lower_body), "upper_body": bool(upper_body)}
        self.actor_updates_by_key = requested
        self.actor_updates_enabled = any(requested.values())
        for key, actor in self.actors.items():
            for parameter in actor.parameters():
                parameter.requires_grad_(requested.get(key, False))
        if requested.get("lower_body", False) and self.lower_update_contract is not None:
            self._apply_lower_update_requires_grad()

    def _apply_lower_update_requires_grad(self) -> None:
        contract = self.lower_update_contract
        if contract is None or not self.actor_updates_by_key.get("lower_body", False):
            return
        actor = self.actors["lower_body"]
        for parameter in actor.parameters():
            parameter.requires_grad_(False)
        layers = [layer for layer in actor.actor.module if isinstance(layer, nn.Linear)]
        if contract["unfreeze_last_hidden"]:
            layers[-2].weight.requires_grad_(True)
            layers[-2].bias.requires_grad_(True)
        layers[-1].weight.requires_grad_(True)
        layers[-1].bias.requires_grad_(True)

    def configure_lower_update_contract(
        self,
        allowed_indices: list[int],
        teacher_actor=None,
        unfreeze_last_hidden: bool = False,
        teacher_strong_weight: float = 0.25,
        teacher_allowed_weight: float = 0.02,
    ) -> None:
        """Constrain lower PPO to selected rows with an exact actor teacher."""
        indices = sorted({int(index) for index in allowed_indices})
        if not indices or min(indices) < 0 or max(indices) >= 15:
            raise ValueError(f"invalid lower update rows: {indices}")
        if teacher_actor is None:
            teacher_actor = deepcopy(self.actors["lower_body"])
        teacher_actor = teacher_actor.to(self.device).eval()
        for parameter in teacher_actor.parameters():
            parameter.requires_grad_(False)
        mask = torch.zeros(15, dtype=torch.bool, device=self.device)
        mask[indices] = True
        self.lower_update_contract = {
            "allowed_indices": indices,
            "allowed_mask": mask,
            "unfreeze_last_hidden": bool(unfreeze_last_hidden),
            "teacher_strong_weight": float(teacher_strong_weight),
            "teacher_allowed_weight": float(teacher_allowed_weight),
        }
        self.stage_a_teachers["lower_body"] = teacher_actor
        self._apply_lower_update_requires_grad()

    def set_stage_a_learning_rates(self, lower_actor: float, upper_actor: float, critic: float) -> None:
        requested = {"lower_body": float(lower_actor), "upper_body": float(upper_actor)}
        for key, value in requested.items():
            if value <= 0.0:
                raise ValueError(f"actor learning rate for {key} must be positive")
            self.actor_learning_rates[key] = value
            for group in self.actor_optimizers[key].param_groups:
                group["lr"] = value
            self.critic_learning_rates[key] = float(critic)
            for group in self.critic_optimizers[key].param_groups:
                group["lr"] = float(critic)

    def _fast_parseval_loss(self, key: str) -> torch.Tensor:
        if not self.fast_inspired_objective:
            return torch.zeros((), device=self.device)
        actor = self.actors[key]
        adapter = getattr(actor, "adapter", None)
        network = getattr(adapter, "net", None)
        if network is None:
            return torch.zeros((), device=self.device)
        layers = [layer for layer in network if isinstance(layer, nn.Linear)]
        # Parseval regularization is applied to hidden linear layers only;
        # constraining the zero-initialized output layer would suppress the
        # adapter's first useful task gradient.
        losses = []
        for layer in layers[:-1]:
            fan_in = float(max(layer.weight.shape[1], 1))
            normalized = layer.weight / math.sqrt(fan_in)
            gram = normalized @ normalized.transpose(0, 1)
            identity = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
            losses.append(torch.mean(torch.square(gram - identity)))
        return torch.stack(losses).mean() if losses else torch.zeros((), device=self.device)

    def _fast_lower_teacher_kl(
        self,
        key: str,
        mu_batch: torch.Tensor,
        actor_obs: torch.Tensor,
    ) -> torch.Tensor:
        if not self.fast_inspired_objective or key != "lower_body":
            return torch.zeros((), device=mu_batch.device)
        actor = self.actors[key]
        if self.v4_partial_lower_base_finetune:
            teacher = self.stage_a_teachers.get("v4_exact_lower_base")
            if teacher is None:
                raise RuntimeError("V4_PARTIAL_LOWER_EXACT_TEACHER_MISSING")
            with torch.no_grad():
                base_action = teacher.act_inference(neutralize_reference_observation(actor_obs))
        else:
            base_action = getattr(actor, "_last_base_action", None)
            if base_action is None:
                return torch.zeros((), device=mu_batch.device)
        # Preserve only locomotion channels. Waist (14) is a custom absolute
        # reference and upper14 is deliberately excluded from this term.
        preserved = slice(0, 14)
        base_std = actor.std[:14].to(dtype=mu_batch.dtype, device=mu_batch.device).clamp_min(1.0e-4)
        per_sample = 0.5 * torch.mean(
            torch.square((mu_batch[:, preserved] - base_action[:, preserved]) / base_std), dim=-1
        )
        final_task = bool(getattr(self.env, "_stage_a_final_task", False))
        if not final_task:
            self._last_fast_teacher_partition = {
                "anchor_fraction": 1.0,
                "final_fraction": 0.0,
                "anchor_raw": float(per_sample.detach().mean().item()),
                "final_raw": 0.0,
                "final_scale_relative_to_anchor": 1.0,
            }
            return per_sample.mean()
        custom = custom_reference_mask(actor_obs)
        final_scale = float(
            self.env.config.stage_a.get("fast_lower_teacher_final_task_ratio", 0.40)
        )
        if not (0.0 <= final_scale <= 1.0):
            raise ValueError("INVALID_FAST_LOWER_TEACHER_FINAL_TASK_RATIO")

        def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return values[mask].mean() if torch.any(mask) else torch.zeros((), device=values.device)

        anchor = ~custom
        sample_scale = torch.where(custom, torch.full_like(per_sample, final_scale), torch.ones_like(per_sample))
        self._last_fast_teacher_partition = {
            "anchor_fraction": float(anchor.float().mean().detach().item()),
            "final_fraction": float(custom.float().mean().detach().item()),
            "anchor_raw": float(masked_mean(per_sample, anchor).detach().item()),
            "final_raw": float(masked_mean(per_sample, custom).detach().item()),
            "final_scale_relative_to_anchor": final_scale,
        }
        return (per_sample * sample_scale).mean()

    def _compute_ppo_loss(self, policy_state_dict, key):
        actions_batch = policy_state_dict["actions_" + key]
        target_values_batch = policy_state_dict["values_" + key]
        advantages_batch = policy_state_dict["advantages_" + key]
        returns_batch = policy_state_dict["returns_" + key]
        old_actions_log_prob_batch = policy_state_dict["actions_log_prob_" + key]
        old_mu_batch = policy_state_dict["action_mean_" + key]
        old_sigma_batch = policy_state_dict["action_sigma_" + key]

        self.actors[key].act(policy_state_dict["actor_obs"])
        actions_log_prob_batch = self.actors[key].get_actions_log_prob(actions_batch)
        value_batch = self.critics[key].evaluate(policy_state_dict["critic_obs"])
        mu_batch = self.actors[key].action_mean
        sigma_batch = self.actors[key].action_std
        entropy_batch = self.actors[key].entropy
        with torch.no_grad():
            kl = torch.sum(
                torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                / (2.0 * torch.square(sigma_batch) + 1.0e-5)
                - 0.5,
                dim=-1,
            )
            kl_mean = torch.mean(kl)

        ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
        surrogate = -torch.squeeze(advantages_batch) * ratio
        surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
            ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
        )
        surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()
        if self.use_clipped_value_loss:
            value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(-self.clip_param, self.clip_param)
            value_loss = torch.max((value_batch - returns_batch).pow(2), (value_clipped - returns_batch).pow(2)).mean()
        else:
            value_loss = (returns_batch - value_batch).pow(2).mean()
        entropy_loss = entropy_batch.mean()
        actor_loss = surrogate_loss - self.entropy_coef * entropy_loss
        parseval_loss = self._fast_parseval_loss(key)
        teacher_kl = self._fast_lower_teacher_kl(key, mu_batch, policy_state_dict["actor_obs"])
        fast_cfg = getattr(self.env.config, "stage_a", {})
        parseval_weight = float(fast_cfg.get("fast_parseval_weight", 1.0e-4)) if self.fast_inspired_objective else 0.0
        teacher_weight = float(fast_cfg.get("fast_lower_teacher_weight", 0.02)) if self.fast_inspired_objective else 0.0
        fast_weighted_parseval = parseval_weight * parseval_loss
        fast_weighted_teacher = teacher_weight * teacher_kl
        if self.fast_inspired_objective:
            actor_loss = actor_loss + fast_weighted_parseval + fast_weighted_teacher
            self._last_fast_weighted_loss = {
                "parseval": float(fast_weighted_parseval.detach().item()),
                "teacher": float(fast_weighted_teacher.detach().item()),
            }
            self.last_fast_objective[key] = {
                "parseval_raw": float(parseval_loss.detach().item()),
                "parseval_weighted": float(fast_weighted_parseval.detach().item()),
                "FAST_INSPIRED_TASK_ADAPTED_KL_raw": float(teacher_kl.detach().item()),
                "FAST_INSPIRED_TASK_ADAPTED_KL_weighted": float(fast_weighted_teacher.detach().item()),
            }
            if key == "lower_body":
                self.last_fast_objective[key].update(self._last_fast_teacher_partition)
        teacher_loss = torch.zeros((), device=mu_batch.device)
        if key == "lower_body" and self.lower_update_contract is not None and "lower_body" in self.stage_a_teachers:
            with torch.no_grad():
                teacher_mu = self.stage_a_teachers["lower_body"].act_inference(policy_state_dict["actor_obs"])
            delta = mu_batch - teacher_mu
            allowed = self.lower_update_contract["allowed_mask"]
            nonallowed = ~allowed
            strong = torch.mean(torch.square(delta[:, nonallowed])) if torch.any(nonallowed) else torch.zeros((), device=mu_batch.device)
            weak = torch.mean(torch.square(delta[:, allowed])) if torch.any(allowed) else torch.zeros((), device=mu_batch.device)
            teacher_loss = self.lower_update_contract["teacher_strong_weight"] * strong + self.lower_update_contract["teacher_allowed_weight"] * weak
            actor_loss = actor_loss + teacher_loss
            self.last_teacher_mse[key] = {"strong_nonallowed": float(strong.detach().item()), "weak_allowed": float(weak.detach().item()), "weighted": float(teacher_loss.detach().item())}
        return actor_loss, self.value_loss_coef * value_loss, value_loss, surrogate_loss, entropy_loss, kl_mean

    def _update_ppo(self, policy_state_dict, loss_dict, key):
        actor_loss, critic_loss, value_loss, surrogate_loss, entropy_loss, kl_mean = self._compute_ppo_loss(policy_state_dict, key)
        self.critic_optimizers[key].zero_grad(set_to_none=True)
        if self.actor_updates_by_key.get(key, self.actor_updates_enabled):
            self.actor_optimizers[key].zero_grad(set_to_none=True)
            actor_loss.backward()
            if key == "lower_body" and self.lower_update_contract is not None:
                layers = [layer for layer in self.actors[key].actor.module if isinstance(layer, nn.Linear)]
                allowed = self.lower_update_contract["allowed_mask"]
                frozen_rows = ~allowed
                if layers[-1].weight.grad is not None:
                    layers[-1].weight.grad[frozen_rows] = 0.0
                    layers[-1].bias.grad[frozen_rows] = 0.0
            actor_grad = float(nn.utils.clip_grad_norm_(self.actors[key].parameters(), self.max_grad_norm).item())
            self.actor_optimizers[key].step()
        else:
            actor_grad = 0.0
        critic_loss.backward()
        critic_grad = float(nn.utils.clip_grad_norm_(self.critics[key].parameters(), self.max_grad_norm).item())
        self.critic_optimizers[key].step()
        self.last_grad_norm[key] = {"actor": actor_grad, "critic": critic_grad}
        loss_dict["Value_" + key] += value_loss.item()
        loss_dict["Surrogate_" + key] += surrogate_loss.item()
        loss_dict["Entropy_" + key] += entropy_loss.item()
        loss_dict["KL_" + key] += kl_mean.item()
        if self.fast_inspired_objective:
            loss_dict.setdefault("Parseval_" + key, 0.0)
            loss_dict.setdefault("FAST_INSPIRED_TASK_ADAPTED_KL_" + key, 0.0)
            loss_dict["Parseval_" + key] += self._last_fast_weighted_loss["parseval"]
            loss_dict["FAST_INSPIRED_TASK_ADAPTED_KL_" + key] += self._last_fast_weighted_loss["teacher"]
        return loss_dict

    def learn_bounded(
        self,
        iterations: int,
        deadline_epoch_s: float,
        on_iteration: Callable[[int, dict], None] | None = None,
    ) -> bool:
        """Run full PPO iterations, checking the campaign deadline between them."""
        if self._stage_a_obs_dict is None:
            if self.init_at_random_ep_len:
                self.env.episode_length_buf = torch.randint_like(
                    self.env.episode_length_buf, high=int(self.env.max_episode_length)
                )
            if hasattr(self.env, "set_stage_a_iteration"):
                self.env.set_stage_a_iteration(int(getattr(self.env, "stage_a_global_iteration", self.current_learning_iteration)))
            obs_dict = self.env.reset_all()
            self._stage_a_obs_dict = {key: value.to(self.device) for key, value in obs_dict.items()}
        obs_dict = self._stage_a_obs_dict
        self._train_mode()
        completed = True
        for _ in range(int(iterations)):
            if time.time() >= deadline_epoch_s:
                completed = False
                break
            iteration = int(self.current_learning_iteration)
            if hasattr(self.env, "set_stage_a_iteration"):
                self.env.set_stage_a_iteration(int(getattr(self.env, "stage_a_global_iteration", iteration)))
            self.start_time = time.time()
            obs_dict = self._rollout_step(obs_dict)
            self._stage_a_obs_dict = obs_dict
            finite_keys = (
                "actor_obs", "critic_obs", "actions_lower_body", "actions_upper_body",
                "rewards_lower_body", "rewards_upper_body", "advantages_lower_body",
                "advantages_upper_body", "returns_lower_body", "returns_upper_body",
                "values_lower_body", "values_upper_body",
            )
            finite_audit = {
                key: bool(torch.isfinite(self.storage.query_key(key)).all().item()) for key in finite_keys
            }
            if not all(finite_audit.values()):
                raise FloatingPointError(f"non-finite PPO rollout tensors: {finite_audit}")
            critic_diagnostics = {}
            for key in self.keys:
                values = self.storage.query_key("values_" + key)
                returns = self.storage.query_key("returns_" + key)
                return_variance = torch.var(returns, unbiased=False)
                residual_variance = torch.var(returns - values, unbiased=False)
                critic_diagnostics[key] = {
                    "return_mean": float(returns.mean().item()),
                    "return_std": float(returns.std(unbiased=False).item()),
                    "value_mean": float(values.mean().item()),
                    "value_std": float(values.std(unbiased=False).item()),
                    "explained_variance": float(
                        (1.0 - residual_variance / return_variance).item()
                        if return_variance > 1.0e-12 else 0.0
                    ),
                }
            loss_dict = self._training_step()
            reward_terms_raw = self.episode_env_tensors.mean_and_clear()
            reward_terms = {
                key: float(value.detach().mean().item()) if torch.is_tensor(value) else float(value)
                for key, value in reward_terms_raw.items()
            }
            reward_contribution = {"raw_mean": {}, "weighted_mean": {}}
            for key, value in reward_terms.items():
                if key.startswith("stage_a_reward_raw_"):
                    reward_contribution["raw_mean"][key.removeprefix("stage_a_reward_raw_")] = value
                elif key.startswith("stage_a_reward_weighted_"):
                    reward_contribution["weighted_mean"][key.removeprefix("stage_a_reward_weighted_")] = value
            adapter_action_summary = (
                self.adapter_action_summary(obs_dict["actor_obs"])
                if hasattr(self, "adapter_action_summary") else {}
            )
            self.stop_time = time.time()
            self.learn_time = self.stop_time - self.start_time
            fps = float(self.num_steps_per_env * self.env.num_envs / max(self.collection_time + self.learn_time, 1.0e-9))
            stat = {
                "iteration": iteration + 1,
                "actor_updates_enabled": self.actor_updates_enabled,
                "actor_updates_by_key": dict(self.actor_updates_by_key),
                "collection_s": float(self.collection_time),
                "learn_s": float(self.learn_time),
                "steps_per_s": fps,
                "loss": {key: float(value) for key, value in loss_dict.items()},
                "actor_lr": {key: float(value) for key, value in self.actor_learning_rates.items()},
                "critic_lr": {key: float(value) for key, value in self.critic_learning_rates.items()},
                "action_std": {key: float(actor.std.mean().item()) for key, actor in self.actors.items()},
                "grad_norm": self.last_grad_norm.copy(),
                "teacher_mse": dict(self.last_teacher_mse),
                "fast_objective": dict(self.last_fast_objective),
                "critic_diagnostics": critic_diagnostics,
                "distribution": self.env.stage_a_distribution() if hasattr(self.env, "stage_a_distribution") else {},
                "command_summary": self.env.stage_a_command_summary() if hasattr(self.env, "stage_a_command_summary") else {},
                "reward_terms": reward_terms,
                "reward_contribution": reward_contribution,
                "adapter_action_summary": adapter_action_summary,
                "finite": finite_audit,
            }
            self.stage_a_iteration_stats.append(stat)
            self.current_learning_iteration += 1
            if hasattr(self.env, "set_stage_a_iteration"):
                self.env.set_stage_a_iteration(int(getattr(self.env, "stage_a_global_iteration", 0)) + 1)
            if on_iteration is not None:
                on_iteration(int(self.current_learning_iteration), stat)
            self.ep_infos.clear()
        return completed


class StageAResidualAdapterPPOMultiActorCritic(StageAFreshPPOMultiActorCritic):
    """PPO wrapper that updates only a zero-initialized residual adapter."""

    def install_residual_adapters(
        self,
        lower_allowed_indices: tuple[int, ...] = (0, 3, 4, 6, 9, 10, 14),
        upper_allowed_indices: tuple[int, ...] = tuple(range(14)),
        max_adapter_action: float = 2.0,
        lower_adapter_action_bounds: tuple[float, ...] | None = None,
        upper_adapter_action_bounds: tuple[float, ...] | None = None,
        custom_action_std: float = 0.20,
        cancel_base_reference_channels: bool = True,
        freeze_upper_custom_reference_output: bool = False,
    ) -> None:
        if getattr(self, "residual_adapter_installed", False):
            raise RuntimeError("RESIDUAL_ADAPTER_ALREADY_INSTALLED")
        self.actors["lower_body"] = FrozenBaseResidualAdapterActor(
            self.actors["lower_body"],
            action_dim=15,
            allowed_indices=lower_allowed_indices,
            max_adapter_action=(
                lower_adapter_action_bounds
                if lower_adapter_action_bounds is not None else max_adapter_action
            ),
            custom_action_std=custom_action_std,
            cancel_base_reference_channels=cancel_base_reference_channels,
        ).to(self.device)
        self.actors["upper_body"] = FrozenBaseResidualAdapterActor(
            self.actors["upper_body"],
            action_dim=14,
            allowed_indices=upper_allowed_indices,
            max_adapter_action=(
                upper_adapter_action_bounds
                if upper_adapter_action_bounds is not None else max_adapter_action
            ),
            custom_action_std=custom_action_std,
            cancel_base_reference_channels=cancel_base_reference_channels,
            freeze_custom_reference_output=freeze_upper_custom_reference_output,
        ).to(self.device)
        self.residual_adapter_installed = True
        self.adapter_output_contract = {
            "lower_allowed_indices": [int(index) for index in lower_allowed_indices],
            "upper_allowed_indices": [int(index) for index in upper_allowed_indices],
            "max_adapter_action": float(max_adapter_action),
            "lower_adapter_action_bounds": [
                float(value) for value in (
                    lower_adapter_action_bounds
                    if lower_adapter_action_bounds is not None else [max_adapter_action] * 15
                )
            ],
            "upper_adapter_action_bounds": [
                float(value) for value in (
                    upper_adapter_action_bounds
                    if upper_adapter_action_bounds is not None else [max_adapter_action] * 14
                )
            ],
            "custom_action_std": float(custom_action_std),
            "cancel_base_reference_channels": bool(cancel_base_reference_channels),
            "freeze_upper_custom_reference_output": bool(freeze_upper_custom_reference_output),
            "initialization": "final adapter layer weight/bias exactly zero",
            "base": "deep-copied recovered official actor; all base/std parameters frozen",
        }
        self._rebuild_adapter_optimizers()
        self.set_actor_branch_updates_enabled(True, True)

    def _rebuild_adapter_optimizers(self, keys: tuple[str, ...] | None = None) -> None:
        if not getattr(self, "residual_adapter_installed", False):
            return
        weight_decay = float(self.config.get("weight_decay", 0.01))
        if keys is None:
            self.actor_optimizers = {}
            keys = tuple(self.keys)
        for key in keys:
            trainable = [parameter for parameter in self.actors[key].parameters() if parameter.requires_grad]
            if not trainable:
                raise RuntimeError(f"RESIDUAL_ADAPTER_NO_TRAINABLE_PARAMETERS_{key}")
            self.actor_optimizers[key] = optim.AdamW(
                trainable,
                lr=self.actor_learning_rates[key],
                weight_decay=weight_decay,
            )

    def set_actor_branch_updates_enabled(self, lower_body: bool, upper_body: bool) -> None:
        requested = {"lower_body": bool(lower_body), "upper_body": bool(upper_body)}
        self.actor_updates_by_key = requested
        self.actor_updates_enabled = any(requested.values())
        if not getattr(self, "residual_adapter_installed", False):
            return super().set_actor_branch_updates_enabled(lower_body, upper_body)
        for key, actor in self.actors.items():
            for parameter in actor.base_actor.parameters():
                parameter.requires_grad_(False)
            for parameter in actor.adapter.parameters():
                parameter.requires_grad_(requested.get(key, False))
        if getattr(self, "v4_partial_lower_base_finetune", False):
            lower = self.actors["lower_body"]
            for parameter in lower.adapter.parameters():
                parameter.requires_grad_(False)
            layers = [layer for layer in lower.base_actor.actor.module if isinstance(layer, nn.Linear)]
            if len(layers) < 2:
                raise RuntimeError("V4_PARTIAL_LOWER_BASE_TOPOLOGY_INVALID")
            if requested["lower_body"]:
                for layer in layers[-2:]:
                    layer.weight.requires_grad_(True)
                    layer.bias.requires_grad_(True)

    def enable_v4_partial_lower_base_finetune(self) -> None:
        """Enable the non-overwriting V4 actual-lower-base fallback only."""
        if not getattr(self, "residual_adapter_installed", False):
            raise RuntimeError("V4_PARTIAL_LOWER_REQUIRES_RESIDUAL_WRAPPER")
        if self.v4_partial_lower_base_finetune:
            raise RuntimeError("V4_PARTIAL_LOWER_ALREADY_ENABLED")
        lower = self.actors["lower_body"]
        if not isinstance(lower, FrozenBaseResidualAdapterActor):
            raise RuntimeError("V4_PARTIAL_LOWER_ACTOR_TYPE_INVALID")
        teacher = deepcopy(lower.base_actor).to(self.device).eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)
        self.stage_a_teachers["v4_exact_lower_base"] = teacher
        self.v4_partial_lower_base_finetune = True
        lower.train_base_actor = True
        # The lower residual stays at its fresh zero output. It is retained
        # solely because it supplies the neutral-reference base routing needed
        # by the exact recovered policy; upper remains frozen zero on custom
        # references.
        self.set_actor_branch_updates_enabled(True, False)
        self._rebuild_adapter_optimizers(keys=("lower_body",))
        self.v4_partial_lower_base_contract = {
            "label": "PARTIAL_LOWER_FINETUNE",
            "actor_start": "EXACT_RECOVERED_OFFICIAL_LOWER_BASE",
            "teacher": "separate exact recovered lower base on neutralized reference observation",
            "trainable": "lower base final hidden linear layer and output linear layer only",
            "adapter": "lower residual adapter frozen at fresh zero; retained only for neutral-reference routing",
            "upper": "frozen custom-reference zero output",
            "q0_teacher": "strong lower-channel preservation; final custom-reference ratio configured separately",
        }
        # Keep the serialized adapter contract truthful for a fallback
        # checkpoint: this branch is not a frozen-base residual policy.
        self.adapter_output_contract["base"] = (
            "upper base frozen; lower base starts exact recovered official and trains only final hidden/output linear layers"
        )
        self.adapter_output_contract["v4_partial_lower_base_finetune"] = dict(
            self.v4_partial_lower_base_contract
        )

    @torch.no_grad()
    def adapter_action_summary(self, actor_obs: torch.Tensor) -> dict[str, dict[str, float]]:
        if not getattr(self, "residual_adapter_installed", False):
            return {}
        summary = {}
        for key, actor in self.actors.items():
            _, delta = actor.component_actions(actor_obs)
            summary[key] = {
                "mean_abs": float(delta.abs().mean().item()),
                "max_abs": float(delta.abs().max().item()),
                "l2_mean": float(torch.linalg.vector_norm(delta, dim=-1).mean().item()),
            }
        return summary


__all__ = [
    "StageANoBoxTask",
    "StageAFreshPPOMultiActorCritic",
    "StageAResidualAdapterPPOMultiActorCritic",
]
