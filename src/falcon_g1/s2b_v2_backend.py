"""S2B project-local Push Workspace V2 task.

The trusted FALCON checkout is untouched.  This subclass reuses its
torque-limit-aware force computation while keeping the audited Stage-A task
and 29-D action/observation contract.  The force application is enabled only
for this class; ordinary Stage-A no-box workers remain unchanged.
"""
from __future__ import annotations

import torch

from humanoidverse.envs.decoupled_locomotion.decoupled_locomotion_stand_height_waist_wbc_ma_diff_force import (
    LeggedRobotDecoupledLocomotionStanceHeightWBCForce,
)
from falcon_g1.stage_a_falcon_backend import StageANoBoxTask


class S2BPushWorkspaceTask(StageANoBoxTask):
    """No-box V2 workspace/force curriculum with official force semantics."""

    def __init__(self, config, device):
        # StageANoBoxTask's safety contract intentionally sees no force flag;
        # this subclass calls the trusted parent force path explicitly below.
        super().__init__(config, device)
        self.s2b_native_force_enabled = True
        stage_cfg = getattr(config, "stage_a", {})
        try:
            self.s2b_rho_cap = float(stage_cfg.get("s2b_rho_cap", 1.0))
            self.s2b_rho_horizon = max(1.0, float(stage_cfg.get("s2b_rho_horizon", 200.0)))
            self.s2b_force_mode = str(stage_cfg.get("s2b_force_mode", "native")).lower()
        except Exception:
            self.s2b_rho_cap = 1.0
            self.s2b_rho_horizon = 200.0
            self.s2b_force_mode = "native"
        if self.s2b_force_mode not in {"native", "zero"}:
            raise ValueError(f"unsupported S2B force mode: {self.s2b_force_mode}")
        self.s2b_rho_cap = max(0.0, min(1.0, self.s2b_rho_cap))
        self.s2b_rho_pose = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.s2b_rho_force = torch.full((self.num_envs,), 0.10, dtype=torch.float32, device=self.device)
        self.s2b_performance_ema = torch.tensor(1.0, dtype=torch.float32, device=self.device)
        self.s2b_last_score = torch.tensor(1.0, dtype=torch.float32, device=self.device)

    def _calculate_ee_forces(self):
        if self.s2b_force_mode == "zero":
            # Registered P0 no-box gate: retain the same external-force API
            # path while removing the wrench before PhysX.
            self.left_ee_apply_force.zero_()
            self.right_ee_apply_force.zero_()
            self.apply_force_tensor.zero_()
            self.apply_force_pos_tensor.zero_()
            return
        # IsaacSim's legacy wrapper does not cache the PhysX Jacobian, while
        # Isaac Lab exposes the same tensor through root_physx_view. Bridge it
        # here without modifying the trusted FALCON source.
        view = getattr(getattr(self.simulator, "_robot", None), "root_physx_view", None)
        if view is None or not hasattr(view, "get_jacobians"):
            raise RuntimeError("S2B_NATIVE_FORCE_JACOBIAN_UNAVAILABLE")
        self.simulator.jacobian = view.get_jacobians()
        return LeggedRobotDecoupledLocomotionStanceHeightWBCForce._calculate_ee_forces(self)

    def _stage_a_assign(self, env_ids):
        super()._stage_a_assign(env_ids)
        # Episode resets inherit the current coupled rho instead of sampling
        # an out-of-schedule alpha from the legacy V2 helper.
        if hasattr(self, "s2b_rho_pose") and self.stage_a_mode == "RESIDUAL_ADAPTER_V2":
            adaptation = self.stage_a_kind[env_ids] == self._RESIDUAL_ADAPTER_ADAPTATION
            if torch.any(adaptation):
                ids = env_ids[adaptation]
                self.stage_a_alpha[ids] = self.s2b_rho_pose[ids]
                self.stage_a_waist_fraction[ids] = self.s2b_rho_pose[ids]
                self.stage_a_velocity_level[ids] = 0.3
                self._stage_a_refresh_target_buffers()

    def _apply_force_in_physics_step(self):
        # The base Stage-A config keeps apply_force_in_physics_step false so
        # its no-force guard remains intact.  V2 applies the same trusted force
        # tensor here and leaves the native torque/PD path unchanged.
        self.torques = self._compute_torques(self.actions_after_delay).view(self.torques.shape)
        # IsaacSim wraps an Isaac Lab Articulation rather than IsaacGym's
        # ``apply_rigid_body_force_at_pos_tensor`` method.  Use the public
        # Articulation external-wrench buffer; ``simulate_at_each_physics_step``
        # writes this buffer immediately before stepping PhysX.
        robot = getattr(self.simulator, "_robot", None)
        if robot is None or not hasattr(robot, "set_external_force_and_torque"):
            raise RuntimeError("S2B_NATIVE_FORCE_ARTICULATION_API_UNAVAILABLE")
        robot.set_external_force_and_torque(
            forces=self.apply_force_tensor,
            torques=torch.zeros_like(self.apply_force_tensor),
            positions=self.apply_force_pos_tensor,
            is_global=True,
        )
        self.simulator.apply_torques_at_dof(self.torques)

    def set_stage_a_iteration(self, iteration: int) -> None:
        super().set_stage_a_iteration(iteration)
        progress = self._stage_a_smoothstep(torch.tensor(float(self.stage_a_global_iteration) / self.s2b_rho_horizon, device=self.device))
        with torch.no_grad():
            vx_score = torch.clamp(torch.mean(self.base_lin_vel[:, 0]) / 0.30, 0.0, 1.0)
            palm_score = torch.tensor(1.0, device=self.device)
            if self._stage_a_palm_aux_enabled:
                palm_score = torch.clamp(self._reward_stage_a_palm_xyz().mean(), 0.0, 1.0)
            self.s2b_last_score = 0.5 * vx_score + 0.5 * palm_score
            self.s2b_performance_ema = 0.90 * self.s2b_performance_ema + 0.10 * self.s2b_last_score
            cap = 0.75 if float(self.s2b_performance_ema.item()) < 0.50 else 1.0
            cap = min(cap, self.s2b_rho_cap)
            rho = float(progress.item()) * cap
            self.s2b_rho_pose.fill_(rho)
            self.s2b_rho_force.fill_(rho)
            adaptation = self.stage_a_kind == self._RESIDUAL_ADAPTER_ADAPTATION
            self.stage_a_alpha[adaptation] = rho
            self.stage_a_waist_fraction[adaptation] = rho
            self._stage_a_refresh_target_buffers()
            # The official force scale starts at 0.1 and grows smoothly with
            # rho; reset-time resampling remains exactly the native FALCON path.
            self.apply_force_scale.fill_(0.10 + 0.90 * rho)

    def stage_a_command_summary(self):
        out = super().stage_a_command_summary()
        out.update({
            "s2b_rho_pose": float(self.s2b_rho_pose.mean().item()),
            "s2b_rho_force": float(self.s2b_rho_force.mean().item()),
            "s2b_performance_ema": float(self.s2b_performance_ema.item()),
            "s2b_force_scale": float(self.apply_force_scale.mean().item()),
            "s2b_rho_cap": float(self.s2b_rho_cap),
            "s2b_rho_horizon": float(self.s2b_rho_horizon),
            "native_force_path": "trusted FALCON torque-limit-aware bilateral EE force; no box",
        })
        return out

    def _compute_reward(self):
        super()._compute_reward()
        # These telemetry streams are not task reward terms.  They are kept in
        # the same per-iteration log as the official terms for checkpoint
        # decision-tree inspection.
        self.log_dict["s2b_rho_pose"] = self.s2b_rho_pose
        self.log_dict["s2b_rho_force"] = self.s2b_rho_force
        self.log_dict["s2b_force_scale"] = self.apply_force_scale[:, 0]
        self.log_dict["s2b_force_left_body_x"] = self.left_ee_apply_force[:, 0]
        self.log_dict["s2b_force_right_body_x"] = self.right_ee_apply_force[:, 0]
        self.log_dict["s2b_root_vx"] = self.base_lin_vel[:, 0]
        self.log_dict["s2b_root_vy"] = self.base_lin_vel[:, 1]
        self.log_dict["s2b_root_roll_proxy"] = self.projected_gravity[:, 1]
        self.log_dict["s2b_root_pitch_proxy"] = self.projected_gravity[:, 0]


__all__ = ["S2BPushWorkspaceTask"]
