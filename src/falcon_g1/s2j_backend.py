"""S2J dual-agent no-box task-specific push-pose pretraining.

The task reference is generated in palm task space (position + palm normal)
and transported to the upper joints with a damped dual-arm Jacobian.  It does
not interpolate a pair of joint vectors.  The lower and upper actors remain
trainable and the lower branch is softly anchored to the recovered official
FALCON actor by a PPO loss term.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from isaac_utils.rotations import quat_rotate, quat_rotate_inverse
from falcon_g1.stage_a_falcon_backend import StageANoBoxTask, StageAFreshPPOMultiActorCritic


FALCON_ROOT = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
PALM_FRAME_JSON = Path(
    "/root/autodl-tmp/robotics/runs/cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json"
)


class S2JDualAgentPushPoseTask(StageANoBoxTask):
    """No-box task-space curriculum around a fixed symmetric push geometry."""

    def __init__(self, config, device):
        self._s2j_bootstrap = True
        # POSTURE keeps all official motion-library and command initialization
        # alive while S2J replaces only the upper target path below.
        config.stage_a.mode = "POSTURE"
        super().__init__(config, device)
        self.stage_a_mode = "S2J"
        self._s2j_bootstrap = False
        s2j = config.stage_a.get("s2j", {})
        self.s2j_rho_max = float(s2j.get("rho_max", 0.1))
        self.s2j_transition_s = float(s2j.get("transition_s", 2.0))
        self.s2j_reference_rate = float(s2j.get("reference_rate", 0.20))
        self.s2j_joint_rate_limit = float(s2j.get("joint_rate_limit_rad_s", 2.0))
        self.s2j_joint_acc_limit = float(s2j.get("joint_acc_limit_rad_s2", 12.0))
        self.s2j_lower_kl_lambda = float(s2j.get("lower_kl_lambda", 0.50))
        self.s2j_virtual_clearance_m = float(s2j.get("virtual_clearance_m", 0.076))
        push = s2j.get("push_target_body", {})
        self.s2j_push_position = torch.as_tensor(
            push.get("position", [0.38, 0.0, -0.054]), dtype=torch.float32, device=self.device
        )
        if tuple(self.s2j_push_position.shape) != (3,):
            raise ValueError("S2J_PUSH_POSITION_SHAPE_MISMATCH")
        self.s2j_push_half_separation = float(push.get("half_separation", 0.17))
        self.s2j_push_normal_world = F.normalize(
            torch.as_tensor(push.get("normal_world", [1.0, 0.0, 0.0]), dtype=torch.float32, device=self.device),
            dim=0,
        )
        self.s2j_push_position = self.s2j_push_position.clone()
        self.s2j_push_position[1] = 0.0
        self._load_palm_calibration()
        self.s2j_q_lower = self.simulator.dof_pos_limits[self.upper_dof_indices, 0].to(self.device)
        self.s2j_q_upper = self.simulator.dof_pos_limits[self.upper_dof_indices, 1].to(self.device)
        self._build_partial_pose_jacobian()
        self.s2j_rho = torch.zeros(self.num_envs, device=self.device)
        self.s2j_rho_target = torch.zeros_like(self.s2j_rho)
        self.s2j_rho_effective = torch.zeros_like(self.s2j_rho)
        self.s2j_natural_position = torch.zeros(self.num_envs, 2, 3, device=self.device)
        self.s2j_natural_normal = torch.zeros(self.num_envs, 2, 3, device=self.device)
        self.s2j_reference = self.simulator.dof_pos[:, self.upper_dof_indices].detach().clone()
        self.s2j_previous_reference = self.s2j_reference.clone()
        self.s2j_previous_reference_velocity = torch.zeros_like(self.s2j_reference)
        self.s2j_last_errors = {
            "position": torch.zeros(self.num_envs, device=self.device),
            "normal": torch.zeros(self.num_envs, device=self.device),
            "symmetry": torch.zeros(self.num_envs, device=self.device),
        }
        self._s2j_assign(torch.arange(self.num_envs, device=self.device))
        self._s2j_capture_natural(torch.arange(self.num_envs, device=self.device))
        self._s2j_update_reference(force_reset=True)

    def _load_palm_calibration(self):
        import json

        payload = json.loads(PALM_FRAME_JSON.read_text())
        offsets, frames = [], []
        for side in ("left", "right"):
            offsets.append([float(v) for v in payload[side]["p_palm_local"]])
            frame = np.asarray(payload[side]["frame_from_link"], dtype=np.float32)
            # Match the calibrated runtime convention used by Stage-A.
            frame[:, 0] *= -1.0
            frame[:, 1] *= -1.0
            frames.append(frame.tolist())
        self.s2j_palm_offset = torch.as_tensor(offsets, dtype=torch.float32, device=self.device)
        self.s2j_palm_frame = torch.as_tensor(frames, dtype=torch.float32, device=self.device)
        self.left_hand_link_index = getattr(self, "left_hand_link_index", getattr(self, "left_hand", 0))
        self.right_hand_link_index = getattr(self, "right_hand_link_index", getattr(self, "right_hand", 0))

    def _build_partial_pose_jacobian(self):
        """Build a fixed dual-arm [normal-rotation, position] DLS map.

        The target has no palm-spin component: its rotation vector is the
        shortest normal-alignment vector, so rotation about the normal is left
        free while the position and facing normal are controlled.
        """
        try:
            import pinocchio as pin

            urdf = FALCON_ROOT / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
            model = pin.buildModelFromUrdf(str(urdf))
            locked_names = (
                "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
                "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
                "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
            )
            locked = [model.getJointId(name) for name in locked_names]
            reduced = pin.buildReducedModel(model, locked, pin.neutral(model))
            reduced.addFrame(pin.Frame("L_ee", reduced.getJointId("left_wrist_yaw_joint"), 0, pin.SE3(np.eye(3), np.asarray((.15, -.075, 0.0))), pin.FrameType.OP_FRAME))
            reduced.addFrame(pin.Frame("R_ee", reduced.getJointId("right_wrist_yaw_joint"), 0, pin.SE3(np.eye(3), np.asarray((.15, .075, 0.0))), pin.FrameType.OP_FRAME))
            q = np.asarray(self.simulator.dof_pos[0, self.upper_dof_indices].detach().cpu(), dtype=np.float64)
            if reduced.nq == 17:
                # The waist is retained in the model; prepend its neutral
                # coordinates and later select the 14 arm columns.
                q = np.pad(q, (3, 0))
            elif reduced.nq != 14:
                raise ValueError(f"S2J_REDUCED_MODEL_NQ_UNEXPECTED_{reduced.nq}")
            data = reduced.createData()
            pin.framesForwardKinematics(reduced, data, q)
            frames = [reduced.getFrameId("L_ee"), reduced.getFrameId("R_ee")]
            blocks = []
            for fid in frames:
                jac = pin.computeFrameJacobian(reduced, data, q, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
                # spatial rows: angular then linear; both are retained.  The
                # desired rotation vector has zero spin, so spin is not a
                # target constraint despite the full matrix.
                blocks.append(np.concatenate((jac[3:, :], jac[:3, :]), axis=0))
            jac = np.concatenate(blocks, axis=0)
            # Keep only the 14 arm columns if waist was present in the reduced model.
            if jac.shape[1] != 14:
                jac = jac[:, -14:]
            jtj = jac @ jac.T + 2.0e-3 * np.eye(jac.shape[0])
            self.s2j_jacobian = torch.as_tensor(jac, dtype=torch.float32, device=self.device)
            self.s2j_jacobian_pinv = torch.as_tensor(jac.T @ np.linalg.inv(jtj), dtype=torch.float32, device=self.device)
            self.s2j_ik_status = "PINOCCHIO_PARTIAL_POSE_DLS"
        except Exception as exc:
            # A task-space reference is mandatory; never silently fall back to
            # a joint interpolation if Pinocchio is unavailable.
            raise RuntimeError(f"S2J_PARTIAL_POSE_IK_UNAVAILABLE:{type(exc).__name__}") from exc

    def _palm_state(self):
        hand_pos = torch.stack([self.simulator._rigid_body_pos[:, i, :] for i in (self.left_hand_link_index, self.right_hand_link_index)], dim=1)
        hand_quat = torch.stack([self.simulator._rigid_body_rot[:, i, :] for i in (self.left_hand_link_index, self.right_hand_link_index)], dim=1)
        offsets = self.s2j_palm_offset.unsqueeze(0).expand(self.num_envs, -1, -1)
        frames = self.s2j_palm_frame.unsqueeze(0).expand(self.num_envs, -1, -1, -1)
        anchors = torch.stack([hand_pos[:, s] + quat_rotate(hand_quat[:, s], offsets[:, s], True) for s in range(2)], dim=1)
        normals = torch.stack([quat_rotate(hand_quat[:, s], frames[:, s, :, 0], True) for s in range(2)], dim=1)
        pelvis_pos = self.simulator._rigid_body_pos[:, self.pelvis_id, :]
        pelvis_quat = self.simulator._rigid_body_rot[:, self.pelvis_id, :]
        return anchors, F.normalize(normals, dim=-1), pelvis_pos, pelvis_quat

    def _body_to_world(self, pelvis_pos, pelvis_quat, body_points):
        return pelvis_pos[:, None, :] + quat_rotate(pelvis_quat[:, None, :].expand(-1, body_points.shape[1], -1).reshape(-1, 4), body_points.reshape(-1, 3), True).reshape(self.num_envs, body_points.shape[1], 3)

    def _target_task(self):
        anchors, normals, pelvis_pos, pelvis_quat = self._palm_state()
        target_body = torch.zeros(self.num_envs, 2, 3, device=self.device, dtype=anchors.dtype)
        target_body[:] = self.s2j_push_position
        target_body[:, 0, 1] = self.s2j_push_half_separation
        target_body[:, 1, 1] = -self.s2j_push_half_separation
        target_body[:, :, :] = self.s2j_natural_position + self.s2j_rho_effective[:, None, None] * (target_body - self.s2j_natural_position)
        target_world = self._body_to_world(pelvis_pos, pelvis_quat, target_body)
        target_normal = F.normalize(
            self.s2j_natural_normal + self.s2j_rho_effective[:, None, None] * (self.s2j_push_normal_world.view(1, 1, 3) - self.s2j_natural_normal), dim=-1
        )
        return anchors, normals, pelvis_pos, pelvis_quat, target_world, target_normal, target_body

    def _s2j_capture_natural(self, env_ids):
        anchors, normals, _, pelvis_quat = self._palm_state()
        pelvis_pos = self.simulator._rigid_body_pos[:, self.pelvis_id, :]
        rel = anchors - pelvis_pos[:, None, :]
        self.s2j_natural_position[env_ids] = quat_rotate_inverse(pelvis_quat[env_ids, None, :].expand(-1, 2, -1).reshape(-1, 4), rel[env_ids].reshape(-1, 3), True).reshape(-1, 2, 3)
        self.s2j_natural_normal[env_ids] = quat_rotate_inverse(pelvis_quat[env_ids, None, :].expand(-1, 2, -1).reshape(-1, 4), normals[env_ids].reshape(-1, 3), True).reshape(-1, 2, 3)

    def _s2j_assign(self, env_ids):
        if self._s2j_bootstrap or env_ids.numel() == 0:
            return
        self.s2j_rho_target[env_ids] = torch.rand(env_ids.numel(), device=self.device) * self.s2j_rho_max
        self.s2j_rho[env_ids] = 0.0
        self.s2j_rho_effective[env_ids] = 0.0

    def _stage_a_assign(self, env_ids):
        if self._s2j_bootstrap:
            return super()._stage_a_assign(env_ids)
        self._s2j_assign(env_ids)

    def _resample_commands(self, env_ids):
        if self._s2j_bootstrap:
            return super()._resample_commands(env_ids)
        if env_ids.numel() == 0:
            return
        self.commands[env_ids, 0] = 0.3
        self.commands[env_ids, 1:4] = 0.0
        self.commands[env_ids, 4] = 1.0
        self.tapping_in_place[env_ids, 0] = 1.0
        self.commands[env_ids, 5:8] = 0.0
        self.commands[env_ids, 8] = self.config.rewards.desired_base_height

    def _stage_a_apply_persistent_commands(self):
        if self._s2j_bootstrap:
            return super()._stage_a_apply_persistent_commands()
        self.commands[:, 0] = 0.3
        self.commands[:, 1:4] = 0.0
        self.commands[:, 4] = 1.0
        self.tapping_in_place[:, 0] = 1.0
        self.commands[:, 5:8] = 0.0
        self.commands[:, 8] = self.config.rewards.desired_base_height

    def _s2j_update_reference(self, force_reset=False):
        if self._s2j_bootstrap:
            return
        t = self.episode_length_buf.float() * float(self.dt)
        progress = (t / max(self.s2j_transition_s, 1.0e-3)).clamp(0.0, 1.0)
        smooth = progress * progress * (3.0 - 2.0 * progress)
        self.s2j_rho_effective = self.s2j_rho_target * smooth
        anchors, normals, pelvis_pos, pelvis_quat, target_world, target_normal, _ = self._target_task()
        normal_error = torch.cross(normals, target_normal, dim=-1)
        # [angular xyz, linear xyz] for each palm; the normal cross-product
        # contains no spin component and therefore leaves palm spin free.
        error = torch.cat((normal_error, target_world - anchors), dim=-1).reshape(self.num_envs, 12)
        error = error.clamp(-0.35, 0.35)
        dq = self.s2j_reference_rate * torch.matmul(error, self.s2j_jacobian_pinv.T)
        q_target = self.s2j_reference + dq
        max_step = self.s2j_joint_rate_limit * float(self.dt)
        q_target = self.s2j_reference + (q_target - self.s2j_reference).clamp(-max_step, max_step)
        if not force_reset:
            velocity = (q_target - self.s2j_reference) / max(float(self.dt), 1.0e-6)
            acceleration = (velocity - self.s2j_previous_reference_velocity) / max(float(self.dt), 1.0e-6)
            acceleration = acceleration.clamp(-self.s2j_joint_acc_limit, self.s2j_joint_acc_limit)
            velocity = self.s2j_previous_reference_velocity + acceleration * float(self.dt)
            q_target = self.s2j_reference + velocity * float(self.dt)
            self.s2j_previous_reference_velocity = velocity.detach()
        q_target = torch.maximum(torch.minimum(q_target, self.s2j_q_upper.unsqueeze(0)), self.s2j_q_lower.unsqueeze(0))
        self.s2j_previous_reference = self.s2j_reference.detach().clone()
        self.s2j_reference = q_target.detach().clone()
        self.ref_upper_dof_pos.copy_(q_target)
        self.stage_a_target_upper_dof_pos.copy_(q_target)
        self.stage_a_desired_upper_dof_pos.copy_(q_target)
        self.stage_a_ref_after_override.copy_(q_target)
        pos_err = torch.linalg.vector_norm(target_world - anchors, dim=-1).mean(dim=1)
        nerr = torch.acos(torch.clamp((normals * target_normal).sum(dim=-1), -1.0 + 1e-6, 1.0 - 1e-6)).mean(dim=1)
        symmetry = torch.linalg.vector_norm((anchors[:, 0, 1] + anchors[:, 1, 1]).unsqueeze(-1), dim=-1) + torch.abs(anchors[:, 0, 2] - anchors[:, 1, 2])
        self.s2j_last_errors = {"position": pos_err.detach(), "normal": nerr.detach(), "symmetry": symmetry.detach()}

    def _stage_a_apply_persistent_ref(self):
        if self._s2j_bootstrap:
            return super()._stage_a_apply_persistent_ref()
        self._s2j_update_reference(force_reset=False)

    def _pre_compute_observations_callback(self, debug=False):
        # StageANoBoxTask invokes _stage_a_apply_persistent_ref dynamically;
        # that hook performs the single reference update for this step.
        super()._pre_compute_observations_callback(debug)

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if self._s2j_bootstrap:
            return
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        self._s2j_capture_natural(env_ids)
        self._s2j_assign(env_ids)
        q = self.simulator.dof_pos[env_ids][:, self.upper_dof_indices].detach().clone()
        self.s2j_reference[env_ids] = q
        self.s2j_previous_reference[env_ids] = q
        self.s2j_previous_reference_velocity[env_ids] = 0.0
        self._s2j_update_reference(force_reset=True)

    def _reward_s2j_palm_position(self):
        return torch.exp(-torch.square(self.s2j_last_errors["position"] / 0.08))

    def _reward_s2j_palm_normal(self):
        return torch.exp(-torch.square(self.s2j_last_errors["normal"] / math.radians(15.0)))

    def _reward_s2j_symmetry(self):
        return torch.exp(-torch.square(self.s2j_last_errors["symmetry"] / 0.06))

    def _reward_s2j_smoothness(self):
        velocity = self.s2j_reference - self.s2j_previous_reference
        return torch.exp(-torch.mean(torch.square(velocity / 0.05), dim=-1))

    def _reward_s2j_joint_limit(self):
        q = self.simulator.dof_pos[:, self.upper_dof_indices]
        low = self.s2j_q_lower.unsqueeze(0)
        high = self.s2j_q_upper.unsqueeze(0)
        return torch.sum(-(q - low).clamp(max=0.0) + (q - high).clamp(min=0.0), dim=1)

    def stage_a_distribution(self):
        return {"S2J_task_space": int(self.num_envs), "rho_max": float(self.s2j_rho_max), "rho_mean": float(self.s2j_rho_target.mean().item())}

    def stage_a_command_summary(self):
        return {"count": int(self.num_envs), "command_vx_mps": 0.3, "walking_flag": 1, "rho_max": float(self.s2j_rho_max), "rho_mean": float(self.s2j_rho_target.mean().item())}

    def s2j_canary_metrics(self):
        return {
            "rho_max": float(self.s2j_rho_max),
            "root_vx_mps": float(self.base_lin_vel[:, 0].mean().item()),
            "palm_position_error_m": float(self.s2j_last_errors["position"].mean().item()),
            "palm_normal_error_deg": float(torch.rad2deg(self.s2j_last_errors["normal"]).mean().item()),
            "symmetry_error_m": float(self.s2j_last_errors["symmetry"].mean().item()),
            "virtual_nonpalm_clearance_m": self.s2j_virtual_clearance_m,
        }


class S2JDualAgentPushPosePPO(StageAFreshPPOMultiActorCritic):
    """Dual-agent PPO with a strong official lower-policy KL anchor."""

    def install_s2j_lower_kl_anchor(self):
        self.s2j_official_lower = copy.deepcopy(self.actors["lower_body"]).to(self.device).eval()
        for parameter in self.s2j_official_lower.parameters():
            parameter.requires_grad_(False)
        self.s2j_kl_lambda = float(getattr(self.env, "s2j_lower_kl_lambda", 0.50))
        self.last_s2j_kl = 0.0

    def _compute_ppo_loss(self, policy_state_dict, key):
        losses = list(super()._compute_ppo_loss(policy_state_dict, key))
        if key == "lower_body" and hasattr(self, "s2j_official_lower"):
            obs = policy_state_dict["actor_obs"]
            with torch.no_grad():
                ref = self.s2j_official_lower.act_inference(obs)
            mu = self.actors[key].action_mean
            kl = 0.5 * torch.mean(torch.square((mu - ref) / self.actors[key].std.clamp_min(1e-4)))
            weighted = self.s2j_kl_lambda * kl
            losses[0] = losses[0] + weighted
            self.last_s2j_kl = float(weighted.detach().item())
        return tuple(losses)


__all__ = ["S2JDualAgentPushPoseTask", "S2JDualAgentPushPosePPO"]
