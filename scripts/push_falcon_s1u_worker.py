#!/usr/bin/env python3
"""Push-FALCON S1U worker: frozen official lower, upper-only PPO.

The worker imports the already smoke-validated S1R Isaac Lab scene only for
its real G1, 5 kg box, contacts, and rear-bimanual reset.  It does *not* use
the S1R dual-update PPO path: S1U has a separate, audited FALCON PPO adapter
in which the official lower actor is deterministic and immutable.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
RECOVERED_ROOT = RUNS / "stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts"
LOWER_RECOVERED = RECOVERED_ROOT / "lower_actor_recovered.pt"
UPPER_RECOVERED = RECOVERED_ROOT / "upper_actor_recovered.pt"
CONTROL_DT = 0.02
BOX_MASS = 5.0
BOX_DIMS = (1.40, 0.70, 0.80)
BOX_FRICTION = 0.15
CONTACT_THRESHOLD_N = 0.25
ILLEGAL_TERMINATION_FORCE_N = 5.0
PALM_HARD_GATE_TIME_S = 1.0
SMOKE_PREPUSH_ACTION_NORM_LIMIT = 0.65
SMOKE_PREPUSH_ACTION_DELTA_NORM_LIMIT = 0.12


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=(
        "contract", "smoke_A", "smoke_C", "smoke_100", "finalize_smoke", "pilot",
        "eval", "video", "select_best", "report",
    ))
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--label", type=str, default="unknown")
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--updates", type=int, default=10)
    parser.add_argument("--wall-seconds", type=float, default=2700.0)
    parser.add_argument("--checkpoint-interval", type=int, default=50)
    parser.add_argument("--actor-lr", type=float, default=1.0e-5)
    parser.add_argument("--critic-lr", type=float, default=3.0e-4)
    parser.add_argument("--rollout-steps", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--minibatches", type=int, default=8)
    parser.add_argument("--visual-review", choices=("PASS", "FAIL"))
    return parser.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]

# Import the S1R scene definition without executing its main function.  Its
# own import reaches the historical S1 scene that owns the sole Isaac Sim app.
# Video modes deliberately request its camera-enabled bootstrap.
_original_argv = list(sys.argv)
_need_camera = ARGS.mode in ("smoke_A", "smoke_C", "smoke_100", "video")
sys.argv = [
    str(REPO / "scripts/push_falcon_s1r_worker.py"),
    "--mode", "physical_smoke" if _need_camera else "contract",
    "--run-root", str(ARGS.run_root / "_s1u_scene_bootstrap"),
    "--num-envs", str(ARGS.num_envs),
    "--seed", str(ARGS.seed),
]
try:
    import push_falcon_s1r_worker as s1r
finally:
    sys.argv = _original_argv

import numpy as np
import torch

from falcon_g1.cp1_policy import ACTION_SCALE, DEFAULT_JOINT_POS, ISAACLAB_TO_OFFICIAL
from falcon_g1.s1u_upper_ppo import (
    CRITIC_OBS_DIM,
    LOWER_OBS_DIM,
    S1UTaskAdapter,
    S1UUpperPPO,
    UPPER_KEY,
    UPPER_OBS_DIM,
    make_s1u_ppo_config,
)


def clean(value):
    if isinstance(value, torch.Tensor):
        return clean(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int, bool)) or value is None or isinstance(value, str):
        return value
    return str(value)


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def read_json(path: Path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text())


def csv_append(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file()
    keys = list(row)
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        if not exists:
            writer.writeheader()
        writer.writerow({key: clean(row.get(key, "")) for key in keys})


def tensor_scalar(value, index=0) -> float:
    if isinstance(value, torch.Tensor):
        flat = value.detach().reshape(-1)
        return float(flat[min(index, len(flat) - 1)]) if len(flat) else float("nan")
    return float(value)


@s1r.s1.configclass
class S1UEnvCfg(s1r.S1REnvCfg):
    """The S1R physical scene with the same 575-D official lower contract."""

    observation_space = LOWER_OBS_DIM
    state_space = CRITIC_OBS_DIM


class S1UPushEnv(s1r.S1RPushEnv):
    """Same real scene/reset, but only computes the S1U upper reward channel."""

    # CP2A10_CP2A9_TARGET: the previously verified comfortable, symmetric
    # full-wrist target.  Unlike the old S1U reset q, this pose presents the
    # broad fakehand palm toward +x (the box rear-face normal) and keeps the
    # elbows naturally flexed.  It is in official FALCON upper-joint order.
    NOMINAL_UPPER_Q = (
        -0.18, 0.10, 0.0, 0.50, 0.0, 0.0, 0.0,
        -0.18, -0.10, 0.0, 0.50, 0.0, 0.0, 0.0,
    )
    # Verified S1/S1R rear reset.  It is retained only as the physical
    # transition start because the official lower actor is recovered for this
    # exact locomotion state; it is not the learned pushing nominal.
    RESET_UPPER_Q = (
        -0.7096956, -0.0393194, 0.8363383, 0.9357699, -0.8857732, 0.2211488, 1.0814298,
        -0.7145369, 0.0383968, -0.8380399, 0.9418381, 0.8871759, 0.2257998, -1.0814566,
    )
    # Bounds are in FALCON action units; target displacement is 0.25 * bound.
    # Shoulders/elbows may make small task corrections; wrists are deliberately
    # much tighter so edge/finger contact cannot be discovered by wrist flipping.
    UPPER_RESIDUAL_ACTION_LIMIT = (
        0.24, 0.18, 0.12, 0.20, 0.08, 0.06, 0.06,
        0.24, 0.18, 0.12, 0.20, 0.08, 0.06, 0.06,
    )
    # The policy emits residual increments.  These limits are deliberately
    # much smaller than the absolute residual envelope above, especially at
    # the wrists, so one update cannot flip the hands onto an edge contact.
    UPPER_RESIDUAL_DELTA_ACTION_LIMIT = (
        0.040, 0.030, 0.020, 0.035, 0.015, 0.012, 0.012,
        0.040, 0.030, 0.020, 0.035, 0.015, 0.012, 0.012,
    )
    PALM_NORMAL_LOCAL = (
        (0.0428789177, 0.9990170834, 0.0112367914),
        (0.0429918609, -0.9990134369, 0.0111289153),
    )
    PALM_NORMAL_SIGMA_RAD = math.radians(12.0)
    PALM_NORMAL_HARD_LIMIT_RAD = math.radians(30.0)
    UPPER_SCALES = {
        "box_vx_tracking": 3.0,
        "box_vy_tracking": 0.25,
        "box_wz_tracking": 0.25,
        "bilateral_reach_hmean": 0.04,
        "bilateral_contact_weak": 0.01,
        "palm_normal_alignment": 0.25,
        "q_nominal_deviation": -0.10,
        "upper_action_rate": -0.15,
        "upper_joint_velocity": -0.002,
        "upper_torque_ratio": -0.01,
        "upper_joint_limit": -5.0,
        "illegal_or_fall_terminal": -25.0,
    }

    def __init__(self, cfg):
        super().__init__(cfg)
        self.nominal_upper_q = torch.tensor(self.NOMINAL_UPPER_Q, device=self.device)
        self.reset_upper_q = torch.tensor(self.RESET_UPPER_Q, device=self.device)
        self.upper_residual_action_limit = torch.tensor(self.UPPER_RESIDUAL_ACTION_LIMIT, device=self.device)
        self.upper_residual_delta_action_limit = torch.tensor(self.UPPER_RESIDUAL_DELTA_ACTION_LIMIT, device=self.device)
        self.upper_residual_action = torch.zeros(self.num_envs, 14, device=self.device)
        self.latest_upper_residual_delta = torch.zeros_like(self.upper_residual_action)
        self.palm_normal_local = torch.tensor(self.PALM_NORMAL_LOCAL, device=self.device)
        self.latest_upper_reward = torch.zeros(self.num_envs, device=self.device)
        self.latest_s1u_obs: dict[str, torch.Tensor] = {}
        self.capture_video_frames = False
        self.pre_reset_rgb = None
        self.pre_reset_side_rgb = None
        self.pre_reset_front_rgb = None

    def _palm_orientation(self):
        """Return calibrated palm normals and error to the box rear normal."""
        hand_quat = self.robot.data.body_quat_w[:, [self.left_hand, self.right_hand]]
        local = self.palm_normal_local.unsqueeze(0).expand(self.num_envs, -1, -1)
        normals = s1r.s1.quat_rotate(hand_quat.reshape(-1, 4), local.reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        box_quat = self.box.data.root_quat_w
        box_x = torch.zeros(self.num_envs, 3, device=self.device)
        box_x[:, 0] = 1.0
        target = s1r.s1.quat_rotate(box_quat, box_x)
        dot = (normals * target[:, None, :]).sum(dim=-1).clamp(-1.0, 1.0)
        angle = torch.acos(dot)
        return normals, dot, angle

    def _get_dones(self):
        died, timeout = super()._get_dones()
        _normals, _dot, angle = self._palm_orientation()
        # The trusted reset is the official lower's starting state and is
        # intentionally blended to q_push_nominal during the hold phase.  The
        # hard gate becomes active only after that deterministic transition.
        posture_violation = (self.episode_step.to(torch.float32) * CONTROL_DT >= PALM_HARD_GATE_TIME_S) & (angle.amax(dim=-1) > self.PALM_NORMAL_HARD_LIMIT_RAD)
        return died | posture_violation, timeout

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        # Parent reset remains authoritative for the official lower contract.
        # Upper target transition is handled in _pre_physics_step.
        if hasattr(self, "upper_residual_action"):
            if env_ids is None:
                self.upper_residual_action.zero_()
                self.latest_upper_residual_delta.zero_()
            else:
                self.upper_residual_action[env_ids] = 0.0
                self.latest_upper_residual_delta[env_ids] = 0.0

    def _pre_physics_step(self, actions):
        incoming = actions.clamp(-s1r.s1.ACTION_LIMIT, s1r.s1.ACTION_LIMIT)
        lower_action = incoming[:, :15]
        requested_delta = incoming[:, 15:].clamp(
            -self.upper_residual_delta_action_limit,
            self.upper_residual_delta_action_limit,
        )
        previous_residual = self.upper_residual_action.clone()
        upper_action = (previous_residual + requested_delta).clamp(
            -self.upper_residual_action_limit,
            self.upper_residual_action_limit,
        )
        self.upper_residual_action = upper_action
        self.latest_upper_residual_delta = upper_action - previous_residual
        # ``self.actions`` is the physical target residual used by the legacy
        # reward/history telemetry; the PPO action itself is requested_delta.
        self.actions = torch.cat((lower_action, upper_action), dim=-1)
        target = self.default.unsqueeze(0) + ACTION_SCALE * self.actions
        t = self.episode_step.to(dtype=torch.float32) * CONTROL_DT
        blend = (t / 0.5).clamp(0.0, 1.0)
        blend = blend * blend * (3.0 - 2.0 * blend)
        upper_reference = self.reset_upper_q.unsqueeze(0) + blend.unsqueeze(-1) * (self.nominal_upper_q - self.reset_upper_q).unsqueeze(0)
        target[:, 15:] = upper_reference + ACTION_SCALE * upper_action
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        self.processed_actions = target[:, self.to_isaac]
        ramp = ((t - 0.5) / 0.5).clamp(0.0, 1.0)
        self.actual_command[:, 0] = 0.3 * ramp
        self.actual_command[:, 1:] = 0.0
        self.episode_step += 1

    def _get_observations(self):
        result = self._s1r_observations(commit_history=True)
        # Preserve the conventional Isaac Lab return while retaining all
        # branch observations for the upper-only FALCON adapter.
        self.latest_s1r_obs = {name: value.detach().clone() for name, value in result.items()}
        self.latest_s1u_obs = {name: value.detach().clone() for name, value in result.items()}
        self.previous_action = self.actions.clone()
        return {"policy": result["lower"], "critic": result["critic"]}

    def _upper_reward_terms_s1u(self, q, dq, torque, force_norm, terminated):
        box_twist = self._box_twist_B()
        error = box_twist - self.actual_command
        _box_rel, left_rel, right_rel = self._relative_object_state()
        left_target = torch.tensor([-0.786, 0.170, 0.432], device=self.device).expand(self.num_envs, -1)
        right_target = torch.tensor([-0.786, -0.170, 0.432], device=self.device).expand(self.num_envs, -1)
        left_distance = torch.linalg.vector_norm(left_rel - left_target, dim=-1)
        right_distance = torch.linalg.vector_norm(right_rel - right_target, dim=-1)
        left_reach = torch.exp(-left_distance.square() / 0.06**2)
        right_reach = torch.exp(-right_distance.square() / 0.06**2)
        harmonic = 2.0 * left_reach * right_reach / (left_reach + right_reach + 1.0e-6)
        _palm_normals, palm_dot, palm_angle = self._palm_orientation()
        palm_alignment = torch.exp(-(palm_angle / self.PALM_NORMAL_SIGMA_RAD).square()).mean(dim=-1)
        left_contact = force_norm[:, self.box_left_contact_id] > CONTACT_THRESHOLD_N
        right_contact = force_norm[:, self.box_right_contact_id] > CONTACT_THRESHOLD_N
        both_contact = left_contact & right_contact
        upper_q = q[:, 15:]
        upper_dq = dq[:, 15:]
        upper_tau = torque[:, 15:]
        joint_limits = self._lower_limits(upper_q, self.q_lower[15:], self.q_upper[15:])
        action_delta = self.actions[:, 15:] - self.previous_action[:, 15:]
        terms = {
            # Exact peak: exp(-((vx_B - 0.3)/0.10)^2), with actual_command
            # providing 0 during hold/ramp and 0.3 from t >= 1.0 s.
            "box_vx_tracking": torch.exp(-(error[:, 0] / 0.10).square()),
            "box_vy_tracking": torch.exp(-(error[:, 1] / 0.08).square()),
            "box_wz_tracking": torch.exp(-(error[:, 2] / 0.12).square()),
            "bilateral_reach_hmean": harmonic,
            "bilateral_contact_weak": both_contact.float(),
            "palm_normal_alignment": palm_alignment,
            "q_nominal_deviation": -((upper_q - self.nominal_upper_q) / 0.05).square().mean(dim=-1),
            "upper_action_rate": action_delta.square().mean(dim=-1),
            "upper_joint_velocity": upper_dq.square().mean(dim=-1),
            "upper_torque_ratio": (upper_tau.abs() / self.effort[15:]).square().mean(dim=-1),
            "upper_joint_limit": joint_limits,
            "illegal_or_fall_terminal": terminated.float(),
        }
        auxiliary = {
            "box_twist": box_twist,
            "box_error": error,
            "left_contact": left_contact,
            "right_contact": right_contact,
            "both_contact": both_contact,
            "left_reach": left_reach,
            "right_reach": right_reach,
            "left_distance": left_distance,
            "right_distance": right_distance,
            "upper_action_delta_norm": torch.linalg.vector_norm(action_delta, dim=-1),
            "palm_normal_dot": palm_dot,
            "palm_angle_rad": palm_angle,
            "palm_angle_max_rad": palm_angle.amax(dim=-1),
            "palm_alignment": palm_alignment,
        }
        return terms, auxiliary

    def _capture_pre_reset_visuals(self):
        if not self.capture_video_frames or not hasattr(self, "camera"):
            return
        self.sim.render()
        center = (self.robot.data.root_pos_w[0, :3] + self.box.data.root_pos_w[0, :3]) * 0.5

        def capture(offset):
            eye = center + torch.tensor(offset, device=self.device)
            target = center + torch.tensor([0.0, 0.0, 0.55], device=self.device)
            self.camera.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0))
            self.camera.update(CONTROL_DT)
            return self.camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8).copy()

        # Captured in _get_rewards before DirectRLEnv auto-reset, so terminal
        # videos and stills never silently show the next episode's reset pose.
        self.pre_reset_rgb = capture([2.8, 2.8, 1.7])
        self.pre_reset_side_rgb = capture([3.2, 0.0, 1.5])
        self.pre_reset_front_rgb = capture([0.0, -3.2, 1.45])

    def _get_rewards(self):
        force = self._contact_forces()
        force_norm = torch.linalg.vector_norm(force, dim=-1)
        illegal_force = force_norm[:, self.illegal_ids].amax(dim=-1) if len(self.illegal_ids) else torch.zeros(self.num_envs, device=self.device)
        illegal = illegal_force > ILLEGAL_TERMINATION_FORCE_N
        _normals, _dots, palm_angle = self._palm_orientation()
        posture_violation = (self.episode_step.to(torch.float32) * CONTROL_DT >= PALM_HARD_GATE_TIME_S) & (palm_angle.amax(dim=-1) > self.PALM_NORMAL_HARD_LIMIT_RAD)
        terminated = getattr(self, "reset_terminated", torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)).bool() | illegal | posture_violation
        truncated = getattr(self, "reset_time_outs", torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)).bool()
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        torque = self.robot.data.applied_torque[:, self.to_official]
        feet, foot_vel, _foot_pos, _foot_quat = self._feet_state()
        terms, aux = self._upper_reward_terms_s1u(q, dq, torque, force_norm, terminated)
        upper_reward = self._weighted_reward(terms, self.UPPER_SCALES)
        self.latest_upper_reward = upper_reward
        self.latest_rewards_dict = {UPPER_KEY: upper_reward}
        self.latest_reward_terms = {UPPER_KEY: terms}

        _box_pos, box_quat = self._box_pose()
        force_b = s1r.s1.quat_rotate_inverse(
            box_quat[:, None, :].expand(-1, force.shape[1], -1).reshape(-1, 4), force.reshape(-1, 3)
        ).reshape_as(force)
        hand_normal_force = force_b[:, [self.box_left_contact_id, self.box_right_contact_id], 0].abs()
        hand_velocity = self.robot.data.body_lin_vel_w[:, [self.left_hand, self.right_hand]] - self.box.data.root_lin_vel_w[:, None, :]
        hand_velocity_b = s1r.s1.quat_rotate_inverse(
            box_quat[:, None, :].expand(-1, 2, -1).reshape(-1, 4), hand_velocity.reshape(-1, 3)
        ).reshape_as(hand_velocity)
        roll, pitch = s1r.quat_roll_pitch(self.robot.data.root_quat_w)
        telemetry = {
            "time_s": self.episode_step.float() * CONTROL_DT,
            "target_box_vx": self.actual_command[:, 0],
            "box_vx": aux["box_twist"][:, 0],
            "box_vy": aux["box_twist"][:, 1],
            "box_wz": aux["box_twist"][:, 2],
            "base_vx": self.robot.data.root_lin_vel_b[:, 0],
            "root_height": self.robot.data.root_pos_w[:, 2],
            "root_roll": roll,
            "root_pitch": pitch,
            "feet_contact_ratio": feet.float().mean(dim=-1),
            "feet_slip": (foot_vel * feet.float()).mean(dim=-1),
            "left_contact": aux["left_contact"].float(),
            "right_contact": aux["right_contact"].float(),
            "both_contact": aux["both_contact"].float(),
            "left_normal_force": hand_normal_force[:, 0],
            "right_normal_force": hand_normal_force[:, 1],
            "maximum_hand_normal_force": hand_normal_force.amax(dim=-1),
            "left_hand_box_normal_velocity": hand_velocity_b[:, 0, 0],
            "right_hand_box_normal_velocity": hand_velocity_b[:, 1, 0],
            "lower_action_norm": torch.linalg.vector_norm(self.actions[:, :15], dim=-1),
            "upper_action_norm": torch.linalg.vector_norm(self.actions[:, 15:], dim=-1),
            "upper_action_delta_norm": torch.linalg.vector_norm(self.latest_upper_residual_delta, dim=-1),
            "upper_action_rate": terms["upper_action_rate"],
            "palm_normal_dot_min": aux["palm_normal_dot"].amin(dim=-1),
            "palm_angle_max_rad": aux["palm_angle_max_rad"],
            "palm_angle_max_deg": torch.rad2deg(aux["palm_angle_max_rad"]),
            "palm_alignment": aux["palm_alignment"],
            "palm_violation": posture_violation.float(),
            "upper_joint_velocity": terms["upper_joint_velocity"],
            "upper_torque_ratio": (torque[:, 15:].abs() / self.effort[15:]).amax(dim=-1),
            "illegal_force": illegal_force,
            "illegal": illegal.float(),
            "terminated": terminated.float(),
            "truncated": truncated.float(),
            "upper_reward": upper_reward,
        }
        telemetry.update({"upper_term_" + name: value for name, value in terms.items()})
        self.pre_reset_telemetry = {name: value.detach().clone() for name, value in telemetry.items()}
        self.latest_metrics = {
            "box_twist": aux["box_twist"],
            "box_vx_error": aux["box_error"][:, 0],
            "box_vy": aux["box_twist"][:, 1],
            "box_wz": aux["box_twist"][:, 2],
            "left_contact": aux["left_contact"],
            "right_contact": aux["right_contact"],
            "both_contact": aux["both_contact"],
            "illegal_force": illegal_force,
        }
        self.terminal_critic_obs = self._s1r_observations(commit_history=False)["critic"].detach().clone()
        self._capture_pre_reset_visuals()
        self.previous_joint_vel = self.robot.data.joint_vel.clone()
        # DirectRLEnv requires a scalar return, but the S1U PPO adapter only
        # consumes latest_upper_reward above.  Returning zeros catches any
        # accidental reintroduction of a shared scalar reward path.
        return torch.zeros_like(upper_reward)


def reward_contract() -> dict:
    velocity_values = [0.00, 0.15, 0.30, 0.45, 0.60]
    reward_values = []
    for vx in velocity_values:
        raw = math.exp(-((vx - 0.30) / 0.10) ** 2)
        reward_values.append({
            "box_vx_B": vx,
            "raw_box_vx_tracking": raw,
            "weighted_per_control_step": S1UPushEnv.UPPER_SCALES["box_vx_tracking"] * raw * CONTROL_DT,
        })
    at = {item["box_vx_B"]: item["raw_box_vx_tracking"] for item in reward_values}
    peak = at[0.30] > at[0.15] and at[0.30] > at[0.45] and at[0.30] > at[0.60]
    return {
        "status": "PASS" if peak else "FAIL",
        "REWARD_IMPLEMENTATION_STATUS": "PASS" if peak else "FAIL",
        "box_twist_frame": "box body frame",
        "desired_box_twist_B": [0.3, 0.0, 0.0],
        "box_vx_formula": "exp(-((box_vx_B - target_box_vx_B)/0.10)^2)",
        "box_vy_formula": "exp(-((box_vy_B - target_box_vy_B)/0.08)^2)",
        "box_wz_formula": "exp(-((box_wz_B - target_box_wz_B)/0.12)^2)",
        "scale": S1UPushEnv.UPPER_SCALES["box_vx_tracking"],
        "normalization": "none",
        "clipping": "tracking exponentials naturally in (0,1]; penalties and final reward are unclipped",
        "target_peak_strictly_exceeds_0p15_0p45_0p60": peak,
        "actual_box_vx_test": reward_values,
        "progress_style_reward": False,
        "larger_vx_secretly_rewarded": False,
    }


def resolved_contract(algo: S1UUpperPPO) -> dict:
    return {
        "schema": "PUSH_FALCON_S1U_V1",
        "physical_scene": {
            "robot": "real Isaac Lab G1 29-DoF",
            "box_mass_kg": BOX_MASS,
            "box_dimensions_m": BOX_DIMS,
            "box_friction": BOX_FRICTION,
            "target_box_twist_B": [0.3, 0.0, 0.0],
            "rear_bimanual_near_precontact_reset": "reused unchanged from physically smoke-validated S1R rear template",
            "box_dynamic": True,
            "box_attachment": False,
            "synthetic_hand_force": False,
        },
        "timeline": {
            "0_to_0p5_s": {"lower_command": [0.0, 0.0, 0.0], "box_target": [0.0, 0.0, 0.0]},
            "0p5_to_1p0_s": "linear smooth ramp lower command and desired box vx 0 -> 0.3",
            "after_1p0_s": {"lower_command": [0.3, 0.0, 0.0], "box_target": [0.3, 0.0, 0.0]},
        },
        "action_semantics": {
            "lower_actor_output": "15-D official FALCON joint action",
            "upper_actor_output": "14-D bounded residual increment; env integrates into bounded absolute residual",
            "whole_body_action": "concat(lower, upper) -> 29-D",
            "joint_target": "lower: default + 0.25*action; upper: smooth(reset_q, q_push_nominal) + 0.25*bounded_integrated_residual, then joint-limit clamp and official-to-IsaacLab mapping",
            "new_residual_controller": True,
            "upper_residual_increment_is_squashed_before_ppo_storage": True,
            "upper_residual_absolute_limit": list(S1UPushEnv.UPPER_RESIDUAL_ACTION_LIMIT),
            "upper_residual_increment_limit": list(S1UPushEnv.UPPER_RESIDUAL_DELTA_ACTION_LIMIT),
        },
        "lower": {
            "actor": "verified official recovered FALCON lower",
            "observation_dim": LOWER_OBS_DIM,
            "object_observation": False,
            "frozen": True,
            "reward": False,
            "critic": False,
            "gae": False,
            "ppo_loss": False,
            "optimizer": False,
            "running_statistics_update": False,
        },
        "upper": {
            "actor": "verified official recovered FALCON upper + exactly 12 zero-initialized first-layer columns",
            "observation_dim": UPPER_OBS_DIM,
            "object_observation": ["desired_box_twist_B(3)", "actual_box_twist_B(3)", "left_EE_rel_box(3)", "right_EE_rel_box(3)"],
            "critic": {"private": True, "privileged_inputs": ["exact_box_twist", "hand_contact_and_force", "box_pose", "root_state"]},
            "reward_scales": S1UPushEnv.UPPER_SCALES,
            "nominal_posture": "CP2A10_CP2A9_TARGET absolute upper target; actor output is bounded residual around it",
            "upper_residual_action_limit": list(S1UPushEnv.UPPER_RESIDUAL_ACTION_LIMIT),
            "upper_residual_delta_action_limit": list(S1UPushEnv.UPPER_RESIDUAL_DELTA_ACTION_LIMIT),
            "upper_residual_target_limit_rad": [float(ACTION_SCALE * value) for value in S1UPushEnv.UPPER_RESIDUAL_ACTION_LIMIT],
            "palm_normal_local": S1UPushEnv.PALM_NORMAL_LOCAL,
            "palm_normal_soft_limit_deg": 12.0,
            "palm_normal_hard_limit_deg": 30.0,
            "palm_hard_gate_time_s": PALM_HARD_GATE_TIME_S,
            "palm_normal_source": "CP2B calibrated fakehand broad palmar surface",
        },
        "ppo": algo.contract_snapshot(),
        "initialization": algo.provenance,
        "initialization_regression": algo.initialization_regression,
        "episode_semantics": {
            "terminated_fall_or_illegal": "terminal; no bootstrap",
            "truncated_time_limit": "gamma * V(captured pre-reset terminal critic observation)",
            "physical_evaluation_metrics": "captured pre-reset state only; active mask removes all post-reset data",
        },
    }


def reward_contract_detail() -> dict:
    return {
        "receiver": "upper actor return only",
        "per_control_step_dt": CONTROL_DT,
        "terms": {
            "box_vx_tracking": {"formula": "exp(-((box_vx_B - desired_vx_B)/0.10)^2)", "scale": 3.0, "normalization": "none", "clipping": "natural (0,1]"},
            "box_vy_tracking": {"formula": "exp(-((box_vy_B - desired_vy_B)/0.08)^2)", "scale": 0.25, "normalization": "none", "clipping": "natural (0,1]"},
            "box_wz_tracking": {"formula": "exp(-((box_wz_B - desired_wz_B)/0.12)^2)", "scale": 0.25, "normalization": "none", "clipping": "natural (0,1]"},
            "bilateral_reach_hmean": {"formula": "2*rL*rR/(rL+rR+1e-6), r=exp(-distance_to_rear_face_nominal_region^2/0.06^2)", "scale": 0.04, "normalization": "none", "clipping": "natural [0,1]"},
            "bilateral_contact_weak": {"formula": "1[left_hand_contact AND right_hand_contact]", "scale": 0.01, "normalization": "none", "clipping": "boolean"},
            "palm_normal_alignment": {"formula": "mean(exp(-(angle(palm_normal, box_rear_normal)/12deg)^2))", "scale": 0.25, "normalization": "mean over two palms", "clipping": "natural (0,1]"},
            "q_nominal_deviation": {"formula": "-mean(((q_upper-q_push_nominal)/0.05rad)^2)", "scale": -0.10, "normalization": "mean over 14 upper joints", "clipping": "none"},
            "upper_action_rate": {"formula": "mean((a_upper_t-a_upper_tminus1)^2)", "scale": -0.15, "normalization": "mean over 14 upper actions", "clipping": "none"},
            "upper_joint_velocity": {"formula": "mean(dq_upper^2)", "scale": -0.002, "normalization": "mean over 14 upper joints", "clipping": "none"},
            "upper_torque_ratio": {"formula": "mean((abs(tau_upper)/effort_limit_upper)^2)", "scale": -0.01, "normalization": "mean over 14 upper joints", "clipping": "none"},
            "upper_joint_limit": {"formula": "sum distance outside upper joint limits", "scale": -5.0, "normalization": "none", "clipping": "none"},
            "illegal_or_fall_terminal": {"formula": "1[fall OR non-hand box contact]", "scale": -25.0, "normalization": "none", "clipping": "boolean"},
        },
        "lower_return": "not constructed; lower has no object/task reward",
        "shared_scalar_reward_enters_ppo": False,
        "total_formula": "control_dt * sum(scale_i * term_i)",
    }


def make_env_and_algo():
    cfg = S1UEnvCfg()
    cfg.scene.num_envs = ARGS.num_envs
    cfg.seed = ARGS.seed
    env = S1UPushEnv(cfg)
    env.reset(seed=ARGS.seed)
    s1r.s1.assert_scene_contract(env)
    adapter = S1UTaskAdapter(env)
    config = make_s1u_ppo_config(
        actor_lr=ARGS.actor_lr,
        critic_lr=ARGS.critic_lr,
        rollout_steps=ARGS.rollout_steps,
        epochs=ARGS.epochs,
        minibatches=ARGS.minibatches,
    )
    algo = S1UUpperPPO(adapter, config, ARGS.run_root / "tensorboard", LOWER_RECOVERED, UPPER_RECOVERED, env.device)
    peak = reward_contract()
    write_json(ARGS.run_root / "s1u_reward_contract.json", {**reward_contract_detail(), "box_vx_peak_test": peak})
    write_json(ARGS.run_root / "s1u_resolved_contract.json", resolved_contract(algo))
    write_json(ARGS.run_root / "s1u_upper_init_regression.json", algo.initialization_regression)
    if peak["status"] != "PASS":
        raise RuntimeError("S1U_REWARD_IMPLEMENTATION_STATUS_FAIL")
    if algo.initialization_regression["status"] != "PASS":
        raise RuntimeError("S1U_UPPER_INIT_REGRESSION_FAIL")
    return env, adapter, algo


def termination_semantic_probe(algo: S1UUpperPPO, adapter: S1UTaskAdapter):
    result = {}
    obs = adapter.reset_all()
    n = adapter.num_envs
    terminal_obs = obs["critic_obs"].detach().clone()
    base = {UPPER_KEY: torch.full((n,), 0.123, device=algo.device)}
    for kind in ("terminated", "truncated"):
        algo.storage.clear()
        with torch.no_grad():
            algo._multi_actor_critic_rollout_step(obs)
            value = algo.critics[UPPER_KEY].evaluate(terminal_obs).detach()
            dones = torch.ones(n, dtype=torch.bool, device=algo.device)
            infos = {
                "terminal_critic_obs": terminal_obs,
                "terminated": torch.ones(n, dtype=torch.bool, device=algo.device) if kind == "terminated" else torch.zeros(n, dtype=torch.bool, device=algo.device),
                "time_outs": torch.ones(n, dtype=torch.bool, device=algo.device) if kind == "truncated" else torch.zeros(n, dtype=torch.bool, device=algo.device),
            }
            algo._process_env_step(base, dones, infos)
        actual = algo.storage.query_key("rewards_" + UPPER_KEY)[0]
        expected = base[UPPER_KEY].view(-1, 1) + (algo.gamma * value if kind == "truncated" else 0.0)
        error = float((actual - expected).abs().max())
        result[kind] = {"max_abs_error": error, "pass": error <= 1.0e-6}
    algo.storage.clear()
    return {
        "status": "PASS" if all(entry["pass"] for entry in result.values()) else "FAIL",
        "fall_condition": "root height < 0.55 OR projected gravity z > -0.75; non-hand box contact force > 5 N is illegal terminal",
        "terminal_bootstrap": False,
        "truncated_bootstrap": "gamma*V(captured pre-reset terminal critic observation)",
        "post_reset_metric_pollution": False,
        **result,
    }


def run_contract(algo: S1UUpperPPO, adapter: S1UTaskAdapter):
    gradient = algo.synthetic_gradient_contract_test()
    termination = termination_semantic_probe(algo, adapter)
    obs = adapter.reset_all()
    with torch.no_grad():
        upper = algo.deterministic_upper_actions(obs)
        _next, rewards, _dones, infos = adapter.step({"actions": upper})
    physical_channel = {
        "upper_reward_mean": float(rewards[UPPER_KEY].mean()),
        "lower_action_shape": list(infos["frozen_lower_action"].shape),
        "upper_reward_only": list(rewards) == [UPPER_KEY],
        "pass": list(rewards) == [UPPER_KEY] and infos["frozen_lower_action"].shape[-1] == 15,
    }
    result = {
        **algo.contract_snapshot(),
        "initialization_regression": algo.initialization_regression,
        "gradient_routing": gradient,
        "termination_semantics": termination,
        "physical_reward_channel": physical_channel,
    }
    result["status"] = "PASS" if (
        result["status"] == "PASS"
        and algo.initialization_regression["status"] == "PASS"
        and gradient["status"] == "PASS"
        and termination["status"] == "PASS"
        and physical_channel["pass"]
    ) else "FAIL"
    write_json(ARGS.run_root / "s1u_smoke_B_gradient_contract.json", result)
    write_json(ARGS.run_root / "s1u_termination_audit.json", termination)
    return result


def video_writer(output: Path):
    import cv2
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), 1.0 / CONTROL_DT, (640, 480))
    if not writer.isOpened():
        raise RuntimeError("S1U_VIDEO_WRITER_OPEN_FAILED")
    return cv2, writer


def annotate_frame(cv2, rgb, telemetry, label: str, step: int):
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    value = lambda name: tensor_scalar(telemetry[name])
    lines = [
        f"PUSH-FALCON S1U | {label} | t={value('time_s'):.2f}s",
        f"target box vx={value('target_box_vx'):+.3f} | box vx={value('box_vx'):+.3f} vy={value('box_vy'):+.3f} wz={value('box_wz'):+.3f}",
        f"base vx={value('base_vx'):+.3f} | root h={value('root_height'):.3f} | L/R contact={int(value('left_contact'))}/{int(value('right_contact'))}",
        f"fall={int(value('terminated') > 0.5)} illegal={int(value('illegal') > 0.5)} timeout={int(value('truncated') > 0.5)}",
    ]
    for index, line in enumerate(lines):
        cv2.putText(image, line, (12, 25 + 25 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.48 if index else 0.56, (235, 245, 245), 2 if index == 0 else 1)
    return image


def save_pre_reset_stills(cv2, env: S1UPushEnv, video: Path):
    base = video.with_suffix("")
    if env.pre_reset_side_rgb is not None:
        cv2.imwrite(str(base.with_name(base.name + "_side.png")), cv2.cvtColor(env.pre_reset_side_rgb, cv2.COLOR_RGB2BGR))
    if env.pre_reset_front_rgb is not None:
        cv2.imwrite(str(base.with_name(base.name + "_front.png")), cv2.cvtColor(env.pre_reset_front_rgb, cv2.COLOR_RGB2BGR))


def prepush_motion_summary(csv_path: Path) -> dict:
    rows = []
    if csv_path.is_file():
        with csv_path.open() as stream:
            for row in csv.DictReader(stream):
                try:
                    if float(row.get("time_s", 999.0)) < 0.5:
                        rows.append(row)
                except (TypeError, ValueError):
                    continue

    def maximum(name: str):
        values = []
        for row in rows:
            try:
                values.append(float(row[name]))
            except (KeyError, TypeError, ValueError):
                pass
        return max(values) if values else 0.0

    all_rows = []
    if csv_path.is_file():
        with csv_path.open() as stream:
            all_rows = list(csv.DictReader(stream))

    def any_value(name: str, predicate):
        for row in all_rows:
            try:
                if predicate(float(row.get(name, 0.0))):
                    return True
            except (KeyError, TypeError, ValueError):
                pass
        return False

    return {
        "prepush_samples": len(rows),
        "prepush_fall_or_terminal": any_value("terminated", lambda value: value > 0.5),
        "prepush_illegal": any_value("illegal", lambda value: value > 0.5),
        "post_transition_palm_violation": any_value("palm_violation", lambda value: value > 0.5),
        "post_transition_palm_angle_max_deg": max((float(row.get("palm_angle_max_deg", 0.0)) for row in all_rows if float(row.get("time_s", 0.0)) >= PALM_HARD_GATE_TIME_S), default=0.0),
        "prepush_upper_action_norm_max": maximum("upper_action_norm"),
        "prepush_upper_action_delta_norm_max": maximum("upper_action_delta_norm"),
        "prepush_upper_action_rate_max": maximum("upper_action_rate"),
    }


def deterministic_rollout(env: S1UPushEnv, adapter: S1UTaskAdapter, algo: S1UUpperPPO, steps: int, label: str, video: Path | None = None, csv_path: Path | None = None):
    obs = adapter.reset_all()
    active = torch.ones(adapter.num_envs, dtype=torch.bool, device=env.device)
    time_to_fall = torch.full((adapter.num_envs,), float("nan"), device=env.device)
    time_to_illegal = torch.full((adapter.num_envs,), float("nan"), device=env.device)
    time_to_end = torch.full((adapter.num_envs,), float("nan"), device=env.device)
    push_count = torch.zeros((), device=env.device)
    push_sum: dict[str, torch.Tensor] = {}
    terminal_before_push = torch.zeros((), device=env.device)
    rows: list[dict] = []
    cv2 = writer = None
    if video is not None:
        cv2, writer = video_writer(video)
        env.capture_video_frames = True
        env.pre_reset_rgb = env.pre_reset_side_rgb = env.pre_reset_front_rgb = None
    try:
        with torch.no_grad():
            for _step in range(steps):
                upper = algo.deterministic_upper_actions(obs)
                obs, _rewards, dones, infos = adapter.step({"actions": upper})
                telemetry = infos["pre_reset_telemetry"]
                pre_active = active.clone()
                time_s = telemetry["time_s"]
                illegal = telemetry["illegal"].bool()
                terminated = infos["terminated"].bool()
                ended = dones.bool() & pre_active
                fall = terminated & ~illegal & pre_active
                illegal_end = illegal & pre_active
                time_to_end[ended] = time_s[ended]
                time_to_fall[fall] = time_s[fall]
                time_to_illegal[illegal_end] = time_s[illegal_end]
                terminal_before_push += ((ended & (time_s < 1.0)).float()).sum()
                push_mask = pre_active & (time_s >= 1.0)
                push_count += push_mask.float().sum()
                for name in ("box_vx", "box_vy", "box_wz", "base_vx", "both_contact", "upper_action_rate", "maximum_hand_normal_force"):
                    value = telemetry[name].float()
                    if name == "maximum_hand_normal_force":
                        push_sum[name] = torch.maximum(push_sum.get(name, torch.zeros((), device=env.device)), value[push_mask].amax() if bool(push_mask.any()) else torch.zeros((), device=env.device))
                    elif name == "box_vx":
                        push_sum["box_vx_sum"] = push_sum.get("box_vx_sum", torch.zeros((), device=env.device)) + value[push_mask].sum()
                        push_sum["box_vx_sqerr"] = push_sum.get("box_vx_sqerr", torch.zeros((), device=env.device)) + (value[push_mask] - 0.3).square().sum()
                    else:
                        push_sum[name] = push_sum.get(name, torch.zeros((), device=env.device)) + value[push_mask].sum()
                if csv_path is not None:
                    for index in torch.where(pre_active)[0].detach().cpu().tolist():
                        row = {"env_id": index, "label": label, "step": _step}
                        for name, value in telemetry.items():
                            if isinstance(value, torch.Tensor) and value.ndim >= 1 and value.shape[0] == adapter.num_envs:
                                row[name] = tensor_scalar(value, index)
                        rows.append(row)
                if writer is not None:
                    if env.pre_reset_rgb is None:
                        raise RuntimeError("S1U_PRE_RESET_VIDEO_FRAME_MISSING")
                    writer.write(annotate_frame(cv2, env.pre_reset_rgb, telemetry, label, _step))
                active &= ~ended
                if not bool(active.any()):
                    break
    finally:
        env.capture_video_frames = False
        if writer is not None:
            writer.release()
            save_pre_reset_stills(cv2, env, video)
    if rows and csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="") as stream:
            writer_csv = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer_csv.writeheader()
            writer_csv.writerows(rows)
    n_push = float(push_count)
    safe_div = max(n_push, 1.0)
    finite_fall = torch.isfinite(time_to_fall)
    finite_illegal = torch.isfinite(time_to_illegal)
    finite_end = torch.isfinite(time_to_end)
    lower_integrity = algo.lower_integrity()
    result = {
        "status": "PASS",
        "label": label,
        "num_envs": adapter.num_envs,
        "steps_executed": int(len(rows) / max(adapter.num_envs, 1)) if adapter.num_envs else 0,
        "time_to_fall_s": float(torch.nanmean(time_to_fall)) if bool(finite_fall.any()) else None,
        "time_to_illegal_s": float(torch.nanmean(time_to_illegal)) if bool(finite_illegal.any()) else None,
        "box_vx_mean_during_push_ge_1s": float(push_sum.get("box_vx_sum", torch.zeros((), device=env.device)) / safe_div) if n_push else None,
        "box_vx_RMSE_to_0p3_during_push_ge_1s": float(torch.sqrt(push_sum.get("box_vx_sqerr", torch.zeros((), device=env.device)) / safe_div)) if n_push else None,
        "box_vy_mean": float(push_sum.get("box_vy", torch.zeros((), device=env.device)) / safe_div) if n_push else None,
        "box_wz_mean": float(push_sum.get("box_wz", torch.zeros((), device=env.device)) / safe_div) if n_push else None,
        "base_vx_mean": float(push_sum.get("base_vx", torch.zeros((), device=env.device)) / safe_div) if n_push else None,
        "both_hand_contact_ratio": float(push_sum.get("both_contact", torch.zeros((), device=env.device)) / safe_div) if n_push else None,
        "upper_action_rate": float(push_sum.get("upper_action_rate", torch.zeros((), device=env.device)) / safe_div) if n_push else None,
        "maximum_hand_normal_force": float(push_sum.get("maximum_hand_normal_force", torch.zeros((), device=env.device))) if n_push else None,
        "lower_parameter_drift": lower_integrity["relative_parameter_l2_delta"],
        # Selection-only physical facts; none are training reward.
        "physical_selection": {
            "fall_rate": float(finite_fall.float().mean()),
            "illegal_rate": float(finite_illegal.float().mean()),
            "survival_time_mean_s": float(torch.where(finite_end, time_to_end, torch.full_like(time_to_end, steps * CONTROL_DT)).mean()),
            "terminal_before_push_count": int(terminal_before_push),
            "push_frame_count": int(push_count),
        },
        "metrics_use_pre_reset_state_only": True,
        "timeseries_csv": str(csv_path.resolve()) if csv_path is not None and csv_path.is_file() else None,
        "video": str(video.resolve()) if video is not None and video.is_file() else None,
    }
    return result


def smoke_A(env, adapter, algo):
    output = ARGS.run_root / "s1u_smoke_A_official.mp4"
    csv_path = ARGS.run_root / "s1u_smoke_A_timeseries.csv"
    trace = deterministic_rollout(env, adapter, algo, max(ARGS.steps, 200), "official-frozen-lower-upper-init", output, csv_path)
    motion = prepush_motion_summary(csv_path)
    automated = not motion["prepush_fall_or_terminal"] and not motion["prepush_illegal"] and not motion["post_transition_palm_violation"] and motion["prepush_upper_action_norm_max"] <= SMOKE_PREPUSH_ACTION_NORM_LIMIT and motion["prepush_upper_action_delta_norm_max"] <= SMOKE_PREPUSH_ACTION_DELTA_NORM_LIMIT
    result = {
        "automated_status": "PASS" if automated else "FAIL",
        "status": "PENDING_VISUAL_REVIEW" if automated else "FAIL",
        "timeline": "0-0.5 hold; 0.5-1.0 ramp; 1.0-4.0 push",
        "video": str(output.resolve()),
        "rollout": trace,
        "prepush_motion": motion,
        "fixed_motion_limits": {"upper_action_norm": SMOKE_PREPUSH_ACTION_NORM_LIMIT, "upper_action_delta_norm": SMOKE_PREPUSH_ACTION_DELTA_NORM_LIMIT},
        "requires_actual_video_review": True,
    }
    write_json(ARGS.run_root / "s1u_smoke_A.json", result)
    return result


def smoke_C(env, adapter, algo):
    smoke_a = read_json(ARGS.run_root / "s1u_smoke_A.json", {})
    smoke_b = read_json(ARGS.run_root / "s1u_smoke_B_gradient_contract.json", {})
    if smoke_a.get("automated_status") != "PASS" or smoke_b.get("status") != "PASS":
        raise RuntimeError("S1U_SMOKE_C_PREREQUISITE_NOT_PASS")
    before_upper = torch.cat([parameter.detach().flatten().cpu() for parameter in algo.actors[UPPER_KEY].parameters()])
    lower_before = algo.lower_integrity()
    obs = adapter.reset_all()
    metric_path = ARGS.run_root / "s1u_smoke_C_training_metrics.csv"
    losses = []
    finite = True
    for update in range(1, ARGS.updates + 1):
        obs, loss = algo.train_one_iteration(obs)
        finite &= all(math.isfinite(float(value)) for value in loss.values())
        finite &= all(bool(torch.isfinite(parameter).all()) for module in (algo.actors[UPPER_KEY], algo.critics[UPPER_KEY]) for parameter in module.parameters())
        row = {"update": update, **loss, **algo.last_rollout_summary, "lower_parameter_drift": algo.lower_integrity()["relative_parameter_l2_delta"]}
        csv_append(metric_path, row)
        losses.append(row)
    upper_after = torch.cat([parameter.detach().flatten().cpu() for parameter in algo.actors[UPPER_KEY].parameters()])
    upper_change = float(torch.linalg.vector_norm(upper_after - before_upper))
    lower_after = algo.lower_integrity()
    checkpoint = ARGS.run_root / "checkpoints" / f"s1u_after_{ARGS.updates}_updates.pt"
    algo.save_checkpoint(checkpoint, {"kind": "smoke_C_after_10_upper_updates", "last_loss": losses[-1] if losses else {}})
    probe_obs = adapter.reset_all()
    with torch.no_grad():
        reference = algo.deterministic_upper_actions(probe_obs).detach().clone()
    algo.load_s1u_checkpoint(checkpoint, load_optimizer=False)
    with torch.no_grad():
        restored = algo.deterministic_upper_actions(probe_obs).detach().clone()
    checkpoint_ok = bool(torch.equal(reference, restored))
    output = ARGS.run_root / f"s1u_smoke_C_after{ARGS.updates}.mp4"
    csv_path = ARGS.run_root / f"s1u_smoke_C_after{ARGS.updates}_timeseries.csv"
    trace = deterministic_rollout(env, adapter, algo, max(ARGS.steps, 200), f"after-{ARGS.updates}-upper-updates", output, csv_path)
    motion = prepush_motion_summary(csv_path)
    automated = (
        finite
        and upper_change > 0.0
        and lower_before["parameters_exactly_equal"]
        and lower_after["parameters_exactly_equal"]
        and lower_after["relative_parameter_l2_delta"] == 0.0
        and checkpoint_ok
        and not motion["prepush_fall_or_terminal"]
        and not motion["prepush_illegal"]
        and not motion["post_transition_palm_violation"]
        and motion["prepush_upper_action_norm_max"] <= SMOKE_PREPUSH_ACTION_NORM_LIMIT
        and motion["prepush_upper_action_delta_norm_max"] <= SMOKE_PREPUSH_ACTION_DELTA_NORM_LIMIT
    )
    result = {
        "automated_status": "PASS" if automated else "FAIL",
        "status": "PENDING_VISUAL_REVIEW" if automated else "FAIL",
        "updates": ARGS.updates,
        "NaN": 0 if finite else 1,
        "finite_losses": finite,
        "upper_actor_parameter_l2_change": upper_change,
        "lower_integrity_before": lower_before,
        "lower_integrity_after": lower_after,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_save_load": checkpoint_ok,
        "video": str(output.resolve()),
        "rollout": trace,
        "prepush_motion": motion,
        "fixed_motion_limits": {"upper_action_norm": SMOKE_PREPUSH_ACTION_NORM_LIMIT, "upper_action_delta_norm": SMOKE_PREPUSH_ACTION_DELTA_NORM_LIMIT},
        "requires_actual_video_review": True,
    }
    write_json(ARGS.run_root / "s1u_smoke_C.json", result)
    return result


def finalize_smoke():
    smoke_a = read_json(ARGS.run_root / "s1u_smoke_A.json", {})
    smoke_b = read_json(ARGS.run_root / "s1u_smoke_B_gradient_contract.json", {})
    smoke_c = read_json(ARGS.run_root / "s1u_smoke_C.json", {})
    if ARGS.visual_review is None:
        raise RuntimeError("S1U_VISUAL_REVIEW_DECISION_REQUIRED")
    all_automated = smoke_a.get("automated_status") == "PASS" and smoke_b.get("status") == "PASS" and smoke_c.get("automated_status") == "PASS"
    passed = all_automated and ARGS.visual_review == "PASS"
    result = {
        "S1U_SMOKE": "PASS" if passed else "FAIL",
        "status": "PASS" if passed else "FAIL",
        "smoke_A_automated": smoke_a.get("automated_status"),
        "smoke_B_gradient_contract": smoke_b.get("status"),
        "smoke_C_automated": smoke_c.get("automated_status"),
        "actual_video_review": ARGS.visual_review,
        "reviewed_videos": [str((ARGS.run_root / "s1u_smoke_A_official.mp4").resolve()), str((ARGS.run_root / "s1u_smoke_C_after10.mp4").resolve())],
        "pilot_permitted": passed,
    }
    write_json(ARGS.run_root / "s1u_smoke_status.json", result)
    return result


def frozen_pilot_config(algo: S1UUpperPPO) -> dict:
    return {
        "campaign": "PUSH_FALCON_S1U_45M",
        "duration_s": 2700.0,
        "num_envs": ARGS.num_envs,
        "ppo": {
            "actor_lr": ARGS.actor_lr,
            "critic_lr": ARGS.critic_lr,
            "rollout_steps": ARGS.rollout_steps,
            "epochs": ARGS.epochs,
            "minibatches": ARGS.minibatches,
            "gamma": algo.gamma,
            "lambda": algo.lam,
            "clip": algo.clip_param,
        },
        "physical": {"box_mass_kg": BOX_MASS, "box_dimensions_m": BOX_DIMS, "friction": BOX_FRICTION, "target_box_twist_B": [0.3, 0.0, 0.0]},
        "reset": "verified S1R rear-bimanual near-precontact template; unchanged",
        "reward": S1UPushEnv.UPPER_SCALES,
        "lower": algo.lower_integrity(),
        "initialization": algo.provenance,
        "automatic_3h_continuation": False,
    }


def pilot(env, adapter, algo):
    smoke = read_json(ARGS.run_root / "s1u_smoke_status.json", {})
    if smoke.get("S1U_SMOKE") != "PASS":
        raise RuntimeError("S1U_SMOKE_NOT_PASS_PILOT_FORBIDDEN")
    config = frozen_pilot_config(algo)
    config_path = ARGS.run_root / "s1u_pilot_frozen_config.json"
    encoded = json.dumps(clean(config), indent=2, sort_keys=True)
    if config_path.is_file() and config_path.read_text().strip() != encoded:
        raise RuntimeError("S1U_PILOT_CONFIG_MUTATION_FORBIDDEN")
    write_json(config_path, config)
    checkpoints = ARGS.run_root / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    baseline = checkpoints / "s1u_baseline_official_init.pt"
    algo.save_checkpoint(baseline, {"kind": "official_frozen_lower_official_upper_init"})
    metrics_path = ARGS.run_root / "s1u_pilot_training_metrics.csv"
    obs = adapter.reset_all()
    start = time.monotonic()
    deadline = start + ARGS.wall_seconds
    update = 0
    status_path = ARGS.run_root / "s1u_pilot_status.json"
    write_json(status_path, {"status": "RUNNING", "duration_s": ARGS.wall_seconds, "frozen_config_sha256": hashlib.sha256(encoded.encode()).hexdigest(), "lower_integrity": algo.lower_integrity()})
    while time.monotonic() < deadline:
        update += 1
        obs, losses = algo.train_one_iteration(obs)
        integrity = algo.lower_integrity()
        row = {"update": update, "wall_time_s": time.monotonic() - start, **losses, **algo.last_rollout_summary, "lower_parameter_drift": integrity["relative_parameter_l2_delta"], "lower_checksum_equal": integrity["checksum_equal"]}
        csv_append(metrics_path, row)
        if update % ARGS.checkpoint_interval == 0:
            algo.save_checkpoint(checkpoints / f"s1u_iteration_{update:06d}.pt", {"kind": "periodic", "update": update, "lower_integrity": integrity})
        write_json(status_path, {"status": "RUNNING", "updates_completed": update, "wall_time_s": time.monotonic() - start, "latest": row, "lower_integrity": integrity})
    last = checkpoints / "s1u_last_45m.pt"
    algo.save_checkpoint(last, {"kind": "last_45m", "updates": update, "wall_time_s": time.monotonic() - start, "lower_integrity": algo.lower_integrity()})
    result = {
        "status": "COMPLETE",
        "updates_completed": update,
        "wall_time_s": time.monotonic() - start,
        "baseline": str(baseline.resolve()),
        "last": str(last.resolve()),
        "automatic_3h_continuation": False,
        "lower_integrity": algo.lower_integrity(),
    }
    write_json(status_path, result)
    return result


def load_checkpoint(algo: S1UUpperPPO, path: Path | None):
    if path is None:
        raise RuntimeError("S1U_CHECKPOINT_REQUIRED")
    algo.load_s1u_checkpoint(path, load_optimizer=False)


def run_eval(env, adapter, algo):
    load_checkpoint(algo, ARGS.checkpoint)
    result = deterministic_rollout(env, adapter, algo, ARGS.steps, ARGS.label, None, ARGS.run_root / "evaluation" / f"{ARGS.label}_timeseries.csv")
    result["checkpoint"] = str(ARGS.checkpoint.resolve())
    write_json(ARGS.run_root / "evaluation" / f"{ARGS.label}.json", result)
    return result


def run_video(env, adapter, algo):
    load_checkpoint(algo, ARGS.checkpoint)
    output_names = {
        "baseline": "s1u_baseline.mp4",
        "best_45m": "s1u_best_45m.mp4",
        "last_45m": "s1u_last_45m.mp4",
    }
    output = ARGS.run_root / output_names.get(ARGS.label, f"s1u_{ARGS.label}.mp4")
    result = deterministic_rollout(env, adapter, algo, ARGS.steps, ARGS.label, output, ARGS.run_root / "evaluation" / f"{ARGS.label}_video_timeseries.csv")
    result["checkpoint"] = str(ARGS.checkpoint.resolve())
    write_json(ARGS.run_root / "evaluation" / f"{ARGS.label}_video.json", result)
    return result


def _ranking_key(evaluation: dict):
    selection = evaluation.get("physical_selection", {})
    rmse = evaluation.get("box_vx_RMSE_to_0p3_during_push_ge_1s")
    vy = evaluation.get("box_vy_mean")
    wz = evaluation.get("box_wz_mean")
    both = evaluation.get("both_hand_contact_ratio")
    return (
        float(selection.get("fall_rate", 1.0)),
        float(selection.get("illegal_rate", 1.0)),
        -float(selection.get("survival_time_mean_s", 0.0)),
        float("inf") if rmse is None else float(rmse),
        abs(float(vy)) + abs(float(wz)) if vy is not None and wz is not None else float("inf"),
        -float(both) if both is not None else 0.0,
    )


def select_best():
    evaluation_dir = ARGS.run_root / "evaluation"
    candidates = []
    for path in sorted(evaluation_dir.glob("candidate_*.json")):
        payload = read_json(path, {})
        if payload.get("status") == "PASS" and payload.get("checkpoint"):
            candidates.append(payload)
    if not candidates:
        raise RuntimeError("S1U_PHYSICAL_CANDIDATE_EVALUATIONS_MISSING")
    ordered = sorted(candidates, key=_ranking_key)
    best = ordered[0]
    result = {
        "status": "PASS",
        "selection_rule": ["no_fall", "no_illegal", "longest_stable_pushing_duration", "lowest_box_vx_RMSE", "low_abs_box_vy_wz", "higher_bilateral_interaction"],
        "training_reward_used": False,
        "collision_impulse_not_selected_by_reward": True,
        "best_checkpoint": best["checkpoint"],
        "best_candidate_label": best["label"],
        "ranking": [{"label": item["label"], "checkpoint": item["checkpoint"], "physical_key": list(_ranking_key(item))} for item in ordered],
    }
    write_json(ARGS.run_root / "s1u_physical_checkpoint_selection.json", result)
    return result


def automatic_status(evaluation: dict) -> str:
    selection = evaluation.get("physical_selection", {})
    fall = float(selection.get("fall_rate", 1.0))
    illegal = float(selection.get("illegal_rate", 1.0))
    prepush = int(selection.get("terminal_before_push_count", 1))
    vx = evaluation.get("box_vx_mean_during_push_ge_1s")
    rmse = evaluation.get("box_vx_RMSE_to_0p3_during_push_ge_1s")
    if fall > 0.0 or illegal > 0.0 or prepush > 0:
        return "UPPER_POLICY_INSTABILITY"
    if vx is not None and rmse is not None and float(vx) >= 0.20 and float(rmse) <= 0.10:
        return "PROMISING"
    if vx is None or abs(float(vx)) < 0.03:
        return "UPPER_PUSH_AUTHORITY_INSUFFICIENT"
    return "LEARNING_SIGNAL_POSITIVE"


def reviewed_status(evaluation: dict, final_video_review: dict) -> str:
    """Apply the required final visual hard gate after numeric evaluation.

    Physical ranking deliberately does not use training return, but the S1U
    contract also requires that a learned upper not reintroduce a visible
    pre-push arm whip.  A failed reviewed video therefore takes precedence
    over an otherwise stable aggregate rollout.
    """
    if final_video_review.get("status") == "FAIL":
        return str(final_video_review.get("S1U_STATUS_OVERRIDE", "UPPER_POLICY_INSTABILITY"))
    return automatic_status(evaluation)


def report():
    pilot_status = read_json(ARGS.run_root / "s1u_pilot_status.json", {})
    selection = read_json(ARGS.run_root / "s1u_physical_checkpoint_selection.json", {})
    evaluations = {label: read_json(ARGS.run_root / "evaluation" / f"{label}.json", {}) for label in ("baseline", "best_45m", "last_45m")}
    final_video_review = read_json(ARGS.run_root / "s1u_final_video_review.json", {})
    status = reviewed_status(evaluations.get("best_45m", {}), final_video_review) if evaluations.get("best_45m") else "INCOMPLETE"

    def number(value, digits=4):
        return "n/a" if value is None else f"{float(value):.{digits}f}"

    lines = [
        "# Push-FALCON S1U — Frozen-Lower / Upper-Only Straight Push",
        "",
        f"`S1U_STATUS={status}`. Pilot: `{pilot_status.get('status', 'NOT_RUN')}`; updates: `{pilot_status.get('updates_completed', 'n/a')}`; automatic 3-hour continuation: `False`.",
        "",
        "All physical metrics below use only pre-reset state and only the push phase `t >= 1.0 s`. The frozen lower checksum and parameter delta are asserted after every PPO iteration.",
        "",
        "| checkpoint | time to fall | time to illegal | box vx mean | box vx RMSE to 0.3 | box vy mean | box wz mean | base vx mean | both-hand contact | upper action rate | max hand normal force | lower drift |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in ("baseline", "best_45m", "last_45m"):
        item = evaluations[label]
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            label,
            number(item.get("time_to_fall_s")),
            number(item.get("time_to_illegal_s")),
            number(item.get("box_vx_mean_during_push_ge_1s")),
            number(item.get("box_vx_RMSE_to_0p3_during_push_ge_1s")),
            number(item.get("box_vy_mean")),
            number(item.get("box_wz_mean")),
            number(item.get("base_vx_mean")),
            number(item.get("both_hand_contact_ratio")),
            number(item.get("upper_action_rate")),
            number(item.get("maximum_hand_normal_force")),
            number(item.get("lower_parameter_drift"), 8),
        ))
    lines += [
        "",
        "## Physical checkpoint selection",
        "",
        f"Selected without training reward: `{selection.get('best_candidate_label', 'n/a')}` -> `{selection.get('best_checkpoint', 'n/a')}`.",
        "",
        "## Artifacts",
        "",
        "`s1u_baseline.mp4`, `s1u_best_45m.mp4`, `s1u_last_45m.mp4`, their side/front PNG stills, `evaluation/*_timeseries.csv`, `s1u_physical_checkpoint_selection.json`, and the frozen configuration/checksum artifacts.",
        "",
        "## Final video audit",
        "",
        f"Review result: `{final_video_review.get('status', 'NOT_RECORDED')}`. {final_video_review.get('summary', 'No final-video review artifact was recorded.')}",
        "",
        "The 45-minute pilot stops here; no automatic 3-hour run is started.",
    ]
    report_path = ARGS.run_root / "s1u_45m_report.md"
    report_path.write_text("\n".join(lines) + "\n")
    return {"status": "PASS" if pilot_status.get("status") == "COMPLETE" else "FAIL", "S1U_STATUS": status, "report": str(report_path.resolve()), "evaluations": evaluations}


def main():
    (ARGS.run_root / "worker_failure.json").unlink(missing_ok=True)
    stage_path = ARGS.run_root / "s1u_worker_stage.json"

    def stage(name: str, **extra):
        write_json(stage_path, {"stage": name, "mode": ARGS.mode, **extra})
        print("S1U_STAGE=" + name, flush=True)

    stage("ENTRY")
    if ARGS.mode == "finalize_smoke":
        result = finalize_smoke()
        write_json(ARGS.run_root / "worker_result.json", result)
        print(json.dumps(clean(result), indent=2), flush=True)
        return 0 if result["status"] == "PASS" else 2
    if ARGS.mode == "select_best":
        result = select_best()
        write_json(ARGS.run_root / "worker_result.json", result)
        print(json.dumps(clean(result), indent=2), flush=True)
        return 0 if result["status"] == "PASS" else 2
    if ARGS.mode == "report":
        result = report()
        write_json(ARGS.run_root / "worker_result.json", result)
        print(json.dumps(clean(result), indent=2), flush=True)
        return 0 if result["status"] == "PASS" else 2
    env = adapter = algo = None
    try:
        stage("MAKE_ENV_AND_ALGO")
        env, adapter, algo = make_env_and_algo()
        stage("ENV_AND_ALGO_READY")
        if ARGS.mode == "contract":
            stage("SMOKE_B_GRADIENT_CONTRACT")
            result = run_contract(algo, adapter)
        elif ARGS.mode == "smoke_A":
            stage("SMOKE_A")
            result = smoke_A(env, adapter, algo)
        elif ARGS.mode in ("smoke_C", "smoke_100"):
            stage("SMOKE_C")
            result = smoke_C(env, adapter, algo)
        elif ARGS.mode == "pilot":
            stage("PILOT")
            result = pilot(env, adapter, algo)
        elif ARGS.mode == "eval":
            stage("EVAL")
            result = run_eval(env, adapter, algo)
        elif ARGS.mode == "video":
            stage("VIDEO")
            result = run_video(env, adapter, algo)
        else:
            raise RuntimeError("S1U_UNKNOWN_MODE")
        write_json(ARGS.run_root / "worker_result.json", result)
        stage("RESULT_WRITTEN", status=result.get("status"))
        print(json.dumps(clean(result), indent=2), flush=True)
        return 0 if result.get("status") not in ("FAIL", "EARLY_STOPPED") else 2
    except BaseException as exc:
        write_json(ARGS.run_root / "worker_failure.json", {"type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc(), "mode": ARGS.mode})
        stage("EXCEPTION", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        stage("CLOSING")
        if env is not None:
            env.close()
        s1r.s1.simulation_app.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException as exc:
        write_json(ARGS.run_root / "worker_failure.json", {"type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()})
        raise
