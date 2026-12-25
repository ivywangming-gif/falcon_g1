#!/usr/bin/env python3
"""S1S no-contact ergonomic-posture qualification worker.

This worker deliberately reuses the local FALCON-style S1P dual PPO storage:
one 29-D physical action is applied once, while lower/upper actors, critics,
rewards, GAE and PPO losses remain distinct.  Its only task is to retain one
pre-qualified pre-push posture.  There is no contact, pushing or box-speed
reward in this file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import traceback
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
RUN_ROOT_DEFAULT = REPO.parent / "runs" / "push_falcon_s1s_20260815_013358"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
S1P_REFERENCE_ROOT = REPO.parent / "runs" / "push_falcon_s1p_20260814"
S1P_SEED_CONFIG = S1P_REFERENCE_ROOT / "s1p_seed_selection.json"
S1P_RECIPE_CONFIG = S1P_REFERENCE_ROOT / "s1p_policy_recipes.json"
RECOVERED_ROOT = REPO.parent / "runs" / "stage_a1d_true_lean_velocity_curriculum_20260810_020239" / "artifacts"
LOWER_RECOVERED = RECOVERED_ROOT / "lower_actor_recovered.pt"
UPPER_RECOVERED = RECOVERED_ROOT / "upper_actor_recovered.pt"
PHYSICAL_FRAME_JSON = REPO.parent / "runs" / "cp2b_physical_palm_frame_calibration_20260807_040343" / "physical_palm_frame.json"
CONTROL_DT = 0.02
CONTACT_EPS_N = 0.25


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("architecture_smoke", "train", "evaluate"))
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT_DEFAULT)
    parser.add_argument("--posture", required=True, choices=("P1", "P2"))
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--minibatches", type=int, default=2)
    parser.add_argument("--checkpoint", type=Path)
    return parser.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]


# The existing S1P module owns the tested Isaac scene and local FALCON dual
# PPO adapter.  It has no side effects beyond constructing its application at
# import, and never executes its main routine when imported.
_original_argv = list(sys.argv)
sys.argv = [
    str(REPO / "scripts" / "push_falcon_s1p_worker.py"),
    "--mode", "video" if ARGS.mode == "evaluate" else "capacity",
    "--run-root", str(ARGS.run_root / "_s1p_scene_bootstrap"),
    "--seed-config", str(S1P_SEED_CONFIG),
    "--recipe-config", str(S1P_RECIPE_CONFIG),
    "--num-envs", str(ARGS.num_envs),
    "--seed", str(ARGS.seed),
]
try:
    import push_falcon_s1p_worker as s1p
finally:
    sys.argv = _original_argv

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from falcon_g1.s1p_dual_ppo import (
    LOWER_OBJECT_OBS_DIM,
    LOWER_OBS_DIM,
    OFFICIAL_OBS_DIM,
    S1PDualPPO,
    S1PTaskAdapter,
    UPPER_OBS_DIM,
    make_s1p_ppo_config,
)
from falcon_g1.s1r_dual_ppo import _linear_layers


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


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def candidate_record() -> dict:
    ranking_path = ARGS.run_root / "s1s_posture_ranking.json"
    ranking = json.loads(ranking_path.read_text())
    identifier = {
        "P1": "S1S_STANCE_A_Z0p75_SEP0p31",
        "P2": "S1S_STANCE_A_Z0p72_SEP0p36",
    }[ARGS.posture]
    candidate = ranking["posture_candidates_full"].get(identifier)
    if candidate is None:
        raise RuntimeError(f"S1S_CANDIDATE_MISSING:{identifier}")
    q_xyzw = Rotation.from_matrix(np.asarray(candidate["root_rotation_w"], dtype=np.float64)).as_quat()
    q_wxyz = [float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])]
    return {
        "posture": ARGS.posture,
        "candidate_id": identifier,
        "candidate": candidate,
        "root_quaternion_wxyz": q_wxyz,
        "ranking_path": str(ranking_path),
        "ranking_sha256": sha256(ranking_path),
    }


def make_s1p_seed(record: dict) -> dict:
    candidate = record["candidate"]
    center = [float(value) for value in candidate["box_center_w_m"]]
    return {
        "label": record["posture"],
        "q_full_29d": [float(value) for value in candidate["q_full_29d"]],
        "settled": {
            "root_position_w_m": [float(value) for value in candidate["root_position_w_m"]],
            "root_quaternion_wxyz": record["root_quaternion_wxyz"],
            "box_state_w": [*center, 1.0, 0.0, 0.0, 0.0],
            "actual_d_m": float(center[0] - .70 - candidate["root_position_w_m"][0]),
        },
    }


def _physical_palm_frame() -> tuple[np.ndarray, np.ndarray]:
    from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload

    _payload, physical, _provenance = physical_palmar_frame_payload()
    offsets, normals = [], []
    for side in ("left", "right"):
        offsets.append(np.asarray(physical[side]["offset"], dtype=np.float32))
        normals.append(np.asarray(physical[side]["normal_local"], dtype=np.float32))
    return np.stack(offsets), np.stack(normals)


@s1p.s1.configclass
class S1SEnvCfg(s1p.S1PEnvCfg):
    """The same real G1 + real 5-kg box scene; contact is forbidden here."""

    observation_space = UPPER_OBS_DIM
    state_space = 1024


class S1SPostureEnv(s1p.S1PPushEnv):
    """Direct 29-D pre-push posture task with separate lower/upper rewards."""

    LOWER_SCALES = {
        "root_velocity_zero": 2.0,
        "upright": 2.0,
        "root_height": 2.0,
        "torso_reference": 0.75,
        "feet_support": 1.0,
        "feet_orientation": 1.0,
        "torque": -1.0e-5,
        "joint_velocity": -1.0e-3,
        "action_rate": -0.08,
        "root_motion": -1.0,
        "lower_limits": -5.0,
        "termination": -250.0,
    }
    UPPER_SCALES = {
        "palm_reference": 1.2,
        "palm_normal": 0.4,
        "elbow_ergonomic": 0.35,
        "upper_posture_prior": 0.08,
        "upper_action_rate": -0.02,
        "upper_torque": -1.0e-5,
        "upper_limits": -5.0,
        "termination": -25.0,
    }

    def __init__(self, cfg):
        self._s1s_candidate = getattr(cfg, "s1s_candidate", None)
        if not isinstance(self._s1s_candidate, dict):
            raise RuntimeError("S1S_ENV_CANDIDATE_MISSING")
        super().__init__(cfg)
        candidate = self._s1s_candidate
        offsets, normals = _physical_palm_frame()
        self.s1s_offsets = torch.tensor(offsets, dtype=torch.float32, device=self.device)
        self.s1s_normal_local = torch.tensor(normals, dtype=torch.float32, device=self.device)
        self.s1s_target_support = torch.tensor(
            [candidate["hands"][side]["support_world_m"] for side in ("left", "right")],
            dtype=torch.float32, device=self.device,
        )
        self.s1s_target_normal = torch.tensor(
            [candidate["hands"][side]["normal_world"] for side in ("left", "right")],
            dtype=torch.float32, device=self.device,
        )
        self.s1s_root_height = float(candidate["root_position_w_m"][2])
        self.s1s_root_pitch = float(math.asin(-candidate["root_rotation_w"][2][0]))
        self.s1s_upper_reference = self.seed_q[15:].clone()
        self.s1s_elbow_reference = self.seed_q[[18, 25]].clone()
        self.s1s_shoulder_ids = [self.robot.body_names.index(name) for name in ("left_shoulder_pitch_link", "right_shoulder_pitch_link")]
        self.s1s_elbow_ids = [self.robot.body_names.index(name) for name in ("left_elbow_link", "right_elbow_link")]
        self.s1s_wrist_ids = [self.robot.body_names.index(name) for name in ("left_wrist_yaw_link", "right_wrist_yaw_link")]
        self.s1s_initial_foot_positions = torch.zeros(self.num_envs, 2, 3, device=self.device)

    def _official_frame(self):
        # DirectRLEnv can ask for an observation while the S1P base is still
        # constructing itself.  At that point none of the S1S reference
        # tensors exists yet, so retain the known-safe S1P bootstrap frame.
        if not self._s1p_ready or not hasattr(self, "s1s_root_height"):
            return super()._official_frame()
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        # Existing FALCON command fields only.  The lower receives no object
        # state in this posture-only stage; appended lower columns stay zero.
        return s1p.build_actor_frame_torch({
            "actions": self.previous_action,
            "base_ang_vel": self.robot.data.root_ang_vel_b,
            "command_ang_vel": torch.zeros(self.num_envs, 1, device=self.device),
            "command_base_height": torch.full((self.num_envs, 1), self.s1s_root_height, device=self.device),
            "command_lin_vel": torch.zeros(self.num_envs, 2, device=self.device),
            "command_stand": torch.zeros(self.num_envs, 1, device=self.device),
            "command_waist_dofs": self.seed_q[12:15].unsqueeze(0).expand(self.num_envs, -1),
            "dof_pos": q - self.default,
            "dof_vel": dq,
            "projected_gravity": self.robot.data.projected_gravity_b,
            "ref_upper_dof_pos": self.s1s_upper_reference.unsqueeze(0).expand(self.num_envs, -1),
        })

    def _palm_state_s1s(self):
        hand_pos = self.robot.data.body_pos_w[:, [self.left_hand, self.right_hand]]
        hand_quat = self.robot.data.body_quat_w[:, [self.left_hand, self.right_hand]]
        offsets = self.s1s_offsets.unsqueeze(0).expand(self.num_envs, -1, -1)
        normals_local = self.s1s_normal_local.unsqueeze(0).expand(self.num_envs, -1, -1)
        supports = hand_pos + s1p.s1.quat_rotate(
            hand_quat.reshape(-1, 4), offsets.reshape(-1, 3)
        ).reshape(self.num_envs, 2, 3)
        normals = s1p.s1.quat_rotate(
            hand_quat.reshape(-1, 4), normals_local.reshape(-1, 3)
        ).reshape(self.num_envs, 2, 3)
        targets = self.s1s_target_support.unsqueeze(0) + self.scene.env_origins[:, None, :]
        target_normal = self.s1s_target_normal.unsqueeze(0).expand_as(normals)
        error = supports - targets
        cosine = (torch.nn.functional.normalize(normals, dim=-1) * target_normal).sum(dim=-1).clamp(-1.0, 1.0)
        angle_deg = torch.rad2deg(torch.acos(cosine))
        return {"supports": supports, "normals": normals, "targets": targets, "error": error, "angle_deg": angle_deg}

    def _runtime_elbow_angles_deg(self):
        """Same shoulder--elbow--wrist geometric angle used by the atlas."""
        shoulder = self.robot.data.body_pos_w[:, self.s1s_shoulder_ids]
        elbow = self.robot.data.body_pos_w[:, self.s1s_elbow_ids]
        wrist = self.robot.data.body_pos_w[:, self.s1s_wrist_ids]
        first = torch.nn.functional.normalize(shoulder - elbow, dim=-1)
        second = torch.nn.functional.normalize(wrist - elbow, dim=-1)
        return torch.rad2deg(torch.acos((first * second).sum(dim=-1).clamp(-1.0, 1.0)))

    def _s1p_observations(self, commit_history: bool):
        if not self._s1p_ready or not hasattr(self, "s1s_offsets"):
            return super()._s1p_observations(commit_history)
        frame = self._official_frame()
        history = torch.roll(self.history, -1, dims=1)
        history[:, -1] = frame
        if commit_history:
            self.history.copy_(history)
        official = history.reshape(self.num_envs, -1)
        lower = torch.cat((official, torch.zeros(self.num_envs, LOWER_OBJECT_OBS_DIM, device=self.device)), dim=-1)
        palms = self._palm_state_s1s()
        left = torch.cat((palms["error"][:, 0], palms["angle_deg"][:, 0:1] / 180.0), dim=-1)
        right = torch.cat((palms["error"][:, 1], palms["angle_deg"][:, 1:2] / 180.0), dim=-1)
        upper = torch.cat((lower, left, right), dim=-1)
        critic = super()._critic_observation(upper)
        if lower.shape[-1] != LOWER_OBS_DIM or upper.shape[-1] != UPPER_OBS_DIM:
            raise RuntimeError("S1S_POSTURE_OBSERVATION_DIM_MISMATCH")
        return {"lower": lower, "upper": upper, "critic": critic}

    def _pre_physics_step(self, actions):
        if not self._s1p_ready or not hasattr(self, "s1s_upper_reference"):
            return super()._pre_physics_step(actions)
        self.actions = actions.clamp(-s1p.s1.ACTION_LIMIT, s1p.s1.ACTION_LIMIT)
        # One native target: the whole candidate q is the posture reference;
        # lower/upper actor actions are simply its 15/14-D residuals.
        target = self.seed_q.unsqueeze(0) + s1p.s1.ACTION_SCALE * self.actions
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        self.processed_actions = target[:, self.to_isaac]
        self.actual_command.zero_()
        self.episode_step += 1

    def _lower_terms_s1s(self, q, dq, torque, feet, foot_vel, foot_quat, terminated):
        root_lin = self.robot.data.root_lin_vel_b
        root_ang = self.robot.data.root_ang_vel_b
        gravity = self.robot.data.projected_gravity_b
        height = self.robot.data.root_pos_w[:, 2]
        _roll, root_pitch = s1p.quat_roll_pitch(self.robot.data.root_quat_w)
        world_down = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, -1)
        feet_down = s1p.s1.quat_rotate_inverse(
            foot_quat.reshape(-1, 4), world_down[:, None, :].expand(-1, 2, -1).reshape(-1, 3)
        ).reshape(self.num_envs, 2, 3)
        foot_orientation = torch.linalg.vector_norm(feet_down[..., :2], dim=-1).sum(dim=-1)
        lower_q, lower_dq, lower_tau = q[:, :15], dq[:, :15], torque[:, :15]
        dof_acc = (dq - self.previous_joint_vel[:, self.to_official])[:, :15] / CONTROL_DT
        return {
            "root_velocity_zero": torch.exp(-root_lin[:, :2].square().sum(dim=-1) / .08),
            "upright": torch.exp(-gravity[:, :2].square().sum(dim=-1) / .08),
            "root_height": torch.exp(-((height - self.s1s_root_height) / .05).square()),
            # This is intentionally a soft base/torso posture term rather
            # than lower-joint tracking: the legs retain the redundancy they
            # need to keep both planted feet stable.
            "torso_reference": torch.exp(-((root_pitch - self.s1s_root_pitch) / .20).square()),
            "feet_support": feet.float().mean(dim=-1),
            "feet_orientation": torch.exp(-foot_orientation / .15),
            "torque": lower_tau.square().sum(dim=-1),
            "joint_velocity": lower_dq.square().sum(dim=-1) + 0.1 * dof_acc.square().sum(dim=-1),
            "action_rate": (self.actions[:, :15] - self.previous_action[:, :15]).square().sum(dim=-1),
            "root_motion": root_ang.square().sum(dim=-1) + .5 * root_lin[:, 2].square(),
            "lower_limits": self._limits(lower_q, self.q_lower[:15], self.q_upper[:15]),
            "termination": terminated.float(),
        }

    def _upper_terms_s1s(self, q, torque, terminated):
        palms = self._palm_state_s1s()
        position_error = torch.linalg.vector_norm(palms["error"], dim=-1).mean(dim=-1)
        normal_error = palms["angle_deg"].mean(dim=-1)
        upper_q, upper_tau = q[:, 15:], torque[:, 15:]
        elbow_angles = self._runtime_elbow_angles_deg()
        return {
            "palm_reference": torch.exp(-(position_error / .08).square()),
            "palm_normal": torch.exp(-(normal_error / 15.0).square()),
            "elbow_ergonomic": torch.exp(-torch.mean(((elbow_angles - 115.0) / 25.0).square(), dim=-1)),
            "upper_posture_prior": torch.exp(-torch.mean((upper_q - self.s1s_upper_reference).square(), dim=-1) / (.50 ** 2)),
            "upper_action_rate": (self.actions[:, 15:] - self.previous_action[:, 15:]).square().mean(dim=-1),
            "upper_torque": upper_tau.square().sum(dim=-1),
            "upper_limits": self._limits(upper_q, self.q_lower[15:], self.q_upper[15:]),
            "termination": terminated.float(),
        }, palms

    def _get_rewards(self):
        if not self._s1p_ready or not hasattr(self, "s1s_offsets"):
            return super()._get_rewards()
        force = self._contact_forces()
        force_norm = torch.linalg.vector_norm(force, dim=-1)
        unexpected_contact = force_norm.amax(dim=-1) > CONTACT_EPS_N
        terminated = getattr(self, "reset_terminated", torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)).bool() | unexpected_contact
        truncated = getattr(self, "reset_time_outs", torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)).bool()
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        torque = self.robot.data.applied_torque[:, self.to_official]
        feet, foot_vel, foot_pos, foot_quat = self._feet_state()
        lower = self._lower_terms_s1s(q, dq, torque, feet, foot_vel, foot_quat, terminated)
        upper, palms = self._upper_terms_s1s(q, torque, terminated)
        lower_reward = self._weighted_reward(lower, self.LOWER_SCALES)
        upper_reward = self._weighted_reward(upper, self.UPPER_SCALES)
        roll, pitch = s1p.quat_roll_pitch(self.robot.data.root_quat_w)
        box_pos, _box_quat = self._box_pose()
        knee_clearance = self._box_signed_distance_to_points(self.robot.data.body_pos_w[:, [
            self.robot.body_names.index("left_knee_link"), self.robot.body_names.index("right_knee_link"),
        ]]).amin(dim=-1)
        wrist_clearance = self._box_signed_distance_to_points(self.robot.data.body_pos_w[:, self.s1s_wrist_ids]).amin(dim=-1)
        elbow_angles = self._runtime_elbow_angles_deg()
        telemetry = {
            "time_s": self.episode_step.float() * CONTROL_DT,
            "target_box_vx": torch.zeros(self.num_envs, device=self.device),
            "box_position_x": box_pos[:, 0], "box_position_y": box_pos[:, 1],
            "box_vx": torch.zeros(self.num_envs, device=self.device), "box_vy": torch.zeros(self.num_envs, device=self.device), "box_wz": torch.zeros(self.num_envs, device=self.device),
            "base_vx": self.robot.data.root_lin_vel_b[:, 0], "root_height": self.robot.data.root_pos_w[:, 2],
            "root_roll": roll, "root_pitch": pitch,
            "feet_contact_ratio": feet.float().mean(dim=-1), "feet_slip": (foot_vel * feet.float()).mean(dim=-1),
            "left_contact": (force_norm[:, self.box_left_contact_id] > CONTACT_EPS_N).float(),
            "right_contact": (force_norm[:, self.box_right_contact_id] > CONTACT_EPS_N).float(),
            "both_contact": torch.zeros(self.num_envs, device=self.device),
            "left_normal_force": force_norm[:, self.box_left_contact_id], "right_normal_force": force_norm[:, self.box_right_contact_id],
            "left_hand_box_normal_velocity": torch.zeros(self.num_envs, device=self.device), "right_hand_box_normal_velocity": torch.zeros(self.num_envs, device=self.device),
            "left_palm_gap": torch.linalg.vector_norm(palms["error"][:, 0], dim=-1), "right_palm_gap": torch.linalg.vector_norm(palms["error"][:, 1], dim=-1),
            "left_palm_normal_error_deg": palms["angle_deg"][:, 0], "right_palm_normal_error_deg": palms["angle_deg"][:, 1],
            "left_palm_body_height": palms["supports"][:, 0, 2], "right_palm_body_height": palms["supports"][:, 1, 2],
            "left_elbow_angle_deg": elbow_angles[:, 0], "right_elbow_angle_deg": elbow_angles[:, 1],
            "minimum_knee_box_origin_clearance_m": knee_clearance,
            "minimum_wrist_box_origin_clearance_m": wrist_clearance,
            "lower_action_norm": torch.linalg.vector_norm(self.actions[:, :15], dim=-1), "upper_action_norm": torch.linalg.vector_norm(self.actions[:, 15:], dim=-1),
            "lower_torque_ratio": (torque[:, :15].abs() / self.effort[:15]).amax(dim=-1), "upper_torque_ratio": (torque[:, 15:].abs() / self.effort[15:]).amax(dim=-1),
            "illegal_force": force_norm.amax(dim=-1), "illegal": unexpected_contact.float(),
            "terminated": terminated.float(), "truncated": truncated.float(),
            "lower_reward": lower_reward, "upper_reward": upper_reward,
        }
        telemetry.update({"lower_term_" + name: value for name, value in lower.items()})
        telemetry.update({"upper_term_" + name: value for name, value in upper.items()})
        self.latest_rewards_dict = {"lower_body": lower_reward, "upper_body": upper_reward}
        self.latest_reward_terms = {"lower_body": lower, "upper_body": upper}
        self.pre_reset_telemetry = {name: value.detach().clone() for name, value in telemetry.items()}
        self.terminal_critic_obs = self._s1p_observations(commit_history=False)["critic"].detach().clone()
        self.previous_joint_vel = self.robot.data.joint_vel.clone()
        return torch.zeros_like(lower_reward)

    def _get_dones(self):
        died, timeout = super(s1p.S1PPushEnv, self)._get_dones()
        if not self._s1p_ready:
            return died, timeout
        force = self._contact_forces()
        unexpected_contact = torch.linalg.vector_norm(force, dim=-1).amax(dim=-1) > CONTACT_EPS_N
        return died | unexpected_contact, timeout


class S1SPosturePPO(S1PDualPPO):
    """Official lower + zero-residual upper head for S1S posture holds."""

    def _setup_models_and_optimizer(self):
        super()._setup_models_and_optimizer()
        layers = _linear_layers(self.actors["upper_body"].actor)
        with torch.no_grad():
            layers[-1].weight.zero_()
            layers[-1].bias.zero_()
        lower_regression = dict(self.initialization_regression)
        atol = float(lower_regression["official_output_equivalence_atol"])
        self.initialization_regression = {
            "status": "PASS" if lower_regression.get("lower_official_output_max_abs", float("inf")) <= atol else "FAIL",
            "lower_official_recovered_with_constant_zero_extension": lower_regression.get("lower_official_output_max_abs"),
            "official_output_equivalence_atol": atol,
            "upper_hidden_trunk": "official recovered layers copied exactly before zeroing only final residual head",
            "upper_final_residual_head": {"weight_abs_max": float(layers[-1].weight.abs().max()), "bias_abs_max": float(layers[-1].bias.abs().max())},
            "upper_iteration0_residual": "exact zero around candidate q_ref",
        }
        self.provenance["s1s_upper_initialization"] = "official hidden/trunk; final residual output head exact zero"

    def contract_snapshot(self):
        result = super().contract_snapshot()
        result.update({
            "s1s": {
                "physical_action": "one 29-D candidate-q reference plus concatenated lower15/upper14 residual",
                "lower_object_observation": "nine appended columns are constant zero; no box/task state is supplied to lower",
                "upper_goal": "candidate physical-palm support position/normal error only",
                "reward": "posture-hold only; no contact reward, no box velocity reward",
            }
        })
        return result


def make_env_and_algo(record: dict):
    seed = make_s1p_seed(record)
    cfg = S1SEnvCfg()
    cfg.scene.num_envs = ARGS.num_envs
    cfg.seed = ARGS.seed
    cfg.s1p_seed_record = seed
    cfg.s1s_candidate = record["candidate"]
    env = S1SPostureEnv(cfg)
    env.reset(seed=ARGS.seed)
    adapter = S1PTaskAdapter(env)
    config = make_s1p_ppo_config(
        critic_lr=1.0e-4,
        rollout_steps=ARGS.rollout_steps,
        epochs=ARGS.epochs,
        minibatches=ARGS.minibatches,
    )
    algo = S1SPosturePPO(
        adapter, config, ARGS.run_root / "s1s_tensorboard" / ARGS.posture,
        LOWER_RECOVERED, UPPER_RECOVERED, env.device,
        lower_actor_lr=2.0e-7, upper_actor_lr=1.0e-5, lower_anchor_weight=0.50,
    )
    return env, adapter, algo, seed


def architecture_smoke(env, adapter, algo, record: dict):
    result = algo.contract_snapshot()
    result["initialization_regression"] = algo.initialization_regression
    result["gradient_routing"] = algo.synthetic_gradient_routing_test()
    result["termination_semantics"] = s1p.termination_semantics_probe(algo, adapter)
    obs = adapter.reset_all()
    with torch.no_grad():
        actions = algo.deterministic_actions(obs)
        _next, rewards, _dones, infos = adapter.step({"actions": actions})
    result["reward_channels"] = {
        "lower_equals_upper": bool(torch.equal(rewards["lower_body"], rewards["upper_body"])),
        "lower_mean": float(rewards["lower_body"].mean()), "upper_mean": float(rewards["upper_body"].mean()),
        "telemetry_lower_terms": sorted(name for name in infos["pre_reset_telemetry"] if name.startswith("lower_term_")),
        "telemetry_upper_terms": sorted(name for name in infos["pre_reset_telemetry"] if name.startswith("upper_term_")),
    }
    obs = adapter.reset_all()
    algo._rollout_step(obs)
    lower_gae = algo.storage.query_key("advantages_lower_body").detach().clone()
    upper_gae = algo.storage.query_key("advantages_upper_body").detach().clone()
    algo.storage.clear()
    result["separate_gae"] = {"equal": bool(torch.equal(lower_gae, upper_gae)), "mean_abs_delta": float((lower_gae - upper_gae).abs().mean())}
    result["candidate"] = {"posture": record["posture"], "candidate_id": record["candidate_id"]}
    result["status"] = "PASS" if (
        result["initialization_regression"]["status"] == "PASS"
        and result["gradient_routing"]["status"] == "PASS"
        and result["termination_semantics"]["status"] == "PASS"
        and not result["reward_channels"]["lower_equals_upper"]
        and not result["separate_gae"]["equal"]
    ) else "FAIL"
    write_json(ARGS.run_root / f"s1s_architecture_smoke_{ARGS.posture}.json", result)
    return result


def parameter_vector(module):
    return torch.cat([parameter.detach().flatten().cpu() for parameter in module.parameters()])


def train(env, adapter, algo, record: dict):
    root = ARGS.run_root / "s1s_posture_training" / ARGS.posture
    checkpoints = root / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    frozen = {
        "stage": "S1S_POSTURE_HOLD", "posture": record["posture"], "candidate_id": record["candidate_id"],
        "updates": ARGS.updates, "num_envs": ARGS.num_envs, "rollout_steps": ARGS.rollout_steps,
        "epochs": ARGS.epochs, "minibatches": ARGS.minibatches,
        "physics": {"box": "real static 5kg box", "contact": "forbidden", "pushing": False, "box_velocity_reward": False},
        "learning_rates": {"upper": 1.0e-5, "lower": 2.0e-7, "lower_over_upper": .02},
        "lower_behavior_anchor_weight": .50, "contract": algo.contract_snapshot(),
    }
    frozen_path = root / "frozen_config.json"
    if frozen_path.exists() and json.loads(frozen_path.read_text()) != clean(frozen):
        raise RuntimeError("S1S_FROZEN_CONFIG_MUTATION")
    write_json(frozen_path, frozen)
    algo.save_checkpoint(checkpoints / "baseline.pt", {"kind": "official_lower_zero_upper_residual", "frozen": frozen})
    rows, obs = [], adapter.reset_all()
    for update in range(1, ARGS.updates + 1):
        obs, losses = algo.train_one_iteration(obs)
        if not all(np.isfinite(value) for value in losses.values()):
            raise RuntimeError("S1S_NAN_LOSS")
        summary = dict(algo.last_rollout_summary)
        row = {"update": update, **losses, **summary, "lower_anchor_loss": float(algo.last_lower_anchor_loss)}
        rows.append(row)
        algo.save_checkpoint(checkpoints / f"iteration_{update:04d}.pt", {"update": update, "loss": losses, "rollout": summary})
    with (root / "training_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(clean(rows))
    result = {"status": "PASS", "posture": record["posture"], "candidate_id": record["candidate_id"], "updates": ARGS.updates, "metrics": str((root / "training_metrics.csv").resolve()), "checkpoints": str(checkpoints.resolve()), "NaN": 0}
    write_json(root / "train_result.json", result)
    return result


def deterministic_rollout(env, adapter, algo, steps: int, label: str, video: Path | None = None):
    cv2 = main_writer = side_writer = None
    if video is not None:
        cv2, main_writer = s1p.video_writer(env, video)
        _cv2, side_writer = s1p.video_writer(env, video.with_name(video.stem + "_side.mp4"))
    rows, obs = [], adapter.reset_all()
    active = torch.ones(adapter.num_envs, dtype=torch.bool, device=env.device)
    falls = torch.full((adapter.num_envs,), float("nan"), device=env.device)
    try:
        with torch.no_grad():
            for step in range(steps):
                actions = algo.deterministic_actions(obs)
                official_lower = algo.frozen_lower_reference(obs["actor_obs_lower"][:, :OFFICIAL_OBS_DIM])
                lower_delta = torch.linalg.vector_norm(actions[:, :15] - official_lower, dim=-1)
                obs, _rewards, dones, infos = adapter.step({"actions": actions})
                tele = infos["pre_reset_telemetry"]
                for index in torch.where(active)[0].detach().cpu().tolist():
                    rows.append({"step": step, "env_id": index, "lower_action_official_delta": float(lower_delta[index]), **{name: float(value[index]) for name, value in tele.items() if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == adapter.num_envs}})
                if main_writer is not None:
                    s1p.write_video_frame(cv2, main_writer, env, tele, label, step, bool(infos["terminated"][0]), bool(infos["truncated"][0]))
                    s1p.write_video_frame(cv2, side_writer, env, tele, label + " | SIDE", step, bool(infos["terminated"][0]), bool(infos["truncated"][0]), (0.0, 3.2, 1.5))
                ended = dones.bool() & active
                falls[ended & infos["terminated"].bool()] = (step + 1) * CONTROL_DT
                active &= ~ended
                if not bool(active.any()):
                    break
    finally:
        if main_writer is not None:
            main_writer.release(); side_writer.release()
    valid = rows
    if not valid:
        raise RuntimeError("S1S_EMPTY_DETERMINISTIC_ROLLOUT")
    def mean(name): return float(np.mean([row[name] for row in valid]))
    result = {
        "label": label, "duration_s": float(max(row["step"] for row in valid) + 1) * CONTROL_DT,
        "fall_rate": float(torch.isfinite(falls).float().mean()),
        "time_to_fall_mean_s": float(torch.nanmean(falls)) if bool(torch.isfinite(falls).any()) else None,
        "unexpected_contact_ratio": mean("illegal"), "palm_gap_mean_m": .5 * (mean("left_palm_gap") + mean("right_palm_gap")),
        "palm_normal_error_mean_deg": .5 * (mean("left_palm_normal_error_deg") + mean("right_palm_normal_error_deg")),
        "elbow_angle_mean_deg": .5 * (mean("left_elbow_angle_deg") + mean("right_elbow_angle_deg")),
        "root_height_mean_m": mean("root_height"), "root_pitch_abs_mean_rad": abs(mean("root_pitch")),
        "feet_slip_mean": mean("feet_slip"), "lower_action_norm_mean": mean("lower_action_norm"), "upper_action_norm_mean": mean("upper_action_norm"),
        "lower_torque_ratio_mean": mean("lower_torque_ratio"), "upper_torque_ratio_mean": mean("upper_torque_ratio"),
        "lower_action_official_delta_mean": mean("lower_action_official_delta"),
        "timeseries": valid,
        "main_video": str(video.resolve()) if video is not None else None,
        "side_video": str(video.with_name(video.stem + "_side.mp4").resolve()) if video is not None else None,
    }
    return result


def evaluate(env, adapter, algo, record: dict):
    if ARGS.checkpoint is None:
        raise RuntimeError("S1S_EVALUATE_CHECKPOINT_REQUIRED")
    checkpoint = ARGS.checkpoint.resolve()
    algo.load_s1r_checkpoint(checkpoint, load_optimizer=False)
    output = ARGS.run_root / "s1s_posture_training" / ARGS.posture / f"s1s_{ARGS.posture}_3s.mp4"
    result = deterministic_rollout(env, adapter, algo, int(round(3.0 / CONTROL_DT)), ARGS.posture, output)
    result.update({"status": "PASS", "posture": record["posture"], "candidate_id": record["candidate_id"], "checkpoint": str(checkpoint)})
    result_path = ARGS.run_root / "s1s_posture_training" / ARGS.posture / "evaluation.json"
    # Timeseries is separately saved as CSV to keep the summary readable.
    timeseries = result.pop("timeseries")
    with (result_path.with_name("evaluation_timeseries.csv")).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(timeseries[0])); writer.writeheader(); writer.writerows(timeseries)
    result["timeseries_csv"] = str(result_path.with_name("evaluation_timeseries.csv").resolve())
    write_json(result_path, result)
    return result


def main() -> int:
    env = None
    try:
        torch.manual_seed(ARGS.seed); np.random.seed(ARGS.seed)
        record = candidate_record()
        env, adapter, algo, _seed = make_env_and_algo(record)
        if ARGS.mode == "architecture_smoke":
            result = architecture_smoke(env, adapter, algo, record)
        elif ARGS.mode == "train":
            result = train(env, adapter, algo, record)
        else:
            result = evaluate(env, adapter, algo, record)
        print("S1S_POSTURE_WORKER=" + result["status"], flush=True)
        return 0 if result["status"] == "PASS" else 2
    except BaseException as exc:
        write_json(ARGS.run_root / f"s1s_worker_failure_{ARGS.posture}.json", {"mode": ARGS.mode, "posture": ARGS.posture, "exception_type": type(exc).__name__, "exception": repr(exc), "traceback": traceback.format_exc()})
        print("S1S_POSTURE_WORKER=FAIL", flush=True)
        raise
    finally:
        if env is not None:
            env.close()
        s1p.s1.simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
