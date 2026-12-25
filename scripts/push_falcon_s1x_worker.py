#!/usr/bin/env python3
"""S1X contact-interface worker: identical dual-agent PPO around M0 or M2.

The worker deliberately inherits the verified S1P physical scene and the
local FALCON multi-agent PPO/storage implementation.  It changes neither box
physics nor policy architecture.  A mode changes only its measured contact
surface (the physical palmar patch for M0 or the generated M2 pad).  M1 is
not accepted here because it failed S1X's static hard gate.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
for _path in (REPO / "src", REPO / "scripts", FALCON):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("H1", "H2"), required=True)
    parser.add_argument("--mode", choices=("architecture", "audit", "train", "eval"), required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--s1x-root", type=Path, required=True)
    parser.add_argument("--contact-mode", choices=("M0", "M2"), required=True)
    parser.add_argument("--candidate")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument("--updates", type=int, default=999999)
    parser.add_argument("--wall-seconds", type=float, default=300.0)
    parser.add_argument("--audit-samples", type=int, default=4096)
    parser.add_argument("--eval-steps", type=int, default=200)
    return parser.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.s1x_root = ARGS.s1x_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)


def clean(value):
    import torch
    if isinstance(value, torch.Tensor):
        return clean(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    return value if isinstance(value, (str, bool)) or value is None else str(value)


def dump(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def rotation_matrix_to_wxyz(matrix: np.ndarray) -> list[float]:
    """Dependency-free matrix-to-quaternion conversion before Kit is opened."""
    m = np.asarray(matrix, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w, x, y, z = .25 * scale, (m[2, 1] - m[1, 2]) / scale, (m[0, 2] - m[2, 0]) / scale, (m[1, 0] - m[0, 1]) / scale
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        scale = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w, x, y, z = (m[2, 1] - m[1, 2]) / scale, .25 * scale, (m[0, 1] + m[1, 0]) / scale, (m[0, 2] + m[2, 0]) / scale
    elif m[1, 1] > m[2, 2]:
        scale = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w, x, y, z = (m[0, 2] - m[2, 0]) / scale, (m[0, 1] + m[1, 0]) / scale, .25 * scale, (m[1, 2] + m[2, 1]) / scale
    else:
        scale = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w, x, y, z = (m[1, 0] - m[0, 1]) / scale, (m[0, 2] + m[2, 0]) / scale, (m[1, 2] + m[2, 1]) / scale, .25 * scale
    q = np.asarray((w, x, y, z), dtype=np.float64)
    q /= np.linalg.norm(q)
    return [float(item) for item in q]


SELECTION = json.loads((ARGS.s1x_root / "s1x_mode_selection.json").read_text())
if SELECTION.get("status") != "PASS" or not SELECTION.get("training_permitted"):
    raise RuntimeError("S1X_MODE_SELECTION_NOT_PASS")
BY_MODE = {item["mode"]: item for item in SELECTION["H1_MODES"]}
if ARGS.contact_mode not in BY_MODE:
    raise RuntimeError(f"S1X_CONTACT_MODE_NOT_SELECTED:{ARGS.contact_mode}")
SELECTED = BY_MODE[ARGS.contact_mode]
CANDIDATE = SELECTED["candidate"]
if ARGS.candidate is not None and ARGS.candidate != CANDIDATE["candidate_id"]:
    raise RuntimeError("S1X_CANDIDATE_DOES_NOT_MATCH_FROZEN_SELECTION")
if ARGS.phase == "H2" and ARGS.checkpoint is None:
    raise RuntimeError("S1X_H2_REQUIRES_H1_CHECKPOINT")


def m0_surface_metadata() -> dict[str, np.ndarray]:
    """Read the frozen physical-palmar calibration before starting Isaac."""
    from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload
    import cp2c_rigid_box_precontact_geometry_sanity as cp2c
    raw, physical, _provenance = physical_palmar_frame_payload()
    palms = cp2c.load_calibrated_palms(raw)
    support, normal = [], []
    for side in ("left", "right"):
        surface = np.asarray(cp2c.surface_vertices(palms[side]), dtype=np.float32)
        rotation = np.asarray(physical[side]["rotation"], dtype=np.float32)
        offset = np.asarray(physical[side]["offset"], dtype=np.float32)
        local = (surface - offset) @ rotation
        leading = local[:, 0].max()
        support.append(np.mean(surface[np.abs(local[:, 0] - leading) <= 5.e-4], axis=0))
        normal.append(rotation[:, 0])
    return {"support": np.asarray(support, dtype=np.float32), "normal": np.asarray(normal, dtype=np.float32), "source": "S1K1_physical_true_palmar_frame"}


M2_MANIFEST = json.loads((ARGS.s1x_root / "m2_adapter" / "s1x_m2_adapter_manifest.json").read_text())
if M2_MANIFEST.get("HARDWARE_STATUS") != "SIM_ONLY_ADAPTER_REQUIRED":
    raise RuntimeError("S1X_M2_HARDWARE_STATUS_MISSING")
if ARGS.contact_mode == "M0":
    SURFACE = m0_surface_metadata()
else:
    SURFACE = {
        "support": np.asarray([M2_MANIFEST["pads"][side]["contact_center_link_m"] for side in ("left", "right")], dtype=np.float32),
        "normal": np.asarray([M2_MANIFEST["pads"][side]["normal_link"] for side in ("left", "right")], dtype=np.float32),
        "source": "S1X_M2_compact_pusher_manifest",
    }


quat_wxyz = rotation_matrix_to_wxyz(np.asarray(CANDIDATE["root_rotation_world"], dtype=np.float64))
SEED = {
    "label": "P1",  # S1P container label; provenance keeps the true S1X candidate below.
    "q_full_29d": CANDIDATE["q_ref_29"],
    "settled": {
        "root_position_w_m": CANDIDATE["root_position_world_m"],
        "root_quaternion_wxyz": quat_wxyz,
        "box_state_w": [*CANDIDATE["box_center_world_m"], 1., 0., 0., 0., 0., 0., 0., 0., 0., 0.],
        "actual_d_m": float(CANDIDATE["eta"]["d_surface_m"]),
    },
}

# Import the pre-audited S1P container only after all scipy/pinocchio geometry
# work has finished.  Its app launch is the sole Isaac application in process.
seed_path = ARGS.run_root / "_s1x_seed.json"
recipe_path = ARGS.run_root / "_s1x_recipe.json"
dump(seed_path, {"status": "PASS", "seeds": [SEED]})
dump(recipe_path, {"status": "FROZEN", "common": {"ppo": {"critic_lr": 3.e-4, "rollout_steps": 24, "epochs": 3, "minibatches": 8}}, "recipes": {"A": {"lower_actor_lr": 2.e-7, "upper_actor_lr": 1.e-5, "lower_behavior_anchor_weight": 1.0, "lower_to_upper_lr_ratio": .02}}})
old_argv = list(sys.argv)
sys.argv = [str(REPO / "scripts/push_falcon_s1p_worker.py"), "--mode", "architecture_smoke", "--run-root", str(ARGS.run_root / "_scene_bootstrap"), "--seed-config", str(seed_path), "--recipe-config", str(recipe_path), "--posture", "P1", "--recipe", "A", "--num-envs", str(ARGS.num_envs), "--seed", str(ARGS.seed)]
try:
    import push_falcon_s1p_worker as base
finally:
    sys.argv = old_argv

import torch
from falcon_g1.s1p_dual_ppo import S1PTaskAdapter, make_s1p_ppo_config
from falcon_g1.s1w_dual_ppo import S1WDualPPO


class S1XEnvCfg(base.S1PEnvCfg):
    observation_space = base.UPPER_OBS_DIM
    state_space = 1024


class S1XEnv(base.S1PPushEnv):
    """Common S1X physical scene with a mode-specific measured surface."""

    LOWER_SCALES = dict(base.S1PPushEnv.LOWER_SCALES)
    # Base calls our virtual upper-term function first; the actual per-phase
    # weighted return is installed immediately afterward in _get_rewards.
    UPPER_SCALES: dict[str, float] = {}
    H1_SCALES = {
        "bilateral_approach": 4.0, "palm_orientation": 2.0, "ergonomic_elbow": 1.0,
        "both_legal_contact": 5.0, "box_still": 2.0, "box_accel_impact": -3.0,
        "upper_action_rate": -0.02, "upper_torque_ratio": -0.01,
        "illegal_or_fall_terminal": -10.0,
    }
    H2_SCALES = {
        "bilateral_approach": 4.0, "palm_orientation": 2.0, "ergonomic_elbow": 1.0,
        "both_legal_contact": 5.0, "legal_box_twist_tracking": 5.0,
        "legal_box_wz_tracking": 3.0, "overspeed": -5.0, "box_accel_impact": -4.0,
        "upper_action_rate": -0.02, "upper_torque_ratio": -0.01,
        "illegal_or_fall_terminal": -10.0,
    }

    def __init__(self, cfg):
        self.s1x_phase = ARGS.phase
        self.s1x_mode = ARGS.contact_mode
        super().__init__(cfg)
        self.surface_support_local = torch.tensor(SURFACE["support"], device=self.device)
        self.surface_normal_local = torch.tensor(SURFACE["normal"], device=self.device)
        self.contact_height = float(CANDIDATE["eta"]["z_contact_m"])
        self.contact_separation = float(CANDIDATE["eta"]["hand_separation_m"])
        self.applied_upper = torch.zeros(self.num_envs, 14, device=self.device)
        self.previous_twist_s1x = torch.zeros(self.num_envs, 3, device=self.device)

    def _surface_state(self):
        box_pos, box_quat = self._box_pose()
        hand_q = self.robot.data.body_quat_w[:, [self.left_hand, self.right_hand]]
        hand_p = self.robot.data.body_pos_w[:, [self.left_hand, self.right_hand]]
        support = hand_p + base.s1.quat_rotate(
            hand_q.reshape(-1, 4), self.surface_support_local.unsqueeze(0).expand(self.num_envs, -1, -1).reshape(-1, 3),
        ).reshape(self.num_envs, 2, 3)
        normal_w = base.s1.quat_rotate(
            hand_q.reshape(-1, 4), self.surface_normal_local.unsqueeze(0).expand(self.num_envs, -1, -1).reshape(-1, 3),
        ).reshape(self.num_envs, 2, 3)
        bq = box_quat[:, None, :].expand(-1, 2, -1).reshape(-1, 4)
        support_b = base.s1.quat_rotate_inverse(bq, (support - box_pos[:, None, :]).reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        normal_b = base.s1.quat_rotate_inverse(bq, normal_w.reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        angle = torch.rad2deg(torch.acos(normal_b[:, :, 0].clamp(-1.0, 1.0)))
        target_y = torch.tensor([self.contact_separation * .5, -self.contact_separation * .5], device=self.device)
        gap = -.70 - support_b[:, :, 0]
        state = torch.stack((gap, support_b[:, :, 1] - target_y, support_b[:, :, 2] - (self.contact_height - .40), angle), dim=-1)
        in_face = (support_b[:, :, 1].abs() <= .335) & (support_b[:, :, 2] >= .05) & (support_b[:, :, 2] <= .75)
        return state[:, 0], state[:, 1], angle, in_face, support_b

    def _palm_surface_state(self):
        left, right, angle, _in_face, _support = self._surface_state()
        return left, right, angle

    def _pre_physics_step(self, actions):
        self.actions = actions.clamp(-base.s1.ACTION_LIMIT, base.s1.ACTION_LIMIT)
        raw_upper = self.actions[:, 15:]
        # A rate limited residual is the only learned upper motion.  Both
        # interfaces receive the same bound and update period.
        self.applied_upper += (raw_upper - self.applied_upper).clamp(-.006, .006)
        target = self.default + base.s1.ACTION_SCALE * self.actions
        target[:, 15:] = self.seed_upper.unsqueeze(0) + base.s1.ACTION_SCALE * self.applied_upper
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        self.processed_actions = target[:, self.to_isaac]
        t = self.episode_step.float() * base.CONTROL_DT
        if self.s1x_phase == "H1":
            vx = torch.zeros_like(t)
        else:
            ramp = ((t - 1.5) / 1.0).clamp(0.0, 1.0)
            vx = .30 * ramp.square() * (3.0 - 2.0 * ramp)
        self.actual_command[:, 0] = vx
        self.actual_command[:, 1:] = 0.0
        self.episode_step += 1

    def _upper_reward_terms(self, q, torque, force_norm, terminated):
        left, right, angle, in_face, support_b = self._surface_state()
        t = self.episode_step.float() * base.CONTROL_DT
        gap_target = torch.full_like(t, .020)
        gap_target = torch.where(t < .5, gap_target, torch.where(t < 1.5, .020 * (1.0 - (t - .5)), torch.zeros_like(t)))

        def quality(surface):
            return torch.exp(-((surface[:, 0] - gap_target) / .025).square() - (surface[:, 1] / .14).square() - (surface[:, 2] / .12).square()) * torch.exp(-(surface[:, 3] / 15.0).square())

        left_quality, right_quality = quality(left), quality(right)
        hmean = 2.0 * left_quality * right_quality / (left_quality + right_quality + 1.e-6)
        orientation = .5 * (torch.exp(-(angle[:, 0] / 15.0).square()) + torch.exp(-(angle[:, 1] / 15.0).square()))
        contact = force_norm[:, [self.box_left_contact_id, self.box_right_contact_id]] > base.CONTACT_THRESHOLD_N
        gaps = torch.stack((left[:, 0], right[:, 0]), dim=-1)
        legal = contact & (angle <= 20.0) & in_face & (gaps.abs() <= .035)
        both_legal = legal.all(dim=-1)
        upper_q = q[:, 15:]
        elbow = torch.stack((upper_q[:, 3], upper_q[:, 10]), dim=-1)
        ergonomic = torch.exp(-((elbow - 115.0 * math.pi / 180.0) / .35).square().mean(dim=-1))
        twist = self._box_twist_B()
        error = twist - self.actual_command
        acceleration = torch.linalg.vector_norm((twist - self.previous_twist_s1x) / base.CONTROL_DT, dim=-1)
        self.previous_twist_s1x = twist.detach()
        # The contact gate prevents free-box velocity, including overspeed,
        # from being a substitute for bilateral legal pushing.
        qbi = hmean * both_legal.float()
        twist_quality = torch.exp(-4.0 * ((twist[:, 0] - .30).square() + twist[:, 1].square()))
        yaw_quality = torch.exp(-4.0 * twist[:, 2].square())
        overspeed = (twist[:, 0] - .30).clamp(min=0.0).square() + twist[:, 1].square()
        terms = {
            "bilateral_approach": hmean,
            "palm_orientation": orientation,
            "ergonomic_elbow": ergonomic,
            "both_legal_contact": both_legal.float() * (t >= 1.5).float(),
            "box_still": torch.exp(-4.0 * twist.square().sum(dim=-1)),
            "legal_box_twist_tracking": qbi * twist_quality,
            "legal_box_wz_tracking": qbi * yaw_quality,
            "overspeed": overspeed,
            "box_accel_impact": acceleration,
            "upper_action_rate": (self.applied_upper - self.previous_action[:, 15:]).square().mean(dim=-1),
            "upper_torque_ratio": (torque[:, 15:].abs() / self.effort[15:]).square().mean(dim=-1),
            "illegal_or_fall_terminal": terminated.float(),
        }
        aux = {
            "box_twist": twist, "box_error": error, "left_surface": left, "right_surface": right,
            "palm_angle_deg": angle, "near_left": left_quality, "near_right": right_quality,
            "hmean": hmean, "both_legal": both_legal, "support_b": support_b,
        }
        return terms, aux

    def _get_rewards(self):
        # Parent owns lower reward implementation, illegal-contact telemetry,
        # pre-reset critic observation, and all physical metric collection.
        super()._get_rewards()
        terms = self.latest_reward_terms["upper_body"]
        scales = self.H1_SCALES if self.s1x_phase == "H1" else self.H2_SCALES
        reward = self._weighted_reward(terms, scales)
        self.latest_rewards_dict["upper_body"] = reward
        self.pre_reset_telemetry["upper_reward"] = reward.detach().clone()
        self.pre_reset_telemetry.update({"upper_term_" + name: value.detach().clone() for name, value in terms.items()})
        _left, _right, _angle, in_face, _support = self._surface_state()
        force = torch.linalg.vector_norm(self._contact_forces(), dim=-1)
        gaps = torch.stack((_left[:, 0], _right[:, 0]), dim=-1)
        legal = (force[:, [self.box_left_contact_id, self.box_right_contact_id]] > base.CONTACT_THRESHOLD_N) & (_angle <= 20.0) & in_face & (gaps.abs() <= .035)
        self.pre_reset_telemetry["both_legal_contact"] = legal.all(dim=-1).float().detach().clone()
        return torch.zeros_like(reward)

    def _get_dones(self):
        # Do not call S1PPushEnv here: its palm-normal persistence uses an old
        # hard-coded geometry.  Native fall/non-hand collision semantics stay
        # exactly under the original scene's ownership.
        died, timeout = base.s1.S1Env._get_dones(self)
        _left, _right, angle, _in_face, _support = self._surface_state()
        active = self.episode_step.float() * base.CONTROL_DT >= .5
        bad = (angle.amax(dim=-1) > 35.0) & active
        self.palm_bad_steps = torch.where(bad, self.palm_bad_steps + 1, torch.zeros_like(self.palm_bad_steps))
        return died | (self.palm_bad_steps >= 10), timeout

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if getattr(self, "_s1p_ready", False):
            if env_ids is None:
                env_ids = self.robot._ALL_INDICES
            self.applied_upper[env_ids] = 0.0
            self.previous_twist_s1x[env_ids] = 0.0


def configure_m2_usd(cfg) -> str | None:
    if ARGS.contact_mode != "M2":
        return None
    from isaacsim.core.utils.extensions import enable_extension
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
    enable_extension("isaacsim.asset.importer.urdf")
    asset = Path(M2_MANIFEST["m2_urdf"])
    usd_dir = ARGS.run_root / "m2_usd"
    converter = UrdfConverter(UrdfConverterCfg(
        asset_path=str(asset), usd_dir=str(usd_dir), usd_file_name="g1_29dof_compact_pusher.usd",
        fix_base=False, merge_fixed_joints=True, force_usd_conversion=True,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0), target_type="position",
        ),
    ))
    cfg.robot.spawn.usd_path = converter.usd_path
    return str(converter.usd_path)


def resolved_contract(algo, m2_usd: str | None) -> dict:
    return {
        "schema": "PUSH_FALCON_S1X_V1",
        "phase": ARGS.phase,
        "contact_mode": ARGS.contact_mode,
        "candidate_id": CANDIDATE["candidate_id"],
        "HARDWARE_STATUS": M2_MANIFEST["HARDWARE_STATUS"] if ARGS.contact_mode == "M2" else "REAL_HAND_GEOMETRY",
        "physical_scene": {"robot": "real Isaac Lab G1 29-DoF", "box_dimensions_m": [1.4, .7, .8], "box_mass_kg": 5.0, "box_ground_friction": .15, "target_box_twist_B": [.3, 0., 0.], "m2_usd": m2_usd},
        "frozen_selection": {"selection_file": str((ARGS.s1x_root / "s1x_mode_selection.json")), "selection_score": SELECTED["selection_score"], "surface_source": SURFACE["source"]},
        "timeline": {"H1": {"0_to_0p5": "20-mm precontact", "0p5_to_1p5": "20-mm to contact approach at <=0.04 m/s", "after_1p5": "bilateral hold; box/root command zero"}, "H2": {"0_to_0p5": "20-mm precontact", "0p5_to_1p5": "attach", "1p5_to_2p5": "root/box vx command smooth ramp 0 to .3", "after_2p5": "target box twist (.3,0,0)"}},
        "upper_reward_scales": self_scales(),
        "lower_reward_scales": S1XEnv.LOWER_SCALES,
        "reward_contract": {"lower_box_velocity_reward": False, "shared_scalar_reward_enters_ppo": False, "H1_regularization_terms": ["upper_action_rate", "upper_torque_ratio"], "H2_velocity_gate": "q_bi = harmonic_bilateral_surface_quality * legal_bilateral_contact"},
        "termination": {"fall_or_nonhand_box_contact": "terminated; no bootstrap", "persistent_mode_surface_normal_gt_35deg": "terminated after 10 active steps", "time_limit": "truncated; captured pre-reset terminal critic value bootstrap"},
        "ppo": algo.contract_snapshot(), "initialization": algo.provenance, "initialization_regression": algo.initialization_regression,
    }


def self_scales() -> dict:
    return S1XEnv.H1_SCALES if ARGS.phase == "H1" else S1XEnv.H2_SCALES


def make():
    cfg = S1XEnvCfg()
    cfg.scene.num_envs = ARGS.num_envs
    cfg.seed = ARGS.seed
    cfg.s1p_seed_record = SEED
    cfg.episode_length_s = 3.0 if ARGS.phase == "H1" else 8.0
    m2_usd = configure_m2_usd(cfg)
    env = S1XEnv(cfg)
    env.reset(seed=ARGS.seed)
    base.s1.assert_scene_contract(env)
    adapter = S1PTaskAdapter(env)
    config = make_s1p_ppo_config(critic_lr=3.e-4, rollout_steps=24, epochs=3, minibatches=8)
    algo = S1WDualPPO(
        adapter, config, ARGS.run_root / "tensorboard", base.LOWER_RECOVERED, base.UPPER_RECOVERED, env.device,
        lower_actor_lr=2.e-7, upper_actor_lr=1.e-5, lower_anchor_weight=1.0,
        lower_frozen=False, upper_action_bound=.35,
    )
    if ARGS.checkpoint is not None:
        algo.load_s1r_checkpoint(ARGS.checkpoint.resolve())
    contract = resolved_contract(algo, m2_usd)
    dump(ARGS.run_root / "s1x_resolved_contract.json", contract)
    return env, adapter, algo


def reward_audit(env, adapter, algo) -> dict:
    obs = adapter.reset_all()
    values, weighted = {}, {}
    steps = max(1, math.ceil(ARGS.audit_samples / env.num_envs))
    with torch.no_grad():
        for _ in range(steps):
            actions = algo.deterministic_actions(obs)
            obs, _rewards, _dones, _infos = adapter.step({"actions": actions})
            for group, terms in env.latest_reward_terms.items():
                scales = env.LOWER_SCALES if group == "lower_body" else self_scales()
                for name, term in terms.items():
                    values.setdefault(group + ":" + name, []).append(term.detach())
                    weighted.setdefault(group + ":" + name, []).append((float(scales.get(name, 0.0)) * term * base.CONTROL_DT).detach())
    result, task, regularization = {}, 0.0, 0.0
    for key, tensors in values.items():
        raw = torch.cat([item.flatten() for item in tensors])
        contribution = torch.cat([item.flatten() for item in weighted[key]])
        item = {"raw_mean": float(raw.mean()), "raw_std": float(raw.std()), "raw_p50": float(raw.quantile(.5)), "raw_p95": float(raw.quantile(.95)), "weighted_mean": float(contribution.mean()), "abs_contribution": float(contribution.abs().mean())}
        result[key] = item
        if key.startswith("upper_body:"):
            if any(token in key for token in ("torque", "action_rate", "joint_limit", "dof_vel", "dof_acc")):
                regularization += item["abs_contribution"]
            else:
                task += item["abs_contribution"]
    for item in result.values():
        item["abs_contribution_pct"] = 100.0 * item["abs_contribution"] / max(task + regularization, 1.e-9)
    payload = {"status": "PASS" if regularization <= .30 * max(task, 1.e-9) else "FAIL", "phase": ARGS.phase, "contact_mode": ARGS.contact_mode, "candidate_id": CANDIDATE["candidate_id"], "env_steps": steps * env.num_envs, "terms": result, "upper_task_abs": task, "upper_regularization_abs": regularization, "upper_regularization_to_task": regularization / max(task, 1.e-9), "requirement": "regularization <= 30 percent of upper task contribution"}
    dump(ARGS.run_root / "s1x_reward_scale_audit.json", payload)
    return payload


def architecture(env, adapter, algo) -> dict:
    result = base.architecture_smoke(env, adapter, algo)
    result.update({"phase": ARGS.phase, "contact_mode": ARGS.contact_mode, "candidate_id": CANDIDATE["candidate_id"], "lower_lr": algo.actor_learning_rates["lower_body"], "upper_lr": algo.actor_learning_rates["upper_body"], "lower_to_upper_lr_ratio": algo.actor_learning_rates["lower_body"] / algo.actor_learning_rates["upper_body"], "lower_frozen": algo.lower_frozen})
    result["status"] = "PASS" if result["status"] == "PASS" and abs(result["lower_to_upper_lr_ratio"] - .02) < 1.e-12 and not result["lower_frozen"] else "FAIL"
    dump(ARGS.run_root / "s1x_dual_agent_contract.json", result)
    return result


def train(env, adapter, algo) -> dict:
    obs = adapter.reset_all()
    checkpoints = ARGS.run_root / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    algo.save_checkpoint(checkpoints / "baseline.pt", {"phase": ARGS.phase, "mode": ARGS.contact_mode, "candidate": CANDIDATE["candidate_id"]})
    start = time.monotonic()
    rows, best_score = [], -float("inf")
    for update in range(1, ARGS.updates + 1):
        obs, losses = algo.train_one_iteration(obs)
        telemetry = dict(algo.last_rollout_summary)
        row = {"update": update, "loss": losses, "telemetry": telemetry, "elapsed_s": time.monotonic() - start}
        rows.append(row)
        dump(ARGS.run_root / "latest_update.json", row)
        if update == 1:
            dump(ARGS.run_root / "first_real_ppo_update.json", {"status": "PASS", "phase": ARGS.phase, "contact_mode": ARGS.contact_mode, "candidate_id": CANDIDATE["candidate_id"], "update": update, "loss": losses, "telemetry": telemetry})
        score = float(telemetry.get("upper_reward_mean", -float("inf")))
        if score >= best_score:
            best_score = score
            algo.save_checkpoint(checkpoints / "best.pt", {"phase": ARGS.phase, "mode": ARGS.contact_mode, "candidate": CANDIDATE["candidate_id"], "update": update, "selection_metric": "upper_reward_mean", "score": score})
        if update % 5 == 0:
            algo.save_checkpoint(checkpoints / f"update_{update:04d}.pt", {"phase": ARGS.phase, "mode": ARGS.contact_mode, "update": update})
        if time.monotonic() - start >= ARGS.wall_seconds:
            break
    algo.save_checkpoint(checkpoints / "last.pt", {"phase": ARGS.phase, "mode": ARGS.contact_mode, "candidate": CANDIDATE["candidate_id"], "updates": len(rows)})
    payload = {"status": "COMPLETE", "phase": ARGS.phase, "contact_mode": ARGS.contact_mode, "candidate_id": CANDIDATE["candidate_id"], "updates": len(rows), "elapsed_s": time.monotonic() - start, "best_upper_reward_mean": best_score, "checkpoint_dir": str(checkpoints)}
    dump(ARGS.run_root / "s1x_train_status.json", payload)
    return payload


def evaluate(env, adapter, algo) -> dict:
    csv_path = ARGS.run_root / "s1x_eval_timeseries.csv"
    result = base.deterministic_rollout(env, adapter, algo, ARGS.eval_steps, f"S1X-{ARGS.phase}-{ARGS.contact_mode}", csv_path)
    if ARGS.phase == "H1":
        # Last .5s bilateral-contact gate is calculated strictly from logged
        # pre-reset physical states, never from reset observations.
        rows = list(csv.DictReader(csv_path.open()))
        tail = [row for row in rows if float(row["time_s"]) >= 2.5]
        legal = [float(row.get("both_legal_contact", row.get("both_contact", 0.0))) for row in tail]
        tail_ratio = sum(value > .5 for value in legal) / max(len(legal), 1)
        gate = {"fall_rate_zero": result["fall_rate"] == 0.0, "illegal_zero": result["illegal_contact_count"] == 0, "bilateral_ratio": result["both_hand_contact_ratio"] >= .75, "last_0p5_bilateral_ratio": tail_ratio >= .75}
        result["H1_GATE"] = {"status": "PASS" if all(gate.values()) else "FAIL", **gate, "last_0p5_bilateral_ratio": tail_ratio}
    dump(ARGS.run_root / "s1x_eval.json", result)
    return result


def main() -> int:
    env = None
    try:
        env, adapter, algo = make()
        if ARGS.mode == "architecture":
            result = architecture(env, adapter, algo)
        elif ARGS.mode == "audit":
            result = reward_audit(env, adapter, algo)
        elif ARGS.mode == "train":
            result = train(env, adapter, algo)
        else:
            result = evaluate(env, adapter, algo)
        print("S1X_WORKER=" + result["status"], flush=True)
        return 0 if result["status"] in ("PASS", "COMPLETE") else 2
    except BaseException as error:
        dump(ARGS.run_root / "s1x_worker_failure.json", {"exception_type": type(error).__name__, "exception": repr(error), "traceback": traceback.format_exc(), "phase": ARGS.phase, "mode": ARGS.mode, "contact_mode": ARGS.contact_mode})
        raise
    finally:
        if env is not None:
            env.close()
        base.s1.simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
