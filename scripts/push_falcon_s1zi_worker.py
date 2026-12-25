#!/usr/bin/env python3
"""S1ZI: direct C1 Push-FALCON PPO for one fixed straight-push condition.

This is intentionally a thin task layer over the audited S1P/S1X dual-agent
PPO path.  It reuses the frozen C1 reset and TASK_PALM_PAD_V0 dimensions,
while making box-velocity reward conditional on bilateral legal pad contact.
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
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
C1_PATH = RUNS / "s1zh_quick_c1_push_20260817_002" / "s1zh_static_c1.json"
PAD_PATH = RUNS / "s1zg_minimal_palm_pusher_contact_20260817_135515" / "task_palm_pad_config.json"
for item in (REPO / "src", REPO / "scripts", FALCON):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "pilot", "eval"), required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260817)
    parser.add_argument("--box-mass", type=float, default=8.0)
    parser.add_argument("--box-friction", type=float, default=.25)
    parser.add_argument("--wall-seconds", type=float, default=600.0)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--condition", choices=("E1", "E2"), default="E1")
    parser.add_argument("--eval-steps", type=int, default=150)
    return parser.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)


def clean(value):
    try:
        import torch
        if isinstance(value, torch.Tensor):
            return clean(value.detach().cpu().tolist())
    except ImportError:
        pass
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    return value if isinstance(value, (str, bool)) or value is None else str(value)


def dump(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def append_csv(path: Path, row: dict) -> None:
    row = clean(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def matrix_to_wxyz(matrix: np.ndarray) -> list[float]:
    """Stable local conversion so C1 can be loaded before Kit starts."""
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
    quat = np.asarray((w, x, y, z), dtype=np.float64)
    quat /= np.linalg.norm(quat)
    return [float(item) for item in quat]


def frozen_c1() -> tuple[dict, dict]:
    payload = json.loads(C1_PATH.read_text())
    c1 = payload["C1"]
    if payload.get("status") != "PASS" or not c1.get("hard_pass"):
        raise RuntimeError("S1ZI_C1_NOT_PASS")
    seed = {
        # S1P's legacy parser only accepts P1/P2/P3 container labels.  The
        # payload is still the frozen S1ZH C1 state below.
        "label": "P1",
        "q_full_29d": c1["q_ref_29"],
        "settled": {
            "root_position_w_m": c1["root_position_world_m"],
            "root_quaternion_wxyz": matrix_to_wxyz(np.asarray(c1["root_rotation_world"], dtype=np.float64)),
            "box_state_w": [*c1["box_center_world_m"], 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "actual_d_m": float(c1["standoff_m"]),
        },
    }
    return c1, seed


C1, SEED = frozen_c1()
PAD_CONFIG = json.loads(PAD_PATH.read_text())
if PAD_CONFIG.get("schema") != "TASK_PALM_PUSHER_PAD_V0":
    raise RuntimeError("S1ZI_TASK_PALM_PAD_V0_MISSING")

# The S1P worker is the sole Isaac app owner.  It needs a seed/recipe while
# importing; these files are only its container bootstrap, not a new posture.
seed_path = ARGS.run_root / "_s1zi_c1_seed.json"
recipe_path = ARGS.run_root / "_s1zi_recipe.json"
dump(seed_path, {"status": "PASS", "seeds": [SEED]})
dump(recipe_path, {"status": "FROZEN", "common": {"ppo": {"critic_lr": 3.e-4, "rollout_steps": 24, "epochs": 3, "minibatches": 8}}, "recipes": {"A": {"lower_actor_lr": 2.e-7, "upper_actor_lr": 1.e-5, "lower_behavior_anchor_weight": 1.0, "lower_to_upper_lr_ratio": .02}}})
old_argv = list(sys.argv)
sys.argv = [
    str(REPO / "scripts/push_falcon_s1p_worker.py"), "--mode", "video" if ARGS.mode == "eval" else "architecture_smoke",
    "--run-root", str(ARGS.run_root / "_scene_bootstrap"), "--seed-config", str(seed_path),
    "--recipe-config", str(recipe_path), "--posture", "P1", "--recipe", "A",
    "--num-envs", str(ARGS.num_envs), "--seed", str(ARGS.seed),
]
try:
    import push_falcon_s1p_worker as base
finally:
    sys.argv = old_argv

import torch
from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload
from falcon_g1.s1p_dual_ppo import S1PTaskAdapter, make_s1p_ppo_config
from falcon_g1.s1w_dual_ppo import S1WDualPPO


def task_pad_local_metadata() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the frozen C1 pad front points and physical outward normals."""
    _raw, physical, _provenance = physical_palmar_frame_payload()
    center_s1t = np.asarray(PAD_CONFIG["footprint_center_s1t_frame_m"], dtype=np.float64)
    front_s1t = center_s1t.copy()
    front_s1t[0] = float(PAD_CONFIG["front_plane_s1t_normal_m"])
    centers, fronts, normals = [], [], []
    for side in ("left", "right"):
        frame = np.asarray(physical[side]["rotation"], dtype=np.float64)
        offset = np.asarray(physical[side]["offset"], dtype=np.float64)
        centers.append(offset + frame @ center_s1t)
        fronts.append(offset + frame @ front_s1t)
        normals.append(frame[:, 0])
    return np.asarray(centers, dtype=np.float32), np.asarray(fronts, dtype=np.float32), np.asarray(normals, dtype=np.float32)


PAD_CENTERS_LOCAL, PAD_FRONTS_LOCAL, PAD_NORMALS_LOCAL = task_pad_local_metadata()
PAD_SCALE = np.asarray((PAD_CONFIG["dimensions_m"]["thickness_normal"], PAD_CONFIG["dimensions_m"]["width_lateral"], PAD_CONFIG["dimensions_m"]["height_distal"]), dtype=np.float64)
TARGET_Y = np.asarray([C1["support"]["left"]["pad_front_world_m"][1] - C1["box_center_world_m"][1], C1["support"]["right"]["pad_front_world_m"][1] - C1["box_center_world_m"][1]], dtype=np.float32)
TARGET_Z = np.asarray([C1["support"]["left"]["pad_front_world_m"][2] - C1["box_center_world_m"][2], C1["support"]["right"]["pad_front_world_m"][2] - C1["box_center_world_m"][2]], dtype=np.float32)


class S1ZIEnvCfg(base.S1PEnvCfg):
    observation_space = base.UPPER_OBS_DIM
    state_space = 1024


class S1ZIEnv(base.S1PPushEnv):
    """C1 scene with fixed S1ZG pad collision and contact-gated upper task."""

    LOWER_SCALES = dict(base.S1PPushEnv.LOWER_SCALES)
    UPPER_SCALES = {
        "bilateral_legal_pad_contact": 5.0,
        "legal_box_vx_tracking": 5.0,
        "legal_box_vy_tracking": 1.0,
        "legal_box_wz_tracking": 2.0,
        "c1_hand_object_prior": .50,
        "upper_action_rate": -.02,
        "upper_torque_ratio": -.01,
        "upper_joint_limit": -5.0,
        "illegal_or_fall_terminal": -25.0,
    }

    def _setup_scene(self):
        # This mirrors S1Env verbatim except for injecting the already-frozen
        # TASK_PALM_PAD_V0 cube before the source environment is cloned.
        self.robot = base.s1.Articulation(self.cfg.robot)
        self.box = base.s1.RigidObject(self.cfg.box)
        self.box_robot_contact = base.s1.ContactSensor(self.cfg.box_robot_contact)
        self.all_contacts = base.s1.ContactSensor(self.cfg.all_robot_contact)
        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["box"] = self.box
        self.scene.sensors["box_robot_contact"] = self.box_robot_contact
        self.scene.sensors["all_contacts"] = self.all_contacts
        if base.s1.ARGS.mode == "video":
            self.camera = base.s1.Camera(base.s1.CameraCfg(
                prim_path="/World/envs/env_.*/ReviewCamera", update_period=0.0, height=480, width=640, data_types=["rgb"],
                spawn=base.s1.sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 30.0)),
            ))
            self.scene.sensors["camera"] = self.camera
        self._spawn_fixed_task_pads()
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        base.s1.sim_utils.DomeLightCfg(intensity=2000.0, color=(.75, .75, .75)).func("/World/Light", base.s1.sim_utils.DomeLightCfg(intensity=2000.0, color=(.75, .75, .75)))

    def _spawn_fixed_task_pads(self) -> None:
        from pxr import Gf, UsdGeom, UsdPhysics
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        for index, side in enumerate(("left", "right")):
            path = f"/World/envs/env_0/Robot/{side}_rubber_hand/TaskPalmPadV0"
            parent = stage.GetPrimAtPath(f"/World/envs/env_0/Robot/{side}_rubber_hand")
            if not parent or not parent.IsValid():
                raise RuntimeError(f"S1ZI_PAD_PARENT_MISSING:{side}")
            cube = UsdGeom.Cube.Define(stage, path)
            cube.CreateSizeAttr(1.0)
            xform = UsdGeom.Xformable(cube.GetPrim())
            xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, PAD_CENTERS_LOCAL[index])))
            w, x, y, z = matrix_to_wxyz(np.asarray(physical_palmar_frame_payload()[1][side]["rotation"], dtype=np.float64))
            xform.AddOrientOp().Set(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))
            xform.AddScaleOp().Set(Gf.Vec3f(*map(float, PAD_SCALE)))
            cube.GetDisplayColorPrimvar().Set([Gf.Vec3f(.82, .10, .08)])
            collision = UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            collision.CreateCollisionEnabledAttr().Set(True)

    def __init__(self, cfg):
        super().__init__(cfg)
        self.pad_front_local = torch.tensor(PAD_FRONTS_LOCAL, device=self.device)
        self.pad_normal_local = torch.tensor(PAD_NORMALS_LOCAL, device=self.device)
        self.c1_target_y = torch.tensor(TARGET_Y, device=self.device)
        self.c1_target_z = torch.tensor(TARGET_Z, device=self.device)
        self.applied_upper = torch.zeros(self.num_envs, 14, device=self.device)

    def _surface_state(self):
        box_pos, box_quat = self._box_pose()
        hand_q = self.robot.data.body_quat_w[:, [self.left_hand, self.right_hand]]
        hand_p = self.robot.data.body_pos_w[:, [self.left_hand, self.right_hand]]
        local_front = self.pad_front_local.unsqueeze(0).expand(self.num_envs, -1, -1).reshape(-1, 3)
        local_normal = self.pad_normal_local.unsqueeze(0).expand(self.num_envs, -1, -1).reshape(-1, 3)
        flat_hand_q = hand_q.reshape(-1, 4)
        support = hand_p + base.s1.quat_rotate(flat_hand_q, local_front).reshape(self.num_envs, 2, 3)
        normal_w = base.s1.quat_rotate(flat_hand_q, local_normal).reshape(self.num_envs, 2, 3)
        flat_box_q = box_quat[:, None, :].expand(-1, 2, -1).reshape(-1, 4)
        support_b = base.s1.quat_rotate_inverse(flat_box_q, (support - box_pos[:, None, :]).reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        normal_b = base.s1.quat_rotate_inverse(flat_box_q, normal_w.reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        angle = torch.rad2deg(torch.acos(normal_b[:, :, 0].clamp(-1.0, 1.0)))
        gap = -.70 - support_b[:, :, 0]
        state = torch.stack((gap, support_b[:, :, 1] - self.c1_target_y, support_b[:, :, 2] - self.c1_target_z, angle), dim=-1)
        in_face = (support_b[:, :, 1].abs() <= .335) & (support_b[:, :, 2] >= .05) & (support_b[:, :, 2] <= .75)
        return state[:, 0], state[:, 1], angle, in_face

    def _palm_surface_state(self):
        left, right, angle, _in_face = self._surface_state()
        return left, right, angle

    def _s1p_observations(self, commit_history: bool):
        frame = self._official_frame()
        history = torch.roll(self.history, -1, dims=1)
        history[:, -1] = frame
        if commit_history:
            self.history.copy_(history)
        official = history.reshape(self.num_envs, -1)
        object_lower = torch.cat((self.actual_command, self._box_twist_B(), self._base_box_relative_stance()), dim=-1)
        left, right, _angle, _in_face = self._surface_state()
        force = torch.linalg.vector_norm(self._contact_forces(), dim=-1)
        contact = (force[:, [self.box_left_contact_id, self.box_right_contact_id]] > base.s1.CONTACT_THRESHOLD_N).float()
        # The fourth surface column is explicit pad-contact state.  It replaces
        # only the actor's prior angle column; reward still uses orientation.
        left_actor = torch.cat((left[:, :3], contact[:, :1]), dim=-1)
        right_actor = torch.cat((right[:, :3], contact[:, 1:]), dim=-1)
        lower = torch.cat((official, object_lower), dim=-1)
        upper = torch.cat((lower, left_actor, right_actor), dim=-1)
        critic = base.s1.S1Env._critic_observation(self, upper)
        if lower.shape[-1] != base.LOWER_OBS_DIM or upper.shape[-1] != base.UPPER_OBS_DIM or critic.shape[-1] != 1024:
            raise RuntimeError(f"S1ZI_OBSERVATION_DIM_MISMATCH:{tuple(lower.shape)}:{tuple(upper.shape)}:{tuple(critic.shape)}")
        return {"lower": lower, "upper": upper, "critic": critic}

    def _pre_physics_step(self, actions):
        self.actions = actions.clamp(-base.s1.ACTION_LIMIT, base.s1.ACTION_LIMIT)
        raw_upper = self.actions[:, 15:]
        self.applied_upper += (raw_upper - self.applied_upper).clamp(-.006, .006)
        target = self.default + base.s1.ACTION_SCALE * self.actions
        target[:, 15:] = self.seed_upper.unsqueeze(0) + base.s1.ACTION_SCALE * self.applied_upper
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        self.processed_actions = target[:, self.to_isaac]
        t = self.episode_step.float() * base.CONTROL_DT
        ramp = ((t - .5) / 1.0).clamp(0.0, 1.0)
        self.actual_command[:, 0] = .30 * ramp.square() * (3.0 - 2.0 * ramp)
        self.actual_command[:, 1:] = 0.0
        self.episode_step += 1

    def _upper_reward_terms(self, q, torque, force_norm, terminated):
        left, right, angle, in_face = self._surface_state()
        contact = force_norm[:, [self.box_left_contact_id, self.box_right_contact_id]] > base.s1.CONTACT_THRESHOLD_N
        gaps = torch.stack((left[:, 0], right[:, 0]), dim=-1)
        legal = contact & (angle <= 20.0) & in_face & (gaps.abs() <= .035)
        both_legal = legal.all(dim=-1)

        def c1_quality(surface):
            return torch.exp(-((surface[:, 0] / .025).square() + (surface[:, 1] / .14).square() + (surface[:, 2] / .12).square() + (surface[:, 3] / 15.0).square()))

        left_quality, right_quality = c1_quality(left), c1_quality(right)
        hmean = 2.0 * left_quality * right_quality / (left_quality + right_quality + 1.e-6)
        contact_gate = both_legal.float() * hmean
        twist = self._box_twist_B()
        error = twist - self.actual_command
        upper_q = q[:, 15:]
        return {
            "bilateral_legal_pad_contact": both_legal.float(),
            # No legal bilateral pad contact means zero positive velocity reward.
            "legal_box_vx_tracking": contact_gate * torch.exp(-((twist[:, 0] - .30) / .10).square()),
            "legal_box_vy_tracking": contact_gate * torch.exp(-(twist[:, 1] / .08).square()),
            "legal_box_wz_tracking": contact_gate * torch.exp(-(twist[:, 2] / .12).square()),
            "c1_hand_object_prior": hmean,
            "upper_action_rate": (self.applied_upper - self.previous_action[:, 15:]).square().mean(dim=-1),
            "upper_torque_ratio": (torque[:, 15:].abs() / self.effort[15:]).square().mean(dim=-1),
            "upper_joint_limit": self._limits(upper_q, self.q_lower[15:], self.q_upper[15:]),
            "illegal_or_fall_terminal": terminated.float(),
        }, {"box_twist": twist, "box_error": error, "left_surface": left, "right_surface": right, "palm_angle_deg": angle, "near_left": left_quality, "near_right": right_quality, "hmean": hmean, "legal": legal}

    def _get_rewards(self):
        super()._get_rewards()
        terms = self.latest_reward_terms["upper_body"]
        reward = self._weighted_reward(terms, self.UPPER_SCALES)
        self.latest_rewards_dict["upper_body"] = reward
        self.pre_reset_telemetry["upper_reward"] = reward.detach().clone()
        self.pre_reset_telemetry.update({"upper_term_" + name: value.detach().clone() for name, value in terms.items()})
        left, right, angle, in_face = self._surface_state()
        force = torch.linalg.vector_norm(self._contact_forces(), dim=-1)
        raw_contact = force[:, [self.box_left_contact_id, self.box_right_contact_id]] > base.s1.CONTACT_THRESHOLD_N
        gaps = torch.stack((left[:, 0], right[:, 0]), dim=-1)
        legal = raw_contact & (angle <= 20.0) & in_face & (gaps.abs() <= .035)
        names = base.s1.BOX_ROBOT_CONTACT_NAMES
        def group_contact(tokens):
            ids = [index for index, name in enumerate(names) if any(token in name for token in tokens)]
            return (force[:, ids].amax(dim=-1) > base.s1.ILLEGAL_TERMINATION_FORCE_N).float() if ids else torch.zeros(self.num_envs, device=self.device)
        yaw = base.s1.quat_yaw(self.box.data.root_quat_w)
        self.pre_reset_telemetry.update({
            "left_pad_contact": legal[:, 0].float().detach().clone(), "right_pad_contact": legal[:, 1].float().detach().clone(),
            "bilateral_pad_contact": legal.all(dim=-1).float().detach().clone(),
            "left_pad_raw_contact": raw_contact[:, 0].float().detach().clone(), "right_pad_raw_contact": raw_contact[:, 1].float().detach().clone(),
            "illegal_wrist_contact": group_contact(("wrist",)).detach().clone(),
            "illegal_forearm_contact": group_contact(("elbow",)).detach().clone(),
            "illegal_body_contact": group_contact(("pelvis", "waist", "torso")).detach().clone(),
            "illegal_leg_contact": group_contact(("hip", "knee", "ankle")).detach().clone(),
            "box_yaw_drift_rad": torch.atan2(torch.sin(yaw), torch.cos(yaw)).detach().clone(),
        })
        return torch.zeros_like(reward)

    def _get_dones(self):
        # Preserve the native fall/non-hand-box termination without adding a
        # new pad/orientation gate before PPO can learn the contact interface.
        return base.s1.S1Env._get_dones(self)

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if getattr(self, "_s1p_ready", False):
            if env_ids is None:
                env_ids = self.robot._ALL_INDICES
            self.applied_upper[env_ids] = 0.0


def resolved_contract(algo) -> dict:
    return {
        "schema": "PUSH_FALCON_S1ZI_V1", "c1_source": str(C1_PATH), "task_pad_source": str(PAD_PATH),
        "physical_scene": {"box_dimensions_m": [1.4, .7, .8], "box_mass_kg": ARGS.box_mass, "box_ground_friction": ARGS.box_friction, "dynamic": True, "collision": True, "attachment": False, "target_box_twist_B": [.3, 0., 0.]},
        "observation": {"desired_box_twist": True, "actual_box_twist": True, "robot_box_relative": True, "left_right_pad_relative": True, "left_right_pad_contact": True, "previous_action": "official_115d_history"},
        "reward": {"lower": S1ZIEnv.LOWER_SCALES, "upper": S1ZIEnv.UPPER_SCALES, "positive_velocity_gate": "bilateral legal task-pad contact times C1 relative quality"},
        "ppo": algo.contract_snapshot(), "c1": {"source_frame": C1["source_s1v_frame"], "standoff_m": C1["standoff_m"], "pad_gaps_m": [C1["support"]["left"]["gap_m"], C1["support"]["right"]["gap_m"]]},
    }


def make():
    cfg = S1ZIEnvCfg()
    cfg.scene.num_envs = ARGS.num_envs
    cfg.seed = ARGS.seed
    cfg.s1p_seed_record = SEED
    cfg.episode_length_s = 8.0
    cfg.box.spawn.mass_props.mass = float(ARGS.box_mass)
    cfg.box.spawn.physics_material.static_friction = float(ARGS.box_friction)
    cfg.box.spawn.physics_material.dynamic_friction = float(ARGS.box_friction)
    env = S1ZIEnv(cfg)
    env.reset(seed=ARGS.seed)
    base.s1.assert_scene_contract(env)
    adapter = S1PTaskAdapter(env)
    ppo_config = make_s1p_ppo_config(critic_lr=3.e-4, rollout_steps=24, epochs=3, minibatches=8)
    algo = S1WDualPPO(adapter, ppo_config, ARGS.run_root / "tensorboard", base.LOWER_RECOVERED, base.UPPER_RECOVERED, env.device, lower_actor_lr=2.e-7, upper_actor_lr=1.e-5, lower_anchor_weight=1.0, lower_frozen=False, upper_action_bound=.35)
    if ARGS.checkpoint is not None:
        algo.load_s1r_checkpoint(ARGS.checkpoint.resolve(), load_optimizer=False)
    dump(ARGS.run_root / "s1zi_resolved_contract.json", resolved_contract(algo))
    return env, adapter, algo


def parameter_vector(module):
    return torch.cat([parameter.detach().flatten().cpu() for parameter in module.parameters()])


def smoke(env, adapter, algo) -> dict:
    before = {key: parameter_vector(algo.actors[key]) for key in algo.keys}
    obs = adapter.reset_all()
    obs, losses = algo.train_one_iteration(obs)
    finite = all(np.isfinite(value) for value in losses.values()) and all(bool(torch.isfinite(parameter).all()) for module in list(algo.actors.values()) + list(algo.critics.values()) for parameter in module.parameters())
    delta = {key: float(torch.linalg.vector_norm(parameter_vector(algo.actors[key]) - before[key])) for key in algo.keys}
    for actor in algo.actors.values():
        actor.zero_grad(set_to_none=True)
    anchor = torch.nn.functional.mse_loss(algo.actors["lower_body"].actor(obs["actor_obs_lower"]), algo.frozen_lower_reference(obs["actor_obs_lower"][:, :575]).detach())
    anchor.backward()
    anchor_grad = algo._grad_norm(algo.actors["lower_body"])
    for actor in algo.actors.values():
        actor.zero_grad(set_to_none=True)
    checkpoint = ARGS.run_root / "checkpoints" / "s1zi_smoke.pt"
    algo.save_checkpoint(checkpoint, {"kind": "s1zi_smoke"})
    probe = adapter.reset_all()
    with torch.no_grad():
        expected = algo.deterministic_actions(probe).clone()
    algo.load_s1r_checkpoint(checkpoint)
    with torch.no_grad():
        restored = algo.deterministic_actions(probe).clone()
    checkpoint_ok = bool(torch.equal(expected, restored))
    summary = dict(algo.last_rollout_summary)
    required = ("lower_reward_mean", "upper_reward_mean")
    result = {
        "status": "PASS" if finite and all(value > 0.0 for value in delta.values()) and anchor_grad > 0.0 and checkpoint_ok and all(key in summary for key in required) else "FAIL",
        "losses": losses, "actor_parameter_l2_change": delta, "gradient_finite": finite,
        "lower_anchor_gradient_l2": anchor_grad, "checkpoint": str(checkpoint.resolve()), "checkpoint_save_load": checkpoint_ok,
        "separate_critics": algo.critics["lower_body"] is not algo.critics["upper_body"], "separate_gae_and_rewards": all(key in summary for key in required), "rollout": {"num_envs": ARGS.num_envs, "steps_per_env": 24, "epochs": 3, "minibatches": 8},
    }
    dump(ARGS.run_root / "s1zi_smoke.json", result)
    return result


def pilot(env, adapter, algo) -> dict:
    checkpoints = ARGS.run_root / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    algo.save_checkpoint(checkpoints / "baseline_official_c1.pt", {"kind": "baseline_official_c1"})
    metrics_path = ARGS.run_root / "training_metrics.csv"
    metrics_path.unlink(missing_ok=True)
    status_path = ARGS.run_root / "pilot_status.json"
    start = time.monotonic()
    dump(status_path, {"status": "RUNNING", "wall_seconds": ARGS.wall_seconds, "physics": {"mass_kg": ARGS.box_mass, "friction": ARGS.box_friction}, "checkpoint_dir": str(checkpoints.resolve())})
    obs = adapter.reset_all()
    updates = 0
    while time.monotonic() - start < ARGS.wall_seconds:
        updates += 1
        obs, losses = algo.train_one_iteration(obs)
        if not all(np.isfinite(value) for value in losses.values()):
            raise RuntimeError("S1ZI_NAN_LOSS")
        telemetry = dict(algo.last_rollout_summary)
        append_csv(metrics_path, {"update": updates, "elapsed_wall_s": time.monotonic() - start, **losses, **telemetry})
        dump(ARGS.run_root / "latest_update.json", {"update": updates, "elapsed_wall_s": time.monotonic() - start, "loss": losses, "telemetry": telemetry})
        if updates % 5 == 0:
            algo.save_checkpoint(checkpoints / f"iteration_{updates:06d}.pt", {"update": updates, "loss": losses, "telemetry": telemetry})
    last = checkpoints / "last.pt"
    algo.save_checkpoint(last, {"kind": "last", "updates": updates, "telemetry": algo.last_rollout_summary})
    result = {"status": "COMPLETE", "updates": updates, "elapsed_wall_s": time.monotonic() - start, "last_checkpoint": str(last.resolve()), "metrics": str(metrics_path.resolve())}
    dump(status_path, result)
    return result


def camera_frame(env, view: str):
    import cv2
    center = (env.robot.data.root_pos_w[0, :3] + env.box.data.root_pos_w[0, :3]) * .5
    target = center + torch.tensor([0.0, 0.0, .55], device=env.device, dtype=torch.float32)
    if view == "FRONT":
        eye = center + torch.tensor([.15, -3.4, 1.35], device=env.device, dtype=torch.float32)
    else:
        eye = center + torch.tensor([-2.7, .10, 1.20], device=env.device, dtype=torch.float32)
    env.camera.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0))
    env.sim.render()
    env.camera.update(base.CONTROL_DT)
    rgb = env.camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)


def evaluate(env, adapter, algo) -> dict:
    if ARGS.checkpoint is None or not ARGS.checkpoint.is_file():
        raise RuntimeError("S1ZI_EVAL_CHECKPOINT_MISSING")
    import cv2
    algo.load_s1r_checkpoint(ARGS.checkpoint.resolve(), load_optimizer=False)
    adapter.reset_all()
    prefix = ARGS.run_root / f"{ARGS.condition}_GLOBAL"
    front_path = prefix.with_name(prefix.name + "_FRONT.mp4")
    side_path = prefix.with_name(prefix.name + "_SIDE.mp4")
    front_start = prefix.with_name(prefix.name + "_FRONT_START.png")
    side_start = prefix.with_name(prefix.name + "_SIDE_START.png")
    front_end = prefix.with_name(prefix.name + "_FRONT_END.png")
    side_end = prefix.with_name(prefix.name + "_SIDE_END.png")
    cv2.imwrite(str(front_start), camera_frame(env, "FRONT"))
    cv2.imwrite(str(side_start), camera_frame(env, "SIDE"))
    codec = cv2.VideoWriter_fourcc(*"mp4v")
    front_writer = cv2.VideoWriter(str(front_path), codec, 25.0, (640, 480))
    side_writer = cv2.VideoWriter(str(side_path), codec, 25.0, (640, 480))
    if not front_writer.isOpened() or not side_writer.isOpened():
        raise RuntimeError("S1ZI_EVAL_VIDEO_OPEN_FAILED")
    totals: dict[str, float] = {}
    fall_count = 0
    try:
        obs = adapter.reset_all()
        with torch.no_grad():
            for _step in range(ARGS.eval_steps):
                actions = algo.deterministic_actions(obs)
                obs, _rewards, dones, infos = adapter.step({"actions": actions})
                tele = infos["pre_reset_telemetry"]
                for name, value in tele.items():
                    if isinstance(value, torch.Tensor) and value.ndim >= 1:
                        totals[name] = totals.get(name, 0.0) + float(value[0])
                fall_count += int(infos["terminated"][0])
                front_writer.write(camera_frame(env, "FRONT"))
                side_writer.write(camera_frame(env, "SIDE"))
    finally:
        front_writer.release()
        side_writer.release()
    cv2.imwrite(str(front_end), camera_frame(env, "FRONT"))
    cv2.imwrite(str(side_end), camera_frame(env, "SIDE"))
    denominator = max(ARGS.eval_steps, 1)
    mean = lambda name: totals.get(name, 0.0) / denominator
    result = {
        "status": "PASS", "condition": ARGS.condition, "checkpoint": str(ARGS.checkpoint.resolve()), "physics": {"box_mass_kg": ARGS.box_mass, "box_ground_friction": ARGS.box_friction, "target_box_twist_B": [.3, 0., 0.]},
        "metrics": {"box_vx_mean": mean("box_vx"), "abs_box_vy_mean": abs(mean("box_vy")), "abs_box_wz_mean": abs(mean("box_wz")), "root_vx_mean": mean("base_vx"), "bilateral_pad_contact_fraction": mean("bilateral_pad_contact"), "left_pad_contact_fraction": mean("left_pad_contact"), "right_pad_contact_fraction": mean("right_pad_contact"), "illegal_wrist_contact_rate": mean("illegal_wrist_contact"), "illegal_forearm_contact_rate": mean("illegal_forearm_contact"), "illegal_body_contact_rate": mean("illegal_body_contact"), "illegal_leg_contact_rate": mean("illegal_leg_contact"), "fall_count": fall_count, "box_yaw_drift_deg_mean": math.degrees(abs(mean("box_yaw_drift_rad")))},
        "front_video": str(front_path.resolve()), "side_video": str(side_path.resolve()),
        "front_start": str(front_start.resolve()), "front_end": str(front_end.resolve()), "side_start": str(side_start.resolve()), "side_end": str(side_end.resolve()),
    }
    dump(ARGS.run_root / f"s1zi_eval_{ARGS.condition}.json", result)
    return result


def main() -> int:
    env = None
    try:
        env, adapter, algo = make()
        if ARGS.mode == "smoke":
            result = smoke(env, adapter, algo)
        elif ARGS.mode == "pilot":
            result = pilot(env, adapter, algo)
        else:
            result = evaluate(env, adapter, algo)
        print("S1ZI_RESULT=" + result["status"], flush=True)
        return 0 if result["status"] in ("PASS", "COMPLETE") else 2
    except BaseException as error:
        dump(ARGS.run_root / "s1zi_worker_failure.json", {"mode": ARGS.mode, "exception_type": type(error).__name__, "exception": repr(error), "traceback": traceback.format_exc()})
        print("S1ZI_RESULT=FAIL", flush=True)
        raise
    finally:
        if env is not None:
            env.close()
        base.s1.simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
