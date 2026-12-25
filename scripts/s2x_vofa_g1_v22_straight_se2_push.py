#!/usr/bin/env python3
"""S2X V22 fresh straight SE(2) push PPO.

This file is intentionally independent of the V21 task actor/checkpoints.  It
reuses only the audited V5 Isaac lifecycle and the frozen official G1 FALCON
ONNX controller.  The learned policy is a fresh 17-D high-level actor and an
asymmetric critic; no old task checkpoint is loaded.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import types
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
FAKEHAND_USD = Path("/root/autodl-tmp/robotics/runs/falcon_proven_cp1_vx_pos_0p3_canary_20260805_110734/artifacts/g1_usd/g1_29dof_fakehand.usd")
OLD_REF = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_baseline_contract_reset_v3_20260824/OLD_SPHERE_REFERENCE.json")
ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"

PHYSICS_DT = 0.005
CONTROL_DT = 0.020
DECIMATION = 4
NUM_JOINTS = 29
UPPER_DIM = 14
ACTION_DIM = 17
ACTOR_DIM = 83
# actor(83) + contact flags(2) + per-hand force vectors(6) + object COM(3)
# + mass(1) + box dimensions(3) + object linear/angular velocity(6) = 104.
CRITIC_DIM = 104
BOX_DIMS = (1.40, 0.70, 0.80)
BOX_MASS = 5.0
BOX_FRICTION = 0.15
BOX_CENTER = np.array([1.8, 0.0, 0.4], dtype=np.float32)
BOX_RBOX = 0.5 * math.sqrt(1.40 * 1.40 + 0.70 * 0.70)
ROOT_HEIGHT = 0.75
CONTACT_THRESHOLD_N = 0.25
ILLEGAL_TERMINATION_FORCE_N = 5.0
TEMPLATES = ("rear", "front", "right", "left")

sys.path.insert(0, str(REPO / "src"))
from falcon_g1.vofa_v21_contract import action_mapping, ORACLE_OPERATIONAL_BOUNDS  # noqa: E402


def _clean(x: Any) -> Any:
    import torch
    if isinstance(x, torch.Tensor):
        return _clean(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (np.integer, int, bool)) or x is None or isinstance(x, str):
        return x
    return str(x)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(value), indent=2, sort_keys=True) + "\n")


def append_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            w.writeheader()
        w.writerow(_clean(row))


def _load_scene(seed: int, num_envs: int, run_root: Path, scene_mode: str = "throughput"):
    """Load only the audited V5 scene, replacing its robot asset with raw fakehand."""
    old_argv = list(sys.argv)
    old_env = os.environ.get("S2X_V5_RESET_UPPER_OLD")
    sys.argv = [str(REPO / "scripts/s2x_vofa_g1_clean_teacher_v5.py"),
                "--mode", scene_mode, "--run-root", str(run_root / "_scene"),
                "--num-envs", str(num_envs), "--seed", str(seed), "--steps", "1"]
    os.environ["S2X_V5_RESET_UPPER_OLD"] = "0"
    spec = importlib.util.spec_from_file_location("s2x_v22_v5_scene", REPO / "scripts/s2x_vofa_g1_clean_teacher_v5.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("V22_V5_IMPORT_FAILED")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    sys.argv = old_argv
    if old_env is None:
        os.environ.pop("S2X_V5_RESET_UPPER_OLD", None)
    else:
        os.environ["S2X_V5_RESET_UPPER_OLD"] = old_env
    if not FAKEHAND_USD.is_file():
        raise FileNotFoundError(FAKEHAND_USD)
    mod.SPHERE_USD = FAKEHAND_USD
    cfg = mod.VofaG1TeacherFixedStraightEnvCfg()
    cfg.scene.num_envs = int(num_envs)
    cfg.terrain.num_envs = int(num_envs)
    cfg.seed = int(seed)
    cfg.episode_length_s = 30.0
    cfg.robot.spawn.usd_path = str(FAKEHAND_USD)
    env = mod.VofaG1TeacherFixedStraightEnv(cfg)
    env.low_policy = mod.OfficialOnnxBatch(ONNX)
    return mod, env


def _yaw_from_quat(q):
    import torch
    return torch.atan2(2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]),
                       1 - 2 * (q[..., 2] * q[..., 2] + q[..., 3] * q[..., 3]))


def _quat_rotate(q, v):
    import torch
    w, x, y, z = q.unbind(-1)
    qv = torch.stack((x, y, z), -1)
    uv = torch.cross(qv, v, dim=-1)
    uuv = torch.cross(qv, uv, dim=-1)
    return v + 2 * (w.unsqueeze(-1) * uv + uuv)


def _quat_rotate_inverse(q, v):
    return _quat_rotate(__import__("torch").cat((q[..., :1], -q[..., 1:]), -1), v)


def _quat_matrix(q):
    import torch
    w, x, y, z = q.unbind(-1)
    return torch.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w),
        2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w),
        2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)), -1)


def bind_v22(env, mod, seed: int = 42):
    """Bind V21's audited low-level lifecycle and replace its task boundary."""
    import torch
    from falcon_g1.cp1_7_training import build_actor_frame_torch
    from falcon_g1.cp1_policy import ISAACLAB_TO_OFFICIAL, OFFICIAL_TO_ISAACLAB
    from falcon_g1.cp1_runtime_constants import JOINT_POS_LOWER, JOINT_POS_UPPER
    from falcon_g1.vofa_v21_geometry import finite_face_metrics_torch
    # ``scripts`` is intentionally not a Python package in this repository;
    # load the audited V21 helper by path without changing package semantics.
    v21_spec = importlib.util.spec_from_file_location("s2x_v22_v21_helper", REPO / "scripts/s2x_vofa_g1_v21_train.py")
    if v21_spec is None or v21_spec.loader is None:
        raise RuntimeError("V22_V21_HELPER_IMPORT_FAILED")
    v21 = importlib.util.module_from_spec(v21_spec)
    sys.modules[v21_spec.name] = v21
    v21_spec.loader.exec_module(v21)

    # The V21 binder is used only for the already-audited reset/PD/ONNX path;
    # every V21 task observation, reset target and reward is replaced below.
    env = v21._bind_v21(env, mod, all_templates=True, seed=seed)
    env.v22_rng = torch.Generator(device=env.device); env.v22_rng.manual_seed(int(seed))
    env.v22_template = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    env.v22_goal_world = torch.zeros(env.num_envs, 3, device=env.device)
    env.v22_goal_yaw = torch.zeros(env.num_envs, device=env.device)
    env.v22_goal_prev = torch.zeros(env.num_envs, device=env.device)
    env.v22_bilateral_time = torch.zeros(env.num_envs, device=env.device)
    env.v22_bilateral_start_d = torch.zeros(env.num_envs, device=env.device)
    env.v22_success_time = torch.zeros(env.num_envs, device=env.device)
    env.v22_success = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    env.v22_s_max = 0.7
    env.v22_episode_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    env.v22_pusher_offsets = torch.tensor(((.098, -.01462729, .010), (.098, .01462729, .010)), device=env.device, dtype=torch.float32)
    env.v22_upper_nominal = env.old_upper.clone()
    env.v22_q_lower = torch.tensor(JOINT_POS_LOWER, device=env.device)[15:]
    env.v22_q_upper = torch.tensor(JOINT_POS_UPPER, device=env.device)[15:]
    env.v22_to_official = torch.tensor(ISAACLAB_TO_OFFICIAL, device=env.device, dtype=torch.long)
    env.v22_to_isaac = torch.tensor(OFFICIAL_TO_ISAACLAB, device=env.device, dtype=torch.long)
    base_reset = env._reset_idx

    def pusher_points(self):
        body_pos = self.robot.data.body_pos_w[:, [self.left_hand, self.right_hand]]
        body_q = self.robot.data.body_quat_w[:, [self.left_hand, self.right_hand]]
        return body_pos + _quat_rotate(body_q, self.v22_pusher_offsets.unsqueeze(0).expand(self.num_envs, -1, -1))

    def reset_idx(self, env_ids=None):
        base_reset(env_ids)
        if env_ids is None or len(env_ids) == self.num_envs:
            ids = self.robot._ALL_INDICES.to(device=self.device, dtype=torch.long)
        else:
            ids = env_ids.to(device=self.device, dtype=torch.long)
        n = int(ids.numel())
        tids = torch.randint(0, 4, (n,), generator=self.v22_rng, device=self.device)
        self.v22_template[ids] = tids
        origins = self.scene.env_origins[ids]
        box_pose = self.box.data.root_pose_w[ids].clone()
        box_pose[:, :3] = origins + box_pose.new_tensor([1.8, 0.0, 0.4])
        box_pose[:, 3:7] = box_pose.new_tensor([1., 0., 0., 0.])
        root = self.robot.data.root_pose_w[ids].clone()
        root[:, 2] = origins[:, 2] + .80
        root[:, 7:] = 0.
        hx, hy = BOX_DIMS[0] / 2., BOX_DIMS[1] / 2.
        tang = (torch.rand(n, generator=self.v22_rng, device=self.device) - .5) * .10
        gap_target = .08 + .10 * torch.rand(n, generator=self.v22_rng, device=self.device)
        yaw_jit = (torch.rand(n, generator=self.v22_rng, device=self.device) - .5) * math.radians(6.)
        for j in range(n):
            t = int(tids[j]); c = origins[j] + root.new_tensor([1.8, 0., 0.])
            if t == 0:  # rear (-x), robot faces +x
                root[j, :2] = c[:2] + root.new_tensor([-hx-.30, 0.]) + root.new_tensor([0., float(tang[j])]); yaw = float(yaw_jit[j])
            elif t == 1:  # front (+x), robot faces -x
                root[j, :2] = c[:2] + root.new_tensor([hx+.30, 0.]) + root.new_tensor([0., float(tang[j])]); yaw = math.pi + float(yaw_jit[j])
            elif t == 2:  # right (-y), robot faces +y
                root[j, :2] = c[:2] + root.new_tensor([float(tang[j]), -hy-.30]); yaw = math.pi/2 + float(yaw_jit[j])
            else:  # left (+y), robot faces -y
                root[j, :2] = c[:2] + root.new_tensor([float(tang[j]), hy+.30]); yaw = -math.pi/2 + float(yaw_jit[j])
            root[j, 3:7] = root.new_tensor([math.cos(yaw/2), 0., 0., math.sin(yaw/2)])
            # Straight goal is along the selected face's inward normal.
            inward = ((1., 0.) if t == 0 else (-1., 0.) if t == 1 else (0., 1.) if t == 2 else (0., -1.))
            s = .2 + (float(self.v22_s_max) - .2) * float(torch.rand((), generator=self.v22_rng, device=self.device))
            self.v22_goal_world[ids[j]] = box_pose[j, :3] + box_pose.new_tensor([inward[0]*s, inward[1]*s, 0.])
            self.v22_goal_yaw[ids[j]] = 0.
        self.robot.write_root_pose_to_sim(root[:, :7], ids)
        self.robot.write_root_velocity_to_sim(torch.zeros(n, 6, device=self.device), ids)
        self.box.write_root_pose_to_sim(box_pose[:, :7], ids)
        self.box.write_root_velocity_to_sim(torch.zeros(n, 6, device=self.device), ids)
        # Two-pass geometric placement: adjust the base along the face normal
        # so the actual pusher point starts in the requested 8--18 cm band.
        self.robot.write_data_to_sim(); self.box.write_data_to_sim()
        try: self.robot.update(0.0); self.box.update(0.0)
        except Exception: pass
        pp = self._sphere_centers()[ids]
        for j in range(n):
            t = int(tids[j]); inward = pp.new_tensor((1.,0.,0.) if t == 0 else (-1.,0.,0.) if t == 1 else (0.,1.,0.) if t == 2 else (0.,-1.,0.))
            face = box_pose[j, :3].clone(); face[:2] += face.new_tensor((hx,0.)) if t == 1 else face.new_tensor((-hx,0.)) if t == 0 else face.new_tensor((0.,hy)) if t == 3 else face.new_tensor((0.,-hy))
            gap = torch.dot(face - pp[j, 0], inward)
            root[j, :3] += -inward * (gap_target[j] - gap)
        self.robot.write_root_pose_to_sim(root[:, :7], ids); self.robot.write_data_to_sim()
        self.command[ids] = 0.; self.q_ref_upper[ids] = self.v22_upper_nominal[ids]
        self.raw_high_action[ids] = 0.; self.physical_high_action[ids] = 0.; self.previous_physical_high_action[ids] = 0.
        self.native_action[ids] = 0.; self.native_history[ids] = 0.; self.v21_last_q_target[ids] = 0.
        self.v22_goal_prev[ids] = torch.linalg.vector_norm(self.v22_goal_world[ids, :2] - box_pose[:, :2], dim=-1)
        self.v22_bilateral_time[ids] = 0.; self.v22_bilateral_start_d[ids] = self.v22_goal_prev[ids]
        self.v22_success_time[ids] = 0.
        self.v22_success[ids] = False
        self.v22_episode_steps[ids] = 0

    def patch_metrics(self, p):
        # pusher points are in world; finite_face_metrics_torch handles each
        # selected face and all vertical/tangential bounds.
        bq = self.box.data.root_quat_w; bp = self.box.data.root_pos_w
        local = _quat_rotate_inverse(bq[:, None, :].expand(-1, 2, -1), p - bp[:, None, :])
        return finite_face_metrics_torch(local, self.v22_template)

    def pre_physics(self, actions):
        if actions.shape[-1] != ACTION_DIM: raise RuntimeError(f"V22_ACTION_SHAPE:{tuple(actions.shape)}")
        self.raw_high_action = actions.clone(); self.previous_physical_high_action = self.physical_high_action.clone()
        mapped = action_mapping(actions, self.v22_upper_nominal, self.v22_q_lower, self.v22_q_upper, .25)
        self.command = mapped["physical_command"]; self.q_ref_upper = mapped["q_ref_upper"]
        self.physical_high_action = torch.cat((self.command, mapped["delta_upper"]), -1); self.clip_fraction = mapped["q_ref_clipped"].float()
        frame = self._native_frame(); self.native_history = torch.roll(self.native_history, shifts=-1, dims=1); self.native_history[:, -1] = frame
        self.native_action = self.low_policy(self.native_history.reshape(self.num_envs, -1))
        target = self.default.unsqueeze(0).expand(self.num_envs, -1).clone(); target[:, :15] = self.default[:15] + .25*self.native_action[:, :15]; target[:, 15:] = self.q_ref_upper + .25*self.native_action[:, 15:]
        self.v21_last_q_target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower); self.processed_actions = self.v21_last_q_target[:, self.to_isaac]

    def obs_pair(self):
        root_q = self.robot.data.root_quat_w; root_p = self.robot.data.root_pos_w; box_p = self.box.data.root_pos_w; box_q = self.box.data.root_quat_w
        p = self._sphere_centers(); p_rel = _quat_rotate_inverse(root_q[:, None, :].expand(-1,2,-1), p - box_p[:,None,:]).reshape(self.num_envs,6)
        root_r = _quat_matrix(root_q).reshape(self.num_envs,3,3); box_r = _quat_matrix(box_q).reshape(self.num_envs,3,3); obj_rot = torch.bmm(root_r.transpose(1,2), box_r).reshape(self.num_envs,9)
        goal_rel = _quat_rotate_inverse(root_q, self.v22_goal_world - box_p)
        yaw_root = _yaw_from_quat(root_q); yaw_box = _yaw_from_quat(box_q); ey = (self.v22_goal_yaw - yaw_box + math.pi) % (2*math.pi) - math.pi
        q = self.robot.data.joint_pos[:, self.to_official]; dq = self.robot.data.joint_vel[:, self.to_official]
        fvec, flags = self.contact_flags(); lin_b = _quat_rotate_inverse(root_q, self.box.data.root_lin_vel_w); ang_b = _quat_rotate_inverse(root_q, self.box.data.root_ang_vel_w)
        onehot = torch.nn.functional.one_hot(self.v22_template, num_classes=4).float()
        actor = torch.cat((self.robot.data.root_lin_vel_b, self.robot.data.root_ang_vel_b, self.robot.data.projected_gravity_b, self.physical_high_action, q[:,15:], dq[:,15:], p_rel, obj_rot, goal_rel[:,:2], torch.sin(ey).unsqueeze(-1), torch.cos(ey).unsqueeze(-1), lin_b, ang_b, onehot), -1)
        if actor.shape[-1] != ACTOR_DIM: raise RuntimeError(f"V22_ACTOR_OBS_DIM:{actor.shape}")
        com_b = _quat_rotate_inverse(root_q, box_p-root_p); dims = torch.tensor(BOX_DIMS, device=self.device).expand(self.num_envs,-1)
        critic = torch.cat((actor, flags.float(), fvec.reshape(self.num_envs,6), com_b, torch.full((self.num_envs,1), BOX_MASS, device=self.device), dims, lin_b, ang_b), -1)
        if critic.shape[-1] != CRITIC_DIM: raise RuntimeError(f"V22_CRITIC_OBS_DIM:{critic.shape}")
        return {"policy": actor, "critic": critic}

    def rewards(self):
        p = self._sphere_centers(); fm = self.patch_metrics(p); dpatch = fm["legal_patch_distance"]
        scores = torch.exp(-(dpatch/.30).square()); reach = 2*scores[:,0]*scores[:,1]/scores.sum(-1).clamp_min(1e-8)
        bp = self.box.data.root_pos_w; bq = self.box.data.root_quat_w; goal = self.v22_goal_world
        ep = goal[:,:2]-bp[:,:2]; dp = torch.linalg.vector_norm(ep, dim=-1); ye = (self.v22_goal_yaw-_yaw_from_quat(bq)+math.pi)%(2*math.pi)-math.pi
        D = dp + 2*BOX_RBOX*torch.sin(ye.abs()/2)
        progress = torch.clamp((self.v22_goal_prev-D)/.01, -1., 1.); self.v22_goal_prev = D.detach()
        fvec, flags = self.contact_flags(); bilat = flags[:,0]&flags[:,1]; self.v22_bilateral_time = torch.where(bilat, self.v22_bilateral_time+CONTROL_DT, torch.zeros_like(self.v22_bilateral_time))
        self.v22_bilateral_start_d = torch.where(bilat & (self.v22_bilateral_time <= CONTROL_DT+.001), D.detach(), self.v22_bilateral_start_d)
        pose = torch.exp(-(dp/.08).square()-(ye/.06).square()); speed = torch.linalg.vector_norm(self.box.data.root_lin_vel_w, dim=-1); yawrate = torch.abs(self.box.data.root_ang_vel_w[:,2])
        goal_stop = pose*torch.exp(-(speed/.10).square()-(yawrate/.12).square()); stall = ((self.v22_bilateral_time >= .5) & ((self.v22_bilateral_start_d-D) < .01)).float()
        smooth = torch.sum((self.physical_high_action-self.previous_physical_high_action).square(),-1); upper_reg = torch.sum((self.q_ref_upper-self.v22_upper_nominal).square(),-1)
        root_up = _quat_rotate(bq, torch.tensor([0.,0.,1.], device=self.device).expand(self.num_envs,-1)); tilt = torch.linalg.vector_norm(root_up[:,:2],dim=-1)
        illegal = torch.linalg.vector_norm(self._box_contact_matrix()[:, self.illegal_ids], dim=-1).amax(-1) if self.illegal_ids.numel() else torch.zeros(self.num_envs, device=self.device)
        reward = 4.*progress + .8*pose + .4*reach*(~bilat).float() + .2*bilat.float()*torch.clamp(progress,min=0.) + .5*goal_stop - .2*stall - .01*smooth - .002*upper_reg - .05*tilt.square() - 10.*(illegal>ILLEGAL_TERMINATION_FORCE_N).float()
        self.latest_terms = {"se2_progress":4.*progress,"terminal_pose":.8*pose,"precontact_reach":.4*reach*(~bilat).float(),"useful_contact":.2*bilat.float()*torch.clamp(progress,min=0.),"goal_stop":.5*goal_stop,"stall_penalty":-.2*stall,"action_rate":-.01*smooth,"upper_residual":-.002*upper_reg,"tilt":-.05*tilt.square(),"illegal":-10.*(illegal>ILLEGAL_TERMINATION_FORCE_N).float(),"total":reward}
        self.latest_metrics = {"left_contact":flags[:,0],"right_contact":flags[:,1],"bilateral_contact":bilat,"left_force":torch.linalg.vector_norm(fvec[:,0],dim=-1),"right_force":torch.linalg.vector_norm(fvec[:,1],dim=-1),"illegal_force":illegal,"goal_dp":dp,"goal_yaw":ye.abs(),"se2_error":D,"box_vx":self.box.data.root_lin_vel_w[:,0],"root_vx":self.robot.data.root_lin_vel_b[:,0],"reach":reach,"bilateral_duration":self.v22_bilateral_time,"face_distance_L":dpatch[:,0],"face_distance_R":dpatch[:,1],"upper_residual_norm":torch.linalg.vector_norm(self.q_ref_upper-self.v22_upper_nominal,dim=-1),"hl_vx":self.command[:,0],"hl_vy":self.command[:,1],"hl_wz":self.command[:,2]}
        return reward * CONTROL_DT

    def dones(self):
        grav = self.robot.data.projected_gravity_b; illegal = self.latest_metrics.get("illegal_force", torch.zeros(self.num_envs,device=self.device))
        terminated = (self.robot.data.root_pos_w[:,2] < .55) | (grav[:,2] > -.75) | (illegal > ILLEGAL_TERMINATION_FORCE_N)
        dp = self.latest_metrics.get("goal_dp", torch.full((self.num_envs,),99.,device=self.device)); ye = self.latest_metrics.get("goal_yaw", torch.full_like(dp,99.)); speed=torch.linalg.vector_norm(self.box.data.root_lin_vel_w,dim=-1); yr=torch.abs(self.box.data.root_ang_vel_w[:,2])
        success_now = (dp<=.04)&(ye<=.04)&(speed<=.08)&(yr<=.08)
        self.v22_success_time = torch.where(success_now, self.v22_success_time + CONTROL_DT, torch.zeros_like(self.v22_success_time))
        success = self.v22_success_time >= .20 - 1.0e-6
        self.v22_success = success
        return terminated, (self.episode_length_buf >= self.max_episode_length-1) | success

    env._reset_idx = types.MethodType(reset_idx, env); env._sphere_centers = types.MethodType(pusher_points, env); env.patch_metrics = types.MethodType(patch_metrics, env); env._pre_physics_step = types.MethodType(pre_physics, env); env.actor_critic_obs = types.MethodType(obs_pair, env); env._get_observations = lambda: env.actor_critic_obs(); env._get_rewards = types.MethodType(rewards, env); env._get_dones = types.MethodType(dones, env)
    return env


def gae(rewards, terminals, values, next_value, gamma=.995, lam=.95):
    import torch
    adv = torch.zeros_like(rewards); carry = torch.zeros_like(next_value)
    for t in reversed(range(rewards.shape[0])):
        mask = 1. - terminals[t]; nxt = next_value if t == rewards.shape[0]-1 else values[t+1]
        delta = rewards[t] + gamma*nxt*mask - values[t]; carry = delta + gamma*lam*mask*carry; adv[t] = carry
    return adv, adv + values


class V22Actor(__import__('torch').nn.Module):
    def __init__(self, logstd=-1.8):
        import torch.nn as nn, torch
        super().__init__(); self.net=nn.Sequential(nn.Linear(ACTOR_DIM,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,ACTION_DIM)); self.log_std=nn.Parameter(torch.full((ACTION_DIM,),float(logstd)))
    def forward(self,x): return self.net(x)
    def dist(self,x):
        import torch
        return torch.distributions.Normal(self(x),self.log_std.exp().expand_as(self(x)))
    def sample(self,x):
        import torch
        d=self.dist(x); z=d.rsample(); a=torch.tanh(z); return a,(d.log_prob(z)-torch.log(1-a.square()+1e-6)).sum(-1)
    def log_prob(self,x,a):
        import torch
        a=a.clamp(-1+1e-6,1-1e-6); z=.5*(torch.log1p(a)-torch.log1p(-a)); d=self.dist(x); return (d.log_prob(z)-torch.log(1-a.square()+1e-6)).sum(-1)


class V22Critic(__import__('torch').nn.Module):
    def __init__(self):
        import torch.nn as nn
        super().__init__(); self.net=nn.Sequential(nn.Linear(CRITIC_DIM,256),nn.ELU(),nn.Linear(256,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,1))
    def forward(self,x): return self.net(x).squeeze(-1)


def train(args):
    import torch
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    mod, env = _load_scene(args.seed,args.num_envs,args.run_root,"throughput"); env=bind_v22(env,mod,args.seed); obs,_=env.reset(seed=args.seed)
    actor,critic=V22Actor().to(env.device),V22Critic().to(env.device); opt_a=torch.optim.Adam(actor.parameters(),lr=1e-4); opt_c=torch.optim.Adam(critic.parameters(),lr=1e-4)
    contract={"campaign":"S2X_V22A_STRAIGHT_SE2_PUSH_FRESH_PPO100","fresh_initialization":True,"old_task_checkpoints_loaded":False,"asset":{"robot_usd":str(FAKEHAND_USD),"box_dims_m":BOX_DIMS,"mass_kg":BOX_MASS,"floor_friction":BOX_FRICTION},"low_level":{"official_onnx":str(ONNX),"onnx_sha256":ONNX_SHA,"frozen":True,"falcon_hz":50,"physics_hz":200,"history":5,"action_scale":.25,"walking_flag":1,"root_height_m":ROOT_HEIGHT},"high_level":{"actor_obs_dim":ACTOR_DIM,"critic_obs_dim":CRITIC_DIM,"action_dim":ACTION_DIM,"mlp_actor":[ACTOR_DIM,256,128,128,ACTION_DIM],"mlp_critic":[CRITIC_DIM,256,256,128,1],"fields":["base state","upper q/dq","L/R hand relative face","box state","goal SE2","template one-hot"],"mapping":"[vx,vy,wz,delta_upper14]"},"ppo":{"lr_actor":1e-4,"lr_critic":1e-4,"gamma":.995,"gae_lambda":.95,"clip":.2,"horizon":32,"epochs":5,"entropy":.002,"initial_logstd":-1.8},"reset":{"face_templates":list(TEMPLATES),"pusher_face_gap_m":[.08,.18],"tangential_offset_m":.05,"relative_yaw_deg":3,"episode_length_s":30},"reward":{"se2_error":"dp+2*rbox*sin(|dtheta|/2)","progress":4.0,"terminal_pose":.8,"precontact_reach":.4,"useful_contact":.2,"goal_stop":.5,"stall":-.2,"action_rate":-.01,"upper_residual":-.002,"tilt":"small","success":"dp<=.04,dtheta<=.04,speed<=.08,yaw_rate<=.08 for .2s"}}
    write_json(args.run_root/"V22_CONTRACT.json",contract); torch.save({"update":0,"actor":actor.state_dict(),"critic":critic.state_dict(),"contract":contract},args.run_root/"checkpoint_update_0000.pt")
    metrics=args.run_root/"training_metrics.csv"; horizon=32
    for update in range(1,args.updates+1):
        env.v22_s_max=.7 if update<=35 else 1.2 if update<=70 else 2.0
        store={k:[] for k in ("oa","oc","a","lp","v","r","term")}; accum={}
        with torch.no_grad():
            for _ in range(horizon):
                a,lp=actor.sample(obs["policy"]); value=critic(obs["critic"]); nxt,r,term,trunc,_=env.step(a)
                for k,x in (("oa",obs["policy"]),("oc",obs["critic"]),("a",a),("lp",lp),("v",value),("r",r),("term",term.float())): store[k].append(x.clone())
                for k,x in env.latest_metrics.items():
                    if isinstance(x,torch.Tensor) and x.ndim==1: accum.setdefault(k,[]).append(float(x.float().mean()))
                obs=nxt
        with torch.no_grad(): nv=critic(obs["critic"])
        st={k:torch.stack(v) for k,v in store.items()}; adv,ret=gae(st["r"],st["term"],st["v"],nv); adv=(adv-adv.mean())/(adv.std()+1e-8); flat={k:v.reshape((-1,)+v.shape[2:]) for k,v in st.items()}; af,rf=adv.reshape(-1),ret.reshape(-1); n=af.numel(); finite=True; la_val=lc_val=0.
        for _ in range(5):
            for idx in torch.randperm(n,device=env.device).chunk(4):
                la=-(torch.minimum((actor.log_prob(flat["oa"][idx],flat["a"][idx])-flat["lp"][idx]).exp()*af[idx],((actor.log_prob(flat["oa"][idx],flat["a"][idx])-flat["lp"][idx]).exp()).clamp(.8,1.2)*af[idx])).mean(); lc=.5*(critic(flat["oc"][idx])-rf[idx]).square().mean(); opt_a.zero_grad(set_to_none=True); la.backward(); ga=torch.nn.utils.clip_grad_norm_(actor.parameters(),1.0); opt_a.step(); opt_c.zero_grad(set_to_none=True); lc.backward(); gc=torch.nn.utils.clip_grad_norm_(critic.parameters(),1.0); opt_c.step(); finite &= bool(torch.isfinite(la)&torch.isfinite(lc)&torch.isfinite(ga)&torch.isfinite(gc)); la_val=float(la.detach());lc_val=float(lc.detach())
        row={"update":update,"mean_reward":float(st["r"].mean()),"se2_error":float(np.mean(accum.get("se2_error",[0]))),"goal_dp":float(np.mean(accum.get("goal_dp",[0]))),"goal_yaw":float(np.mean(accum.get("goal_yaw",[0]))),"reach":float(np.mean(accum.get("reach",[0]))),"bilateral_fraction":float(np.mean(accum.get("bilateral_contact",[0]))),"bilateral_duration":float(np.mean(accum.get("bilateral_duration",[0]))),"box_vx":float(np.mean(accum.get("box_vx",[0]))),"root_vx":float(np.mean(accum.get("root_vx",[0]))),"left_distance":float(np.mean(accum.get("face_distance_L",[0]))),"right_distance":float(np.mean(accum.get("face_distance_R",[0]))),"illegal_rate":float(np.mean([x>ILLEGAL_TERMINATION_FORCE_N for x in accum.get("illegal_force",[0])])),"finite":finite,"actor_loss":la_val,"critic_loss":lc_val,"s_max":env.v22_s_max}
        append_csv(metrics,row); print(json.dumps(_clean(row)),flush=True)
        if update%args.save_every==0 or update==args.updates: torch.save({"update":update,"actor":actor.state_dict(),"critic":critic.state_dict(),"optimizer_actor":opt_a.state_dict(),"optimizer_critic":opt_c.state_dict(),"contract":contract},args.run_root/f"checkpoint_update_{update:04d}.pt")
        if not finite: raise RuntimeError(f"V22_NONFINITE_UPDATE:{update}")
    write_json(args.run_root/"V22_TRAIN_RESULT.json",{"status":"PASS","updates":args.updates,"metrics":str(metrics),"best_checkpoint":str(args.run_root/f"checkpoint_update_{args.updates:04d}.pt")}); env.close(); mod.simulation_app.close(); return 0


def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("smoke","train"),required=True);p.add_argument("--run-root",type=Path,required=True);p.add_argument("--num-envs",type=int,default=64);p.add_argument("--updates",type=int,default=2);p.add_argument("--save-every",type=int,default=10);p.add_argument("--seed",type=int,default=42);a=p.parse_args();a.run_root=a.run_root.resolve();a.run_root.mkdir(parents=True,exist_ok=True);a.updates=min(a.updates,2) if a.mode=="smoke" else a.updates;return train(a)


if __name__=="__main__": raise SystemExit(main())
