#!/usr/bin/env python3
"""Fresh S2X-V21 teacher PPO (capsule asset, frozen official FALCON).

This runner is deliberately separate from V5/V20 training.  It imports only
the audited V5 *scene/lifecycle* and replaces the high-level observation,
action, reset, and reward boundary with the V21 template-conditioned SE(2)
contract.  No task checkpoint is loaded; the 80/94-D teacher is always fresh.

Use ``--mode smoke --updates 2`` after the V21 no-training gates.  ``train``
is capped by ``--updates`` (normally 100).  The simulator is imported lazily
so ``python -m py_compile`` works on machines without Isaac Lab.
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
CAPSULE_USD = REPO / ".cache/s2u_g_realistic_pusher/g1_usd/g1_29dof_realistic_capsule_pusher.usda"
OLD_REF = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_baseline_contract_reset_v3_20260824/OLD_SPHERE_REFERENCE.json")
ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"

sys.path.insert(0, str(REPO / "src"))
from falcon_g1.vofa_v21_contract import (  # noqa: E402
    BOX_DIMS_M, BOX_FRICTION, BOX_MASS_KG, HIGH_ACTION_DIM, ORACLE_OPERATIONAL_BOUNDS,
    P0_TWISTS, TEMPLATES, V21Actor, V21Critic, V21PPOConfig, contract_snapshot,
    harmonic_reach,
)
from falcon_g1.vofa_v21_geometry import RESET_BASE_FACE_STANDOFF_M  # noqa: E402


def _jsonable(x: Any) -> Any:
    import torch
    if isinstance(x, torch.Tensor):
        return _jsonable(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (np.integer, int, bool)) or x is None or isinstance(x, str):
        return x
    return str(x)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(value), indent=2, sort_keys=True) + "\n")


def _append_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if f.tell() == 0:
            writer.writeheader()
        writer.writerow(_jsonable(row))


def _load_v5(seed: int, num_envs: int, run_root: Path, scene_mode: str = "throughput"):
    """Import the audited scene without importing any V5 task actor/checkpoint."""
    old_argv = list(sys.argv)
    old_env = os.environ.get("S2X_V5_RESET_UPPER_OLD")
    # V5's module parser/AppLauncher is intentionally used only to construct
    # the official Isaac lifecycle.  Throughput mode creates no cameras.
    sys.argv = [str(REPO / "scripts/s2x_vofa_g1_clean_teacher_v5.py"),
                "--mode", scene_mode, "--run-root", str(run_root / "_scene"),
                "--num-envs", str(num_envs), "--seed", str(seed), "--steps", "1"]
    os.environ["S2X_V5_RESET_UPPER_OLD"] = "0"
    spec = importlib.util.spec_from_file_location("s2x_v21_v5_scene", REPO / "scripts/s2x_vofa_g1_clean_teacher_v5.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("V5_IMPORT_FAILED")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    sys.argv = old_argv
    if old_env is None:
        os.environ.pop("S2X_V5_RESET_UPPER_OLD", None)
    else:
        os.environ["S2X_V5_RESET_UPPER_OLD"] = old_env

    # Mutate only the asset path/endpoint offsets.  The low-level ONNX,
    # history builder, PD gains, joint order, and 29-D composition stay in V5.
    mod.SPHERE_USD = CAPSULE_USD
    mod.SPHERE_OFFSETS = ((.065, -.01462729, .010), (.065, .01462729, .010))
    cfg = mod.VofaG1TeacherFixedStraightEnvCfg()
    cfg.scene.num_envs = int(num_envs)
    cfg.terrain.num_envs = int(num_envs)
    cfg.seed = int(seed)
    cfg.robot.spawn.usd_path = str(CAPSULE_USD)
    env = mod.VofaG1TeacherFixedStraightEnv(cfg)
    env.low_policy = mod.OfficialOnnxBatch(ONNX)
    env.sphere_offsets = env.sphere_offsets.new_tensor(mod.SPHERE_OFFSETS)
    return mod, env


def _yaw_from_quat(q):
    # Isaac uses scalar-first quaternions.
    import torch
    return torch.atan2(2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]),
                       1 - 2 * (q[..., 2] * q[..., 2] + q[..., 3] * q[..., 3]))


def _bind_v21(env, mod, *, all_templates: bool = False, seed: int = 42):
    """Attach V21 methods to an already-created official scene."""
    import torch
    from falcon_g1.cp1_7_training import build_actor_frame_torch
    from falcon_g1.vofa_v21_contract import action_mapping
    from falcon_g1.vofa_v21_geometry import parse_capsule_usd

    env.v21_all_templates = bool(all_templates)
    env.v21_template = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    env.v21_uB = torch.zeros(env.num_envs, 3, device=env.device)
    env.v21_goal_yaw = torch.zeros(env.num_envs, device=env.device)
    env.v21_goal_error_prev = torch.zeros(env.num_envs, device=env.device)
    env.v21_rng = torch.Generator(device=env.device)
    env.v21_rng.manual_seed(int(seed))
    env.v21_nominal_upper = env.old_upper.clone()
    env.v21_q_lower = env.q_lower[15:].clone()
    env.v21_q_upper = env.q_upper[15:].clone()
    env.v21_goal_world = torch.zeros(env.num_envs, 3, device=env.device)
    env.v21_face_yaw = torch.zeros(env.num_envs, device=env.device)
    env.v21_last_q_target = torch.zeros(env.num_envs, 29, device=env.device)
    # Read the authored composed capsule gprim once; runtime support points
    # use these values instead of a link-center approximation.
    _cg = parse_capsule_usd(CAPSULE_USD, "left")
    env.v21_capsule_spine_m = float(_cg.spine_height_m)
    env.v21_capsule_radius_m = float(_cg.radius_m)
    env.v21_capsule_local_offset = torch.tensor(_cg.local_translate, device=env.device, dtype=torch.float32)
    env.v21_capsule_axis_local = torch.tensor(_cg.world_axis, device=env.device, dtype=torch.float32)
    # Resettable telemetry/state buffers are explicit so subset resets cannot
    # inherit contact, reward-progress, or success state from another episode.
    env.v21_contact_history = torch.zeros(env.num_envs, 2, dtype=torch.bool, device=env.device)
    env.v21_reward_history = torch.zeros(env.num_envs, device=env.device)
    env.v21_success = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    env.v21_reset_initial_metrics = {}

    # Tables are kept in source order, matching primitive_contract.yaml.
    choices = []
    for name in TEMPLATES:
        choices.append([tuple(float(v) for v in t) for t in P0_TWISTS[name]])
    env.v21_twist_choices = choices

    old_reset = mod.VofaG1TeacherFixedStraightEnv._reset_idx
    old_sphere_centers = env._sphere_centers

    def reset_idx(self, env_ids=None):
        # Let the verified lifecycle clear scene buffers first, then replace
        # only task pose/goal fields.  This preserves subset-reset semantics.
        old_reset(self, env_ids)
        if env_ids is None or len(env_ids) == self.num_envs:
            ids = self.robot._ALL_INDICES.to(device=self.device, dtype=torch.long)
        else:
            ids = env_ids.to(device=self.device, dtype=torch.long)
        n = int(ids.numel())
        if self.v21_all_templates:
            tids = torch.randint(0, len(TEMPLATES), (n,), generator=self.v21_rng, device=self.device)
        else:
            tids = torch.zeros(n, dtype=torch.long, device=self.device)  # rear canonical
        self.v21_template[ids] = tids

        # Keep box fixed at the canonical world pose; put base .30m outside
        # the selected face and face it.  This is a work-zone reset, not a
        # bilateral-contact initializer.
        origins = self.scene.env_origins[ids]
        box_pose = self.box.data.root_pose_w[ids].clone()
        box_pose[:, :3] = origins + box_pose.new_tensor([1.8, 0.0, 0.4])
        box_pose[:, 3:7] = box_pose.new_tensor([1.0, 0.0, 0.0, 0.0])
        root_pose = self.robot.data.root_pose_w[ids].clone()
        root_pose[:, 2] = root_pose.new_tensor(.80) + origins[:, 2]
        root_pose[:, 3:7] = root_pose.new_tensor([1.0, 0.0, 0.0, 0.0])
        hx, hy = BOX_DIMS_M[0] / 2, BOX_DIMS_M[1] / 2
        for j in range(n):
            t = int(tids[j])
            standoff = RESET_BASE_FACE_STANDOFF_M
            if t == 0:  # rear (-x), face yaw 0
                root_pose[j, :2] = origins[j, :2] + root_pose.new_tensor([1.8 - hx - standoff, 0.0]); yaw = 0.0
            elif t == 1:  # front (+x), face yaw pi
                root_pose[j, :2] = origins[j, :2] + root_pose.new_tensor([1.8 + hx + standoff, 0.0]); yaw = math.pi
            elif t == 2:  # right (-y), face yaw +pi/2
                root_pose[j, :2] = origins[j, :2] + root_pose.new_tensor([1.8, -hy - standoff]); yaw = math.pi / 2
            else:  # left (+y), face yaw -pi/2
                root_pose[j, :2] = origins[j, :2] + root_pose.new_tensor([1.8, hy + standoff]); yaw = -math.pi / 2
            root_pose[j, 3:7] = root_pose.new_tensor([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
            self.v21_face_yaw[ids[j]] = yaw
            # Pick one registered P0 primitive for this lambda.
            idx = int(torch.randint(0, len(self.v21_twist_choices[t]), (1,), generator=self.v21_rng, device=self.device))
            self.v21_uB[ids[j]] = self.v21_uB.new_tensor(self.v21_twist_choices[t][idx])
            vx, vy, wz = self.v21_twist_choices[t][idx]
            dt = .5; th = wz * dt
            if abs(wz) < 1e-9:
                dx, dy = vx * dt, vy * dt
            else:
                dx = (math.sin(th) * vx + (math.cos(th) - 1) * vy) / wz
                dy = ((1 - math.cos(th)) * vx + math.sin(th) * vy) / wz
            # P0 is expressed in the selected face/canonical frame.  Rotate
            # its planar displacement and yaw back to world coordinates; this
            # keeps left/right/front templates genuinely distinct.
            cface, sface = math.cos(yaw), math.sin(yaw)
            dxw, dyw = cface * dx - sface * dy, sface * dx + cface * dy
            self.v21_goal_world[ids[j]] = box_pose[j, :3] + box_pose.new_tensor([dxw, dyw, 0.0])
            self.v21_goal_yaw[ids[j]] = yaw + th
        self.robot.write_root_pose_to_sim(root_pose[:, :7], ids)
        self.robot.write_root_velocity_to_sim(torch.zeros(n, 6, device=self.device), ids)
        self.box.write_root_pose_to_sim(box_pose[:, :7], ids)
        self.box.write_root_velocity_to_sim(torch.zeros(n, 6, device=self.device), ids)
        # V21B reset contract: synchronize the actual upper articulation with
        # the configured nominal reference before any ONNX inference.
        q_official = self.robot.data.joint_pos[ids][:, self.to_official].clone()
        q_official[:, 15:] = self.v21_nominal_upper[ids]
        q_isaac = q_official[:, self.to_isaac]
        self.robot.write_joint_state_to_sim(q_isaac, torch.zeros_like(q_isaac), None, ids)
        self.command[ids] = 0.0
        self.q_ref_upper[ids] = self.v21_nominal_upper[ids]
        self.raw_high_action[ids] = 0.0
        self.physical_high_action[ids] = 0.0
        self.previous_physical_high_action[ids] = 0.0
        self.native_action[ids] = 0.0
        # The final PD target is part of the reset state, not an uninitialised
        # all-zero telemetry placeholder.  Keep it in official joint order,
        # matching q_ref_upper and the first native action computation.
        self.v21_last_q_target[ids] = q_official
        self.native_history[ids] = 0.0
        self.clip_fraction[ids] = 0.0
        self.v21_goal_error_prev[ids] = torch.linalg.vector_norm(self.v21_goal_world[ids, :2] - box_pose[:, :2], dim=-1)
        self.v21_contact_history[ids] = False
        self.v21_reward_history[ids] = 0.0
        self.v21_success[ids] = False
        self.robot.write_data_to_sim(); self.box.write_data_to_sim()
        # Fill all five native history slots with the same post-reset frame;
        # zero-filling here would mix an old/default q state into the first tick.
        frame0 = self._native_frame()[ids].detach()
        self.native_history[ids] = frame0.unsqueeze(1).expand(-1, self.native_history.shape[1], -1)
        q_err = torch.max(torch.abs(self.robot.data.joint_pos[ids][:, self.to_official][:, 15:] - self.q_ref_upper[ids]), dim=-1).values
        if bool(torch.any(q_err > 1.0e-5)):
            raise RuntimeError(f"V21B_RESET_UPPER_Q_MISMATCH:{float(q_err.max())}")

    def sphere_centers(self):
        """Return composed capsule support points, not link/centerline points."""
        body_pos = self.robot.data.body_pos_w[:, [self.left_hand, self.right_hand]]
        body_q = self.robot.data.body_quat_w[:, [self.left_hand, self.right_hand]]
        # The two hand transforms are the capsule parent links; the gprim
        # local translation/axis come from the approved USD contract.
        off = self.sphere_offsets.unsqueeze(0).expand(self.num_envs, -1, -1)
        center = body_pos + mod.quat_rotate(body_q, off)
        axis_local = self.v21_capsule_axis_local.view(1, 1, 3).expand(self.num_envs, 2, -1)
        axis = mod.quat_rotate(body_q, axis_local)
        face_normals_local = torch.tensor([(-1., 0., 0.), (1., 0., 0.), (0., -1., 0.), (0., 1., 0.)], device=self.device, dtype=center.dtype)
        n_world = mod.quat_rotate(self.box.data.root_quat_w, face_normals_local[self.v21_template])
        toward = -n_world
        dot = (axis * toward[:, None, :]).sum(-1)
        sign = torch.where(dot < 0., -torch.ones_like(dot), torch.ones_like(dot))
        return center + 0.5 * self.v21_capsule_spine_m * sign[..., None] * axis + self.v21_capsule_radius_m * toward[:, None, :]

    def face_distance(self, sphere):
        """Return shared finite 3-D legal-patch distances."""
        from falcon_g1.vofa_v21_geometry import finite_face_metrics_torch
        box_q = self.box.data.root_quat_w; box_p = self.box.data.root_pos_w
        local = mod.quat_rotate_inverse(box_q[:, None, :].expand(-1, sphere.shape[1], -1), sphere - box_p[:, None, :])
        return finite_face_metrics_torch(local, self.v21_template)["legal_patch_distance"]

    def filtered_hand_forces(self):
        """Return per-pusher force from independent box-filtered sensors.

        Isaac Lab versions expose a force matrix with either ``(N,B,M,3)`` or
        ``(N,M,3)`` shape.  Each V21B sensor has exactly one pusher body and
        filters only ``Box``; summing contact slots therefore preserves the
        box-specific vector without mixing wrist/ground/self contacts.
        """
        import torch
        def one(sensor):
            m = sensor.data.force_matrix_w
            if m is None:
                return torch.zeros(self.num_envs, 3, device=self.device)
            if m.ndim == 2 and m.shape[-1] == 3:
                return m
            if m.ndim >= 3 and m.shape[-1] == 3:
                return m.reshape(self.num_envs, -1, 3).sum(dim=1)
            raise RuntimeError(f"V21B_FILTERED_FORCE_SHAPE:{tuple(m.shape)}")
        return torch.stack((one(self.left_box_contact), one(self.right_box_contact)), dim=1)

    def contact_flags(self):
        forces = self.filtered_hand_forces()
        flags = torch.linalg.vector_norm(forces, dim=-1) > .25
        return forces, flags

    def native_frame(self):
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        return build_actor_frame_torch({
            "actions": self.native_action, "base_ang_vel": self.robot.data.root_ang_vel_b,
            "command_ang_vel": self.command[:, 2:3], "command_base_height": torch.full((self.num_envs, 1), .75, device=self.device),
            "command_lin_vel": self.command[:, :2], "command_stand": torch.ones((self.num_envs, 1), device=self.device),
            "command_waist_dofs": torch.zeros((self.num_envs, 3), device=self.device),
            "dof_pos": q - self.default, "dof_vel": dq,
            "projected_gravity": self.robot.data.projected_gravity_b, "ref_upper_dof_pos": self.q_ref_upper,
        })

    def pre_physics(self, actions):
        if actions.shape[-1] != 17:
            raise RuntimeError(f"V21_ACTION_SHAPE:{tuple(actions.shape)}")
        self.raw_high_action = actions.clone()
        self.previous_physical_high_action = self.physical_high_action.clone()
        mapped = action_mapping(actions, self.v21_nominal_upper, self.v21_q_lower, self.v21_q_upper, .25)
        self.command = mapped["physical_command"]
        self.q_ref_upper = mapped["q_ref_upper"]
        self.physical_high_action = torch.cat((self.command, mapped["delta_upper"]), dim=-1)
        self.clip_fraction = mapped["q_ref_clipped"].float()
        frame = self._native_frame()
        self.native_history = torch.roll(self.native_history, shifts=-1, dims=1); self.native_history[:, -1] = frame
        self.native_action = self.low_policy(self.native_history.reshape(self.num_envs, -1))
        target = self.default.unsqueeze(0).expand(self.num_envs, -1).clone()
        target[:, :15] = self.default[:15] + .25 * self.native_action[:, :15]
        target[:, 15:] = self.q_ref_upper + .25 * self.native_action[:, 15:]
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        self.v21_last_q_target = target
        self.processed_actions = target[:, self.to_isaac]

    def observations(self):
        root_p, root_q = self.robot.data.root_pos_w, self.robot.data.root_quat_w
        box_p, box_q = self.box.data.root_pos_w, self.box.data.root_quat_w
        sphere = self._sphere_centers()
        sphere_rel = mod.quat_rotate_inverse(root_q[:, None, :].expand(-1, 2, -1), sphere - box_p[:, None, :]).reshape(self.num_envs, 6)
        root_rot = mod.quat_matrix(root_q).reshape(self.num_envs, 3, 3)
        box_rot = mod.quat_matrix(box_q).reshape(self.num_envs, 3, 3)
        obj_rot = torch.bmm(root_rot.transpose(1, 2), box_rot).reshape(self.num_envs, 9)
        goal_rel = mod.quat_rotate_inverse(root_q, self.v21_goal_world - box_p)
        yaw_root = _yaw_from_quat(root_q); yaw_box = _yaw_from_quat(box_q)
        e_yaw = self.v21_goal_yaw - (yaw_box - yaw_root)
        e_yaw = (e_yaw + math.pi) % (2 * math.pi) - math.pi
        goal_se2 = torch.cat((goal_rel[:, :2], torch.sin(e_yaw).unsqueeze(-1), torch.cos(e_yaw).unsqueeze(-1)), -1)
        q = self.robot.data.joint_pos[:, self.to_official]; dq = self.robot.data.joint_vel[:, self.to_official]
        onehot = torch.nn.functional.one_hot(self.v21_template, num_classes=4).float()
        obs = torch.cat((self.robot.data.root_lin_vel_b, self.robot.data.root_ang_vel_b, self.robot.data.projected_gravity_b,
                         self.physical_high_action, q[:, 15:], dq[:, 15:], sphere_rel, obj_rot, goal_se2,
                         self.v21_uB, onehot), -1)
        if obs.shape[-1] != 80: raise RuntimeError(f"V21_ACTOR_OBS_DIM:{obs.shape}")
        _, hand_flags = self.contact_flags()
        cflag = hand_flags.any(dim=-1).float().unsqueeze(-1)
        obj_com = mod.quat_rotate_inverse(root_q, box_p - root_p)
        obj_lin = mod.quat_rotate_inverse(root_q, self.box.data.root_lin_vel_w)
        obj_ang = mod.quat_rotate_inverse(root_q, self.box.data.root_ang_vel_w)
        critic = torch.cat((obs, cflag, obj_com, torch.full((self.num_envs, 1), BOX_MASS_KG, device=self.device),
                            torch.tensor(BOX_DIMS_M, device=self.device).expand(self.num_envs, -1), obj_lin, obj_ang), -1)
        if critic.shape[-1] != 94: raise RuntimeError(f"V21_CRITIC_OBS_DIM:{critic.shape}")
        return {"policy": obs, "critic": critic}

    def rewards(self):
        from falcon_g1.vofa_v21_geometry import CONTACT_FACE_BAND_M, finite_face_metrics_torch
        sphere = self._sphere_centers(); dpatch = self.face_distance(sphere)
        scores = torch.exp(-dpatch.square() / (.30 ** 2)); face = 2 * scores[:, 0] * scores[:, 1] / scores.sum(-1).clamp_min(1e-8)
        box_p, box_q = self.box.data.root_pos_w, self.box.data.root_quat_w
        goal_d = torch.linalg.vector_norm(self.v21_goal_world[:, :2] - box_p[:, :2], dim=-1)
        yaw_err = self.v21_goal_yaw - _yaw_from_quat(box_q)
        yaw_err = (yaw_err + math.pi) % (2 * math.pi) - math.pi
        goal = torch.exp(-goal_d.square() - (1 - torch.cos(yaw_err)))
        progress = torch.clamp((self.v21_goal_error_prev - goal_d) / (.15 * .02), -1., 1.)
        self.v21_goal_error_prev = goal_d.detach()
        mat = self._box_contact_matrix(); filtered_vec, hand_flags = self.contact_flags()
        f = torch.linalg.vector_norm(filtered_vec, dim=-1); left, right = hand_flags[:, 0], hand_flags[:, 1]
        # Contact-point APIs are not consistently exposed by the supported
        # Isaac version.  Use the composed capsule support point plus an
        # explicit selected-face band for classification, while retaining the
        # independent force-matrix sensors as the true-contact source.
        box_local = mod.quat_rotate_inverse(
            self.box.data.root_quat_w[:, None, :].expand(-1, sphere.shape[1], -1),
            sphere - self.box.data.root_pos_w[:, None, :])
        fm = finite_face_metrics_torch(box_local, self.v21_template)
        face_band = fm["dn"] <= CONTACT_FACE_BAND_M
        phys_inside = fm["physical_face_inside"] & face_band
        legal_inside = fm["legal_patch_inside"] & face_band
        selected_left, selected_right = left & phys_inside[:, 0], right & phys_inside[:, 1]
        legal_left, legal_right = left & legal_inside[:, 0], right & legal_inside[:, 1]
        bilateral = legal_left & legal_right
        illegal = torch.linalg.vector_norm(mat[:, self.illegal_ids], dim=-1).amax(-1) if self.illegal_ids.numel() else torch.zeros(self.num_envs, device=self.device)
        box_up = mod.quat_rotate(box_q, torch.tensor([0., 0., 1.], device=self.device).expand(self.num_envs, -1)); tilt = torch.linalg.vector_norm(box_up[:, :2], dim=-1)
        smooth = torch.sum((self.physical_high_action - self.previous_physical_high_action).square(), -1)
        reward = face + 2.0 * goal + .5 * progress + .1 * bilateral.float() - .01 * smooth - .1 * tilt - 5.0 * (illegal > mod.ILLEGAL_TERMINATION_FORCE_N).float()
        self.latest_terms = {"face_reach": face, "goal": goal, "goal_progress": progress, "bilateral": bilateral.float(), "smooth_penalty": -.01 * smooth, "tilt_penalty": -.1 * tilt, "illegal_penalty": -5. * (illegal > mod.ILLEGAL_TERMINATION_FORCE_N).float(), "total": reward}
        # Geometric reach and filtered physical contact are deliberately separate.
        self.v21_contact_history = torch.stack((left, right), dim=-1)
        self.v21_reward_history = reward.detach()
        self.latest_metrics = {"left_contact": left, "right_contact": right, "bilateral_contact": bilateral, "true_box_contact_left": left, "true_box_contact_right": right, "true_selected_face_contact_left": selected_left, "true_selected_face_contact_right": selected_right, "selected_face_contact": selected_left | selected_right, "legal_selected_face_contact_left": legal_left, "legal_selected_face_contact_right": legal_right, "legal_selected_face_contact": legal_left | legal_right, "true_legal_bilateral_contact": bilateral, "contact_point_proxy_used": True, "left_force": f[:, 0], "right_force": f[:, 1], "left_force_vec": filtered_vec[:, 0], "right_force_vec": filtered_vec[:, 1], "filtered_normal_contact_force_w": filtered_vec, "illegal_force": illegal, "left_distance": dpatch[:, 0], "right_distance": dpatch[:, 1], "geometric_reach": face, "capsule_radius_m": torch.full((self.num_envs,), self.v21_capsule_radius_m, device=self.device), "goal_distance": goal_d, "box_vx": self.box.data.root_lin_vel_w[:, 0], "root_vx": self.robot.data.root_lin_vel_b[:, 0], "face_reach": face, "normal_gap_L": fm["normal_gap"][:, 0], "normal_gap_R": fm["normal_gap"][:, 1], "tangent_overflow_L": fm["tangent_overflow"][:, 0], "tangent_overflow_R": fm["tangent_overflow"][:, 1], "vertical_overflow_L": fm["vertical_overflow"][:, 0], "vertical_overflow_R": fm["vertical_overflow"][:, 1]}
        return reward

    def dones(self):
        grav = self.robot.data.projected_gravity_b; illegal = self.latest_metrics.get("illegal_force", torch.zeros(self.num_envs, device=self.device))
        terminated = (self.robot.data.root_pos_w[:, 2] < .55) | (grav[:, 2] > -.75) | (illegal > mod.ILLEGAL_TERMINATION_FORCE_N)
        truncated = self.episode_length_buf >= self.max_episode_length - 1
        return terminated, truncated

    env._reset_idx = types.MethodType(reset_idx, env)
    env._sphere_centers = types.MethodType(sphere_centers, env)
    env.face_distance = types.MethodType(face_distance, env)
    env.filtered_hand_forces = types.MethodType(filtered_hand_forces, env)
    env.contact_flags = types.MethodType(contact_flags, env)
    env._pre_physics_step = types.MethodType(pre_physics, env)
    env.actor_critic_obs = types.MethodType(observations, env)
    env._get_observations = lambda: {"policy": env.actor_critic_obs()["policy"], "critic": env.actor_critic_obs()["critic"]}
    # Avoid evaluating observations twice in one call.
    def get_obs():
        return env.actor_critic_obs()
    env._get_observations = get_obs
    env._get_rewards = types.MethodType(rewards, env)
    env._get_dones = types.MethodType(dones, env)
    return env


def gae(rewards, terminals, values, next_value, gamma, lam):
    import torch
    adv = torch.zeros_like(rewards); carry = torch.zeros_like(next_value)
    for t in reversed(range(rewards.shape[0])):
        mask = 1.0 - terminals[t]
        nxt = next_value if t == rewards.shape[0] - 1 else values[t + 1]
        delta = rewards[t] + gamma * nxt * mask - values[t]
        carry = delta + gamma * lam * mask * carry; adv[t] = carry
    return adv, adv + values


def train(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    mod, env = _load_v5(args.seed, args.num_envs, args.run_root)
    env = _bind_v21(env, mod, all_templates=args.all_templates, seed=args.seed)
    obs, _ = env.reset(seed=args.seed)
    actor, critic = V21Actor().to(env.device), V21Critic().to(env.device)
    cfg = V21PPOConfig(); opt_a = torch.optim.Adam(actor.parameters(), lr=cfg.actor_lr); opt_c = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    contract = contract_snapshot(); contract.update({"fresh_initialization": True, "old_task_checkpoints_loaded": False, "capsule_asset": str(CAPSULE_USD), "official_onnx": str(ONNX), "official_onnx_sha256": ONNX_SHA, "num_envs": args.num_envs, "updates": args.updates, "templates": "all" if args.all_templates else "rear_canonical"})
    _write_json(args.run_root / "V21_CONTRACT.json", contract)
    torch.save({"update": 0, "actor": actor.state_dict(), "critic": critic.state_dict(), "contract": contract}, args.run_root / "checkpoint_update_0000.pt")
    metrics_path = args.run_root / "training_metrics.csv"
    for update in range(1, args.updates + 1):
        store = {k: [] for k in ("oa", "oc", "a", "lp", "v", "r", "term")}; accum: dict[str, list[float]] = {}
        with torch.no_grad():
            for _ in range(cfg.horizon):
                bounded, lp = actor.sample(obs["policy"]); value = critic(obs["critic"])
                nxt, reward, term, trunc, _ = env.step(bounded)
                store["oa"].append(obs["policy"].clone()); store["oc"].append(obs["critic"].clone()); store["a"].append(bounded.clone()); store["lp"].append(lp.clone()); store["v"].append(value.clone()); store["r"].append(reward.clone()); store["term"].append(term.float().clone())
                for k, v in env.latest_metrics.items():
                    if isinstance(v, torch.Tensor) and v.ndim == 1: accum.setdefault(k, []).append(float(v.float().mean()))
                obs = nxt
        with torch.no_grad(): next_v = critic(obs["critic"])
        stack = {k: torch.stack(v) for k, v in store.items()}; adv, ret = gae(stack["r"], stack["term"], stack["v"], next_v, cfg.gamma, cfg.gae_lambda); adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        flat = {k: v.reshape((-1,) + v.shape[2:]) for k, v in stack.items()}; af, rf = adv.reshape(-1), ret.reshape(-1); n = af.numel(); finite = True; last = {}
        for _ in range(cfg.mini_epochs):
            for idx in torch.randperm(n, device=env.device).chunk(cfg.mini_batches):
                lp_new = actor.log_prob(flat["oa"][idx], flat["a"][idx]); ratio = (lp_new - flat["lp"][idx]).exp(); surr = torch.minimum(ratio * af[idx], ratio.clamp(1 - cfg.clip_param, 1 + cfg.clip_param) * af[idx]); la = -surr.mean(); lc = .5 * (critic(flat["oc"][idx]) - rf[idx]).square().mean()
                opt_a.zero_grad(set_to_none=True); la.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0); opt_a.step()
                opt_c.zero_grad(set_to_none=True); lc.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0); opt_c.step()
                finite &= bool(torch.isfinite(la) and torch.isfinite(lc)); last = {"actor_loss": float(la.detach()), "critic_loss": float(lc.detach())}
        row = {"update": update, "mean_reward": float(stack["r"].mean()), "face_reach": float(np.mean(accum.get("face_reach", [0]))), "goal_distance": float(np.mean(accum.get("goal_distance", [0]))), "bilateral_fraction": float(np.mean(accum.get("bilateral_contact", [0]))), "left_distance": float(np.mean(accum.get("left_distance", [0]))), "right_distance": float(np.mean(accum.get("right_distance", [0]))), "root_vx": float(np.mean(accum.get("root_vx", [0]))), "box_vx": float(np.mean(accum.get("box_vx", [0]))), "illegal_rate": float(np.mean([x > mod.ILLEGAL_TERMINATION_FORCE_N for x in accum.get("illegal_force", [0])])), "finite": finite, **last}
        _append_csv(metrics_path, row); print(json.dumps(_jsonable(row)), flush=True)
        if update % args.save_every == 0 or update == args.updates:
            torch.save({"update": update, "actor": actor.state_dict(), "critic": critic.state_dict(), "optimizer_actor": opt_a.state_dict(), "optimizer_critic": opt_c.state_dict(), "contract": contract}, args.run_root / f"checkpoint_update_{update:04d}.pt")
        if not finite: raise RuntimeError(f"V21_NONFINITE_UPDATE:{update}")
    result = {"status": "PASS", "updates": args.updates, "fresh_initialization": True, "metrics": str(metrics_path), "best_checkpoint": str(args.run_root / f"checkpoint_update_{args.updates:04d}.pt")}
    _write_json(args.run_root / "V21_TRAIN_RESULT.json", result); env.close(); mod.simulation_app.close(); return result


def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("--mode", choices=("smoke", "train"), required=True); p.add_argument("--run-root", type=Path, required=True); p.add_argument("--num-envs", type=int, default=64); p.add_argument("--updates", type=int, default=2); p.add_argument("--save-every", type=int, default=20); p.add_argument("--seed", type=int, default=42); p.add_argument("--all-templates", action="store_true")
    args = p.parse_args(); args.run_root = args.run_root.resolve(); args.run_root.mkdir(parents=True, exist_ok=True)
    if not CAPSULE_USD.is_file(): raise FileNotFoundError(CAPSULE_USD)
    if args.mode == "smoke": args.updates = min(args.updates, 2)
    return 0 if train(args).get("status") == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
