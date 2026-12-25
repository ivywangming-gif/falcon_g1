#!/usr/bin/env python3
"""S2X V13 Stage-A contact-transition teacher.

V13 is intentionally isolated from V12 checkpoints.  It fixes only the
released observation normalization/filter contract and adds progress-rate
shaping from the correct pushing side to the contact stance.  Upper residuals
remain frozen in Stage A.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
V12_PATH = REPO / "scripts/s2x_vofa_g1_v12_acquisition_rebuild.py"
RUN_DEFAULT = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v13_contact_transition_20260825")
DT = 0.02
GAMMA = 0.995
W_BASE = 0.5
W_FACE = 0.25
D_CONTACT = 1.0273992624769213
ORACLE_FRONT_FACE_REACH = 0.3273992624769213
FACE_PATCH_MARGIN_TANGENT = 0.05
FACE_PATCH_MARGIN_VERTICAL = 0.05
SPHERE_RADIUS_M = 0.032
FACE_BOX_DIMS = (1.40, 0.70, 0.80)
FACE_NAMES = ("-X", "+X", "-Y", "+Y")


def make_stage_b_actor(v9):
    """Build the narrowly authorized Stage-B actor.

    Stage A hard-masks the proximal-arm output rows.  After deterministic
    contact and a non-zero contact trend, V13 permits only those existing
    eight proximal residuals to be released; vy remains hard zero and wrists
    remain outside the high-level action.
    """
    import torch

    class StageBActor(v9.V9Actor):
        def __init__(self):
            super().__init__()
            with torch.no_grad():
                final = self.network[-1]
                # Start the newly released residual at the approved center;
                # exploration uses the locked V9 init log-std, not a jump in q_ref.
                final.weight[1].zero_(); final.bias[1].zero_()
                final.weight[3:].zero_(); final.bias[3:].zero_()
                self.log_std[1].fill_(-20.0); self.log_std[3:].fill_(-2.9)

        def forward(self, x):
            out = self.network(x)
            return torch.cat((out[..., :1], torch.zeros_like(out[..., 1:2]), out[..., 2:]), dim=-1)

        def distribution(self, x):
            mean = self(x)
            logstd = self.log_std.clone()
            logstd[1] = -20.0
            return torch.distributions.Normal(mean, logstd.exp().expand_as(mean))

        def deterministic(self, x):
            return self(x)

        def freeze_stage1_rows(self):
            with torch.no_grad():
                self.network[-1].weight[1].zero_()
                self.network[-1].bias[1].zero_()
                self.log_std[1].fill_(-20.0)

    return StageBActor()


def load_v12():
    spec = importlib.util.spec_from_file_location("s2x_v12_for_v13", V12_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("V13_V12_IMPORT_FAILED")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def clean(v):
    import torch
    if isinstance(v, torch.Tensor):
        return clean(v.detach().cpu().tolist())
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, (int, bool, str)) or v is None:
        return v
    return str(v)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n")


def quat_rotate_inverse(q, v):
    """Scalar-first quaternion inverse rotation, batched over any prefix."""
    import torch
    w, x, y, z = q.unbind(-1)
    qv = torch.stack((-x, -y, -z), dim=-1)
    t = 2.0 * torch.cross(qv, v, dim=-1)
    return v + w.unsqueeze(-1) * t + torch.cross(qv, t, dim=-1)


def quat_matrix(q):
    import torch
    w, x, y, z = q.unbind(-1)
    return torch.stack((
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
    ), dim=-1)


def face_contact_geometry(env, margin_tangent_m, margin_vertical_m,
                          base_to_pusher_reach_m, pre_offset_m=0.15):
    """Vectorized goal-conditioned rectangular face geometry.

    This is intentionally separate from the legacy center-radius geometry.
    Margins and the measured base-to-pusher reach are required inputs when
    face mode is enabled; no unverified geometry constants are silently used.
    Return order matches :func:`contact_geometry` so the Stage-A reward hook
    remains unchanged.
    """
    import torch
    if margin_tangent_m is None or margin_vertical_m is None or base_to_pusher_reach_m is None:
        raise ValueError("FACE_CAPTURE_REQUIRES_REGISTERED_MARGINS_AND_REACH")
    if margin_tangent_m < 0 or margin_vertical_m < 0 or base_to_pusher_reach_m <= 0 or pre_offset_m < 0:
        raise ValueError("invalid face geometry contract values")
    nenv = env.num_envs
    device = env.device
    box3 = env.box.data.root_pos_w
    box = box3[:, :2]
    goal = env.v9_goal[:, :2]
    gvec = goal - box
    g = gvec / torch.linalg.vector_norm(gvec, dim=-1, keepdim=True).clamp_min(1e-8)
    g3 = torch.cat((g, torch.zeros((nenv, 1), device=device, dtype=g.dtype)), dim=-1)
    rot = quat_matrix(env.box.data.root_quat_w).reshape(nenv, 3, 3)
    normals_local = torch.tensor(((-1., 0., 0.), (1., 0., 0.), (0., -1., 0.), (0., 1., 0.)), device=device, dtype=box3.dtype)
    normals_world = torch.einsum("nij,kj->nki", rot, normals_local)
    face_scores = (normals_world * (-g3[:, None, :])).sum(-1)
    face_idx = face_scores.argmax(-1)  # fixed order gives deterministic ties
    axis_table = torch.tensor((0, 0, 1, 1), device=device, dtype=torch.long)
    sign_table = torch.tensor((-1., 1., -1., 1.), device=device, dtype=box3.dtype)
    axis = axis_table[face_idx]
    sign = sign_table[face_idx]
    nlocal = normals_local[face_idx]
    nworld = normals_world[torch.arange(nenv, device=device), face_idx]
    half = box3.new_tensor((.70, .35, .40))
    half_axis = half[axis]
    face_center = box3 + torch.bmm(rot, (nlocal * half_axis[:, None]).unsqueeze(-1)).squeeze(-1)
    tangent_axis = torch.where(axis == 0, torch.ones_like(axis), torch.zeros_like(axis))
    tangent_half = half[tangent_axis] - float(margin_tangent_m)
    vertical_half = half[2] - float(margin_vertical_m)
    if bool((tangent_half <= 0).any()) or bool(vertical_half <= 0):
        raise ValueError("FACE_CAPTURE_MARGIN_REMOVES_PATCH")

    sphere = env._sphere_centers()
    local = torch.einsum("nij,nkj->nki", rot.transpose(1, 2), sphere - box3[:, None, :])
    gather_axis = axis[:, None, None].expand(-1, sphere.shape[1], 1)
    gather_tangent = tangent_axis[:, None, None].expand(-1, sphere.shape[1], 1)
    axis_coord = local.gather(-1, gather_axis).squeeze(-1)
    tangent_coord = local.gather(-1, gather_tangent).squeeze(-1)
    face_coord = sign[:, None] * half_axis[:, None]
    nearest = local.clone()
    nearest.scatter_(-1, gather_axis, face_coord.unsqueeze(-1).expand(-1, sphere.shape[1], -1))
    nearest_tangent = tangent_coord.clamp(-tangent_half[:, None], tangent_half[:, None])
    nearest.scatter_(-1, gather_tangent, nearest_tangent.unsqueeze(-1))
    nearest[:, :, 2] = local[:, :, 2].clamp(-vertical_half, vertical_half)
    center_dist = torch.linalg.vector_norm(local - nearest, dim=-1)
    sphere_radius = float(getattr(env, "sphere_radius_m", 0.032))
    surface_dist = (center_dist - sphere_radius).clamp_min(0.)
    normal_gap = sign[:, None] * (axis_coord - face_coord)
    inside_patch = (tangent_coord.abs() <= tangent_half[:, None]) & (local[:, :, 2].abs() <= vertical_half)
    # Contact stance is measured at the robot base, while patch progress is
    # measured at the actual sphere surface.  Both targets follow the box.
    p_contact = face_center + nworld * float(base_to_pusher_reach_m)
    p_pre = p_contact + nworld * float(pre_offset_m)
    root = env.robot.data.root_pos_w[:, :2]
    cd = torch.linalg.vector_norm(root - p_contact[:, :2], dim=-1)
    dpre = torch.linalg.vector_norm(root - p_pre[:, :2], dim=-1)
    matrix = env._box_contact_matrix()
    pair = matrix[:, [env.left_contact_id, env.right_contact_id]]
    fn = torch.linalg.vector_norm(pair, dim=-1)
    left, right = fn[:, 0] > .25, fn[:, 1] > .25
    no_contact, bilateral = ~(left | right), left & right
    phi_each = torch.exp(-((surface_dist / .30) ** 2))
    face_phi = 2. * phi_each[:, 0] * phi_each[:, 1] / (phi_each.sum(-1).clamp_min(1e-8))
    # Convert the bilateral potential back to an equivalent distance so the
    # existing finite-difference (previous-current) shaping remains positive
    # while both pushers approach the patch.
    face = 0.30 * torch.sqrt((-torch.log(face_phi.clamp_min(1e-8))).clamp_min(0.0))
    env.v13_face_selected_idx = face_idx
    env.v13_face_index = face_idx
    # Keep the hot path device-resident.  Human-readable names are derived
    # from ``selected_face_idx`` by the evaluator/report writer, not copied to
    # CPU every 50-Hz training step.
    if nenv <= 4:
        env.v13_face_selected_name = tuple(FACE_NAMES[int(i)] for i in face_idx.detach().cpu().tolist())
    env.v13_face_normal_world = nworld
    env.v13_face_center_world = face_center
    env.v13_face_p_contact = p_contact
    env.v13_face_p_pre = p_pre
    env.v13_face_patch_distance = surface_dist
    # Compatibility aliases used by the aggregate training telemetry path.
    env.v13_face_surface_gaps = surface_dist
    env.v13_face_index = face_idx
    env.v13_face_patch_inside = inside_patch
    env.v13_face_normal_gap = normal_gap
    env.v13_face_phi = face_phi
    env.latest_metrics["selected_face_idx"] = face_idx
    env.latest_metrics["face_patch_distance_left"] = surface_dist[:, 0]
    env.latest_metrics["face_patch_distance_right"] = surface_dist[:, 1]
    env.latest_metrics["face_patch_phi"] = face_phi
    env.latest_metrics["face_normal_gap_left"] = normal_gap[:, 0]
    env.latest_metrics["face_normal_gap_right"] = normal_gap[:, 1]
    env.latest_metrics["face_patch_inside"] = inside_patch.all(-1)
    return cd, face, dpre, no_contact, bilateral


def install_v13(env, v12, base_weight=W_BASE, face_capture=False,
                face_margin_tangent_m=None, face_margin_vertical_m=None,
                base_to_pusher_reach_m=None, face_pre_offset_m=0.15):
    """Install filtered/scaled actor observation and Stage-A rewards."""
    import torch

    v9 = env._v12_v9
    env.v13_face_capture = bool(face_capture)
    env.v13_face_margin_tangent_m = face_margin_tangent_m
    env.v13_face_margin_vertical_m = face_margin_vertical_m
    env.v13_base_to_pusher_reach_m = base_to_pusher_reach_m
    env.v13_face_pre_offset_m = float(face_pre_offset_m)
    geometry_fn = (lambda e: face_contact_geometry(
        e, face_margin_tangent_m, face_margin_vertical_m,
        base_to_pusher_reach_m, face_pre_offset_m
    )) if face_capture else contact_geometry
    env.v13_base_weight = float(base_weight)
    env.v13_lin_filter = torch.zeros((env.num_envs, 3), device=env.device)
    env.v13_ang_filter = torch.zeros((env.num_envs, 3), device=env.device)
    env.v13_prev_contact_d = torch.zeros(env.num_envs, device=env.device)
    env.v13_prev_face = torch.zeros(env.num_envs, device=env.device)
    env.v13_prev_face_phi = torch.zeros(env.num_envs, device=env.device)
    env.v13_prev_no_contact = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    env.v13_prev_bilateral = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    old_reset = env._reset_idx

    def reset_v13(self, env_ids=None):
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(-1)
        old_reset(ids)
        # Released filter is a first-order state.  Seed it with the reset
        # measurement, avoiding a synthetic zero-velocity impulse on reset.
        cur_l = self.robot.data.root_lin_vel_b[ids]
        cur_a = self.robot.data.root_ang_vel_b[ids]
        self.v13_lin_filter[ids] = cur_l
        self.v13_ang_filter[ids] = cur_a
        dpre, _ = v12._v12_geometry(self)
        cd, face, _, _, _ = geometry_fn(self)
        self.v13_prev_contact_d[ids] = cd[ids]
        self.v13_prev_face[ids] = face[ids]
        if self.v13_face_capture:
            self.v13_prev_face_phi[ids] = self.v13_face_phi[ids]
        self.v13_prev_no_contact[ids] = True
        self.v13_prev_bilateral[ids] = False

    env._reset_idx = types.MethodType(reset_v13, env)

    def obs_v13(self):
        root_p, root_q = self.robot.data.root_pos_w, self.robot.data.root_quat_w
        box_p, box_q = self.box.data.root_pos_w, self.box.data.root_quat_w
        sphere = self._sphere_centers()
        rel = quat_rotate_inverse(root_q[:, None, :].expand(-1, 2, -1), sphere - box_p[:, None, :]).reshape(self.num_envs, 6)
        rot_root = quat_matrix(root_q).reshape(self.num_envs, 3, 3)
        rot_box = quat_matrix(box_q).reshape(self.num_envs, 3, 3)
        obj_rot = torch.bmm(rot_root.transpose(1, 2), rot_box).reshape(self.num_envs, 9)
        goal_rel = quat_rotate_inverse(root_q, self.v9_goal - root_p)[:, :2] * 0.2
        cur_l = self.robot.data.root_lin_vel_b
        cur_a = self.robot.data.root_ang_vel_b
        self.v13_lin_filter = 0.1 * cur_l + 0.9 * self.v13_lin_filter
        self.v13_ang_filter = 0.1 * cur_a + 0.9 * self.v13_ang_filter
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        ix = torch.as_tensor(v9.PROXIMAL_ARM_UPPER_INDICES, device=self.device)
        actor = v9.build_v9_actor_observation({
            "base_linear_velocity_b": self.v13_lin_filter,
            "base_angular_velocity_b": self.v13_ang_filter,
            "projected_gravity_b": self.robot.data.projected_gravity_b,
            "previous_raw_high_level_action": self.raw_high_action,
            # Released q-position semantics are unresolved; preserve the
            # actual absolute-q field and register that fact in the contract.
            "proximal_arm_q": q[:, 15:][:, ix],
            "proximal_arm_dq": dq[:, 15:][:, ix] * 0.1,
            "left_right_ee_object_relative_position_b": rel,
            "object_rotation_matrix_b": obj_rot,
            "relative_goal_xy_b": goal_rel,
        })
        matrix = self._box_contact_matrix()
        pair = matrix[:, [self.left_contact_id, self.right_contact_id]]
        force = torch.linalg.vector_norm(pair, dim=-1)
        flag = (force.amax(-1) > 0.25).float().unsqueeze(-1)
        obj_com = quat_rotate_inverse(root_q, box_p - root_p)
        lin = quat_rotate_inverse(root_q, self.box.data.root_lin_vel_w)
        ang = quat_rotate_inverse(root_q, self.box.data.root_ang_vel_w)
        critic = v9.build_v9_critic_observation(actor, {
            "object_contact_flag": flag,
            "object_com_b": obj_com,
            "object_mass_kg": self.v9_mass[:, None],
            "object_dimensions_m": torch.tensor(v9.BOX_DIMS, device=self.device).expand(self.num_envs, -1),
            "object_linear_velocity_b": lin,
            "object_angular_velocity_b": ang,
        })
        return actor, critic

    def obs_method(self):
        a, c = obs_v13(self)
        return {"policy": a, "critic": c}

    env.actor_critic_obs = types.MethodType(obs_v13, env)
    env._get_observations = types.MethodType(obs_method, env)

    base_reward = env._v11_base_reward

    def reward_v13(self):
        base = base_reward()
        cd, face, dpre, no_contact, bilateral = geometry_fn(self)
        eligible = no_contact & (dpre < 0.60) & (~self.v13_prev_bilateral)
        rb = ((self.v13_prev_contact_d - cd) / (0.30 * DT)).clamp(-1., 1.)
        if self.v13_face_capture:
            # The face term is explicitly a finite difference of the
            # bilateral harmonic proximity potential, not an absolute reward
            # for standing near a patch.
            rf = ((self.v13_face_phi - self.v13_prev_face_phi) / (0.30 * DT)).clamp(-1., 1.)
        else:
            rf = ((self.v13_prev_face - face) / (0.30 * DT)).clamp(-1., 1.)
        rb = torch.where(eligible, rb, torch.zeros_like(rb))
        rf = torch.where(eligible, rf, torch.zeros_like(rf))
        wb, wf = self.v13_base_weight * rb, W_FACE * rf
        self.v13_prev_contact_d = cd.detach()
        self.v13_prev_face = face.detach()
        if self.v13_face_capture:
            self.v13_prev_face_phi = self.v13_face_phi.detach()
        self.v13_prev_no_contact = no_contact.detach()
        self.v13_prev_bilateral = self.v13_prev_bilateral | bilateral.detach()
        self.latest_terms["contact_base_progress_raw"] = rb
        self.latest_terms["contact_base_progress_weighted"] = wb
        self.latest_terms["face_progress_raw"] = rf
        self.latest_terms["face_progress_weighted"] = wf
        self.latest_terms["contact_stance_distance"] = cd
        self.latest_terms["face_patch_distance"] = face
        self.latest_terms["pre_push_distance"] = dpre
        self.latest_metrics["contact_stance_distance"] = cd
        self.latest_metrics["face_patch_distance"] = face
        self.latest_metrics["pre_push_distance"] = dpre
        if self.v13_face_capture:
            self.latest_terms["selected_face_idx"] = self.v13_face_selected_idx.float()
            self.latest_terms["face_patch_distance_left"] = self.v13_face_patch_distance[:, 0]
            self.latest_terms["face_patch_distance_right"] = self.v13_face_patch_distance[:, 1]
            self.latest_terms["face_patch_phi"] = self.v13_face_phi
            self.latest_terms["face_normal_gap_left"] = self.v13_face_normal_gap[:, 0]
            self.latest_terms["face_normal_gap_right"] = self.v13_face_normal_gap[:, 1]
            self.latest_metrics["selected_face_idx"] = self.v13_face_selected_idx
            self.latest_metrics["face_patch_distance_left"] = self.v13_face_patch_distance[:, 0]
            self.latest_metrics["face_patch_distance_right"] = self.v13_face_patch_distance[:, 1]
            self.latest_metrics["face_patch_phi"] = self.v13_face_phi
        return base + DT * (wb + wf)

    env._get_rewards = types.MethodType(reward_v13, env)
    env.reset(seed=42)
    return env


def contact_geometry(env):
    import torch
    root = env.robot.data.root_pos_w[:, :2]
    box3 = env.box.data.root_pos_w
    box = box3[:, :2]
    goal = env.v9_goal[:, :2]
    gvec = goal - box
    g = gvec / torch.linalg.vector_norm(gvec, dim=-1, keepdim=True).clamp_min(1e-8)
    pcontact = box - D_CONTACT * g
    cd = torch.linalg.vector_norm(root - pcontact, dim=-1)
    dpre, _ = env._v12_v9._v12_geometry(env) if hasattr(env._v12_v9, "_v12_geometry") else (cd, cd)
    # Use the current V12 pre-push distance independently of its old reward.
    dpre = torch.linalg.vector_norm(root - (box - (D_CONTACT + .15) * g), dim=-1)
    sphere = env._sphere_centers()
    # A rectangular patch on the face opposite the desired motion.  Distances
    # are computed to the closest point of that face patch, not to a fixed
    # world contact point.
    half_x, half_y, half_z = .70, .35, .40
    gx, gy = g[:, 0].abs(), g[:, 1].abs()
    xface = box[:, 0] - torch.sign(g[:, 0]) * half_x
    yface = box[:, 1] - torch.sign(g[:, 1]) * half_y
    use_x = gx >= gy
    px = torch.minimum(torch.maximum(sphere[..., 0], box[:, None, 0] - half_x), box[:, None, 0] + half_x)
    py = torch.minimum(torch.maximum(sphere[..., 1], box[:, None, 1] - half_y), box[:, None, 1] + half_y)
    pz = torch.minimum(torch.maximum(sphere[..., 2], box3[:, None, 2] - half_z), box3[:, None, 2] + half_z)
    target_x = torch.where(use_x[:, None], xface[:, None], px)
    target_y = torch.where(use_x[:, None], py, yface[:, None])
    target_z = pz
    face_each = torch.linalg.vector_norm(sphere - torch.stack((target_x, target_y, target_z), dim=-1), dim=-1)
    face = 2 * face_each[:, 0] * face_each[:, 1] / (face_each.sum(-1).clamp_min(1e-8))
    matrix = env._box_contact_matrix()
    pair = matrix[:, [env.left_contact_id, env.right_contact_id]]
    fn = torch.linalg.vector_norm(pair, dim=-1)
    left, right = fn[:, 0] > .25, fn[:, 1] > .25
    return cd, face, dpre, ~(left | right), left & right


def train(args):
    import torch
    from torch import optim
    v12 = load_v12()
    root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    ns = types.SimpleNamespace(num_envs=args.num_envs, seed=args.seed, candidate="v11a")
    v11 = v12.load_v11()
    env = v12.build_env(ns, "train", root, v11)
    if args.face_capture:
        if args.face_margin_tangent_m is None or args.face_margin_vertical_m is None or args.base_to_pusher_reach_m is None:
            raise RuntimeError("FACE_CAPTURE_REQUIRES_EXPLICIT_MARGIN_AND_REACH")
    env = install_v13(
        env, v12, args.base_weight,
        face_capture=args.face_capture,
        face_margin_tangent_m=args.face_margin_tangent_m,
        face_margin_vertical_m=args.face_margin_vertical_m,
        base_to_pusher_reach_m=args.base_to_pusher_reach_m,
        face_pre_offset_m=args.face_pre_offset_m,
    )
    v9 = env._v12_v9
    actor = (make_stage_b_actor(v9) if getattr(args, "stage_b", False) else v12.make_v12_actor(v9)).to(env.device)
    critic = v9.V9Critic().to(env.device)
    cfg = v9.V9PPOConfig()
    oa = optim.Adam(actor.parameters(), lr=cfg.actor_lr)
    oc = optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    resume_payload = None
    start_update = 0
    if getattr(args, "resume", None) is not None:
        resume_payload = torch.load(Path(args.resume).resolve(), map_location=env.device, weights_only=False)
        actor.load_state_dict(resume_payload["actor"], strict=True)
        critic.load_state_dict(resume_payload["critic"], strict=True)
        if resume_payload.get("optimizer_actor") is not None:
            oa.load_state_dict(resume_payload["optimizer_actor"])
        if resume_payload.get("optimizer_critic") is not None:
            oc.load_state_dict(resume_payload["optimizer_critic"])
        start_update = int(resume_payload.get("update", 0))
        if getattr(args, "stage_b", False):
            with torch.no_grad():
                actor.network[-1].weight[1].zero_(); actor.network[-1].bias[1].zero_()
                actor.network[-1].weight[3:].zero_(); actor.network[-1].bias[3:].zero_()
                actor.log_std[1].fill_(-20.0); actor.log_std[3:].fill_(cfg.initial_logstd)
    obs, _ = env.reset(seed=args.seed)
    contract = {
        "campaign": getattr(args, "campaign", "S2X_VOFA_G1_V13_CONTACT_TRANSITION_AND_CLOSED_LOOP_PUSH"),
        "stage": "B_CONTACT_UPPER8_UNLOCKED" if getattr(args, "stage_b", False) else "A_SIDE_TO_CONTACT_UPPER_FROZEN",
        "fresh_initialization": True, "old_checkpoint_restore": False,
        "observation_parity": str(args.observation_parity),
        "filter": {"weight_current": .1, "weight_previous": .9},
        "scales": {"lin_vel": 1., "ang_vel": 1., "dof_vel": .1, "goal_pos": .2, "dof_pos": 1.},
        "upper_q_semantics": "UNRESOLVED_ABSOLUTE_FIELD_PRESERVED",
        "contact_shaping": {"base_weight": float(args.base_weight), "face_weight": W_FACE, "only_if_dpre_lt_m": .60, "single_dt": True},
        "box": {"mass_kg": 5., "friction": .15, "dims_m": [1.4, .7, .8]},
        "ppo": cfg.as_dict(), "envs": args.num_envs, "episode_length_s": 30.,
        "low_level": "official G1 FALCON ONNX frozen; 50Hz/200Hz; sphere-only",
        "face_geometry": {
            "enabled": bool(args.face_capture),
            "selector": "goal_conditioned_vertical_face_max_dot_minus_goal",
            "patch": "rectangular_edge_safe",
            "margin_tangent_m": args.face_margin_tangent_m,
            "margin_vertical_m": args.face_margin_vertical_m,
            "base_to_pusher_normal_reach_m": args.base_to_pusher_reach_m,
            "pre_offset_m": args.face_pre_offset_m,
            "margin_source": "explicit_cli_contract_required" if args.face_capture else "not_used",
        },
    }
    if resume_payload is not None:
        contract = dict(resume_payload.get("contract", contract))
        contract["continued_from_checkpoint"] = str(Path(args.resume).resolve())
        contract["fresh_initialization"] = False
        contract["continuation_target_update"] = int(args.updates)
        if getattr(args, "stage_b", False):
            contract["stage"] = "B_CONTACT_UPPER8_UNLOCKED"
            contract["upper_authority"] = "proximal_arm8_only; wrists_fixed; vy_zero"
    if getattr(args, "stage_b", False):
        contract["stage"] = "B_CONTACT_UPPER8_UNLOCKED"
        contract["upper_authority"] = "proximal_arm8_only; wrists_fixed; vy_zero"
    write_json(root / "V13_CONTRACT.json", contract)
    if resume_payload is None:
        torch.save({"update": 0, "actor": actor.state_dict(), "critic": critic.state_dict(), "contract": contract}, root / "checkpoint_update_0000.pt")
    metrics = root / "training_metrics.csv"

    def gae(rewards, dones, values, next_value):
        adv = torch.zeros_like(rewards); carry = torch.zeros_like(next_value)
        for t in reversed(range(rewards.shape[0])):
            mask = 1. - dones[t]; nxt = next_value if t == rewards.shape[0]-1 else values[t+1]
            carry = rewards[t] + cfg.gamma*nxt*mask - values[t] + cfg.gamma*cfg.gae_lambda*mask*carry
            adv[t] = carry
        return adv, adv + values

    for update in range(start_update + 1, args.updates + 1):
        st = {k: [] for k in ("oa", "oc", "a", "lp", "v", "r", "d")}; sums = {}
        with torch.no_grad():
            for _ in range(cfg.horizon):
                dist = actor.distribution(obs["policy"]); action = dist.sample(); lp = dist.log_prob(action).sum(-1)
                value = critic(obs["critic"]); nxt, reward, term, trunc, _ = env.step(action); done = (term | trunc).float()
                for k, x in (("oa", obs["policy"]), ("oc", obs["critic"]), ("a", action), ("lp", lp), ("v", value), ("r", reward), ("d", done)): st[k].append(x.detach().clone())
                for k, x in env.latest_terms.items():
                    if isinstance(x, torch.Tensor) and x.ndim == 1: sums.setdefault(k, []).append(float(x.mean()))
                if hasattr(env, "v13_face_phi"):
                    sums.setdefault("face_phi", []).append(float(env.v13_face_phi.mean()))
                    sums.setdefault("face_surface_gap_min", []).append(float(env.v13_face_surface_gaps.min(dim=-1).values.mean()))
                    sums.setdefault("selected_face_index", []).append(float(env.v13_face_index.float().mean()))
                obs = nxt
        with torch.no_grad(): nv = critic(obs["critic"])
        stack = {k: torch.stack(x) for k, x in st.items()}; adv, ret = gae(stack["r"], stack["d"], stack["v"], nv)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        flat = {k: x.reshape((-1,) + x.shape[2:]) for k, x in stack.items()}; af = adv.reshape(-1); rf = ret.reshape(-1); n = af.numel(); last = {}
        for _ in range(cfg.mini_epochs):
            for idx in torch.randperm(n, device=env.device).chunk(cfg.mini_batches):
                dist = actor.distribution(flat["oa"][idx]); ratio = (dist.log_prob(flat["a"][idx]).sum(-1) - flat["lp"][idx]).exp()
                surr = torch.minimum(ratio*af[idx], ratio.clamp(1-cfg.clip_param, 1+cfg.clip_param)*af[idx])
                bound = torch.relu(actor(flat["oa"][idx]).abs()-1).square().mean(); la = -surr.mean() + bound
                lc = .5 * (critic(flat["oc"][idx]) - rf[idx]).square().mean()
                oa.zero_grad(set_to_none=True); la.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.); oa.step(); actor.freeze_stage1_rows()
                oc.zero_grad(set_to_none=True); lc.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.); oc.step()
                last = {"actor_loss": float(la.detach()), "critic_loss": float(lc.detach()), "actor_grad_finite": all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in actor.parameters()), "critic_grad_finite": all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in critic.parameters())}
        row = {"update": update, "mean_reward": float(stack["r"].mean()), "contact_base_progress": float(np.mean(sums.get("contact_base_progress_raw", [0]))), "face_progress": float(np.mean(sums.get("face_progress_raw", [0]))), "contact_stance_distance": float(np.mean(sums.get("contact_stance_distance", [0]))), "face_patch_distance": float(np.mean(sums.get("face_patch_distance", [0]))), "pre_push_distance": float(np.mean(sums.get("pre_push_distance", [0]))), "face_phi": float(np.mean(sums.get("face_phi", [0]))), "face_surface_gap_min": float(np.mean(sums.get("face_surface_gap_min", [0]))), "selected_face_index": float(np.mean(sums.get("selected_face_index", [-1]))), "root_vx": float(env.latest_metrics["root_vx"].mean()), "physical_vx_mean": float(env.command[:, 0].mean()), "ee_distance": float((env.latest_metrics["left_distance"].mean()+env.latest_metrics["right_distance"].mean())/2), "bilateral_fraction": float(env.latest_metrics["bilateral_contact"].float().mean()), "illegal_rate": float((env.latest_metrics["illegal_force"] > 5.).float().mean()), **last}
        with metrics.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row));
            if f.tell() == 0: w.writeheader()
            w.writerow(clean(row))
        if update % 5 == 0 or update == args.updates:
            torch.save({"update": update, "actor": actor.state_dict(), "critic": critic.state_dict(), "optimizer_actor": oa.state_dict(), "optimizer_critic": oc.state_dict(), "contract": contract}, root / f"checkpoint_update_{update:04d}.pt")
        print(json.dumps(clean(row)), flush=True)
    write_json(root / "V13_TRAIN_RESULT.json", {"status": "PASS", "updates": args.updates, "start_update": start_update, "fresh_initialization": start_update == 0, "metrics": str(metrics)})
    env.close()
    if getattr(env, "_v12_simulation_app", None) is not None: env._v12_simulation_app.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--updates", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--base-weight", type=float, default=W_BASE)
    ap.add_argument("--face-capture", action="store_true",
                    help="Enable goal-conditioned rectangular face geometry (requires explicit margins/reach).")
    ap.add_argument("--face-margin-tangent-m", type=float, default=None)
    ap.add_argument("--face-margin-vertical-m", type=float, default=None)
    ap.add_argument("--base-to-pusher-reach-m", type=float, default=None)
    ap.add_argument("--face-pre-offset-m", type=float, default=0.15)
    ap.add_argument("--run-root", type=Path, default=RUN_DEFAULT / "stage_a_ppo")
    ap.add_argument("--observation-parity", type=Path, default=RUN_DEFAULT / "V13_OBSERVATION_PARITY.json")
    ap.add_argument("--campaign", type=str, default="S2X_VOFA_G1_V13_CONTACT_TRANSITION_AND_CLOSED_LOOP_PUSH")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--stage-b", action="store_true", help="Release only the existing proximal-arm8 residual after Stage-A contact trend.")
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    raise SystemExit(main())
