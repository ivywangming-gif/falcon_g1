#!/usr/bin/env python3
"""S2X VOFA G1 V9 privileged teacher reproduction.

The V9 runner is deliberately separate from V5--V8.  It reuses only the
verified Isaac/FALCON lifecycle from V6 and implements the paper-distributed
goal/object reset, V9 observation order, reconstructed 11-D adapter, and
alignment semantics in :mod:`vofa_v9_contract`.

``--mode preflight`` is simulator-free and runs the required reward tests and
reset preview.  ``--mode train`` is a fresh PPO run; no old checkpoint is ever
loaded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUN_DEFAULT = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v9_paper_teacher_reproduction_20260824")
V9_MODULE = REPO / "src/falcon_g1/vofa_v9_contract.py"
V6_MODULE = REPO / "scripts/s2x_vofa_g1_clean_teacher_v6.py"
ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")
SPHERE_USD = REPO / ".cache/s2x_v6_sphere_attached/g1_usd/g1_29dof_sphere_pusher_attached.usda"
OLD_REF = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_baseline_contract_reset_v3_20260824/OLD_SPHERE_REFERENCE.json")
ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
VOFA_CFG_SHA = "0fe4b6f39802e66b9011ac0aa4c5f6686934713be69603cf0da86c38bcc4fcc7"
VOFA_MODEL_SHA = "982863b94f625657fdd4330e581171ed6261328a1ab83c2f402440e8cb4b3796"
BOX_DIMS = (1.40, 0.70, 0.80)
CONTROL_DT = 0.02
PHYSICS_DT = 0.005
ACTION_DIM = 11
PROX_IDX = (0, 1, 2, 3, 7, 8, 9, 10)
WRIST_IDX = (4, 5, 6, 11, 12, 13)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("preflight", "train", "eval"), required=True)
    p.add_argument("--run-root", type=Path, default=RUN_DEFAULT)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--updates", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-seconds", type=float, default=10.0)
    return p.parse_args()


def load_v9():
    spec = importlib.util.spec_from_file_location("vofa_v9_contract_local", V9_MODULE)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def clean(x):
    if hasattr(x, "detach"):
        return clean(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (np.integer, int, bool)) or x is None or isinstance(x, str):
        return x
    return str(x)


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(data), indent=2, sort_keys=True) + "\n")


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def semantics_preflight(root: Path, v9):
    """Run reward-local semantic cases and finite differences, no simulator."""
    root.mkdir(parents=True, exist_ok=True)
    zeros3 = np.zeros((1, 3), np.float32)
    zeros8 = np.zeros((1, 8), np.float32)
    cases = {
        "A_FAR_ALIGNED": dict(robot=(0.0, 0.0), obj=(1.8, 0.0), goal=(3.0, 0.0), ee=(1.8, 1.8)),
        "B_FAR_WRONG_SIDE": dict(robot=(3.6, 0.0), obj=(1.8, 0.0), goal=(3.0, 0.0), ee=(1.8, 1.8)),
        "C_CLOSE_ALIGNED": dict(robot=(0.9, 0.0), obj=(1.8, 0.0), goal=(3.0, 0.0), ee=(0.9, 0.9)),
        "D_CLOSE_MISALIGNED": dict(robot=(1.8, 0.3), obj=(1.8, 0.0), goal=(3.0, 0.0), ee=(0.95, 0.95)),
    }
    rows = []
    case_out = {}
    for name, s in cases.items():
        terms = v9.v9_reward_terms_numpy(
            ee_distances=np.asarray([s["ee"]], np.float32), robot_xy=np.asarray([s["robot"]], np.float32),
            object_xy=np.asarray([s["obj"]], np.float32), goal_xy=np.asarray([s["goal"]], np.float32),
            lower_command=zeros3, previous_lower_command=zeros3, upper_delta=zeros8,
            previous_upper_delta=zeros8, object_tilt=zeros3[:, :2],
        )
        one = {k: float(np.asarray(val).reshape(-1)[0]) for k, val in terms.items() if k != "penalty_coef"}
        case_out[name] = {"state": s, "terms": one}
        rows.append({"case": name, **one})

    def total(robot, obj, goal, ee=None):
        if ee is None:
            ee = [np.linalg.norm(np.asarray(robot)-np.asarray(obj))] * 2
        t = v9.v9_reward_terms_numpy(
            ee_distances=np.asarray([ee], np.float32),
            robot_xy=np.asarray([robot], np.float32), object_xy=np.asarray([obj], np.float32), goal_xy=np.asarray([goal], np.float32),
            lower_command=zeros3, previous_lower_command=zeros3, upper_delta=zeros8,
            previous_upper_delta=zeros8, object_tilt=zeros3[:, :2],
        )
        return float(np.asarray(t["total"]).reshape(-1)[0])

    # The finite differences are task-local and do not advance dynamics.
    fd = {
        "far_robot_toward_object": {"before": total((0, 0), (1.8, 0), (3, 0)), "after": total((0.05, 0), (1.8, 0), (3, 0))},
        "aligned_object_toward_goal": {"before": total((0, 0), (1.8, 0), (3, 0), ee=[.8,.8]), "after": total((0, 0), (1.85, 0), (3, 0), ee=[.8,.8])},
        "lateral_robot_misalignment": {"before": total((0, 0), (1.8, 0), (3, 0)), "after": total((0, .20), (1.8, 0), (3, 0))},
        "lateral_robot_correction": {"before": total((0, .20), (1.8, 0), (3, 0)), "after": total((0, 0), (1.8, 0), (3, 0))},
    }
    checks = {
        "A_align_high": case_out["A_FAR_ALIGNED"]["terms"]["alignment_raw"] > .9,
        "B_wrong_side_low": case_out["B_FAR_WRONG_SIDE"]["terms"]["alignment_raw"] < .1,
        "C_close_aligned_one": abs(case_out["C_CLOSE_ALIGNED"]["terms"]["alignment_raw"] - 1.0) < 1e-8,
        "D_misaligned_below_C": case_out["D_CLOSE_MISALIGNED"]["terms"]["alignment_raw"] < case_out["C_CLOSE_ALIGNED"]["terms"]["alignment_raw"],
        "far_toward_not_decrease": fd["far_robot_toward_object"]["after"] >= fd["far_robot_toward_object"]["before"],
        "object_toward_increases": fd["aligned_object_toward_goal"]["after"] >= fd["aligned_object_toward_goal"]["before"],
        "lateral_misalignment_decreases": fd["lateral_robot_misalignment"]["after"] <= fd["lateral_robot_misalignment"]["before"],
        "lateral_correction_increases": fd["lateral_robot_correction"]["after"] >= fd["lateral_robot_correction"]["before"],
    }
    d = np.asarray([1.006, .701])
    e = np.exp(-d * d / 4.0)
    sanity = {"distances_m": d.tolist(), "sigma_2_each": e.tolist(), "harmonic_reach": float(2*e[0]*e[1]/e.sum()),
              "sigma_0p2_each": np.exp(-d*d/.04).tolist(), "sigma_0p2_harmonic": float(2*np.prod(np.exp(-d*d/.04))/np.sum(np.exp(-d*d/.04)))}
    with (root / "reward_decomposition.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    payload = {"cases": case_out, "finite_difference": fd, "checks": checks, "all_pass": all(checks.values()), "distance_scale_sanity": sanity,
               "alignment_semantics": "PAPER_INTENT_PLUS_CONFIG_RECONSTRUCTION", "head_tracking": "REMOVED_AS_VISION_COUPLED_COMPONENT"}
    write_json(root / "REWARD_LOCAL_SEMANTICS.json", payload)
    (root / "REWARD_LOCAL_SEMANTICS.md").write_text("# V9 reward semantic gate\n\n" + json.dumps(clean(payload), indent=2) + "\n")
    return payload


def reset_preview(root: Path, v9, seed=42):
    """Render four paper-distribution reset layouts without Isaac dynamics."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Circle
    rng = np.random.default_rng(seed)
    specs = []
    for label in ("FRONT", "LATERAL_LEFT", "LATERAL_RIGHT", "REARISH"):
        d = float(rng.uniform(1.8, 2.2)); a = float(rng.uniform(-math.pi/3, math.pi/3))
        obj = np.array([d*math.cos(a), d*math.sin(a)])
        gr = float(rng.uniform(2.5, 3.5)); ga = float(rng.uniform(-math.pi, math.pi))
        goal = np.array([gr*math.cos(ga), gr*math.sin(ga)])
        # Use a goal-side label only for the view; the underlying distribution is unchanged.
        specs.append({"label": label, "object_xy": obj.tolist(), "goal_xy": goal.tolist(), "object_distance_m": d,
                      "object_angle_deg": math.degrees(a), "goal_radius_m": gr, "goal_angle_deg": math.degrees(ga)})
        fig, ax = plt.subplots(figsize=(7, 6), dpi=140)
        ax.set_aspect("equal"); ax.set_xlim(-1.0, 4.2); ax.set_ylim(-3.0, 3.0)
        ax.scatter([0], [0], c="black", s=80, label="robot base")
        ax.add_patch(Rectangle((obj[0]-.7, obj[1]-.35), 1.4, .7, facecolor="#a65a2a", alpha=.8, label="box"))
        ax.add_patch(Circle(tuple(goal), .30, facecolor="none", edgecolor="red", lw=2, label="goal zone"))
        ax.annotate("object→robot", xy=(0,0), xytext=tuple(obj), arrowprops=dict(arrowstyle="->", color="black"))
        ax.annotate("object→goal", xy=tuple(goal), xytext=tuple(obj), arrowprops=dict(arrowstyle="->", color="red"))
        ax.set_title(f"V9 paper reset {label} | d={d:.2f}m  goal r={gr:.2f}m")
        ax.grid(alpha=.25); ax.legend(loc="upper left", fontsize=8)
        path = root / f"RESET_{label}_TOPDOWN.png"; fig.savefig(path, bbox_inches="tight"); plt.close(fig)
    write_json(root / "RESET_PREVIEW.json", {"seed": seed, "distribution": v9.v9_contract_snapshot()["distribution"], "states": specs})
    return specs


def run_preflight(root: Path, seed: int):
    v9 = load_v9()
    sem = semantics_preflight(root, v9)
    specs = reset_preview(root, v9, seed)
    contract = v9.v9_contract_snapshot()
    contract.update({"official_onnx_sha256": ONNX_SHA, "vofa_config_sha256": VOFA_CFG_SHA, "vofa_model_sha256": VOFA_MODEL_SHA,
                     "low_level_checkpoint_role": "VERIFIED_OFFICIAL_G1_FALCON_ONNX",
                     "action_adapter_fidelity": "RECONSTRUCTED_FROM_RELEASED_CONFIG_NOT_EXACT_SOURCE",
                     "non_visual_randomization": {"object_goal_mass_friction": "PAPER_EXPLICIT", "robot_noise": "OFFICIAL_CONFIG_ONLY", "head_camera": "VISION_REMOVED"},
                     "episode_length_s": 30.0, "reset_preview": specs})
    write_json(root / "V9_CONTRACT.json", contract)
    write_json(root / "PRETRAIN_GATE.json", {"reward_semantics": sem, "reset_preview": str(root / "RESET_PREVIEW.json"), "PASS": bool(sem["all_pass"])})
    return sem


def import_v6_for_sim(args, root, v6_mode="train"):
    # V6's module-level AppLauncher must see only its own arguments.  This is
    # low-level plumbing reuse, not reuse of its task/reward/checkpoint.
    os.environ["S2X_V6_RESET_UPPER_OLD"] = "1"
    os.environ.pop("S2X_V6_BOX_CENTER_X", None)
    sys.argv = [str(V6_MODULE), "--mode", v6_mode, "--run-root", str(root / "lowlevel"), "--num-envs", str(args.num_envs), "--updates", "1", "--seed", str(args.seed)]
    spec = importlib.util.spec_from_file_location("s2x_v6_lowlevel_runtime", V6_MODULE)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def install_v9_env(env, v6, args, v9):
    import types
    import torch
    env.cfg.episode_length_s = 30.0
    env.v9_rng = np.random.default_rng(args.seed)
    env.v9_mass = torch.full((env.num_envs,), 5.0, device=env.device)
    env.v9_friction = torch.full((env.num_envs,), .15, device=env.device)
    env.v9_goal = torch.zeros((env.num_envs, 3), device=env.device)
    env.v9_previous_raw = torch.zeros((env.num_envs, ACTION_DIM), device=env.device)
    env.v9_previous_physical = torch.zeros((env.num_envs, ACTION_DIM), device=env.device)
    original_reset = env._reset_idx

    def set_load(self, ids):
        view = getattr(self.box, "root_physx_view", None)
        if view is None:
            view = getattr(self.box, "root_view", None)
        if view is None:
            raise RuntimeError("V9_BOX_PHYSX_VIEW_MISSING")
        idx = torch.as_tensor(ids, dtype=torch.int32, device="cpu")
        # Set the full view because Isaac exposes mass/material tensors with
        # version-dependent trailing singleton dimensions.
        all_idx = torch.arange(self.num_envs, dtype=torch.int32, device="cpu")
        masses = view.get_masses().clone()
        masses[...] = self.v9_mass.detach().cpu().reshape(masses.shape)
        view.set_masses(masses, all_idx)
        mats = view.get_material_properties().clone()
        fr = self.v9_friction.detach().cpu().reshape((self.num_envs,) + (1,) * (mats.ndim - 1))
        mats[..., 0] = fr.squeeze(-1) if mats[..., 0].shape == fr.squeeze(-1).shape else fr
        mats[..., 1] = fr.squeeze(-1) if mats[..., 1].shape == fr.squeeze(-1).shape else fr
        view.set_material_properties(mats, all_idx)

    env.v9_set_load = types.MethodType(set_load, env)

    def reset_v9(self, env_ids=None):
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(-1)
        original_reset(ids)
        n = ids.numel()
        # Paper object/goal distributions; box yaw is intentionally fixed.
        d = self.v9_rng.uniform(1.8, 2.2, n); ang = self.v9_rng.uniform(-math.pi/3, math.pi/3, n)
        gr = self.v9_rng.uniform(2.5, 3.5, n); ga = self.v9_rng.uniform(-math.pi, math.pi, n)
        mass = self.v9_rng.uniform(1.0, 8.0, n); fric = self.v9_rng.uniform(.1, 1.0, n)
        self.v9_mass[ids] = torch.as_tensor(mass, device=self.device, dtype=torch.float32)
        self.v9_friction[ids] = torch.as_tensor(fric, device=self.device, dtype=torch.float32)
        origins = self.scene.env_origins[ids]
        box_root = self.box.data.default_root_state[ids].clone()
        box_xy = torch.as_tensor(np.stack([d*np.cos(ang), d*np.sin(ang)], axis=-1), device=self.device, dtype=torch.float32)
        goal_xy = torch.as_tensor(np.stack([gr*np.cos(ga), gr*np.sin(ga)], axis=-1), device=self.device, dtype=torch.float32)
        box_root[:, :3] = origins + torch.cat((box_xy, torch.full((n,1), .4, device=self.device)), dim=-1)
        box_root[:, 3:7] = box_root.new_tensor([1.,0.,0.,0.]); box_root[:, 7:] = 0.
        self.box.write_root_pose_to_sim(box_root[:, :7], ids)
        self.box.write_root_velocity_to_sim(torch.zeros(n, 6, device=self.device), ids)
        self.v9_goal[ids] = origins + torch.cat((goal_xy, torch.full((n,1), .4, device=self.device)), dim=-1)
        self.v9_previous_raw[ids] = 0.; self.v9_previous_physical[ids] = 0.
        # Apply the released non-visual initialization noise around the
        # verified state.  It is deliberately clipped to joint limits.
        q = self.robot.data.joint_pos[ids].clone(); q += torch.as_tensor(self.v9_rng.normal(0., .05, (n,29)), device=self.device, dtype=q.dtype)
        q = torch.maximum(torch.minimum(q, self.q_upper), self.q_lower)
        dq = torch.as_tensor(self.v9_rng.normal(0., .1, (n,29)), device=self.device, dtype=q.dtype)
        self.robot.write_joint_state_to_sim(q[:, self.to_isaac], dq[:, self.to_isaac], None, ids)
        root_vel = torch.zeros(n, 6, device=self.device); root_vel[:, :2] = torch.as_tensor(self.v9_rng.normal(0., .1, (n,2)), device=self.device)
        self.robot.write_root_velocity_to_sim(root_vel, ids)
        self.box.write_data_to_sim(); self.robot.write_data_to_sim()
        try:
            set_load(self, ids)
        except Exception as exc:
            self.v9_load_error = repr(exc)
            raise
        self.goal_world[ids] = self.v9_goal[ids]
        self.raw_high_action[ids] = 0.; self.physical_high_action[ids] = 0.; self.previous_physical_high_action[ids] = 0.; self.native_action[ids] = 0.; self.native_history[ids] = 0.

    def pre_v9(self, actions):
        import torch
        if actions.shape[-1] != ACTION_DIM: raise RuntimeError(f"V9_ACTION_SHAPE:{tuple(actions.shape)}")
        raw = actions.float(); bounded = raw.clamp(-1., 1.)
        self.v9_previous_raw = self.raw_high_action.clone(); self.raw_high_action = raw.clone()
        self.previous_physical_high_action = self.physical_high_action.clone(); self.v9_previous_physical = self.physical_high_action.clone()
        self.command = torch.stack((.7*bounded[:,0], torch.zeros_like(bounded[:,1]), 1.6*bounded[:,2]), dim=-1)
        delta = .25*bounded[:,3:11]
        qref = self.old_upper.clone()
        idx = torch.as_tensor(PROX_IDX, device=self.device, dtype=torch.long)
        qref[:, idx] += delta
        qref = torch.maximum(torch.minimum(qref, self.q_upper[15:]), self.q_lower[15:])
        self.q_ref_upper = qref
        self.physical_high_action = torch.cat((self.command, delta), dim=-1)
        self.clip_fraction = (raw.abs() > 1.).float().mean(-1)
        frame = self._native_frame()
        self.native_history = torch.roll(self.native_history, shifts=-1, dims=1); self.native_history[:, -1] = frame
        self.native_action = self.low_policy(self.native_history.reshape(self.num_envs, -1))
        target = self.default.unsqueeze(0).expand(self.num_envs,-1).clone(); target[:, :15] = self.default[:15] + .25*self.native_action[:, :15]; target[:,15:] = self.q_ref_upper + .25*self.native_action[:,15:]
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        self.processed_actions = target[:, self.to_isaac]
        self.v9_target = target

    def obs_v9(self):
        import torch
        root_p, root_q = self.robot.data.root_pos_w, self.robot.data.root_quat_w
        box_p, box_q = self.box.data.root_pos_w, self.box.data.root_quat_w
        sphere = self._sphere_centers()
        rel = v6.quat_rotate_inverse(root_q[:,None,:].expand(-1,2,-1), sphere-box_p[:,None,:]).reshape(self.num_envs,6)
        rot_root = v6.quat_matrix(root_q).reshape(self.num_envs,3,3); rot_box = v6.quat_matrix(box_q).reshape(self.num_envs,3,3)
        obj_rot = torch.bmm(rot_root.transpose(1,2), rot_box).reshape(self.num_envs,9)
        goal_rel = v6.quat_rotate_inverse(root_q, self.v9_goal-root_p)[:,:2]
        q = self.robot.data.joint_pos[:, self.to_official]; dq = self.robot.data.joint_vel[:, self.to_official]; ix=torch.as_tensor(PROX_IDX,device=self.device)
        actor = v9.build_v9_actor_observation({"base_linear_velocity_b":self.robot.data.root_lin_vel_b,"base_angular_velocity_b":self.robot.data.root_ang_vel_b,"projected_gravity_b":self.robot.data.projected_gravity_b,"previous_raw_high_level_action":self.raw_high_action,"proximal_arm_q":q[:,15:][:,ix],"proximal_arm_dq":dq[:,15:][:,ix],"left_right_ee_object_relative_position_b":rel,"object_rotation_matrix_b":obj_rot,"relative_goal_xy_b":goal_rel})
        matrix = self._box_contact_matrix(); pair=matrix[:,[self.left_contact_id,self.right_contact_id]]; force=torch.linalg.vector_norm(pair,dim=-1); flag=(force.amax(-1)>.25).float().unsqueeze(-1)
        obj_com=v6.quat_rotate_inverse(root_q,box_p-root_p); lin=v6.quat_rotate_inverse(root_q,self.box.data.root_lin_vel_w); ang=v6.quat_rotate_inverse(root_q,self.box.data.root_ang_vel_w)
        critic=v9.build_v9_critic_observation(actor,{"object_contact_flag":flag,"object_com_b":obj_com,"object_mass_kg":self.v9_mass[:,None],"object_dimensions_m":torch.tensor(BOX_DIMS,device=self.device).expand(self.num_envs,-1),"object_linear_velocity_b":lin,"object_angular_velocity_b":ang})
        return actor,critic

    def obs_method(self):
        a,c=obs_v9(self); return {"policy":a,"critic":c}

    def reward_v9(self):
        import torch
        sphere=self._sphere_centers(); box=self.box.data.root_pos_w; d=torch.linalg.vector_norm(sphere-box[:,None,:],dim=-1); each=torch.exp(-d.square()/4.); reach=2*each[:,0]*each[:,1]/(each.sum(-1)+1e-8)
        goal_vec=self.v9_goal-box; gd=torch.linalg.vector_norm(goal_vec,dim=-1); push=torch.exp(-gd.square()/100.)
        robot_xy=self.robot.data.root_pos_w[:,:2]; obj_xy=box[:,:2]; goal_xy=self.v9_goal[:,:2]; align,angle,theta,err=v9.v9_alignment_raw(robot_xy,obj_xy,goal_xy)
        lc=self.physical_high_action[:,:3]-self.previous_physical_high_action[:,:3]; uc=self.physical_high_action[:,3:]-self.previous_physical_high_action[:,3:]; rate=2*lc.square().sum(-1)+.5*uc.square().sum(-1)
        up=v6.quat_rotate(self.box.data.root_quat_w,torch.tensor([0.,0.,1.],device=self.device).expand(self.num_envs,-1)); tilt=up[:,:2].square().sum(-1); upper=self.physical_high_action[:,3:].square().sum(-1)
        terms={"reach_each_raw":each,"reach_raw":reach,"reach_weighted":1.25*reach,"push_raw":push,"push_weighted":2.5*push,"alignment_raw":align,"alignment_angle_rad":angle,"alignment_error":err,"alignment_weighted":2.*align,"command_smoothness_raw":rate,"command_smoothness_penalty":-.2*rate,"object_balance_raw":tilt,"object_balance_penalty":-.2*.5*tilt,"upper_action_raw":upper,"upper_action_penalty":-.2*.5*upper,"penalty_coef":torch.full_like(reach,.2)}
        terms["total"]=terms["reach_weighted"]+terms["push_weighted"]+terms["alignment_weighted"]+terms["command_smoothness_penalty"]+terms["object_balance_penalty"]+terms["upper_action_penalty"]
        self.latest_terms=terms; matrix=self._box_contact_matrix(); pair=matrix[:,[self.left_contact_id,self.right_contact_id]]; fn=torch.linalg.vector_norm(pair,dim=-1); illegal=torch.linalg.vector_norm(matrix[:,self.illegal_ids],dim=-1).amax(-1) if self.illegal_ids.numel() else torch.zeros(self.num_envs,device=self.device)
        self.latest_metrics={"left_contact":fn[:,0]>.25,"right_contact":fn[:,1]>.25,"bilateral_contact":(fn[:,0]>.25)&(fn[:,1]>.25),"left_force":fn[:,0],"right_force":fn[:,1],"illegal_force":illegal,"left_distance":d[:,0],"right_distance":d[:,1],"box_vx":self.box.data.root_lin_vel_w[:,0],"root_vx":self.robot.data.root_lin_vel_b[:,0],"goal_distance":gd}
        return terms["total"]*CONTROL_DT

    def done_v9(self):
        import torch
        g=self.robot.data.projected_gravity_b; illegal=torch.linalg.vector_norm(self._box_contact_matrix()[:,self.illegal_ids],dim=-1).amax(-1) if self.illegal_ids.numel() else torch.zeros(self.num_envs,device=self.device)
        died=(self.robot.data.root_pos_w[:,2]<.55)|(g[:,2]>-.75)|(illegal>v6.ILLEGAL_TERMINATION_FORCE_N); timeout=self.episode_length_buf>=self.max_episode_length-1; return died,timeout

    env._reset_idx=types.MethodType(reset_v9,env); env._pre_physics_step=types.MethodType(pre_v9,env); env.actor_critic_obs=types.MethodType(obs_v9,env); env._get_observations=types.MethodType(obs_method,env); env._get_rewards=types.MethodType(reward_v9,env); env._get_dones=types.MethodType(done_v9,env)
    env.reset(seed=args.seed)
    return env


def train_v9(args, root):
    import torch
    from torch import optim
    v9=load_v9(); v6=import_v6_for_sim(args,root,"train"); env=install_v9_env(v6.build_env(args.num_envs,"train"),v6,args,v9)
    actor=v9.V9Actor().to(env.device); critic=v9.V9Critic().to(env.device); cfg=v9.V9PPOConfig(); oa=optim.Adam(actor.parameters(),lr=cfg.actor_lr); oc=optim.Adam(critic.parameters(),lr=cfg.critic_lr)
    obs,_=env.reset(seed=args.seed); root.mkdir(parents=True,exist_ok=True); contract=v9.v9_contract_snapshot(); contract.update({"fresh_initialization":True,"official_onnx_sha256":ONNX_SHA,"sphere_usd":str(SPHERE_USD),"old_reference":str(OLD_REF),"randomization_active":{"object_distance":"U[1.8,2.2]","object_angle":"U[-60,60]deg","goal_radius":"U[2.5,3.5]","goal_angle":"U[-180,180]deg","box_mass":"U[1,8]kg","box_friction":"U[.1,1.0]"},"randomization_metadata":{"robot_init_noise":"OFFICIAL_CONFIG_ONLY","head_tracking":"VISION_REMOVED"},"low_level_role":"FORCE_ADAPTIVE_WBC_NOT_GOAL_CONTROLLER"}); write_json(root/"V9_CONTRACT.json",contract); torch.save({"update":0,"actor":actor.state_dict(),"critic":critic.state_dict(),"contract":contract},root/"checkpoint_update_0000.pt")
    metrics=root/"training_metrics.csv"
    def gae(r,d,val,nv):
        adv=torch.zeros_like(r); g=torch.zeros_like(nv)
        for t in reversed(range(r.shape[0])):
            mask=1-d[t]; nxt=nv if t==r.shape[0]-1 else val[t+1]; g=r[t]+cfg.gamma*nxt*mask-val[t]+cfg.gamma*cfg.gae_lambda*mask*g; adv[t]=g
        return adv,adv+val
    for update in range(1,args.updates+1):
        st={k:[] for k in ("oa","oc","a","lp","v","r","d")}; sums={}
        with torch.no_grad():
            for _ in range(cfg.horizon):
                dist=actor.distribution(obs["policy"]); a=dist.sample(); lp=dist.log_prob(a).sum(-1); val=critic(obs["critic"]); nxt,r,term,trunc,_=env.step(a); done=term.float()  # time-limit truncation bootstraps; only true termination masks GAE
                for k,x in (("oa",obs["policy"]),("oc",obs["critic"]),("a",a),("lp",lp),("v",val),("r",r),("d",done)): st[k].append(x.detach().clone())
                for k,x in env.latest_terms.items():
                    if isinstance(x,torch.Tensor) and x.ndim==1: sums.setdefault(k,[]).append(float(x.mean()))
                obs=nxt
        with torch.no_grad(): nv=critic(obs["critic"])
        stack={k:torch.stack(x) for k,x in st.items()}; adv,ret=gae(stack["r"],stack["d"],stack["v"],nv); adv=(adv-adv.mean())/(adv.std()+1e-8); flat={k:x.reshape((-1,)+x.shape[2:]) for k,x in stack.items()}; af=adv.reshape(-1); rf=ret.reshape(-1); n=af.numel(); last={}
        for _ in range(cfg.mini_epochs):
            for idx in torch.randperm(n,device=env.device).chunk(cfg.mini_batches):
                dist=actor.distribution(flat["oa"][idx]); ratio=(dist.log_prob(flat["a"][idx]).sum(-1)-flat["lp"][idx]).exp(); surr=torch.minimum(ratio*af[idx],ratio.clamp(1-cfg.clip_param,1+cfg.clip_param)*af[idx]); bound=torch.relu(actor(flat["oa"][idx]).abs()-1).square().mean(); la=-surr.mean()+cfg.bound_coef*bound; lc=.5*(critic(flat["oc"][idx])-rf[idx]).square().mean(); oa.zero_grad(set_to_none=True); la.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(),1.); oa.step(); oc.zero_grad(set_to_none=True); lc.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(),1.); oc.step(); last={"actor_loss":float(la.detach()),"critic_loss":float(lc.detach()),"bound_loss":float(bound.detach()),"actor_grad_finite":all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in actor.parameters()),"critic_grad_finite":all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in critic.parameters())}
        row={"update":update,"mean_reward":float(stack["r"].mean()),"reach_raw":float(np.mean(sums.get("reach_raw",[0]))),"push_raw":float(np.mean(sums.get("push_raw",[0]))),"alignment_raw":float(np.mean(sums.get("alignment_raw",[0]))),"ee_distance":float((env.latest_metrics["left_distance"].mean()+env.latest_metrics["right_distance"].mean())/2),"root_vx":float(env.latest_metrics["root_vx"].mean()),"box_vx":float(env.latest_metrics["box_vx"].mean()),"goal_distance":float(env.latest_metrics["goal_distance"].mean()),"bilateral_fraction":float(env.latest_metrics["bilateral_contact"].float().mean()),"illegal_rate":float((env.latest_metrics["illegal_force"]>v6.ILLEGAL_TERMINATION_FORCE_N).float().mean()),**last};
        with metrics.open("a",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(row));
            if f.tell()==0:w.writeheader()
            w.writerow(clean(row))
        if update in (10,25,50): torch.save({"update":update,"actor":actor.state_dict(),"critic":critic.state_dict(),"optimizer_actor":oa.state_dict(),"optimizer_critic":oc.state_dict(),"contract":contract},root/f"checkpoint_update_{update:04d}.pt")
        print(json.dumps(clean(row)),flush=True)
    write_json(root/"SMOKE_RESULT.json",{"status":"PASS","updates":args.updates,"fresh_initialization":True,"metrics":str(metrics),"checkpoints":[str(root/f"checkpoint_update_{x:04d}.pt") for x in (0,10,25,50) if (root/f"checkpoint_update_{x:04d}.pt").exists()]})
    env.close(); v6.simulation_app.close()



def _set_fixed_eval_task(env, obj_xy, goal_xy, mass=5.0, friction=0.15):
    import torch
    n = env.num_envs
    origins = env.scene.env_origins
    box_root = env.box.data.default_root_state.clone()
    xy = torch.as_tensor(obj_xy, device=env.device, dtype=torch.float32).reshape(1, 2).expand(n, -1)
    gxy = torch.as_tensor(goal_xy, device=env.device, dtype=torch.float32).reshape(1, 2).expand(n, -1)
    box_root[:, :3] = origins + torch.cat((xy, torch.full((n, 1), .4, device=env.device)), dim=-1)
    box_root[:, 3:7] = box_root.new_tensor([1., 0., 0., 0.]); box_root[:, 7:] = 0.
    env.box.write_root_pose_to_sim(box_root[:, :7])
    env.box.write_root_velocity_to_sim(torch.zeros(n, 6, device=env.device))
    env.v9_goal[:] = origins + torch.cat((gxy, torch.full((n, 1), .4, device=env.device)), dim=-1)
    env.goal_world[:] = env.v9_goal
    env.v9_mass[:] = float(mass); env.v9_friction[:] = float(friction)
    env.box.write_data_to_sim(); env.v9_set_load(torch.arange(n, device=env.device, dtype=torch.long))
    env.box.write_data_to_sim()


def _scalar(x, index=0):
    try:
        return float(x.detach().reshape(-1)[index].cpu())
    except Exception:
        return float(np.asarray(x).reshape(-1)[index])


def _yaw_from_quat(q):
    q = np.asarray(q, dtype=float).reshape(-1, 4)[0]
    w, x, y, z = q
    return float(math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)))


def _eval_images(env, v6, label, goal_xy, robot_xy, box_xy, traj_robot, traj_box):
    import cv2
    try:
        env.sim.render(); v6.set_cameras(env); env.sim.render()
    except Exception:
        pass
    frames = []
    for cam in (getattr(env, "front_camera", None), getattr(env, "side_camera", None)):
        if cam is None:
            frames.append(np.zeros((480, 640, 3), dtype=np.uint8)); continue
        rgb = cam.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
        im = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.putText(im, f"V9 {label}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .52, (255,255,255), 2)
        frames.append(im)
    # The top-down frame is a metric visualization, with the goal zone in red.
    im = np.full((480, 640, 3), 245, dtype=np.uint8)
    xmin, xmax, ymin, ymax = -3.8, 4.2, -3.8, 3.8
    def px(p):
        x, y = float(p[0]), float(p[1]); return (int((x-xmin)/(xmax-xmin)*620+10), int((ymax-y)/(ymax-ymin)*460+10))
    cv2.rectangle(im, (10,10), (630,470), (210,210,210), 1)
    if len(traj_robot) > 1: cv2.polylines(im, [np.asarray([px(p) for p in traj_robot], np.int32)], False, (30,30,30), 2)
    if len(traj_box) > 1: cv2.polylines(im, [np.asarray([px(p) for p in traj_box], np.int32)], False, (150,80,20), 3)
    g = px(goal_xy); cv2.circle(im, g, max(2, int(.30/(ymax-ymin)*460)), (0,0,255), 2)
    b = px(box_xy); r = px(robot_xy); cv2.rectangle(im, (b[0]-54,b[1]-22), (b[0]+54,b[1]+22), (100,60,20), -1); cv2.circle(im, r, 6, (0,0,0), -1)
    cv2.putText(im, f"{label}  red=goal zone", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, .48, (20,20,20), 1)
    return frames[0], frames[1], im


def _save_event(out, name, images):
    import cv2
    for suffix, im in zip(("FRONT", "SIDE", "TOPDOWN"), images):
        cv2.imwrite(str(out / f"{name}_{suffix}.png"), im)


def _eval_case(env, v6, actor, label, obj_xy, goal_xy, out, seed, seconds, video=True):
    import cv2
    import torch
    out.mkdir(parents=True, exist_ok=True)
    # Re-seed the local sampler before every case so all checkpoints see the
    # identical robot reset/noise state.  The task state is then overwritten.
    env.v9_rng = np.random.default_rng(int(seed))
    env.reset(seed=int(seed)); _set_fixed_eval_task(env, obj_xy, goal_xy)
    obs = env._get_observations()
    reset_robot_xy = env.robot.data.root_pos_w[0,:2].detach().cpu().numpy().copy()
    reset_box_xy = env.box.data.root_pos_w[0,:2].detach().cpu().numpy().copy()
    reset_images = _eval_images(env, v6, f"{label} RESET", goal_xy, reset_robot_xy, reset_box_xy, [reset_robot_xy], [reset_box_xy])
    _save_event(out, "RESET", reset_images)
    writers = []
    if video:
        for name in ("GLOBAL_FRONT.mp4", "GLOBAL_SIDE.mp4", "GLOBAL_TOPDOWN.mp4"):
            w = cv2.VideoWriter(str(out / name), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640,480))
            if not w.isOpened(): raise RuntimeError(f"V9_EVAL_VIDEO_OPEN:{out/name}")
            writers.append(w)
    rows=[]; robot_traj=[reset_robot_xy]; box_traj=[reset_box_xy]; first_contact=None; first_left=None; first_right=None; first_bilateral=None; first_illegal=None; term_time=None; precontact_fall=None; bilateral_run=0.; longest=0.; bilat_frames=0; success_run=0.; success=False; min_goal=float("inf"); min_pre=float("inf"); first_goal=None; reset_robot=env.robot.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); reset_box=env.box.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); prev_images=None
    steps=max(1,int(round(seconds/CONTROL_DT)))
    for k in range(steps):
        with torch.no_grad(): action=actor(obs["policy"])
        nxt,reward,term,trunc,_=env.step(action); done=bool((term|trunc)[0]); t=(k+1)*CONTROL_DT
        met=env.latest_metrics; left=bool(met["left_contact"][0]); right=bool(met["right_contact"][0]); bil=left and right; illegal=_scalar(met["illegal_force"])>v6.ILLEGAL_TERMINATION_FORCE_N
        root_xy=env.robot.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); box_xy=env.box.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); robot_traj.append(root_xy); box_traj.append(box_xy)
        goal_dist=_scalar(met["goal_distance"]); ee=.5*(_scalar(met["left_distance"])+_scalar(met["right_distance"])); min_goal=min(min_goal,goal_dist)
        if not (left or right): min_pre=min(min_pre,ee)
        if first_contact is None and (left or right): first_contact=t
        if first_left is None and left: first_left=t
        if first_right is None and right: first_right=t
        if first_bilateral is None and bil: first_bilateral=t
        if illegal and first_illegal is None: first_illegal=t
        if bil: bilat_frames+=1; bilateral_run+=CONTROL_DT; longest=max(longest,bilateral_run)
        else: bilateral_run=0.
        if goal_dist<=.30:
            success_run+=CONTROL_DT
            if success_run>=2.0 and not success: success=True; first_goal=t
        else: success_run=0.
        if done and term_time is None:
            term_time=t; precontact_fall=first_contact is None
        try: images=_eval_images(env,v6,f"{label} t={t:.2f}s",goal_xy,root_xy,box_xy,robot_traj,box_traj)
        except Exception: images=(np.zeros((480,640,3),np.uint8),)*3
        if first_contact is not None and first_contact==t: _save_event(out,"FIRST_CONTACT",images)
        if first_left is not None and first_left==t: _save_event(out,"FIRST_LEFT_CONTACT",images)
        if first_right is not None and first_right==t: _save_event(out,"FIRST_RIGHT_CONTACT",images)
        if first_bilateral is not None and first_bilateral==t: _save_event(out,"FIRST_BILATERAL",images)
        if first_illegal is not None and first_illegal==t: _save_event(out,"FIRST_ILLEGAL",images)
        if goal_dist<=min_goal+1e-9: _save_event(out,"CLOSEST_TO_GOAL",images)
        if not (left or right) and ee<=min_pre+1e-9: _save_event(out,"CLOSEST_PRECONTACT",images)
        if success and first_goal==t: _save_event(out,"SUCCESS",images)
        if done: _save_event(out,"TERMINATION",images)
        if video:
            for w,im in zip(writers,images): w.write(im)
        terms=env.latest_terms
        rows.append({"step":k,"time_s":t,"raw_vx":_scalar(action,0),"raw_vy":_scalar(action,1),"raw_wz":_scalar(action,2),"physical_vx":_scalar(env.command,0),"physical_vy":_scalar(env.command,1),"physical_wz":_scalar(env.command,2),"root_vx":_scalar(met["root_vx"]),"root_vy":float(env.robot.data.root_lin_vel_b[0,1]),"box_vx":_scalar(met["box_vx"]),"box_x":float(env.box.data.root_pos_w[0,0]),"root_x":float(env.robot.data.root_pos_w[0,0]),"goal_distance":goal_dist,"ee_distance":ee,"left_contact":left,"right_contact":right,"bilateral":bil,"illegal":illegal,"yaw":_yaw_from_quat(env.robot.data.root_quat_w[0].detach().cpu().numpy()),"reach_raw":_scalar(terms["reach_raw"]),"push_raw":_scalar(terms["push_raw"]),"alignment_raw":_scalar(terms["alignment_raw"]),"reward":_scalar(reward)})
        obs=nxt
        if done or success: break
    for w in writers: w.release()
    if rows:
        with (out/"metrics.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    last=rows[-min(len(rows),250):] if rows else []
    sphere_z=[]
    if rows:
        # Re-read pusher positions only for the final state; p2p is also kept in JSON if available.
        sphere_z=env._sphere_centers()[0,:,2].detach().cpu().numpy().tolist()
    summary={"case":label,"object_xy":list(map(float,obj_xy)),"goal_xy":list(map(float,goal_xy)),"duration_s":rows[-1]["time_s"] if rows else 0.,"steps":len(rows),"success":success,"time_to_success_s":first_goal,"termination_time_s":term_time,"precontact_fall":bool(precontact_fall) if term_time is not None else False,"fall":term_time is not None,"first_contact_s":first_contact,"first_left_contact_s":first_left,"first_right_contact_s":first_right,"first_bilateral_s":first_bilateral,"bilateral_fraction":bilat_frames/max(len(rows),1),"longest_true_bilateral_duration_s":longest,"illegal_contact":first_illegal is not None,"initial_box_goal_distance":float(np.linalg.norm(np.asarray(goal_xy)-np.asarray(obj_xy))),"final_box_goal_distance":float(rows[-1]["goal_distance"]) if rows else None,"total_box_displacement_m":float(np.linalg.norm(np.asarray(box_traj[-1])-np.asarray(box_traj[0]))) if box_traj else None,"box_displacement_xy_m":(np.asarray(box_traj[-1])-np.asarray(box_traj[0])).tolist() if box_traj else None,"precontact_robot_lateral_displacement_m":float(abs(np.asarray(robot_traj[min(len(robot_traj)-1, int((first_contact or (seconds))/CONTROL_DT))])[1]-reset_robot[1])) if robot_traj else None,"robot_yaw_change_rad":float(rows[-1]["yaw"]-rows[0]["yaw"]) if rows else None,"world_pusher_z_final":sphere_z,"mean_last5s_root_vx":float(np.mean([r["root_vx"] for r in last])) if last else None,"mean_last5s_box_vx":float(np.mean([r["box_vx"] for r in last])) if last else None,"mean_reach":float(np.mean([r["reach_raw"] for r in rows])) if rows else None,"mean_alignment":float(np.mean([r["alignment_raw"] for r in rows])) if rows else None,"corrective_pushing_event":"NOT_DETERMINED","front_video":str(out/"GLOBAL_FRONT.mp4") if video else None,"side_video":str(out/"GLOBAL_SIDE.mp4") if video else None,"topdown_video":str(out/"GLOBAL_TOPDOWN.mp4") if video else None}
    write_json(out/"summary.json",summary); return summary


def run_v9_evaluation(args, root):
    import torch
    v9=load_v9(); v6=import_v6_for_sim(args,root,"eval"); env=install_v9_env(v6.build_env(1,"eval"),v6,args,v9); actor=v9.V9Actor().to(env.device); actor.eval()
    cps={"u0":root/"checkpoint_update_0000.pt","u10":root/"checkpoint_update_0010.pt","u25":root/"checkpoint_update_0025.pt","u50":root/"checkpoint_update_0050.pt"}
    cases={"E0_FRONT":((1.8,0.),(3.,0.)),"E1_LEFT_45":((1.8,0.),(3*math.cos(math.pi/4),3*math.sin(math.pi/4))),"E2_RIGHT_45":((1.8,0.),(3*math.cos(-math.pi/4),3*math.sin(-math.pi/4))),"E3_LEFT_90":((1.8,0.),(0.,3.)),"E4_RIGHT_90":((1.8,0.),(0.,-3.)),"E5_REAR_180":((1.8,0.),(-3.,0.))}
    all_summary={}
    try:
        for ckpt, path in cps.items():
            if not path.is_file(): raise RuntimeError(f"V9_EVAL_CHECKPOINT_MISSING:{path}")
            payload=torch.load(path,map_location=env.device,weights_only=False); actor.load_state_dict(payload["actor"],strict=True); actor.eval(); ckroot=root/"evaluation"/ckpt; ckroot.mkdir(parents=True,exist_ok=True); all_summary[ckpt]={}
            for label,(obj,goal) in cases.items(): all_summary[ckpt][label]=_eval_case(env,v6,actor,label,obj,goal,ckroot/label,42+list(cases).index(label),args.eval_seconds,True)
            rng=np.random.default_rng(1000+int(ckpt[1:])); rand=[]
            for j in range(20):
                d=float(rng.uniform(1.8,2.2)); a=float(rng.uniform(-math.pi/3,math.pi/3)); gr=float(rng.uniform(2.5,3.5)); ga=float(rng.uniform(-math.pi,math.pi)); obj=(d*math.cos(a),d*math.sin(a)); goal=(gr*math.cos(ga),gr*math.sin(ga)); rand.append(_eval_case(env,v6,actor,f"R{j:02d}",obj,goal,ckroot/"random_metrics"/f"R{j:02d}",2000+j,args.eval_seconds,False))
            write_json(ckroot/"random20_metrics.json",rand); all_summary[ckpt]["RANDOM20"]={"count":20,"success_rate":float(np.mean([x["success"] for x in rand])),"contact_rate":float(np.mean([x["first_contact_s"] is not None for x in rand])),"mean_final_goal_distance":float(np.mean([x["final_box_goal_distance"] for x in rand]))}
        write_json(root/"V9_EVALUATION_SUMMARY.json",{"deterministic_mean":True,"eval_seconds":args.eval_seconds,"cases":all_summary,"no_old_checkpoint_loaded":True})
    finally:
        env.close(); v6.simulation_app.close()

def main():
    args=parse_args(); root=args.run_root.resolve(); root.mkdir(parents=True,exist_ok=True)
    if args.mode=="preflight":
        sem=run_preflight(root,args.seed); print(json.dumps(clean({"REWARD_GATE":"PASS" if sem["all_pass"] else "FAIL","run_root":str(root)}),indent=2)); return 0 if sem["all_pass"] else 2
    if args.mode=="eval":
        run_v9_evaluation(args,root); return 0
    train_v9(args,root); return 0


if __name__=="__main__":
    try: raise SystemExit(main())
    except BaseException as exc:
        try: write_json(Path(sys.argv[sys.argv.index("--run-root")+1]) / "FAILURE.json", {"type":type(exc).__name__,"error":str(exc)})
        except Exception: pass
        raise
