#!/usr/bin/env python3
"""S2X_VOFA_G1_TEACHER_PRECONTACT_CAUSAL_GATE.

No PPO is performed here.  The script reuses the already locked official
ONNX + sphere lifecycle, audits the old smoke reset, then runs three identical
free-space command interventions (backward/zero/forward).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
TEACHER = REPO / "scripts/s2x_vofa_g1_teacher_smoke_v3.py"
OLD_RUN = REPO.parent / "runs/s2x_vofa_g1_teacher_interface_lock_smoke_20260824_retry4"
CONFIG = REPO.parent / "runs/s2x_vofa_official_teacher_fidelity_lock_20260823/teacher_policy/config.yaml"


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20260824)
    p.add_argument("--num-envs", type=int, default=3)
    return p.parse_args()


ARGS = args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)

# Importing the locked smoke module imports the worker, which owns the single
# Isaac SimulationApp.  We intentionally do not instantiate a second App.
old_argv = list(sys.argv)
sys.argv = [str(TEACHER), "--run-root", str(ARGS.run_root / "_scene"), "--num-envs", str(ARGS.num_envs), "--updates", "1", "--seed", str(ARGS.seed)]
try:
    import s2x_vofa_g1_teacher_smoke_v3 as teacher
finally:
    sys.argv = old_argv

import torch


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")


def append_csv(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            w.writeheader()
        w.writerow({k: (float(v) if isinstance(v, (np.floating, torch.Tensor)) and np.ndim(v) == 0 else v) for k, v in row.items()})


def sphere_box_gap(env):
    sphere = env.sphere_centers()
    rear = env.box.data.root_pos_w[:, 0] - 0.70
    # Push direction is +world-x in the registered reset.  Sphere surface is
    # conservative radius ahead of the center.
    return rear.unsqueeze(-1) - (sphere[:, :, 0] + 0.032)


def contact_force(env):
    f = env._contact_forces()[:, [env.box_left_contact_id, env.box_right_contact_id]]
    return f, torch.linalg.vector_norm(f, dim=-1)


def reset_box_far(env, distance=2.0):
    ids = env.robot._ALL_INDICES
    pose = env.box.data.root_pos_w[ids].clone()
    pose[:, 0] += distance
    quat = env.box.data.root_quat_w[ids].clone()
    env.box.write_root_pose_to_sim(torch.cat((pose, quat), -1), ids)
    env.box.write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=env.device), ids)
    env.box.write_data_to_sim()
    env.goal_world[:] = pose + torch.tensor((1.20, 0.0, 0.0), device=env.device)
    env.vofa_command[:] = 0.0
    env.upper_ref[:] = env.upper_ref.new_tensor(json.loads(teacher.OLD_REF.read_text())["upper_q_14d"])
    env.high_action[:] = 0.0
    env.previous_action[:] = env.actions
    return pose.clone()


def audit_old_reset(env):
    # This is a no-step read of the exact reset geometry used by the completed
    # smoke.  No old rollout is replayed and no PPO state is loaded.
    f, fn = contact_force(env)
    gap = sphere_box_gap(env)
    box_v = env.box.data.root_lin_vel_w[:, 0]
    sphere = env.sphere_centers()
    return {
        "reset_gap_L_m": float(gap[0, 0]),
        "reset_gap_R_m": float(gap[0, 1]),
        "reset_filtered_force_L_N": float(fn[0, 0]),
        "reset_filtered_force_R_N": float(fn[0, 1]),
        "reset_box_vx_mps": float(box_v[0]),
        "reset_sphere_center_m": sphere[0].detach().cpu().tolist(),
        "old_update1_box_vx_mps": 0.16952018032537808,
        "old_update20_box_vx_mps": -1.5276409559561444e-6,
        "old_rollout_contact_timestamps_saved": False,
        "first_contact_time": "UNKNOWN (old smoke saved update aggregates only)",
        "bilateral_time": "UNKNOWN (old smoke saved update aggregates only)",
        "precontact_duration": "UNKNOWN (old smoke saved update aggregates only)",
        "box_displacement_before_first_contact": "UNKNOWN (no frame trace)",
        "premature_contact_in_smoke": bool(float(gap.min()) <= 0.01),
        "interpretation": "reset geometry is inside/near the contact envelope; update-1 positive box vx cannot be attributed to a learned forward approach",
    }


def run_cases(env, onnx, out):
    names = ("BACKWARD", "ZERO", "FORWARD")
    commands = torch.tensor(((-0.30, 0.0, 0.0), (0.0, 0.0, 0.0), (0.30, 0.0, 0.0)), device=env.device)
    initial_pose = reset_box_far(env)
    initial_box = initial_pose[:, :3].clone()
    gap0 = sphere_box_gap(env)
    f0, fn0 = contact_force(env)
    if float(gap0.min()) < 0.40:
        raise RuntimeError(f"FREE_SPACE_GAP_CONTRACT_FAIL:{gap0.detach().cpu().tolist()}")
    if float((env.box.data.root_pos_w[:, :3] - initial_box).norm(dim=-1).max()) > 0.005:
        raise RuntimeError("FREE_SPACE_RESET_DISPLACEMENT_CONTRACT_FAIL")
    if float(fn0.max()) > 0.1:
        raise RuntimeError("FREE_SPACE_STALE_CONTACT_CONTRACT_FAIL")
    logs = out / "precontact_reward_trace.csv"
    returns = torch.zeros(3, device=env.device)
    discounted = torch.ones(3, device=env.device)
    prev_high = torch.zeros(3, 17, device=env.device)
    max_gap = gap0.clone(); first_contact = torch.full((3, 2), -1.0, device=env.device)
    root_initial = env.robot.data.root_pos_w[:, 0].clone()
    box_initial = env.box.data.root_pos_w[:, 0].clone()
    for t in range(50):  # 1 s at 50 Hz, four 200-Hz physics steps per transition.
        env.vofa_command.copy_(commands)
        nominal = env.upper_ref.new_tensor(json.loads(teacher.OLD_REF.read_text())["upper_q_14d"])
        env.upper_ref.copy_(nominal.expand(3, -1))
        native = onnx(env.history.reshape(3, -1))
        _, _, term, trunc, _ = env.step(native)
        reward, terms = teacher.vofa_reward(env, prev_high)
        returns += reward
        discounted *= teacher.GAMMA
        sphere_gap = sphere_box_gap(env); max_gap = torch.minimum(max_gap, sphere_gap)
        _, force_norm = contact_force(env)
        contact = force_norm > 0.25
        for i in range(3):
            for j in range(2):
                if first_contact[i, j] < 0 and bool(contact[i, j]):
                    first_contact[i, j] = float((t + 1) * teacher.HL_DT)
        if t % 5 == 4 or t == 0:
            for i, name in enumerate(names):
                row = {
                    "case": name, "time_s": (t + 1) * teacher.HL_DT,
                    "root_x_m": float(env.robot.data.root_pos_w[i, 0] - root_initial[i]),
                    "root_vx_mps": float(env.robot.data.root_lin_vel_b[i, 0]),
                    "sphere_obj_dist_L_m": float(terms["left_ee_distance"][i]),
                    "sphere_obj_dist_R_m": float(terms["right_ee_distance"][i]),
                    "harmonic_reach": float(terms["reach_raw"][i]),
                    "reach_weighted": float(terms["reach_weighted"][i]),
                    "alignment": float(terms["alignment_raw"][i]),
                    "push": float(terms["push_raw"][i]),
                    "smooth_penalty": float(terms["smooth_penalty"][i]),
                    "upper_residual_penalty": float(terms["upper_residual_penalty"][i]),
                    "object_tilt_penalty": float(terms["object_tilt_penalty"][i]),
                    "total_reward": float(reward[i]),
                    "box_x_m": float(env.box.data.root_pos_w[i, 0] - box_initial[i]),
                    "box_vx_mps": float(terms["box_vx"][i]),
                    "gap_L_m": float(sphere_gap[i, 0]), "gap_R_m": float(sphere_gap[i, 1]),
                    "left_contact": bool(contact[i, 0]), "right_contact": bool(contact[i, 1]),
                    "termination": bool(term[i] | trunc[i]),
                    "cmd_vx": float(env.vofa_command[i, 0]),
                }
                append_csv(logs, row)
    for i, name in enumerate(names):
        out_case = {
            "case": name,
            "discounted_1s_return": float(returns[i].item()),
            "mean_instant_reward": float((returns[i] / 50.0).item()),
            "initial_gap_L_m": float(gap0[i, 0]), "initial_gap_R_m": float(gap0[i, 1]),
            "minimum_gap_L_m": float(max_gap[i, 0]), "minimum_gap_R_m": float(max_gap[i, 1]),
            "first_contact_L_s": float(first_contact[i, 0]), "first_contact_R_s": float(first_contact[i, 1]),
            "root_displacement_m": float((env.robot.data.root_pos_w[i, 0] - root_initial[i]).item()),
            "box_displacement_m": float((env.box.data.root_pos_w[i, 0] - box_initial[i]).item()),
            "final_root_vx_mps": float(env.robot.data.root_lin_vel_b[i, 0].item()),
            "final_box_vx_mps": float(env.box.data.root_lin_vel_w[i, 0].item()),
        }
        write_json(out / f"{name.lower()}_summary.json", out_case)
    return {name: json.loads((out / f"{name.lower()}_summary.json").read_text()) for name in names}


def main():
    out = ARGS.run_root
    env = teacher.build_env()
    onnx = teacher.OfficialOnnx(teacher.ONNX)
    old_reset = audit_old_reset(env)
    write_json(out / "old_smoke_reset_audit.json", old_reset)
    summary = run_cases(env, onnx, out)
    returns = {k: float(v["discounted_1s_return"]) for k, v in summary.items()}
    forward = summary["FORWARD"]; backward = summary["BACKWARD"]
    sign_pass = forward["root_displacement_m"] > 0.0 and backward["root_displacement_m"] < 0.0
    reward_pass = returns["FORWARD"] > returns["ZERO"] > returns["BACKWARD"] and returns["FORWARD"] > returns["BACKWARD"]
    fidelity = {
        "official_config": str(CONFIG),
        "official_penalty_scales": {"action_rate": -1.0, "object_balance": -0.5, "default_upper_joints": -0.5},
        "official_penalty_schedule": [0.2, 1.0, 1000, 10000],
        "current_implementation": {"reach": {"formula": "harmonic exp(-d^2/2^2)", "weight": 1.25}, "push": {"formula": "exp(-goal_dist^2/10^2)", "weight": 2.5}, "alignment": {"formula": "exp(-angle^2/.25^2)", "weight": 2.0}, "action_rate": "-0.01 mean(delta_high^2)", "object_tilt": "-0.01 (1-|quat_w|)", "default_upper_joints": "not implemented as official target penalty; current upper residual penalty -0.01 against OLD sphere reference", "penalty_schedule": "not implemented"},
        "penalty_schedule_semantics": "UNRESOLVED (no author training implementation found locally; do not invent schedule semantics)",
        "upper_reference_semantics": "current residual is measured against approved OLD_SPHERE_REFERENCE, not absolute zero joint angles",
        "reward_term_fidelity": "FAIL_OFFICIAL_PENALTY_MISMATCH",
    }
    write_json(out / "reward_fidelity_audit.json", fidelity)
    verdict = {
        "PREMATURE_CONTACT_IN_SMOKE": "YES" if old_reset["premature_contact_in_smoke"] else "UNKNOWN",
        "SMOKE_TASK_INITIALIZATION": "UNFAITHFUL_PREMATURE_CONTACT" if old_reset["premature_contact_in_smoke"] else "UNKNOWN",
        "REWARD_TERM_FIDELITY": fidelity["reward_term_fidelity"],
        "PENALTY_SCHEDULE_SEMANTICS": fidelity["penalty_schedule_semantics"],
        "HIGH_LEVEL_VX_SIGN": "PASS" if sign_pass else "FAIL",
        "PRECONTACT_REWARD_ACTION_CAUSALITY": "PASS" if reward_pass else "FAIL",
        "returns": returns,
        "old_smoke_reset": old_reset,
        "cases": summary,
        "note": "No PPO, checkpoint resume, geometry, contactOffset or PD changes were made.",
    }
    write_json(out / "S2X_VOFA_G1_TEACHER_PRECONTACT_CAUSAL_GATE.json", verdict)
    print(json.dumps(verdict, indent=2), flush=True)
    env.close(); teacher.s1.simulation_app.close()


if __name__ == "__main__":
    main()
