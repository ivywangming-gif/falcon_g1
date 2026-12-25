#!/usr/bin/env python3
"""S2X V6 no-box jitter/upper-semantics diagnostic.

This is deliberately a diagnostic-only wrapper.  It does not instantiate a
PPO optimiser or load V5 checkpoints.  The simulator/lower controller is
borrowed from the clean V5 environment, while the high-level boundary is the
V6 11-D contract:

    [vx, vy, wz, d-left-shoulder(4), d-right-shoulder(4)]

The six wrist reference values remain immutable OLD-sphere values.  The
wrapper embeds the 11-D action into the V5 environment's native 17-D action
vector, so the frozen ONNX/history/PD path is not reimplemented here.

Cases:
  1. official: direct [+0.30, 0, 0] and zero proximal residual;
  2. mean: fresh V6 actor deterministic mean (no Normal sampling);
  3. exploration: locomotion fixed at [+0.30, 0, 0], proximal8 Gaussian
     noise with std exp(-2.9), wrists immutable.

The sphere USD and child offset are explicit CLI inputs.  This script is not
run automatically; it is only used after the corrected sphere static images
pass the <=3 mm visible attachment gate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
OLD_REF = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_baseline_contract_reset_v3_20260824/OLD_SPHERE_REFERENCE.json")

PHYSICS_DT = 0.005
CONTROL_DT = 0.020
STEPS_PER_CASE = 150  # three seconds at 50 Hz
NUM_JOINTS = 29
UPPER_DIM = 14
V6_ACTION_DIM = 11
V5_ACTION_DIM = 17
V6_LOGSTD = -2.9
PROX_INDICES = (0, 1, 2, 3, 7, 8, 9, 10)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--sphere-usd", type=Path, required=True)
    p.add_argument("--sphere-offset-x", type=float, required=True,
                   help="Sphere child x offset in hand-link frame (metres).")
    p.add_argument("--sphere-offset-y", type=float, default=0.01462729)
    p.add_argument("--sphere-offset-z", type=float, default=0.010)
    p.add_argument("--seed", type=int, default=20260824)
    return p.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.sphere_usd = ARGS.sphere_usd.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)


def clean(x):
    import torch
    if isinstance(x, torch.Tensor):
        return clean(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (int, bool, np.integer)) or x is None or isinstance(x, str):
        return x
    return str(x)


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n")


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# The V5 module parses its own arguments and creates one SimulationApp at
# import.  Give it a harmless gate argv, then restore this wrapper's argv.
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]
old_argv = list(sys.argv)
sys.argv = [str(REPO / "scripts/s2x_vofa_g1_clean_teacher_v5.py"),
            "--mode", "gate", "--run-root", str(ARGS.run_root / "_scene"),
            "--num-envs", "1", "--updates", "1", "--seed", str(ARGS.seed)]
os.environ["S2X_V5_RESET_UPPER_OLD"] = "1"
try:
    import s2x_vofa_g1_clean_teacher_v5 as v5
finally:
    sys.argv = old_argv

import cv2  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from falcon_g1.vofa_v6_contract import (  # noqa: E402
    ACTOR_DIM, V6Actor, build_actor_observation,
)


class FreshV6Actor(nn.Module):
    """Small independent fresh actor; no checkpoint loading."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(53, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 128), nn.ELU(),
            nn.Linear(128, 11),
        )

    def forward(self, obs):
        if obs.shape[-1] != ACTOR_DIM:
            raise RuntimeError(f"V6_ACTOR_OBS_DIM:{tuple(obs.shape)}")
        return self.net(obs)


def embed_v6(raw11: torch.Tensor) -> torch.Tensor:
    """Embed V6 [command, proximal8] into legacy-native 17-D adapter input."""
    raw17 = torch.zeros(raw11.shape[:-1] + (V5_ACTION_DIM,), device=raw11.device,
                        dtype=raw11.dtype)
    raw17[..., :3] = raw11[..., :3]
    idx = torch.as_tensor(PROX_INDICES, dtype=torch.long, device=raw11.device)
    raw17[..., 3 + idx] = raw11[..., 3:]
    return raw17


def v6_obs(env):
    """Build the exact 53-D V6 actor observation from current env state."""
    root_p = env.robot.data.root_pos_w
    root_q = env.robot.data.root_quat_w
    box_p = env.box.data.root_pos_w
    box_q = env.box.data.root_quat_w
    sphere = env._sphere_centers()
    ee_rel = v5.quat_rotate_inverse(
        root_q[:, None, :].expand(-1, 2, -1), sphere - box_p[:, None, :]
    ).reshape(env.num_envs, 6)
    obj_rot = v5.quat_matrix(root_q).transpose(1, 2).bmm(v5.quat_matrix(box_q)).reshape(env.num_envs, 9)
    goal_rel = v5.quat_rotate_inverse(root_q, env.goal_world - box_p)[:, :2]
    q = env.robot.data.joint_pos[:, env.to_official]
    dq = env.robot.data.joint_vel[:, env.to_official]
    pidx = torch.as_tensor(PROX_INDICES, dtype=torch.long, device=env.device)
    prev17 = env.physical_high_action
    prev11 = torch.cat((prev17[:, :3], prev17[:, 3 + pidx]), dim=-1)
    return build_actor_observation({
        "left_right_ee_object_relative_position_b": ee_rel,
        "object_rotation_matrix_b": obj_rot,
        "controlled_proximal_arm_q": q[:, 15:][:, pidx],
        "controlled_proximal_arm_dq": dq[:, 15:][:, pidx],
        "base_linear_velocity_b": env.robot.data.root_lin_vel_b,
        "base_angular_velocity_b": env.robot.data.root_ang_vel_b,
        "projected_gravity_b": env.robot.data.projected_gravity_b,
        "relative_goal_xy_b": goal_rel,
        "previous_physical_high_level_action": prev11,
    })


def torque_ratio(env):
    """Estimate PD torque ratio in official order without changing control."""
    q = env.robot.data.joint_pos[:, env.to_official]
    dq = env.robot.data.joint_vel[:, env.to_official]
    target = env.processed_actions[:, env.to_official]
    kp = env.effort.new_tensor(v5.JOINT_KP)
    kd = env.effort.new_tensor(v5.JOINT_KD)
    effort = env.effort
    tau = (kp * (target - q) - kd * dq).abs()
    return (tau / effort.clamp_min(1e-6)).amax(-1), tau / effort.clamp_min(1e-6)


def camera_frame(env, view, label):
    v5.set_cameras(env)
    try:
        env.sim.render()
    except Exception:
        pass
    cam = env.front_camera if view == "front" else env.side_camera
    image = cam.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cv2.putText(image, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .50,
                (255, 255, 255), 2, cv2.LINE_AA)
    return image


def run_case(env, label, action_fn, out):
    out.mkdir(parents=True, exist_ok=True)
    env.reset(seed=ARGS.seed)
    fw = cv2.VideoWriter(str(out / "GLOBAL_FRONT.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                         50.0, (640, 480))
    sw = cv2.VideoWriter(str(out / "GLOBAL_SIDE.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                         50.0, (640, 480))
    rows = []
    first_front = camera_frame(env, "front", f"{label} RESET")
    first_side = camera_frame(env, "side", f"{label} RESET")
    cv2.imwrite(str(out / "RESET_FRONT.png"), first_front)
    cv2.imwrite(str(out / "RESET_SIDE.png"), first_side)
    termination = None
    with torch.no_grad():
        for k in range(STEPS_PER_CASE):
            t = (k + 1) * CONTROL_DT
            raw11 = action_fn(k, env)
            if raw11.shape != (env.num_envs, 11):
                raise RuntimeError(f"V6_RAW_ACTION_SHAPE:{tuple(raw11.shape)}")
            raw17 = embed_v6(raw11)
            _, _, terminated, truncated, _ = env.step(raw17)
            done = bool((terminated | truncated)[0])
            snap = {
                "step": k, "time_s": t,
                "raw_vx": float(raw11[0, 0]), "raw_vy": float(raw11[0, 1]),
                "raw_wz": float(raw11[0, 2]),
                "proximal_action_l2": float(torch.linalg.vector_norm(raw11[0, 3:])),
                "qref_upper": env.q_ref_upper[0].detach().cpu().tolist(),
                "qactual_upper": env.robot.data.joint_pos[0, env.to_official][15:].detach().cpu().tolist(),
                "dq_upper": env.robot.data.joint_vel[0, env.to_official][15:].detach().cpu().tolist(),
                "sphere_xyz": env._sphere_centers()[0].detach().cpu().tolist(),
                "sphere_z_left": float(env._sphere_centers()[0, 0, 2]),
                "sphere_z_right": float(env._sphere_centers()[0, 1, 2]),
                "root_vx": float(env.robot.data.root_lin_vel_b[0, 0]),
                "root_x": float(env.robot.data.root_pos_w[0, 0]),
                "gravity": env.robot.data.projected_gravity_b[0].detach().cpu().tolist(),
                "termination": done,
            }
            max_ratio, ratios = torque_ratio(env)
            snap["max_torque_ratio"] = float(max_ratio)
            snap["torque_ratio_upper"] = ratios[0, 15:].detach().cpu().tolist()
            front = camera_frame(env, "front", f"{label} t={t:.2f}s")
            side = camera_frame(env, "side", f"{label} t={t:.2f}s")
            fw.write(front); sw.write(side)
            if k == 24:
                cv2.imwrite(str(out / "T_0P5S_FRONT.png"), front)
                cv2.imwrite(str(out / "T_0P5S_SIDE.png"), side)
            if k == STEPS_PER_CASE - 1:
                cv2.imwrite(str(out / "T_3P0S_FRONT.png"), front)
                cv2.imwrite(str(out / "T_3P0S_SIDE.png"), side)
            rows.append(snap)
            if snap["termination"]:
                termination = t
                cv2.imwrite(str(out / "TERMINATION_FRONT.png"), front)
                cv2.imwrite(str(out / "TERMINATION_SIDE.png"), side)
                break
    fw.release(); sw.release()
    fields = [k for k, v in rows[0].items() if not isinstance(v, (list, tuple))] if rows else ["step"]
    # JSON-encode vector fields while keeping a rectangular CSV.
    with (out / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["step"])
        w.writeheader(); w.writerows(rows)
    z = np.asarray([[r["sphere_z_left"], r["sphere_z_right"]] for r in rows], np.float32)
    qref = np.asarray([r["qref_upper"] for r in rows], np.float32)
    qact = np.asarray([r["qactual_upper"] for r in rows], np.float32)
    dq = np.asarray([r["dq_upper"] for r in rows], np.float32)
    summary = {
        "label": label, "frames": len(rows), "duration_s": len(rows) * CONTROL_DT,
        "termination_s": termination, "fall_or_termination": termination is not None,
        "root_vx_last1s": float(np.mean([r["root_vx"] for r in rows[-50:]])) if rows else None,
        "sphere_z_peak_to_peak_m": float(np.ptp(z, axis=0).max()) if len(z) else None,
        "sphere_z_rms_about_mean_m": float(np.sqrt(np.mean((z - z.mean(0)) ** 2))) if len(z) else None,
        "proximal_dq_rms_rad_s": float(np.sqrt(np.mean(dq[:, [0,1,2,3,7,8,9,10]] ** 2))) if len(dq) else None,
        "wrist_dq_rms_rad_s": float(np.sqrt(np.mean(dq[:, [4,5,6,11,12,13]] ** 2))) if len(dq) else None,
        "qref_rms_rad": float(np.sqrt(np.mean((qref - qref[0]) ** 2))) if len(qref) else None,
        "max_torque_ratio": float(max(r["max_torque_ratio"] for r in rows)) if rows else None,
        "videos": {"front": str(out / "GLOBAL_FRONT.mp4"), "side": str(out / "GLOBAL_SIDE.mp4")},
    }
    write_json(out / "summary.json", summary)
    return summary


def main():
    if not ONNX.is_file() or sha256(ONNX) != ONNX_SHA:
        raise RuntimeError("OFFICIAL_ONNX_SHA_MISMATCH")
    if not ARGS.sphere_usd.is_file():
        raise RuntimeError(f"SPHERE_ASSET_MISSING:{ARGS.sphere_usd}")
    torch.manual_seed(ARGS.seed); np.random.seed(ARGS.seed)
    # Patch only the diagnostic env's asset/point; native controller constants
    # and joint/inertia contracts are untouched.
    v5.VofaG1TeacherFixedStraightEnvCfg.robot.spawn.usd_path = str(ARGS.sphere_usd)
    v5.SPHERE_USD = ARGS.sphere_usd
    v5.SPHERE_OFFSETS = (
        (ARGS.sphere_offset_x, -ARGS.sphere_offset_y, ARGS.sphere_offset_z),
        (ARGS.sphere_offset_x, +ARGS.sphere_offset_y, ARGS.sphere_offset_z),
    )
    cfg = v5.VofaG1TeacherFixedStraightEnvCfg()
    cfg.scene.num_envs = 1; cfg.terrain.num_envs = 1
    env = v5.VofaG1TeacherFixedStraightEnv(cfg)
    env.low_policy = v5.OfficialOnnxBatch(ONNX)
    env.reset(seed=ARGS.seed)
    actor = FreshV6Actor().to(env.device).eval()
    root = ARGS.run_root
    # Case 1 is the frozen official baseline.  Case 2 starts from a new actor
    # and uses its deterministic mean.  Case 3 injects only proximal noise.
    def official(_k, _env):
        return torch.tensor([[0.30, 0.0, 0.0] + [0.0] * 8], device=env.device)

    def fresh_mean(_k, e):
        return actor(v6_obs(e))

    noise_gen = torch.Generator(device=env.device).manual_seed(ARGS.seed + 17)
    noise_std = math.exp(V6_LOGSTD)

    def exploration(_k, e):
        out = torch.zeros((1, 11), device=env.device)
        out[:, 0] = 0.30
        out[:, 3:] = torch.randn((1, 8), generator=noise_gen, device=env.device) * noise_std
        return out

    results = {
        "CASE1_OFFICIAL": run_case(env, "CASE1_OFFICIAL", official, root / "CASE1_OFFICIAL"),
        "CASE2_V6_MEAN": run_case(env, "CASE2_V6_MEAN", fresh_mean, root / "CASE2_V6_MEAN"),
        "CASE3_EXPLORATION": run_case(env, "CASE3_EXPLORATION", exploration, root / "CASE3_EXPLORATION"),
    }
    write_json(root / "V6_NO_BOX_JITTER_GATE.json", {
        "sphere_usd": str(ARGS.sphere_usd), "sphere_child_offset": [ARGS.sphere_offset_x, ARGS.sphere_offset_y, ARGS.sphere_offset_z],
        "sphere_radius_m": 0.032, "official_onnx_sha256": ONNX_SHA,
        "v6_action": "[vx,vy,wz,proximal_arm8]; wrists immutable",
        "evaluation_action_mode": "CASE2_MEAN; CASE3_FIXED_COMMAND_PLUS_GAUSSIAN_PROXIMAL",
        "case3_noise_std": noise_std, "cases": results,
    })
    env.close(); v5.simulation_app.close()
    print(json.dumps(clean(results), indent=2), flush=True)


if __name__ == "__main__":
    main()

