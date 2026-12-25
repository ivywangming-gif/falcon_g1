#!/usr/bin/env python3
"""S2X_VOFA_G1_LOW_LEVEL_COMMAND_CONTRACT_LOCK.

No training.  This is a direct-command contract experiment around the
verified official G1 FALCON ONNX lifecycle.  It deliberately keeps the
sphere asset and OLD upper reference, and changes only the locomotion command.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
TEACHER = REPO / "scripts/s2x_vofa_g1_teacher_smoke_v3.py"
OLD_REF = REPO.parent / "runs/s2x_vofa_g1_baseline_contract_reset_v3_20260824/OLD_SPHERE_REFERENCE.json"
SPHERE_USD = REPO / ".cache/s2x_v3_sphere/g1_usd/g1_29dof_sphere_pusher.usda"
ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")
ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
BOX_DISTANCE = 1.8
BOX_DIMS = (1.4, 0.7, 0.8)
SPHERE_RADIUS = 0.032
DT = 0.02
N_STEPS = 150


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20260824)
    return p.parse_args()


ARGS = args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)

# Importing the existing teacher module owns the one verified SimulationApp.
os.environ["S2X_SCENE_MODE"] = "video"
os.environ["S2X_OFFICIAL_ACTION_CLIP"] = "1"
old_argv = list(sys.argv)
sys.argv = [str(TEACHER), "--run-root", str(ARGS.run_root / "_scene"), "--num-envs", "1", "--updates", "1", "--seed", str(ARGS.seed)]
try:
    import s2x_vofa_g1_teacher_smoke_v3 as teacher
finally:
    sys.argv = old_argv
teacher.s1.ARGS.mode = "video"

import cv2
import torch
from falcon_g1.cp1_7_training import build_actor_frame_torch


def jread(p):
    return json.loads(Path(p).read_text())


def sha256(p):
    import hashlib
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class ContractEnv(teacher.TeacherEnv):
    """Teacher lifecycle with the VOFA fixed walking indicator (always 1)."""

    def __init__(self, cfg):
        super().__init__(cfg)
        # The direct low-level contract case is the archived known-good stock
        # baseline: official/default upper target (all 14 upper offsets zero).
        # The OLD sphere reference remains frozen for the teacher/task runner;
        # it is intentionally not mixed into this command-only baseline.
        self.upper_ref.zero_()

    def _actor_frame(self):
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        cmd = self.vofa_command
        ref = self.upper_ref
        return build_actor_frame_torch({
            "actions": self.previous_action,
            "base_ang_vel": self.robot.data.root_ang_vel_b,
            "command_ang_vel": cmd[:, 2:3],
            "command_base_height": torch.full((self.num_envs, 1), 0.75, device=self.device),
            "command_lin_vel": cmd[:, :2],
            "command_stand": torch.ones((self.num_envs, 1), device=self.device),
            "command_waist_dofs": torch.zeros((self.num_envs, 3), device=self.device),
            "dof_pos": q - self.default,
            "dof_vel": dq,
            "projected_gravity": self.robot.data.projected_gravity_b,
            "ref_upper_dof_pos": ref,
        })

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        ids = env_ids.to(device=self.device, dtype=torch.long)
        # Restore the registered stock FALCON reset exactly: free root at
        # (0,0,0.8), identity orientation, default 29-D q/dq=0, and a box at
        # x=4 m.  This is the command-only baseline, not the task reset.
        root = torch.zeros((len(ids), 7), device=self.device)
        root[:, 0:3] = self.scene.env_origins[ids] + torch.tensor((0.0, 0.0, 0.8), device=self.device)
        root[:, 3] = 1.0
        self.robot.write_root_pose_to_sim(root, ids)
        self.robot.write_root_velocity_to_sim(torch.zeros((len(ids), 6), device=self.device), ids)
        q_off = torch.tensor(teacher.s1.DEFAULT_JOINT_POS, device=self.device).expand(len(ids), -1).clone()
        q_isaac = q_off[:, self.to_isaac]
        self.robot.write_joint_state_to_sim(q_isaac, torch.zeros_like(q_isaac), None, ids)
        root = self.robot.data.root_pos_w[ids]
        pose = torch.zeros((len(ids), 7), device=self.device)
        pose[:, 0] = root[:, 0] + 4.0
        pose[:, 1] = root[:, 1]
        pose[:, 2] = self.scene.env_origins[ids, 2] + 0.4
        pose[:, 3] = 1.0
        self.box.write_root_pose_to_sim(pose, ids)
        self.box.write_root_velocity_to_sim(torch.zeros((len(ids), 6), device=self.device), ids)
        self.goal_world[ids] = pose[:, :3] + torch.tensor((1.2, 0.0, 0.0), device=self.device)
        self.box.write_data_to_sim()
        self.robot.write_data_to_sim()
        self.box.write_data_to_sim()
        self.vofa_command[ids] = 0.0
        self.previous_action[ids] = 0.0
        self.actions[ids] = 0.0
        # Registered stock lifecycle starts from ObservationHistory.zeros();
        # the first control tick appends one current frame.  Do not replicate
        # the current frame into all five slots here.
        self.history[ids] = 0.0


class Onnx:
    def __init__(self):
        if sha256(ONNX) != ONNX_SHA:
            raise RuntimeError("OFFICIAL_ONNX_SHA_MISMATCH")
        import onnxruntime as ort
        self.s = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
        self.name = self.s.get_inputs()[0].name

    def __call__(self, x):
        y = self.s.run(None, {self.name: x.detach().cpu().numpy().astype(np.float32)})[0]
        return torch.from_numpy(np.asarray(y)).to(x.device, dtype=torch.float32)


def camera(env, view, label):
    root = env.robot.data.root_pos_w[0]
    box = env.box.data.root_pos_w[0]
    target = torch.tensor([[(float(root[0] + box[0]) / 2), float(root[1]), .70]], device=env.device)
    eye = target + (torch.tensor([[2.7, -4.0, 1.65]], device=env.device) if view == "front" else torch.tensor([[.8, 4.0, 1.35]], device=env.device))
    env.camera.set_world_poses_from_view(eye, target)
    env.camera.update(DT)
    env.sim.render()
    rgb = env.camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
    im = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.putText(im, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .48, (245, 245, 245), 1, cv2.LINE_AA)
    return im


def contacts(env, body_name):
    try:
        names = list(env.all_contacts.body_names)
        i = names.index(body_name)
        return float(torch.linalg.vector_norm(env.all_contacts.data.net_forces_w[0, i]).item())
    except Exception:
        return float("nan")


def reset_pngs(env, out):
    cv2.imwrite(str(out / "RESET_FRONT.png"), camera(env, "front", "DIRECT CONTRACT RESET | walking=1 | box free-space"))
    cv2.imwrite(str(out / "RESET_SIDE.png"), camera(env, "side", "DIRECT CONTRACT RESET | base-height=.75 | waist=0"))


def run_case(env, onnx, out, name, vx):
    d = out / name.lower()
    d.mkdir(parents=True, exist_ok=True)
    env.reset(seed=ARGS.seed)
    old = jread(OLD_REF)["upper_q_14d"]
    cmd = torch.tensor([[vx, 0.0, 0.0]], device=env.device)
    env.vofa_command.zero_()
    env.upper_ref.copy_(env.upper_ref.new_tensor(old).expand(1, -1))
    initial_root = env.robot.data.root_pos_w.clone()
    initial_box = env.box.data.root_pos_w.clone()
    fw = cv2.VideoWriter(str(d / "GLOBAL_FRONT.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 50., (640, 480))
    sw = cv2.VideoWriter(str(d / "GLOBAL_SIDE.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 50., (640, 480))
    rows = []
    termination = None
    last_front = last_side = None
    for k in range(N_STEPS):
        # Direct, unsmoothed command.  The first inference sees reset history;
        # subsequent frames carry the command through the official lifecycle.
        env.vofa_command.copy_(cmd)
        inp = env.history.clone()
        if k == 0:
            frame = env._actor_frame()
            inp.zero_()
            inp[:, -1] = frame
        raw = onnx(inp.reshape(1, -1))
        qref = env.upper_ref.clone()
        _, _, term, trunc, _ = env.step(raw)
        terminated = bool(term[0] | trunc[0])
        qactual = env.robot.data.joint_pos[:, env.to_official].clone()
        qtarget = env.processed_actions[:, env.to_official].clone()
        root_v_b = env.robot.data.root_lin_vel_b[0].clone()
        root_p = env.robot.data.root_pos_w[0].clone()
        grav = env.robot.data.projected_gravity_b[0].clone()
        box_p = env.box.data.root_pos_w[0].clone()
        # Contact/foot data are diagnostic only; the box remains far away.
        fl = contacts(env, "left_ankle_roll_link")
        fr = contacts(env, "right_ankle_roll_link")
        row = {
            "time_s": (k + 1) * DT, "requested_hl_vx": vx,
            "actual_falcon_command_lin_x": float(env.actual_command[0, 0]),
            "actual_falcon_command_lin_y": float(env.actual_command[0, 1]),
            "walking_flag": 1, "base_height_command": .75,
            "waist_yaw": 0., "waist_roll": 0., "waist_pitch": 0.,
            "root_body_vx": float(root_v_b[0]), "root_body_vy": float(root_v_b[1]), "root_body_wz": float(env.robot.data.root_ang_vel_b[0, 2]),
            "root_world_dx": float(root_p[0] - initial_root[0, 0]), "root_world_dy": float(root_p[1] - initial_root[0, 1]),
            "box_world_dx": float(box_p[0] - initial_box[0, 0]), "projected_gravity_x": float(grav[0]), "projected_gravity_y": float(grav[1]),
            "left_foot_force": fl, "right_foot_force": fr,
            "terminated": terminated,
            "q_ref_upper": json.dumps(qref[0].detach().cpu().tolist()),
            "raw_onnx_action": json.dumps(raw[0].detach().cpu().tolist()),
            "q_target_upper": json.dumps(qtarget[0, 15:].detach().cpu().tolist()),
            "q_target_native29": json.dumps(qtarget[0].detach().cpu().tolist()),
            "q_actual_native29": json.dumps(qactual[0].detach().cpu().tolist()),
            "onnx_input_575": json.dumps(inp[0].reshape(-1).detach().cpu().tolist()),
            "history_5x115": json.dumps(inp[0].detach().cpu().tolist()),
        }
        rows.append(row)
        for view, writer in (("front", fw), ("side", sw)):
            im = camera(env, view, f"{name} t={(k+1)*DT:.2f}s cmd={vx:+.2f} walk=1")
            writer.write(im)
            if view == "front": last_front = im
            else: last_side = im
            if k == 24: cv2.imwrite(str(d / ("T_0P5S_" + view.upper() + ".png")), im)
            if k == 49: cv2.imwrite(str(d / ("T_1P0S_" + view.upper() + ".png")), im)
        if k == 0:
            cv2.imwrite(str(d / "RESET_FRONT.png"), last_front)
            cv2.imwrite(str(d / "RESET_SIDE.png"), last_side)
        if terminated:
            termination = (k + 1) * DT
            cv2.imwrite(str(d / "TERMINATION_FRONT.png"), last_front)
            cv2.imwrite(str(d / "TERMINATION_SIDE.png"), last_side)
            break
    fw.release(); sw.release()
    fields = list(rows[0]) if rows else ["time_s"]
    with (d / "trace.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    # Numeric arrays are also saved without lossy CSV string parsing.
    np.savez_compressed(d / "trace_arrays.npz", raw=np.asarray([[*json.loads(r["raw_onnx_action"])] for r in rows], dtype=np.float32), qtarget=np.asarray([[*json.loads(r["q_target_native29"])] for r in rows], dtype=np.float32), qactual=np.asarray([[*json.loads(r["q_actual_native29"])] for r in rows], dtype=np.float32), qref=np.asarray([[*json.loads(r["q_ref_upper"])] for r in rows], dtype=np.float32), onnx_input=np.asarray([[*json.loads(r["onnx_input_575"])] for r in rows], dtype=np.float32))
    summary = {"case": name, "requested_vx": vx, "walking_flag": 1, "base_height": .75, "waist": [0., 0., 0.], "termination_s": termination, "frames": len(rows), "root_body_vx_mean_last_1s": float(np.mean([r["root_body_vx"] for r in rows[-50:]])) if rows else None, "root_world_dx": rows[-1]["root_world_dx"] if rows else None, "box_world_dx": rows[-1]["box_world_dx"] if rows else None, "video_front": str(d / "GLOBAL_FRONT.mp4"), "video_side": str(d / "GLOBAL_SIDE.mp4")}
    (d / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    if sha256(ONNX) != ONNX_SHA: raise RuntimeError("ONNX_SHA")
    cfg = teacher.TeacherEnvCfg(); cfg.scene.num_envs = 1; cfg.terrain.num_envs = 1; cfg.robot.spawn.usd_path = str(SPHERE_USD); cfg.seed = ARGS.seed
    env = ContractEnv(cfg); env.reset(seed=ARGS.seed); onnx = Onnx(); reset_pngs(env, ARGS.run_root)
    cases = {n: run_case(env, onnx, ARGS.run_root, n, v) for n, v in (("FORWARD", .30), ("ZERO", 0.), ("BACKWARD", -.30))}
    (ARGS.run_root / "DIRECT_COMMAND_CONTRACT.json").write_text(json.dumps({"fixed_walking_flag": 1, "fixed_root_height": .75, "fixed_waist": [0.,0.,0.], "upper_reference": "official_default_14d_zero", "cases": cases}, indent=2) + "\n")
    env.close(); teacher.s1.simulation_app.close(); print(json.dumps(cases, indent=2), flush=True)


if __name__ == "__main__": main()
