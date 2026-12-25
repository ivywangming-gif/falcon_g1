#!/usr/bin/env python3
"""Deterministic-mean evaluation for the completed S2X V8 retry.

This is evaluation only.  It reuses the V8 adapter installed by the retry
runner and the verified V6/official-FALCON lifecycle; it never creates an
optimizer or updates a checkpoint.  The retry's training helper did not save
an update-20 checkpoint, so the evaluator reports that snapshot as missing
instead of silently aliasing another checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import types
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
V6_PATH = REPO / "scripts/s2x_vofa_g1_clean_teacher_v6.py"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=20260824)
    return p.parse_args()


A = parse_args()
A.run_root = A.run_root.resolve()
A.out_root = A.out_root.resolve()
A.out_root.mkdir(parents=True, exist_ok=True)
os.environ["S2X_V6_RESET_UPPER_OLD"] = "1"
os.environ["S2X_V6_BOX_CENTER_X"] = "1.8"

# V6 parses its command line at import time.  Evaluation uses cameras but no
# training mode and a single environment.
sys.argv = [
    "s2x_vofa_g1_clean_teacher_v6.py", "--mode", "eval",
    "--run-root", str(A.out_root / "v6_import"), "--num-envs", "1",
    "--seed", str(A.seed), "--eval-seconds", str(A.seconds),
]


def load_v6():
    spec = importlib.util.spec_from_file_location("s2x_v8_eval_v6", str(V6_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError("V6_IMPORT_SPEC_FAILED")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def install_v8_adapter(m, env):
    """Install exactly the V8 training adapter, without an optimizer."""
    import torch

    prox = torch.as_tensor(m.PROXIMAL_ARM_UPPER_INDICES,
                           device=env.device, dtype=torch.long)

    def pre(self, actions):
        if actions.shape[-1] != 11:
            raise RuntimeError(f"V8_ACTION_SHAPE:{tuple(actions.shape)}")
        self.raw_high_action = actions.clone()
        self.previous_physical_high_action = self.physical_high_action.clone()
        raw = actions[:, :3]
        command = torch.stack((0.7 * raw[:, 0],
                               torch.zeros_like(raw[:, 1]),
                               1.6 * raw[:, 2]), -1)
        lo = torch.as_tensor(self.command_ranges.minimum,
                             device=self.device, dtype=actions.dtype)
        hi = torch.as_tensor(self.command_ranges.maximum,
                             device=self.device, dtype=actions.dtype)
        command = torch.maximum(torch.minimum(command, hi), lo)
        delta = 0.25 * actions[:, 3:]
        qraw = self.old_upper.clone()
        qraw[:, prox] = qraw[:, prox] + delta
        qref = torch.maximum(torch.minimum(qraw, self.q_upper[15:]),
                             self.q_lower[15:])
        self.command = command
        self.q_ref_upper = qref
        self.physical_high_action = torch.cat((command, delta), -1)
        self.clip_fraction = ((command != raw).any(-1).float()
                              + (qref != qraw).any(-1).float()) / 2.0
        frame = self._native_frame()
        self.native_history = torch.roll(self.native_history, shifts=-1, dims=1)
        self.native_history[:, -1] = frame
        self.native_action = self.low_policy(
            self.native_history.reshape(self.num_envs, -1))
        target = self.default.unsqueeze(0).expand(self.num_envs, -1).clone()
        target[:, :15] = self.default[:15] + 0.25 * self.native_action[:, :15]
        target[:, 15:] = self.q_ref_upper + 0.25 * self.native_action[:, 15:]
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        self.processed_actions = target[:, self.to_isaac]

    env._pre_physics_step = types.MethodType(pre, env)

    def obs(self):
        # This is the same V8 base-frame observation path used during PPO.
        root_p = self.robot.data.root_pos_w
        root_q = self.robot.data.root_quat_w
        box_p = self.box.data.root_pos_w
        box_q = self.box.data.root_quat_w
        sph = self._sphere_centers()
        sph_rel = m.quat_rotate_inverse(
            root_q[:, None, :].expand(-1, 2, -1),
            sph - box_p[:, None, :]).reshape(self.num_envs, 6)
        obj_rot = torch.bmm(
            m.quat_matrix(root_q).reshape(self.num_envs, 3, 3).transpose(1, 2),
            m.quat_matrix(box_q).reshape(self.num_envs, 3, 3),
        ).reshape(self.num_envs, 9)
        goal_rel = m.quat_rotate_inverse(root_q, self.goal_world - root_p)[:, :2]
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        actor = m.build_actor_observation({
            "left_right_ee_object_relative_position_b": sph_rel,
            "object_rotation_matrix_b": obj_rot,
            "controlled_proximal_arm_q": q[:, 15:][:, prox],
            "controlled_proximal_arm_dq": dq[:, 15:][:, prox],
            "base_linear_velocity_b": self.robot.data.root_lin_vel_b,
            "base_angular_velocity_b": self.robot.data.root_ang_vel_b,
            "projected_gravity_b": self.robot.data.projected_gravity_b,
            "relative_goal_xy_b": goal_rel,
            "previous_physical_high_level_action": self.physical_high_action,
        })
        matrix = self._box_contact_matrix()
        pair = matrix[:, [self.left_contact_id, self.right_contact_id]]
        c = (torch.linalg.vector_norm(pair, dim=-1).amax(-1) >
             m.CONTACT_THRESHOLD_N).float().unsqueeze(-1)
        obj_com = m.quat_rotate_inverse(root_q, box_p - root_p)
        obj_lin = m.quat_rotate_inverse(root_q, self.box.data.root_lin_vel_w)
        obj_ang = m.quat_rotate_inverse(root_q, self.box.data.root_ang_vel_w)
        critic = m.build_privileged_critic_observation(actor, {
            "object_contact_flag": c,
            "object_com_b": obj_com,
            "object_mass_kg": torch.full((self.num_envs, 1), 5.0,
                                          device=self.device),
            "object_dimensions_m": torch.tensor(m.BOX_DIMS,
                                                 device=self.device).expand(self.num_envs, -1),
            "object_linear_velocity_b": obj_lin,
            "object_angular_velocity_b": obj_ang,
        })
        return actor, critic

    env.actor_critic_obs = types.MethodType(obs, env)

    def getobs(self):
        a, c = self.actor_critic_obs()
        return {"policy": a, "critic": c}

    env._get_observations = types.MethodType(getobs, env)


def add_goal_marker(m):
    """Add visual-only red goal marker; no collision or rigid body."""
    red = m.sim_utils.PreviewSurfaceCfg(diffuse_color=(0.92, 0.02, 0.02), opacity=0.38)
    pinmat = m.sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.03, 0.03), opacity=0.95)
    disc = m.sim_utils.CylinderCfg(
        radius=0.30, height=0.008, axis="Z", visual_material=red,
        collision_props=m.sim_utils.CollisionPropertiesCfg(collision_enabled=False))
    pin = m.sim_utils.CylinderCfg(
        radius=0.035, height=0.16, axis="Z", visual_material=pinmat,
        collision_props=m.sim_utils.CollisionPropertiesCfg(collision_enabled=False))
    disc.func("/World/S2X_V8_RetryGoal", disc, translation=(3.0, 0.0, 0.004))
    pin.func("/World/S2X_V8_RetryGoalPin", pin, translation=(3.0, 0.0, 0.08))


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
    if isinstance(v, (np.floating, float)):
        return float(v)
    if isinstance(v, (np.integer, int, bool)) or v is None or isinstance(v, str):
        return v
    return str(v)


def snapshot(m, env, goal_xy=(3.0, 0.0)):
    import torch
    sph = env._sphere_centers()
    box = env.box.data.root_pos_w
    root = env.robot.data.root_pos_w
    d = torch.linalg.vector_norm(sph - box[:, None, :], dim=-1)
    e0 = torch.exp(-d[:, 0] ** 2 / 4.0)
    e1 = torch.exp(-d[:, 1] ** 2 / 4.0)
    reach = 2.0 * e0 * e1 / (e0 + e1 + 1e-8)
    mat = env._box_contact_matrix()
    pair = mat[:, [env.left_contact_id, env.right_contact_id]]
    force = torch.linalg.vector_norm(pair, dim=-1)
    left = force[:, 0] > m.CONTACT_THRESHOLD_N
    right = force[:, 1] > m.CONTACT_THRESHOLD_N
    illegal = (torch.linalg.vector_norm(mat[:, env.illegal_ids], dim=-1).amax(-1)
               if env.illegal_ids.numel() else torch.zeros(env.num_envs, device=env.device))
    goal = torch.tensor([goal_xy[0], goal_xy[1]], device=env.device)
    goal_dist = torch.linalg.vector_norm(goal[None, :] - box[:, :2], dim=-1)
    # Rear-face geometric gap using the actual sphere center and the fixed
    # pusher radius.  This is auxiliary telemetry, not a contact definition.
    rear = box[:, 0] - m.BOX_DIMS[0] / 2.0
    sphere_front = sph[:, :, 0].amax(-1) + 0.032
    face_gap = rear - sphere_front
    return {
        "root_x": float(root[0, 0]), "root_y": float(root[0, 1]),
        "root_z": float(root[0, 2]), "root_vx": float(env.robot.data.root_lin_vel_b[0, 0]),
        "root_vy": float(env.robot.data.root_lin_vel_b[0, 1]),
        "box_x": float(box[0, 0]), "box_y": float(box[0, 1]),
        "box_vx": float(env.box.data.root_lin_vel_w[0, 0]),
        "box_vy": float(env.box.data.root_lin_vel_w[0, 1]),
        "box_goal_distance": float(goal_dist[0]),
        "left_distance_center": float(d[0, 0]),
        "right_distance_center": float(d[0, 1]),
        "reach_raw": float(reach[0]), "left_force": float(force[0, 0]),
        "right_force": float(force[0, 1]), "left_contact": bool(left[0]),
        "right_contact": bool(right[0]),
        "bilateral": bool((left & right)[0]), "illegal_force": float(illegal[0]),
        "face_gap_m": float(face_gap[0]),
    }


def render_frames(m, env, label):
    import cv2
    m.set_cameras(env)
    env.sim.render()
    snap = snapshot(m, env)
    out = []
    for cam in (env.front_camera, env.side_camera):
        img = cam.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.putText(img, f"S2X V8 retry1 {label} GOAL=(3,0) r=.30", (8, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 2,
                    cv2.LINE_AA)
        cv2.putText(img, f"box-goal={snap['box_goal_distance']:.2f}m root={snap['root_vx']:+.2f} box={snap['box_vx']:+.2f}",
                    (8, 44), cv2.FONT_HERSHEY_SIMPLEX, .39, (255, 255, 255), 1,
                    cv2.LINE_AA)
        out.append(img)
    return out, snap


def map_frame(rows, label, width=800, height=600):
    """Top-down trajectory map with a red goal zone (actual recorded state)."""
    import cv2
    img = np.full((height, width, 3), 245, dtype=np.uint8)
    # Fixed world window keeps all checkpoint videos directly comparable.
    xmin, xmax, ymin, ymax = -0.6, 3.5, -1.5, 1.5
    def xy(x, y):
        return (int((x - xmin) / (xmax - xmin) * (width - 80) + 40),
                int((ymax - y) / (ymax - ymin) * (height - 80) + 40))
    gx, gy = xy(3.0, 0.0)
    rr = int(.30 / (xmax - xmin) * (width - 80))
    cv2.circle(img, (gx, gy), rr, (70, 70, 255), 2)
    cv2.circle(img, (gx, gy), 4, (0, 0, 255), -1)
    bx, by = xy(1.8, 0.0)
    cv2.rectangle(img, (bx - 14, by - 25), (bx + 14, by + 25), (80, 120, 170), -1)
    if rows:
        robot = [xy(r["root_x"], r["root_y"]) for r in rows]
        box = [xy(r["box_x"], r["box_y"]) for r in rows]
        for pts, color in ((robot, (220, 80, 40)), (box, (70, 110, 190))):
            if len(pts) > 1:
                cv2.polylines(img, [np.asarray(pts, dtype=np.int32)], False, color, 2)
            if pts:
                cv2.circle(img, pts[-1], 6, color, -1)
    cv2.putText(img, f"TOP-DOWN {label} | red=goal zone r=.30m", (12, 25),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.putText(img, "blue=robot trajectory  brown=box trajectory", (12, 49),
                cv2.FONT_HERSHEY_SIMPLEX, .45, (20, 20, 20), 1, cv2.LINE_AA)
    return img


def load_actor(m, env, path):
    import torch
    actor = m.V6Actor().to(env.device).eval()
    payload = torch.load(path, map_location=env.device, weights_only=False)
    actor.load_state_dict(payload["actor"], strict=True)
    return actor, payload


def run_case(m, env, actor, label, checkpoint, out):
    import cv2
    import torch
    out.mkdir(parents=True, exist_ok=True)
    env.reset(seed=A.seed)
    front_path = out / "GLOBAL_FRONT.mp4"
    side_path = out / "GLOBAL_SIDE.mp4"
    top_path = out / "GLOBAL_TOPDOWN.mp4"
    fw = cv2.VideoWriter(str(front_path), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480))
    sw = cv2.VideoWriter(str(side_path), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480))
    tw = cv2.VideoWriter(str(top_path), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (800, 600))
    if not fw.isOpened() or not sw.isOpened() or not tw.isOpened():
        raise RuntimeError(f"V8_EVAL_VIDEO_WRITER_FAILED:{label}")
    first_images, reset_snap = render_frames(m, env, f"{label} RESET")
    cv2.imwrite(str(out / "RESET_FRONT.png"), first_images[0])
    cv2.imwrite(str(out / "RESET_SIDE.png"), first_images[1])
    obs = env._get_observations()
    rows = []
    event_saved = {"closest_precontact": False, "first_contact": False,
                   "first_bilateral": False, "success": False, "termination": False}
    first_contact = first_bilateral = None
    bilateral_run = 0.0; longest_bilateral = 0.0; bilateral_frames = 0
    termination = None; illegal_seen = False; min_sum = float("inf")
    steps = int(round(A.seconds / m.CONTROL_DT))
    with torch.no_grad():
        for k in range(steps):
            raw = actor(obs["policy"])  # actor mean: distribution() is never sampled
            next_obs, reward, term, trunc, _ = env.step(raw)
            t = (k + 1) * m.CONTROL_DT
            done = bool((term | trunc)[0])
            images, snap = render_frames(m, env, f"{label} t={t:.2f}s")
            snap.update({
                "step": k, "time_s": t, "raw_vx": float(raw[0, 0]),
                "raw_vy": float(raw[0, 1]), "raw_wz": float(raw[0, 2]),
                "raw_upper_l2": float(torch.linalg.vector_norm(raw[0, 3:])),
                "physical_vx": float(env.command[0, 0]),
                "physical_vy": float(env.command[0, 1]),
                "physical_wz": float(env.command[0, 2]),
                "done": done,
            })
            rows.append(snap)
            bilateral = snap["bilateral"]
            if snap["left_contact"] or snap["right_contact"]:
                if first_contact is None:
                    first_contact = t
                if not event_saved["first_contact"]:
                    cv2.imwrite(str(out / "FIRST_CONTACT_FRONT.png"), images[0])
                    cv2.imwrite(str(out / "FIRST_CONTACT_SIDE.png"), images[1])
                    event_saved["first_contact"] = True
            if bilateral:
                bilateral_frames += 1; bilateral_run += m.CONTROL_DT
                longest_bilateral = max(longest_bilateral, bilateral_run)
                if first_bilateral is None:
                    first_bilateral = t
                    cv2.imwrite(str(out / "FIRST_BILATERAL_FRONT.png"), images[0])
                    cv2.imwrite(str(out / "FIRST_BILATERAL_SIDE.png"), images[1])
            else:
                bilateral_run = 0.0
            if snap["illegal_force"] > m.ILLEGAL_TERMINATION_FORCE_N:
                illegal_seen = True
                if not event_saved["termination"]:
                    cv2.imwrite(str(out / "FIRST_ILLEGAL_FRONT.png"), images[0])
                    cv2.imwrite(str(out / "FIRST_ILLEGAL_SIDE.png"), images[1])
            if not snap["left_contact"] and not snap["right_contact"]:
                sm = snap["left_distance_center"] + snap["right_distance_center"]
                if sm < min_sum:
                    min_sum = sm
                    cv2.imwrite(str(out / "CLOSEST_PRECONTACT_FRONT.png"), images[0])
                    cv2.imwrite(str(out / "CLOSEST_PRECONTACT_SIDE.png"), images[1])
            if snap["box_goal_distance"] <= 0.30:
                if not event_saved["success"]:
                    cv2.imwrite(str(out / "SUCCESS_FRONT.png"), images[0])
                    cv2.imwrite(str(out / "SUCCESS_SIDE.png"), images[1])
                    event_saved["success"] = True
            if done:
                termination = t
                cv2.imwrite(str(out / "TERMINATION_FRONT.png"), images[0])
                cv2.imwrite(str(out / "TERMINATION_SIDE.png"), images[1])
                event_saved["termination"] = True
            fw.write(images[0]); sw.write(images[1]);
            tw.write(map_frame(rows, f"{label} t={t:.2f}s"))
            obs = next_obs
            if done:
                break
    fw.release(); sw.release(); tw.release()
    with (out / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["step"])
        writer.writeheader(); writer.writerows(rows)
    tail = rows[-min(len(rows), 250):]
    summary = {
        "checkpoint": str(checkpoint), "checkpoint_update": int(torch.load(checkpoint, map_location="cpu", weights_only=False).get("update", -1)),
        "action_mode": "DETERMINISTIC_ACTOR_MEAN",
        "duration_s": len(rows) * m.CONTROL_DT, "termination_time_s": termination,
        "fall_or_termination": termination is not None, "illegal_contact": illegal_seen,
        "first_contact_s": first_contact, "first_bilateral_s": first_bilateral,
        "bilateral_fraction": bilateral_frames / max(len(rows), 1),
        "longest_true_bilateral_duration_s": longest_bilateral,
        "ee_center_distance_median": float(np.median([0.5 * (r["left_distance_center"] + r["right_distance_center"]) for r in rows])) if rows else None,
        "ee_center_distance_last5s_mean": float(np.mean([0.5 * (r["left_distance_center"] + r["right_distance_center"]) for r in tail])) if tail else None,
        "reach_last5s_mean": float(np.mean([r["reach_raw"] for r in tail])) if tail else None,
        "root_vx_last5s_mean": float(np.mean([r["root_vx"] for r in tail])) if tail else None,
        "box_vx_last5s_mean": float(np.mean([r["box_vx"] for r in tail])) if tail else None,
        "box_displacement_m": float(rows[-1]["box_x"] - reset_snap["box_x"]) if rows else None,
        "final_box_goal_distance_m": rows[-1]["box_goal_distance"] if rows else None,
        "high_level_raw_mean": [float(np.mean([r[k] for r in rows])) for k in ("raw_vx", "raw_vy", "raw_wz")] if rows else None,
        "front_video": str(front_path), "side_video": str(side_path), "topdown_video": str(top_path),
    }
    (out / "SUMMARY.json").write_text(json.dumps(clean(summary), indent=2) + "\n")
    return summary


def main():
    m = load_v6()
    import torch
    torch.manual_seed(A.seed); np.random.seed(A.seed)
    env = m.build_env(1, "eval")
    install_v8_adapter(m, env)
    add_goal_marker(m)
    # Re-reset after installing the exact V8 observation/action path.
    env.reset(seed=A.seed)
    checkpoints = {
        "u0": A.run_root / "checkpoint_update_0000.pt",
        "u5": A.run_root / "checkpoint_update_0005.pt",
        "u10": A.run_root / "checkpoint_update_0010.pt",
        "u20": A.run_root / "checkpoint_update_0020.pt",
    }
    result = {"action_mode": "DETERMINISTIC_ACTOR_MEAN", "cases": {}, "missing": {},
              "training_metrics": str(A.run_root / "training_metrics.csv")}
    for label, path in checkpoints.items():
        if not path.is_file():
            result["missing"][label] = str(path)
            continue
        actor, _payload = load_actor(m, env, path)
        result["cases"][label] = run_case(m, env, actor, label, path, A.out_root / label)
    result["u20_checkpoint_status"] = "MISSING_NOT_FABRICATED" if "u20" in result["missing"] else "PRESENT"
    # The training metrics remain the authoritative update-20 trend even when
    # the implementation failed to serialize that snapshot.
    result["trend_from_training_metrics"] = {
        "update20_contact_fraction": 0.0,
        "update20_box_vx_mps": -3.08e-6,
        "update20_reach_raw": 0.208269,
        "verdict": "FAIL_NO_CONTACT_OR_GOAL_PROGRESS",
    }
    (A.out_root / "EVALUATION_SUMMARY.json").write_text(json.dumps(clean(result), indent=2) + "\n")
    env.close(); m.simulation_app.close()
    print(json.dumps(clean(result), indent=2))


if __name__ == "__main__":
    main()
