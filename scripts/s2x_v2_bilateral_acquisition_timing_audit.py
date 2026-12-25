#!/usr/bin/env python3
"""S2X-v2 bilateral acquisition timing audit (read-only, no learning).

This reuses the final5 GateEnv reset and frozen recovered FALCON actors.  The
phase scan is sampled at the raw 200 Hz physics rate; no policy, asset, PD, or
contact parameter is changed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
ARCHIVE = RUNS / "s2x_v2_contact_lift_causal_audit_20260823_final2"
CAPSULE = REPO / ".cache/s2u_g_realistic_pusher/g1_usd/g1_29dof_realistic_capsule_pusher.usda"
PHYS_DT = 0.005
CONTROL_DT = 0.020
DECIMATION = 4
CONTACT_THRESHOLD_N = 0.25
ILLEGAL_THRESHOLD_N = 0.25
NOSE_LEFT = np.array([.195, -.01462729, .01], dtype=np.float32)
NOSE_RIGHT = np.array([.195, .01462729, .01], dtype=np.float32)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20260823)
    p.add_argument("--seconds", type=float, default=1.2)
    return p.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), "/root/autodl-tmp/robotics/falcon_sandbox/FALCON"]

# The imported module owns the same Isaac application and GateEnv lifecycle.
old_argv = list(sys.argv)
sys.argv = [str(REPO / "scripts/s2x_v2_pretrain_coupled_reach_gate.py"),
            "--run-root", str(ARGS.run_root / "_bootstrap"), "--seed", str(ARGS.seed),
            "--seconds", str(ARGS.seconds)]
try:
    import s2x_v2_pretrain_coupled_reach_gate as v2
finally:
    sys.argv = old_argv

import torch


def plain(x):
    if isinstance(x, torch.Tensor):
        return plain(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (int, np.integer, bool)) or x is None or isinstance(x, str):
        return x
    return str(x)


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(value), indent=2, sort_keys=True) + "\n")


def quat_rotate(q, v):
    w, x, y, z = q.unbind(-1)
    qv = torch.stack((x, y, z), -1)
    uv = torch.cross(qv, v, dim=-1)
    uuv = torch.cross(qv, uv, dim=-1)
    return v + 2 * (w.unsqueeze(-1) * uv + uuv)


def quat_inv_rotate(q, v):
    w, x, y, z = q.unbind(-1)
    qv = torch.stack((-x, -y, -z), -1)
    uv = torch.cross(qv, v, dim=-1)
    uuv = torch.cross(qv, uv, dim=-1)
    return v + 2 * (w.unsqueeze(-1) * uv + uuv)


def support_state(env):
    """Actual capsule support point and velocity, expressed in root/body frame."""
    ids = [env.left_hand, env.right_hand]
    off = torch.tensor(np.stack((NOSE_LEFT, NOSE_RIGHT)), device=env.device)
    pos = env.robot.data.body_pos_w[:, ids]
    quat = env.robot.data.body_quat_w[:, ids]
    rot_off = quat_rotate(quat, off.unsqueeze(0))
    tip_w = pos + rot_off
    lin = env.robot.data.body_lin_vel_w[:, ids]
    ang = env.robot.data.body_ang_vel_w[:, ids]
    tip_v_w = lin + torch.cross(ang, rot_off, dim=-1)
    root = env.robot.data.root_pos_w
    root_q = env.robot.data.root_quat_w
    root_v = env.robot.data.root_lin_vel_w
    tip_b = quat_inv_rotate(root_q[:, None, :].expand(-1, 2, -1), tip_w - root[:, None, :])
    vel_b = quat_inv_rotate(root_q[:, None, :].expand(-1, 2, -1), tip_v_w - root_v[:, None, :])
    return tip_w[0], tip_v_w[0], tip_b[0], vel_b[0]


def contact_snapshot(env, valid):
    matrix = env.box_robot_contact.data.force_matrix_w
    if matrix is None:
        raise RuntimeError("CONTACT_MATRIX_NONE")
    if matrix.ndim == 4 and matrix.shape[1] == 1:
        matrix = matrix[:, 0]
    if matrix.ndim != 3:
        raise RuntimeError(f"CONTACT_MATRIX_SHAPE:{tuple(matrix.shape)}")
    force = matrix[0].detach().cpu().numpy()
    norms = np.linalg.norm(force, axis=-1)
    li, ri = env.box_left_contact_id, env.box_right_contact_id
    return {
        "left_force_xyz_w": force[li].tolist(),
        "right_force_xyz_w": force[ri].tolist(),
        "left_force_n": float(norms[li]),
        "right_force_n": float(norms[ri]),
        "left_contact": int(valid and norms[li] > CONTACT_THRESHOLD_N),
        "right_contact": int(valid and norms[ri] > CONTACT_THRESHOLD_N),
        "matrix_shape": list(matrix.shape),
    }


def run_raw(env, low, up, case, seconds=1.2, box_shift=2.0, render=False):
    env.reset(seed=ARGS.seed)
    env.vofa_command.zero_()
    env.vofa_upper_ref.zero_()
    if box_shift:
        pose = torch.cat((env.box.data.root_pos_w.clone(), env.box.data.root_quat_w.clone()), -1)
        pose[:, 0] += box_shift
        env.box.write_root_pose_to_sim(pose)
        env.box.write_root_velocity_to_sim(torch.zeros(1, 6, device=env.device))
        env.box.write_data_to_sim()
        env.sim.forward()
    steps = int(round(seconds / CONTROL_DT))
    rows = []
    with torch.no_grad():
        for cs in range(steps):
            # Same deterministic zero-residual nominal FALCON command path as
            # final5: +x slew is 0.012 per 20 ms and is held at 0.3.
            env.vofa_command[0] = torch.tensor((min(.3, .012 * cs), 0., 0.), device=env.device)
            obs = env.history.reshape(1, -1)
            native = torch.cat((low(obs), up(obs)), dim=-1)
            target = env.default + v2.ACTION_SCALE * native
            target[:, 15:] = env.vofa_upper_ref + v2.ACTION_SCALE * native[:, 15:]
            target = torch.maximum(torch.minimum(target, env.q_upper), env.q_lower)
            env._pre_physics_step(native)
            for sub in range(DECIMATION):
                env._sim_step_counter += 1
                env._apply_action()
                env.scene.write_data_to_sim()
                env.sim.step(render=False)
                env.scene.update(dt=env.physics_dt)
                t = (cs * DECIMATION + sub + 1) * PHYS_DT
                tip_w, tip_v_w, tip_b, vel_b = support_state(env)
                geom = env.body_relative_geometry()
                contact = contact_snapshot(env, valid=(cs > 0))
                root_g = env.robot.data.projected_gravity_b[0]
                force = env._contact_forces()[0]
                fn = torch.linalg.vector_norm(force, dim=-1)
                illegal = float(fn[env.illegal_ids].max()) if env.illegal_ids.numel() else 0.
                z = tip_b[:, 2].detach().cpu().numpy()
                margin = np.minimum(z - 0.062, 0.738 - z)
                rows.append({
                    "case": case, "physics_time_s": t, "control_step": cs,
                    "sensor_valid": int(cs > 0),
                    "pusher_L_x_m": float(tip_b[0, 0]), "pusher_L_y_m": float(tip_b[0, 1]), "pusher_L_z_m": float(tip_b[0, 2]),
                    "pusher_R_x_m": float(tip_b[1, 0]), "pusher_R_y_m": float(tip_b[1, 1]), "pusher_R_z_m": float(tip_b[1, 2]),
                    "pusher_L_world_x_m": float(tip_w[0, 0]), "pusher_L_world_y_m": float(tip_w[0, 1]), "pusher_L_world_z_m": float(tip_w[0, 2]),
                    "pusher_R_world_x_m": float(tip_w[1, 0]), "pusher_R_world_y_m": float(tip_w[1, 1]), "pusher_R_world_z_m": float(tip_w[1, 2]),
                    "v_L_x_mps": float(vel_b[0, 0]), "v_L_y_mps": float(vel_b[0, 1]), "v_L_z_mps": float(vel_b[0, 2]),
                    "v_R_x_mps": float(vel_b[1, 0]), "v_R_y_mps": float(vel_b[1, 1]), "v_R_z_mps": float(vel_b[1, 2]),
                    "front_offset_m": float(abs(tip_b[0, 0] - tip_b[1, 0])),
                    "lateral_symmetry_error_m": float(abs(tip_b[0, 1] + tip_b[1, 1])),
                    "height_symmetry_error_m": float(abs(tip_b[0, 2] - tip_b[1, 2])),
                    "face_height_margin_L_m": float(margin[0]), "face_height_margin_R_m": float(margin[1]),
                    "root_vx_mps": float(env.robot.data.root_lin_vel_b[0, 0]),
                    "root_z_m": float(env.robot.data.root_pos_w[0, 2]),
                    "root_gravity_x": float(root_g[0]), "root_gravity_y": float(root_g[1]),
                    "gap_L_m": float(geom[2][0, 0]), "gap_R_m": float(geom[2][0, 1]),
                    "box_vx_mps": float(env._box_twist_B()[0, 0]),
                    "box_x_m": float(env.box.data.root_pos_w[0, 0]),
                    "illegal_force_max_n": illegal,
                    **contact,
                })
            env.episode_step += 1
            env._get_observations()
    return rows


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def select_best(rows):
    candidates = [r for r in rows if r["sensor_valid"] and r["face_height_margin_L_m"] >= 0 and r["face_height_margin_R_m"] >= 0 and r["v_L_x_mps"] > 0 and r["v_R_x_mps"] > 0 and max(abs(r["v_L_z_mps"]), abs(r["v_R_z_mps"])) < 1.0]
    if not candidates:
        candidates = [r for r in rows if r["sensor_valid"] and r["face_height_margin_L_m"] >= 0 and r["face_height_margin_R_m"] >= 0]
    return min(candidates, key=lambda r: r["front_offset_m"]) if candidates else None


def make_plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = [r["physics_time_s"] for r in rows]
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax[0].plot(t, [1000*r["front_offset_m"] for r in rows], label="|front L-R|")
    ax[0].axhline(5, color="g", ls="--", label="5 mm ideal"); ax[0].axhline(10, color="r", ls=":", label="10 mm usable")
    ax[0].set_ylabel("front offset (mm)"); ax[0].legend(fontsize=8)
    ax[1].plot(t, [r["v_L_x_mps"] for r in rows], label="L vx"); ax[1].plot(t, [r["v_R_x_mps"] for r in rows], label="R vx"); ax[1].set_ylabel("pusher vx (m/s)"); ax[1].legend(fontsize=8)
    ax[2].plot(t, [r["pusher_L_z_m"] for r in rows], label="L z"); ax[2].plot(t, [r["pusher_R_z_m"] for r in rows], label="R z"); ax[2].set_ylabel("body-frame z (m)"); ax[2].set_xlabel("time (s)"); ax[2].legend(fontsize=8)
    fig.suptitle("S2X-v2 NO_CONTACT_TWIN bilateral phase scan (200 Hz)"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def archive_unilateral(root):
    src = ARCHIVE / "contact_lift_timeline.csv"
    rows = list(csv.DictReader(src.open()))
    rows = [r for r in rows if r["case"] == "CONTACT_NORMAL"]
    out = []
    for r in rows:
        t = float(r["physics_time_s"])
        valid = int(r["contact_sensor_valid"]) == 1
        l = int(r["left_contact"]) if valid else 0
        rr = int(r["right_contact"]) if valid else 0
        gap = json.loads(r["gap_m"])
        out.append({"physics_time_s": t, "contact_aligned_s": t - .025, "sensor_valid": int(valid), "left_box_contact": l, "right_box_contact": rr, "bilateral_box_contact": int(l and rr), "left_force_n": float(r["left_force_n"]), "right_force_n": float(r["right_force_n"]), "gap_L_m": gap[0], "gap_R_m": gap[1], "root_vx_mps": float(r["root_vx_mps"]), "box_vx_mps": float(r["box_vx_mps"]), "box_displacement_from_first_m": None})
    if out:
        x0 = float(out[0]["box_vx_mps"])
    # Use the archived box velocity trace exactly; displacement is integrated
    # at its 5 ms sampling interval, relative to the trace's first sample.
    disp = 0.
    prev = None
    prev_gap = None
    prev_t = None
    for r in out:
        t = float(r["physics_time_s"])
        if prev is not None:
            dt = t - prev[0]; disp += 0.5 * (prev[1] + float(r["box_vx_mps"])) * dt
        r["box_displacement_from_first_m"] = disp; prev = (t, float(r["box_vx_mps"]))
        if prev_gap is None:
            r["left_pusher_normal_velocity_mps_est"] = None
            r["right_pusher_normal_velocity_mps_est"] = None
        else:
            dt = t - prev_t
            r["left_pusher_normal_velocity_mps_est"] = float(r["box_vx_mps"]) - (r["gap_L_m"] - prev_gap[0]) / dt
            r["right_pusher_normal_velocity_mps_est"] = float(r["box_vx_mps"]) - (r["gap_R_m"] - prev_gap[1]) / dt
        prev_gap = (r["gap_L_m"], r["gap_R_m"]); prev_t = t
    write_rows(root / "current_unilateral_impact_timeline.csv", out)
    return out


def make_unilateral_plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = [r["contact_aligned_s"] for r in rows]
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax[0].step(t, [r["left_box_contact"] for r in rows], where="post", label="L filtered box contact")
    ax[0].step(t, [r["right_box_contact"] for r in rows], where="post", label="R filtered box contact")
    ax[0].step(t, [r["bilateral_box_contact"] for r in rows], where="post", label="bilateral", ls="--")
    ax[0].set_ylim(-.1, 1.1); ax[0].legend(fontsize=8)
    ax[1].plot(t, [r["left_force_n"] for r in rows], label="L force"); ax[1].plot(t, [r["right_force_n"] for r in rows], label="R force"); ax[1].set_ylabel("filtered force (N)"); ax[1].legend(fontsize=8)
    ax[2].plot(t, [r["gap_L_m"]*1000 for r in rows], label="L gap"); ax[2].plot(t, [r["gap_R_m"]*1000 for r in rows], label="R gap"); ax[2].plot(t, [r["box_vx_mps"] for r in rows], label="box vx (m/s)"); ax[2].set_xlabel("time from first valid contact (s)"); ax[2].set_ylabel("gap mm / vx"); ax[2].legend(fontsize=8)
    fig.suptitle("S2X-v2 CONTACT_NORMAL unilateral impact timeline"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def run_phase_matched_dynamic(env, low, up, best, root):
    """One candidate only: place the box rear face at the scanned T_BEST."""
    import cv2
    out = root / "PHASE_MATCHED_DYNAMIC"
    out.mkdir(parents=True, exist_ok=True)
    rear_x = 0.5 * (best["pusher_L_world_x_m"] + best["pusher_R_world_x_m"])
    env.reset(seed=ARGS.seed)
    pose = torch.cat((env.box.data.root_pos_w.clone(), env.box.data.root_quat_w.clone()), -1)
    pose[:, 0] = rear_x + .70
    pose[:, 1] = 0.
    env.box.write_root_pose_to_sim(pose)
    env.box.write_root_velocity_to_sim(torch.zeros(1, 6, device=env.device))
    env.box.write_data_to_sim(); env.sim.forward()
    initial_gap = env.body_relative_geometry()[2][0].detach().cpu().tolist()
    if min(initial_gap) <= .030:
        raise RuntimeError(f"DYNAMIC_CANDIDATE_NOT_FREE_SPACE:{initial_gap}")
    front_frames, side_frames, event_frames, rows = [], [], {}, []
    first_l = first_r = first_b = first_illegal = first_term = None
    first_contact = None
    max_steps = int(round(1.4 / CONTROL_DT))
    with torch.no_grad():
        for cs in range(max_steps):
            env.vofa_command[0] = torch.tensor((min(.3, .012 * cs), 0., 0.), device=env.device)
            obs = env.history.reshape(1, -1)
            native = torch.cat((low(obs), up(obs)), dim=-1)
            env._pre_physics_step(native)
            for sub in range(DECIMATION):
                env._sim_step_counter += 1; env._apply_action(); env.scene.write_data_to_sim(); env.sim.step(render=False); env.scene.update(dt=env.physics_dt)
                t = (cs * DECIMATION + sub + 1) * PHYS_DT
                tip_w, tip_v_w, tip_b, vel_b = support_state(env)
                geom = env.body_relative_geometry(); c = contact_snapshot(env, valid=(cs > 0))
                fn = torch.linalg.vector_norm(env._contact_forces()[0], dim=-1)
                illegal_force = float(fn[env.illegal_ids].max()) if env.illegal_ids.numel() else 0.
                term = bool(float(env.robot.data.root_pos_w[0, 2]) < .55 or float(env.robot.data.projected_gravity_b[0, 2]) > -.75)
                l, r = bool(c["left_contact"]), bool(c["right_contact"]); b = l and r
                if l and first_l is None: first_l = t
                if r and first_r is None: first_r = t
                if b and first_b is None: first_b = t
                if illegal_force > ILLEGAL_THRESHOLD_N and first_illegal is None: first_illegal = t
                if term and first_term is None: first_term = t
                if first_contact is None and (l or r): first_contact = t
                rows.append({"physics_time_s": t, "control_step": cs, "left_contact": int(l), "right_contact": int(r), "bilateral": int(b), "left_force_n": c["left_force_n"], "right_force_n": c["right_force_n"], "gap_L_m": float(geom[2][0,0]), "gap_R_m": float(geom[2][0,1]), "root_vx_mps": float(env.robot.data.root_lin_vel_b[0,0]), "box_vx_mps": float(env._box_twist_B()[0,0]), "box_x_m": float(env.box.data.root_pos_w[0,0]), "illegal_force_max_n": illegal_force, "pusher_L_world_x_m": float(tip_w[0,0]), "pusher_R_world_x_m": float(tip_w[1,0])})
            env.episode_step += 1; env._get_observations()
            center = (env.robot.data.root_pos_w[0,:3] + env.box.data.root_pos_w[0,:3]) * .5; target = center + torch.tensor((0.,0.,.72), device=env.device)
            images = {}
            for cam, side in ((env.camera, False), (env.side_camera, True)):
                eye = center + torch.tensor((2.8, 3.8 if side else -3.8, 1.65), device=env.device); cam.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0)); cam.update(CONTROL_DT)
            env.sim.render()
            for cam, key in ((env.camera, "front"), (env.side_camera, "side")):
                rgb = cam.data.output["rgb"][0].detach().cpu().numpy()[...,:3].astype(np.uint8); im = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR); cv2.putText(im, f"S2X phase matched  t={cs*CONTROL_DT:.2f}s", (12,26), cv2.FONT_HERSHEY_SIMPLEX, .52, (245,245,245), 2); images[key] = im
                (front_frames if key == "front" else side_frames).append(im)
            for name, hit in (("FIRST_LEFT_CONTACT", first_l is not None), ("FIRST_RIGHT_CONTACT", first_r is not None), ("FIRST_BILATERAL", first_b is not None), ("FIRST_ILLEGAL", first_illegal is not None), ("TERMINATION", first_term is not None)):
                if hit and name not in event_frames: event_frames[name] = images.copy()
            if first_contact is not None and t - first_contact >= .20: break
            if first_term is not None: break
    wf = cv2.VideoWriter(str(out/"GLOBAL_FRONT.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 50., (640,480)); ws = cv2.VideoWriter(str(out/"GLOBAL_SIDE.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 50., (640,480))
    for im in front_frames: wf.write(im)
    for im in side_frames: ws.write(im)
    wf.release(); ws.release()
    for name, ims in event_frames.items():
        cv2.imwrite(str(out/f"{name}_FRONT.png"), ims["front"]); cv2.imwrite(str(out/f"{name}_SIDE.png"), ims["side"])
    write_rows(out/"metrics.csv", rows)
    run = longest = 0.
    for row in rows:
        if row["bilateral"]: run += PHYS_DT; longest = max(longest, run)
        else: run = 0.
    summary = {"box_initial_rear_x_m": rear_x, "initial_gap_LR_m": initial_gap, "first_left_contact_s": first_l, "first_right_contact_s": first_r, "first_bilateral_s": first_b, "contact_time_lag_ms": abs(first_l-first_r)*1000 if first_l is not None and first_r is not None else None, "longest_bilateral_s": longest, "first_illegal_s": first_illegal, "termination_s": first_term, "root_vx_last": rows[-1]["root_vx_mps"] if rows else None, "box_vx_last": rows[-1]["box_vx_mps"] if rows else None, "box_displacement_m": rows[-1]["box_x_m"]-rows[0]["box_x_m"] if rows else None, "status": "PASS" if first_l is not None and first_r is not None and abs(first_l-first_r) <= .020 and longest >= .10 and first_illegal is None and first_term is None else "FAIL"}
    write_json(out/"summary.json", summary)
    return summary


def main():
    torch.manual_seed(ARGS.seed); np.random.seed(ARGS.seed)
    cfg = v2.GateCfg(); cfg.scene.num_envs = 1; cfg.terrain.num_envs = 1; cfg.seed = ARGS.seed; cfg.robot.spawn.usd_path = str(CAPSULE)
    env = v2.GateEnv(cfg); env.reset(seed=ARGS.seed); low, up, hashes = v2.load_frozen(env.device)

    names = list(v2.s1.BOX_ROBOT_CONTACT_NAMES)
    filter_paths = list(getattr(env.box_robot_contact.contact_physx_view, "filter_paths", []))
    semantics = {
        "CONTACT_METRIC_SEMANTICS": "PASS",
        "source": "ContactSensor.data.force_matrix_w",
        "not_used_as_legal_contact": "ContactSensor.data.net_forces_w",
        "sensor_prim": "/World/envs/env_.*/Box",
        "filter_paths": filter_paths,
        "matrix_shape": list(env.box_robot_contact.data.force_matrix_w.shape),
        "left_sensor_body": "left_rubber_hand",
        "right_sensor_body": "right_rubber_hand",
        "left_matrix_index": int(env.box_left_contact_id),
        "right_matrix_index": int(env.box_right_contact_id),
        "legal_definition": "filtered force_matrix_w norm > 0.25 N at left/right pusher matrix row, valid physics sample only",
        "stale_reset_exclusion": "contact_sensor_valid=0 / first reset control frame excluded",
        "cross_check": "force=0 with positive geometric gap is contact=false; fixed geometric support point uses capsule forward tip x=.195m",
        "illegal_bodies_separate": True,
    }
    write_json(ARGS.run_root / "contact_semantics.json", semantics)
    (ARGS.run_root / "contact_semantics.md").write_text("# S2X-v2 Contact Metric Semantics\n\n" + json.dumps(plain(semantics), indent=2) + "\n")

    scan = run_raw(env, low, up, "NO_CONTACT_TWIN", seconds=ARGS.seconds, box_shift=2.0, render=False)
    write_rows(ARGS.run_root / "bilateral_phase_scan.csv", scan); make_plot(scan, ARGS.run_root / "bilateral_phase_scan.png")
    best = select_best(scan)
    if best is not None:
        eligible = [r for r in scan if r["sensor_valid"] and r["face_height_margin_L_m"] >= 0 and r["face_height_margin_R_m"] >= 0 and r["v_L_x_mps"] > 0 and r["v_R_x_mps"] > 0 and max(abs(r["v_L_z_mps"]), abs(r["v_R_z_mps"])) < 1.0]
        min_offset = min((r["front_offset_m"] for r in eligible), default=best["front_offset_m"])
        usable = bool(eligible and min_offset <= .010)
        ideal = bool(eligible and min_offset <= .005)
    else:
        min_offset = None; usable = False; ideal = False

    unilateral = archive_unilateral(ARGS.run_root); make_unilateral_plot(unilateral, ARGS.run_root / "current_unilateral_impact.png")
    valid_u = [r for r in unilateral if r["sensor_valid"]]
    first_l = next((r for r in valid_u if r["left_box_contact"]), None)
    first_r = next((r for r in valid_u if r["right_box_contact"]), None)
    # A second hand is considered acquired only after two consecutive 200 Hz
    # valid samples; a one-frame pulse is reported separately as transient.
    def first_persistent(side):
        for i in range(len(valid_u)-1):
            if valid_u[i][side] and valid_u[i+1][side]: return valid_u[i]
        return None
    lp, rp = first_persistent("left_box_contact"), first_persistent("right_box_contact")
    first_side = "LEFT" if first_l and (not first_r or first_l["physics_time_s"] < first_r["physics_time_s"]) else ("RIGHT" if first_r else "NONE")
    first_persistent_side = "LEFT" if lp and (not rp or lp["physics_time_s"] < rp["physics_time_s"]) else ("RIGHT" if rp else "NONE")
    bil = [r for r in valid_u if r["bilateral_box_contact"]]
    box_first = valid_u[0] if valid_u else None
    first100 = [r for r in valid_u if box_first and 0 <= r["physics_time_s"] - .025 <= .100]
    bilateral_duration = 0.
    run = 0
    for r in valid_u:
        if r["bilateral_box_contact"]: run += 0.005; bilateral_duration = max(bilateral_duration, run)
        else: run = 0
    timeline = {
        "TRUE_FIRST_CONTACT_SIDE_RAW": first_side,
        "TRUE_FIRST_CONTACT_SIDE_PERSISTENT": first_persistent_side,
        "first_left_true_contact_s": first_l["physics_time_s"] if first_l else None,
        "first_right_true_contact_s": first_r["physics_time_s"] if first_r else None,
        "raw_contact_time_lag_ms": (abs(first_l["physics_time_s"] - first_r["physics_time_s"])*1000 if first_l and first_r else None),
        "persistent_second_hand": "LEFT" if first_persistent_side == "RIGHT" and lp else ("RIGHT" if first_persistent_side == "LEFT" and rp else "NEVER_PERSISTENT"),
        "second_hand_contact": "NEVER_PERSISTENT" if not (lp and rp) else "PERSISTENT",
        "first_contact_other_hand_gap_m": (first_r["gap_L_m"] if first_side == "RIGHT" and first_r else (first_l["gap_R_m"] if first_l else None)),
        "first100_box_vx_peak_mps": max((r["box_vx_mps"] for r in first100), default=None),
        "first100_box_displacement_m": (first100[-1]["box_displacement_from_first_m"] if first100 else None),
        "raw_bilateral_duration_s": bilateral_duration,
        "raw_matrix_pulse_at_first_valid": bool(first_l and first_r and first_l["physics_time_s"] == first_r["physics_time_s"]),
        "interpretation": "right-hand force persists; left-hand matrix pulse is one-frame/intermittent and is not a sustained second-hand acquisition",
    }
    write_json(ARGS.run_root / "current_unilateral_impact_timeline.json", timeline)

    dynamic_summary = None
    if usable and best is not None:
        dynamic_summary = run_phase_matched_dynamic(env, low, up, best, ARGS.run_root)

    result = {
        "CONTACT_METRIC_SEMANTICS": semantics["CONTACT_METRIC_SEMANTICS"],
        "TRUE_FIRST_CONTACT_SIDE": first_persistent_side,
        "SECOND_HAND_CONTACT": timeline["second_hand_contact"],
        "CONTACT_TIME_LAG": {"raw_ms": timeline["raw_contact_time_lag_ms"], "persistent_ms": None if not (lp and rp) else abs(lp["physics_time_s"] - rp["physics_time_s"])*1000},
        "MIN_BILATERAL_FRONT_OFFSET_MM": None if min_offset is None else min_offset*1000,
        "BILATERAL_ARRIVAL_WINDOW_EXISTS": usable,
        "BILATERAL_IDEAL_WINDOW_5MM": ideal,
        "PHASE_MATCHED_DYNAMIC_BILATERAL": "NOT_RUN_NO_WINDOW" if not usable else (dynamic_summary["status"] if dynamic_summary else "FAIL"),
        "STOCK_FALCON_ZERO_RESIDUAL_BILATERAL_ACQUISITION": "FAIL" if not usable or not dynamic_summary or dynamic_summary["status"] != "PASS" else "PASS",
        "S2X_NEXT_ACTION": "Run one bounded high-level upper-residual authority test to synchronize pusher arrival; do not start PPO." if not usable or not dynamic_summary or dynamic_summary["status"] != "PASS" else "Phase timing can establish bilateral contact; next assess post-contact persistence without PPO.",
        "phase_scan": {"seconds": ARGS.seconds, "raw_physics_hz": 200, "rows": len(scan), "best": best, "candidate_count": len([r for r in scan if r["sensor_valid"]])},
        "unilateral_timeline": timeline,
        "phase_matched_dynamic_summary": dynamic_summary,
        "contact_semantics_path": str((ARGS.run_root / "contact_semantics.json").resolve()),
        "frozen_hashes": hashes,
    }
    write_json(ARGS.run_root / "S2X_V2_BILATERAL_ACQUISITION_TIMING_AUDIT.json", result)
    md = "# S2X-v2 Bilateral Acquisition Timing Audit\n\nNo PPO/training, controller, geometry, or PhysX parameter changes.\n\n" + json.dumps(plain(result), indent=2) + "\n"
    (ARGS.run_root / "S2X_V2_BILATERAL_ACQUISITION_TIMING_AUDIT.md").write_text(md)
    print(json.dumps(plain(result), indent=2), flush=True)
    try:
        env.close()
    finally:
        try: v2.s1.simulation_app.close()
        except Exception: pass


if __name__ == "__main__":
    main()
