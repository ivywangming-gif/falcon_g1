#!/usr/bin/env python3
"""Targeted no-training replay for V7 transferred-teacher contact evidence.

This helper imports the already audited V7 adapter/lifecycle and runs only the
two G cases.  It does not train or alter the sphere, low-level ONNX policy, or
controller semantics; it only adds box-filtered contact telemetry and event
frames that the first V7 gate did not persist.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUN_ROOT = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v7_transferred_contact_replay_20260824")
SEED = 20260824


def load_v7():
    # V7 parses these arguments at import time and imports Isaac only as a
    # lifecycle module.  Its main() is not invoked on import.
    sys.argv = [
        "s2x_vofa_g1_v7_official_adapter.py",
        "--run-root", str(RUN_ROOT), "--seed", str(SEED), "--num-envs", "1",
    ]
    path = REPO / "scripts/s2x_vofa_g1_v7_official_adapter.py"
    spec = importlib.util.spec_from_file_location("s2x_v7_replay_module", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def write_event(mod, env, out_root: Path, label: str):
    out_root.mkdir(parents=True, exist_ok=True)
    for view in ("front", "side"):
        mod.write_img(env, out_root / f"{label}_{view.upper()}.png", label, view)


def run_case(mod, env, actor, label: str, box_x: float, seconds: float):
    import torch
    import cv2

    out = RUN_ROOT / "dynamic"
    out.mkdir(parents=True, exist_ok=True)
    obs = mod.reset_env(env, box_x=box_x)
    write_event(mod, env, out, f"{label}_RESET")
    front_path = out / f"{label}_FRONT.mp4"
    side_path = out / f"{label}_SIDE.mp4"
    fw = cv2.VideoWriter(str(front_path), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480))
    sw = cv2.VideoWriter(str(side_path), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480))

    rows = []
    best_dist = float("inf")
    first_left = first_right = first_bilateral = termination = None
    bilat_run = 0
    longest_bilat = 0
    contact_seen = False
    first_contact_state = None
    first_bilateral_state = None
    first_termination_state = None
    steps = int(round(seconds / 0.02))

    with torch.no_grad():
        for k in range(steps):
            y = actor(obs["policy"])
            # Match retry4 exactly: raw teacher lower is interpreted with the
            # config candidate [0.7, 0, 1.6]; upper arm is physical 0.25x.
            action = torch.cat(
                (torch.clamp(y[:, :3] * torch.tensor([0.7, 0.0, 1.6], device=env.device), -1.0, 1.0),
                 y[:, 3:] * 0.25),
                dim=-1,
            )
            obs, reward, term, trunc, _ = env.step(action)
            t = (k + 1) * 0.02
            sphere = env._sphere_centers()[0].detach().cpu().numpy()
            box = env.box.data.root_pos_w[0].detach().cpu().numpy()
            box_v = env.box.data.root_lin_vel_w[0].detach().cpu().numpy()
            root = env.robot.data.root_pos_w[0].detach().cpu().numpy()
            root_v = env.robot.data.root_lin_vel_b[0].detach().cpu().numpy()
            # This is the audited box-filtered force_matrix path, not net
            # force and not aggregate robot contact.
            matrix = env._box_contact_matrix()[0].detach().cpu().numpy()
            f_l = matrix[env.left_contact_id]
            f_r = matrix[env.right_contact_id]
            n_l = float(np.linalg.norm(f_l)); n_r = float(np.linalg.norm(f_r))
            left = n_l > float(mod.CONTACT_THRESHOLD_N)
            right = n_r > float(mod.CONTACT_THRESHOLD_N)
            bilateral = left and right
            illegal = 0.0
            if env.illegal_ids.numel():
                illegal = float(np.linalg.norm(matrix[env.illegal_ids.detach().cpu().numpy()], axis=-1).max())
            # +x is the canonical push normal in this fixed straight task.
            gap_l = float(box[0] - mod.BOX_DIMS[0] / 2.0 - (sphere[0, 0] + mod.SPHERE_RADIUS))
            gap_r = float(box[0] - mod.BOX_DIMS[0] / 2.0 - (sphere[1, 0] + mod.SPHERE_RADIUS))
            d = np.linalg.norm(sphere - box[None, :], axis=1)
            if not (left or right) and float(d.mean()) < best_dist:
                best_dist = float(d.mean())
                write_event(mod, env, out, f"{label}_CLOSEST_PRECONTACT")
            if left and first_left is None:
                first_left = t
                write_event(mod, env, out, f"{label}_FIRST_LEFT_CONTACT")
                first_contact_state = {"time_s": t, "side": "left"}
            if right and first_right is None:
                first_right = t
                write_event(mod, env, out, f"{label}_FIRST_RIGHT_CONTACT")
                first_contact_state = first_contact_state or {"time_s": t, "side": "right"}
            if bilateral:
                bilat_run += 1
                if first_bilateral is None:
                    first_bilateral = t
                    write_event(mod, env, out, f"{label}_FIRST_BILATERAL")
                    first_bilateral_state = {"time_s": t}
            else:
                bilat_run = 0
            longest_bilat = max(longest_bilat, bilat_run)
            done = bool((term | trunc)[0])
            if done and termination is None:
                termination = t
                write_event(mod, env, out, f"{label}_TERMINATION")
                first_termination_state = {"time_s": t}
            rows.append({
                "step": k, "time_s": t,
                "raw_vx": float(action[0, 0]), "raw_vy": float(action[0, 1]), "raw_wz": float(action[0, 2]),
                "physical_vx": float(env.command[0, 0]), "physical_vy": float(env.command[0, 1]), "physical_wz": float(env.command[0, 2]),
                "root_body_vx": float(root_v[0]), "root_world_x": float(root[0]), "root_world_z": float(root[2]),
                "box_x": float(box[0]), "box_vx": float(box_v[0]), "box_displacement_x": float(box[0] - rows[0]["box_x"] if rows else 0.0),
                "sphere_L_x": float(sphere[0, 0]), "sphere_L_y": float(sphere[0, 1]), "sphere_L_z": float(sphere[0, 2]),
                "sphere_R_x": float(sphere[1, 0]), "sphere_R_y": float(sphere[1, 1]), "sphere_R_z": float(sphere[1, 2]),
                "geometric_gap_L_m": gap_l, "geometric_gap_R_m": gap_r,
                "left_force_N": n_l, "right_force_N": n_r,
                "left_force_x_N": float(f_l[0]), "left_force_y_N": float(f_l[1]), "left_force_z_N": float(f_l[2]),
                "right_force_x_N": float(f_r[0]), "right_force_y_N": float(f_r[1]), "right_force_z_N": float(f_r[2]),
                "left_box_contact": int(left), "right_box_contact": int(right), "bilateral_box_contact": int(bilateral),
                "illegal_force_N": illegal, "ee_L_dist": float(d[0]), "ee_R_dist": float(d[1]),
                "reach": float((2.0 * np.exp(-d[0] ** 2 / 4.0) * np.exp(-d[1] ** 2 / 4.0)) / (np.exp(-d[0] ** 2 / 4.0) + np.exp(-d[1] ** 2 / 4.0) + 1e-8)),
                "terminated": int(done),
            })
            mod.set_camera(env)
            frames = []
            for cam in (env.front_camera, env.side_camera):
                im = cam.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
                im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
                cv2.putText(im, f"{label} t={t:.2f}s root_vx={root_v[0]:+.3f} L/R={int(left)}/{int(right)}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 2)
                frames.append(im)
            fw.write(frames[0]); sw.write(frames[1])
            if done:
                break
    fw.release(); sw.release()
    csv_path = out / f"{label}_contact_telemetry.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    bilateral = np.asarray([r["bilateral_box_contact"] for r in rows], dtype=bool)
    summary = {
        "label": label, "duration_s": len(rows) * .02, "termination_time_s": termination,
        "first_left_contact_s": first_left, "first_right_contact_s": first_right,
        "first_bilateral_contact_s": first_bilateral,
        "first_contact_time_lag_s": (abs(first_left - first_right) if first_left is not None and first_right is not None else None),
        "bilateral_fraction": float(bilateral.mean()) if len(bilateral) else 0.0,
        "longest_bilateral_duration_s": float(longest_bilat * .02),
        "max_left_force_N": float(max((r["left_force_N"] for r in rows), default=0.0)),
        "max_right_force_N": float(max((r["right_force_N"] for r in rows), default=0.0)),
        "max_illegal_force_N": float(max((r["illegal_force_N"] for r in rows), default=0.0)),
        "root_vx_last1s": float(np.mean([r["root_body_vx"] for r in rows[-50:]])) if rows else None,
        "box_vx_last1s": float(np.mean([r["box_vx"] for r in rows[-50:]])) if rows else None,
        "box_displacement_x_m": float(rows[-1]["box_displacement_x"]) if rows else None,
        "ee_distance_start": [rows[0]["ee_L_dist"], rows[0]["ee_R_dist"]] if rows else None,
        "ee_distance_end": [rows[-1]["ee_L_dist"], rows[-1]["ee_R_dist"]] if rows else None,
        "world_sphere_z_p2p_m": [float(np.ptp([r["sphere_L_z"] for r in rows])), float(np.ptp([r["sphere_R_z"] for r in rows]))] if rows else None,
        "contact_source": "box_robot_contact.force_matrix_w filtered to left/right_rubber_hand rows",
        "telemetry_csv": str(csv_path), "front_video": str(out / f"{label}_FRONT.mp4"), "side_video": str(out / f"{label}_SIDE.mp4"),
        "event_frames": {"reset": [str(out / f"{label}_RESET_FRONT.png"), str(out / f"{label}_RESET_SIDE.png")], "closest_precontact": [str(out / f"{label}_CLOSEST_PRECONTACT_FRONT.png"), str(out / f"{label}_CLOSEST_PRECONTACT_SIDE.png")], "first_left": [str(out / f"{label}_FIRST_LEFT_CONTACT_FRONT.png"), str(out / f"{label}_FIRST_LEFT_CONTACT_SIDE.png")], "first_right": [str(out / f"{label}_FIRST_RIGHT_CONTACT_FRONT.png"), str(out / f"{label}_FIRST_RIGHT_CONTACT_SIDE.png")], "first_bilateral": [str(out / f"{label}_FIRST_BILATERAL_FRONT.png"), str(out / f"{label}_FIRST_BILATERAL_SIDE.png")], "termination": [str(out / f"{label}_TERMINATION_FRONT.png"), str(out / f"{label}_TERMINATION_SIDE.png")]},
    }
    (out / f"{label}_CONTACT_SUMMARY.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    mod = load_v7()
    import torch
    _, actor, _ = mod.transfer_weights()
    actor = actor.to("cuda:0").eval()
    env = mod.install_v7(mod.v6.build_env(1, "gate"))
    summaries = {
        "NO_BOX_FAR": run_case(mod, env, actor, "G_TRANSFERRED_U0_NO_BOX", 6.0, 3.0),
        "REAL_BOX_TASK": run_case(mod, env, actor, "G_TRANSFERRED_U0_REAL_BOX", 1.8, 10.0),
    }
    (RUN_ROOT / "G_CONTACT_REPLAY_RESULTS.json").write_text(json.dumps(summaries, indent=2))
    env.close(); mod.v6.simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        (RUN_ROOT / "FAILURE.json").write_text(json.dumps({"type": type(exc).__name__, "error": str(exc)}, indent=2))
        raise
