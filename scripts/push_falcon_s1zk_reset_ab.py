#!/usr/bin/env python3
"""S1ZK: 100-ms C1 reset-impact A/B, with global start/end stills."""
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
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
S1ZG = RUNS / "s1zg_minimal_palm_pusher_contact_20260817_135515"
DT = .020
ROOT_VX = .29682227969169617
for item in (REPO / "src", REPO / "scripts", FALCON):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, required=True)
    return p.parse_args()


def clean(value):
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)): return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool): return int(value)
    return value if isinstance(value, (str, bool)) or value is None else str(value)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def matrix_to_wxyz(matrix):
    from push_falcon_s1zh_dynamic import matrix_to_wxyz as convert
    return np.asarray(convert(np.asarray(matrix, dtype=np.float64)), dtype=np.float64)


def config_and_pad():
    from push_falcon_s1zh_dynamic import make_pad_augmenter, pad_config
    config = pad_config()
    augment, records, physical = make_pad_augmenter(config)
    return config, augment, records, physical


def seed(executor, c1, box_center, root_vx=ROOT_VX):
    q = np.asarray(c1["q_ref_29"], dtype=np.float32)
    root = np.asarray(c1["root_position_world_m"], dtype=np.float64)
    rotation = np.asarray(c1["root_rotation_world"], dtype=np.float64)
    quat = matrix_to_wxyz(rotation)
    world_velocity = rotation @ np.asarray((root_vx, 0., 0.))
    torch = executor.torch
    dev = executor.sim.device
    q_isaac = torch.tensor(q[executor.OFFICIAL_TO_ISAACLAB], device=dev, dtype=executor.robot.data.joint_pos.dtype).unsqueeze(0)
    executor.robot.write_root_pose_to_sim(torch.tensor([[*root, *quat]], device=dev, dtype=torch.float32))
    executor.robot.write_root_velocity_to_sim(torch.tensor([[*world_velocity, 0., 0., 0.]], device=dev, dtype=torch.float32))
    executor.robot.write_joint_state_to_sim(q_isaac, torch.zeros_like(q_isaac))
    executor.robot.set_joint_position_target(q_isaac)
    executor.box.write_root_pose_to_sim(torch.tensor([[*box_center, 1., 0., 0., 0.]], device=dev, dtype=torch.float32))
    executor.box.write_root_velocity_to_sim(torch.zeros((1, 6), device=dev, dtype=torch.float32))
    executor.robot.write_data_to_sim(); executor.box.write_data_to_sim()
    executor.sim.step(render=True); executor._update_all()
    executor._history = executor.ObservationHistory.zeros()
    executor._previous_action = np.zeros(29, dtype=np.float32)


def set_cameras(executor, c1, box_center):
    torch = executor.torch
    root = np.asarray(c1["root_position_world_m"], dtype=np.float64)
    target = .5 * (root + np.asarray(box_center, dtype=np.float64)); target[2] = .53
    dev = executor.sim.device
    target_t = torch.tensor([target.tolist()], device=dev, dtype=torch.float32)
    front_eye = torch.tensor([[target[0] + .15, target[1] - 3.4, 1.35]], device=dev, dtype=torch.float32)
    side_eye = torch.tensor([[target[0] - 2.7, target[1] + .10, 1.20]], device=dev, dtype=torch.float32)
    executor.main_camera.set_world_poses_from_view(front_eye, target_t)
    executor.side_camera.set_world_poses_from_view(side_eye, target_t)
    executor.sim.step(render=True); executor._update_all()


def frame(image, cv2):
    return cv2.cvtColor(np.ascontiguousarray(image[..., :3].astype(np.uint8)), cv2.COLOR_RGB2BGR)


def snapshot(executor, c1, config, physical):
    from push_falcon_s1zh_dynamic import contact_classification
    state = executor.state()
    contacts = contact_classification(executor, state, config, physical)
    torque = executor.robot.data.applied_torque[0].detach().cpu().numpy().astype(np.float64)
    return state, contacts, torque


def run_case(executor, c1, config, physical, root, label, box_center):
    import cv2
    seed(executor, c1, box_center)
    set_cameras(executor, c1, box_center)
    initial, initial_contacts, initial_torque = snapshot(executor, c1, config, physical)
    cv2.imwrite(str(root / f"{label}_GLOBAL_FRONT_START.png"), frame(initial["main_rgb"], cv2))
    cv2.imwrite(str(root / f"{label}_GLOBAL_SIDE_START.png"), frame(initial["side_rgb"], cv2))
    q_ref = np.asarray(c1["q_ref_29"], dtype=np.float64)
    rows = []
    for _ in range(5):
        state = executor.step((.3, 0., 0.), np.asarray(c1["q_upper_14d"], dtype=np.float32), base_height_command=float(c1["root_position_world_m"][2]), waist_dofs_command=np.asarray(c1["q_lower_15d"][12:15], dtype=np.float32), stand_command=1.0)
        state, contacts, torque = snapshot(executor, c1, config, physical)
        rows.append({
            "time_s": float(state["time_s"]), "max_q_error_rad": float(np.max(np.abs(state["joint_pos_official_29"] - q_ref))),
            "max_qdot_rad_s": float(np.max(np.abs(state["joint_vel_official_29"]))), "max_torque": float(np.max(np.abs(torque))),
            "root_x_m": float(state["root_pos_w"][0]), "root_y_m": float(state["root_pos_w"][1]), "root_z_m": float(state["root_pos_w"][2]),
            "root_vx_mps": float(state["base_vx_b"]), "root_vy_mps": float(state["base_vy_b"]), "root_wz_radps": float(state["base_wz_b"]),
            "box_vx_mps": float(state["box_vx_B"]), "box_vy_mps": float(state["box_vy_B"]), "box_wz_radps": float(state["box_wz_B"]),
            "left_pad_contact": bool(contacts["left"]["pad_contact"]), "right_pad_contact": bool(contacts["right"]["pad_contact"]),
            "left_force_N": float(contacts["left"]["normal_force_N"]), "right_force_N": float(contacts["right"]["normal_force_N"]),
            "raw_left_contact": bool(state["left_allowed_contact"]), "raw_right_contact": bool(state["right_allowed_contact"]),
            "illegal_contact": bool(state["illegal_contact"]), "illegal_force_N": float(state["illegal_box_contact_force"]), "illegal_link": str(state["illegal_box_link"]), "fall": bool(state["fall"]),
        })
    final, final_contacts, final_torque = snapshot(executor, c1, config, physical)
    cv2.imwrite(str(root / f"{label}_GLOBAL_FRONT_END.png"), frame(final["main_rgb"], cv2))
    cv2.imwrite(str(root / f"{label}_GLOBAL_SIDE_END.png"), frame(final["side_rgb"], cv2))
    fields = list(rows[0])
    with (root / f"{label}_100ms.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    contacts_at = [r for r in rows if r["raw_left_contact"] or r["raw_right_contact"]]
    summary = {
        "label": label, "duration_s": float(rows[-1]["time_s"] - initial["time_s"]), "box_center_world_m": list(map(float, box_center)),
        "initial": {"q_error_rad": float(np.max(np.abs(initial["joint_pos_official_29"] - q_ref))), "qdot_max_rad_s": float(np.max(np.abs(initial["joint_vel_official_29"]))), "torque_max": float(np.max(np.abs(initial_torque))), "root_state": initial["root_pos_w"].tolist(), "fall": bool(initial["fall"]), "illegal": bool(initial["illegal_contact"]), "contacts": initial_contacts},
        "final": {"q_error_rad": float(np.max(np.abs(final["joint_pos_official_29"] - q_ref))), "qdot_max_rad_s": float(np.max(np.abs(final["joint_vel_official_29"]))), "torque_max": float(np.max(np.abs(final_torque))), "root_state": final["root_pos_w"].tolist(), "fall": bool(final["fall"]), "illegal": bool(final["illegal_contact"]), "contacts": final_contacts},
        "max_q_error_rad": float(max(row["max_q_error_rad"] for row in rows)), "max_qdot_rad_s": float(max(row["max_qdot_rad_s"] for row in rows)), "max_torque": float(max(row["max_torque"] for row in rows)),
        "root_state_delta": (final["root_pos_w"] - initial["root_pos_w"]).tolist(), "first_contact_time_s": (float(contacts_at[0]["time_s"]) if contacts_at else None), "first_contact_force_N": (float(max(contacts_at[0]["left_force_N"], contacts_at[0]["right_force_N"])) if contacts_at else 0.0),
        "max_contact_force_N": float(max(max(row["left_force_N"], row["right_force_N"]) for row in rows)), "fall": bool(any(row["fall"] for row in rows)), "illegal_contact": bool(any(row["illegal_contact"] for row in rows)), "rows": rows,
    }
    dump(root / f"{label}_100ms.json", summary)
    return summary


def main():
    cli = args(); root = cli.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    static = json.loads((RUNS / "s1zh_quick_c1_push_20260817_002" / "s1zh_static_c1.json").read_text())
    c1 = static["C1"]
    config, augment, pad_records, physical = config_and_pad()
    from falcon_g1.verified_push_executor import PushReset, VerifiedPushExecutor
    import cv2  # noqa: F401
    app = VerifiedPushExecutor.launch_app(enable_cameras=True)
    executor = VerifiedPushExecutor(root, render=True, camera_views=True, usd_path=FROZEN_USD, scene_augmenter=augment)
    try:
        executor.construct()
        executor.reset(PushReset(upper_q_14d=np.asarray(c1["q_upper_14d"], dtype=np.float32), rear_face_x_m=4.0))
        base_box = np.asarray(c1["box_center_world_m"], dtype=np.float64)
        # B is the existing C1 near-contact placement; A is 50 mm farther
        # from the robot with identical q/qdot/root and closed-loop command.
        b_box = base_box.copy(); b_box[0] -= .00075
        a_box = b_box.copy(); a_box[0] += .050
        a = run_case(executor, c1, config, physical, root, "A_50MM_PRECONTACT", a_box)
        b = run_case(executor, c1, config, physical, root, "B_034MM_NEARCONTACT", b_box)
        a_stable = not a["fall"] and not a["illegal_contact"]
        b_blow = b["fall"] or b["illegal_contact"] or b["max_q_error_rad"] > max(1.0, 2.0 * a["max_q_error_rad"] + .25)
        classification = "RESET_IMPACT" if a_stable and b_blow else "NO_RESET_IMPACT_PROVEN"
        result = {"status": "PASS", "a": a, "b": b, "a_stable": a_stable, "b_blow": b_blow, "classification": classification, "pad_runtime": pad_records, "final_reset": "50mm_precontact" if a_stable and b_blow else "pending_no_box_dynamic_check"}
        dump(root / "s1zk_reset_ab.json", result)
        print("S1ZK_RESET_AB=" + classification, flush=True)
    finally:
        executor.close(); app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
