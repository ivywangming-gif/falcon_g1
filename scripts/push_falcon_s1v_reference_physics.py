#!/usr/bin/env python3
"""S1V direct-PD reference physics sanity (no actor, no PPO)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
for _path in (REPO / "src", REPO / "scripts", FALCON):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

DT_S = .005
HOLD_S = .50


def parse_args():
    parser = argparse.ArgumentParser(); parser.add_argument("--run-root", required=True, type=Path)
    return parser.parse_args()


def clean(value):
    if isinstance(value, dict): return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [clean(item) for item in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, (np.floating, float)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)): return int(value)
    if isinstance(value, (str, bool)) or value is None: return value
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def rotation_to_wxyz(rotation: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    xyzw = Rotation.from_matrix(np.asarray(rotation, dtype=np.float64)).as_quat()
    return np.asarray((xyzw[3], xyzw[0], xyzw[1], xyzw[2]), dtype=np.float64)


def feet(state: dict) -> dict[str, np.ndarray]:
    body = np.asarray(state["body_pos_w"], dtype=np.float64)
    return {side: body[int(index)].copy() for side, index in state["foot_body_indices"].items()}


def image(rgb, cv2):
    raw = np.asarray(rgb)
    return cv2.cvtColor(raw[..., :3], cv2.COLOR_RGB2BGR)


def overlay(frame, label: str, state: dict, foot_slip: float, cv2):
    lines = (
        f"S1V reference direct-PD sanity | {label} | no policy / no PPO",
        f"t={state['time_s']:.3f} root z={state['root_height']:.3f} roll/pitch={state['roll']:+.3f}/{state['pitch']:+.3f}",
        f"feet slip={foot_slip*1000:.1f}mm hand L/R={state['left_box_contact_force']:.2f}/{state['right_box_contact_force']:.2f}N illegal={state['illegal_box_contact_force']:.2f}N fall={int(state['fall'])}",
    )
    y = 28
    for text in lines:
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, .47, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, .47, (20, 20, 20), 1, cv2.LINE_AA)
        y += 23
    return frame


def run_candidate(executor, label: str, candidate: dict, root: Path) -> dict:
    import cv2
    from falcon_g1.verified_push_executor import PushReset
    q = np.asarray(candidate["q_ref_29"], dtype=np.float32)
    root_pos = np.asarray(candidate["root_position_world_m"], dtype=np.float32)
    root_quat = rotation_to_wxyz(np.asarray(candidate["root_rotation_world"], dtype=np.float64)).astype(np.float32)
    box = np.asarray(candidate["box_center_world_m"], dtype=np.float32)
    executor.reset(PushReset(upper_q_14d=q[15:], rear_face_x_m=float(box[0] - .70), box_y_m=float(box[1]), box_z_m=float(box[2])))
    target = executor.torch.as_tensor(q[executor.OFFICIAL_TO_ISAACLAB], dtype=executor.robot.data.joint_pos.dtype, device=executor.sim.device).unsqueeze(0)
    zeros_joint = executor.torch.zeros_like(target); zeros_root = executor.torch.zeros((1, 6), dtype=executor.torch.float32, device=executor.sim.device)
    executor.robot.write_root_pose_to_sim(executor.torch.as_tensor(np.concatenate((root_pos, root_quat))[None], dtype=executor.torch.float32, device=executor.sim.device))
    executor.robot.write_root_velocity_to_sim(zeros_root); executor.robot.write_joint_state_to_sim(target, zeros_joint); executor.robot.set_joint_position_target(target)
    executor.box.write_root_pose_to_sim(executor.torch.as_tensor(np.asarray((*box, 1., 0., 0., 0.), dtype=np.float32)[None], device=executor.sim.device)); executor.box.write_root_velocity_to_sim(zeros_root)
    executor.robot.write_data_to_sim(); executor.box.write_data_to_sim(); executor.sim.step(render=True); executor._update_all()
    start = executor.state(); start_feet = feet(start); writer_main = writer_side = None; rows = []
    try:
        for step in range(int(round(HOLD_S / DT_S))):
            executor.robot.set_joint_position_target(target); executor.robot.write_data_to_sim(); executor.box.write_data_to_sim(); executor.sim.step(render=True); executor._update_all()
            state = executor.state(); now_feet = feet(state)
            slip = max(float(np.linalg.norm(now_feet[side] - start_feet[side])) for side in start_feet)
            row = {"time_s": float(step * DT_S), "root_height_m": float(state["root_height"]), "roll_rad": float(state["roll"]), "pitch_rad": float(state["pitch"]), "foot_slip_m": slip, "left_hand_force_N": float(state["left_box_contact_force"]), "right_hand_force_N": float(state["right_box_contact_force"]), "illegal_force_N": float(state["illegal_box_contact_force"]), "fall": bool(state["fall"])}
            rows.append(row)
            if step % 2 == 0:
                for view, raw in (("main", state["main_rgb"]), ("side", state["side_rgb"])):
                    if raw is None: continue
                    frame = overlay(image(raw, cv2), label, state, slip, cv2)
                    writer = writer_main if view == "main" else writer_side
                    if writer is None:
                        path = root / f"S1V_{label}_reference_physics_{view}.mp4"
                        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (frame.shape[1], frame.shape[0]))
                        if not writer.isOpened(): raise RuntimeError(f"S1V_REFERENCE_VIDEO_OPEN_FAILED:{view}")
                        if view == "main": writer_main = writer
                        else: writer_side = writer
                    writer.write(frame)
        reasons = []
        if any(row["fall"] for row in rows): reasons.append("FALL")
        if max(row["illegal_force_N"] for row in rows) > 5.: reasons.append("ILLEGAL_NONHAND_BOX_CONTACT")
        if max(row["foot_slip_m"] for row in rows) > .020: reasons.append("FOOT_SLIP_OVER_20MM")
        if min(row["root_height_m"] for row in rows) < .55: reasons.append("ROOT_HEIGHT_COLLAPSE")
        return {"candidate_id": label, "status": "PASS" if not reasons else "FAIL", "reasons": reasons, "protocol": {"duration_s": HOLD_S, "action_source": "constant candidate q_ref direct PD", "official_policy_action_called": False, "ppo_updates": 0}, "max_foot_slip_m": max(row["foot_slip_m"] for row in rows), "max_illegal_force_N": max(row["illegal_force_N"] for row in rows), "max_hand_force_N": max(max(row["left_hand_force_N"], row["right_hand_force_N"]) for row in rows), "rows": rows, "videos": {"main": str(root / f"S1V_{label}_reference_physics_main.mp4"), "side": str(root / f"S1V_{label}_reference_physics_side.mp4")}}
    finally:
        if writer_main is not None: writer_main.release()
        if writer_side is not None: writer_side.release()


def main() -> int:
    args = parse_args(); root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    from falcon_g1.verified_push_executor import VerifiedPushExecutor
    ranking = json.loads((root / "s1v_posture_ranking.json").read_text())
    app = VerifiedPushExecutor.launch_app(enable_cameras=True); executor = VerifiedPushExecutor(root, render=True, camera_views=True); payload = None
    try:
        executor.construct()
        outcomes = {label: run_candidate(executor, label, ranking["postures"][label], root) for label in ("C1", "C2", "C3")}
        payload = {"stage": "S1V_REFERENCE_PHYSICS_SANITY", "status": "PASS" if all(row["status"] == "PASS" for row in outcomes.values()) else "FAIL", "outcomes": outcomes, "next_gate": "reference-centered PPO is permitted only when at least two candidates pass"}
        write_json(root / "s1v_reference_physics_sanity.json", payload)
        fields = ("candidate_id", "status", "max_foot_slip_m", "max_illegal_force_N", "max_hand_force_N", "reasons")
        with (root / "s1v_reference_physics_summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows([{key: value.get(key) if key != "reasons" else ";".join(value["reasons"]) for key in fields} for value in outcomes.values()])
        print("S1V_REFERENCE_PHYSICS=" + payload["status"], flush=True)
        return 0 if payload["status"] == "PASS" else 2
    except BaseException as exc:
        write_json(root / "s1v_reference_physics_failure.json", {"exception_type": type(exc).__name__, "exception": repr(exc), "traceback": traceback.format_exc()}); raise
    finally:
        executor.close()
        for _ in range(3): app.update()
        app.close(wait_for_replicator=False, skip_cleanup=False)


if __name__ == "__main__": raise SystemExit(main())
