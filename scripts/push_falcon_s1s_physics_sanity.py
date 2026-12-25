#!/usr/bin/env python3
"""S1S direct whole-body pose gravity sanity; no policy and no PPO."""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
for location in (REPO / "src", REPO / "scripts", FALCON):
    if str(location) not in sys.path:
        sys.path.insert(0, str(location))

CONTROL_DT = .005
HOLD_S = 1.0
SELECTION = (
    "S1S_STANCE_A_Z0p75_SEP0p31",
    "S1S_STANCE_A_Z0p72_SEP0p36",
    # Both a stance-B alternative and the lower (0.68 m) A stance were
    # hard-rejected by direct no-policy holds.  This is the remaining
    # human-reviewed high posture, differing from P1 in palmar spacing.
    "S1S_STANCE_A_Z0p75_SEP0p36",
)
REJECTED_INITIAL_P3 = "S1S_STANCE_B_Z0p75_SEP0p31"


def clean(value):
    if isinstance(value, dict): return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)): return [clean(item) for item in value]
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


def quaternion_wxyz(rotation: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    xyzw = Rotation.from_matrix(np.asarray(rotation, dtype=np.float64)).as_quat()
    return np.asarray((xyzw[3], xyzw[0], xyzw[1], xyzw[2]), dtype=np.float64)


def foot_positions(state: dict) -> dict:
    positions = np.asarray(state["body_pos_w"], dtype=np.float64)
    return {side: positions[int(state["foot_body_indices"][side])].copy() for side in ("left", "right")}


def prepare(executor, candidate: dict) -> dict:
    """Directly write a static whole-body target; never query the ONNX actor."""
    from falcon_g1.verified_push_executor import PushReset

    upper = np.asarray(candidate["q_upper_14d"], dtype=np.float64)
    box = np.asarray(candidate["box_center_w_m"], dtype=np.float64)
    # This only initializes required scene/sensors.  The policy step method
    # is never called after it returns.
    executor.reset(PushReset(upper_q_14d=upper, rear_face_x_m=float(box[0] - .70), box_y_m=float(box[1]), box_z_m=float(box[2])))
    q = np.asarray(candidate["q_full_29d"], dtype=np.float32)
    target = executor.torch.as_tensor(q[executor.OFFICIAL_TO_ISAACLAB], dtype=executor.robot.data.joint_pos.dtype, device=executor.sim.device).unsqueeze(0)
    root = np.asarray(candidate["root_position_w_m"], dtype=np.float64)
    quat = quaternion_wxyz(np.asarray(candidate["root_rotation_w"], dtype=np.float64))
    root_pose = executor.torch.as_tensor(np.concatenate((root, quat))[None], dtype=executor.torch.float32, device=executor.sim.device)
    zeros_joint = executor.torch.zeros_like(target)
    zeros_root = executor.torch.zeros((1, 6), dtype=executor.torch.float32, device=executor.sim.device)
    box_pose = executor.torch.as_tensor(np.asarray((*box, 1., 0., 0., 0.), dtype=np.float32)[None], device=executor.sim.device)
    executor.robot.write_root_pose_to_sim(root_pose)
    executor.robot.write_root_velocity_to_sim(zeros_root)
    executor.robot.write_joint_state_to_sim(target, zeros_joint)
    executor.robot.set_joint_position_target(target)
    executor.box.write_root_pose_to_sim(box_pose)
    executor.box.write_root_velocity_to_sim(zeros_root)
    executor.robot.write_data_to_sim(); executor.box.write_data_to_sim()
    executor.sim.step(render=False); executor._update_all()
    return {"target": target, "q_policy": q, "root_pose": np.concatenate((root, quat)), "box_pose": np.asarray((*box, 1., 0., 0., 0.))}


def run_candidate(executor, candidate: dict) -> dict:
    source = prepare(executor, candidate)
    first = executor.state(); initial_feet = foot_positions(first); samples = []
    for step in range(int(round(HOLD_S / CONTROL_DT))):
        executor.robot.set_joint_position_target(source["target"])
        executor.robot.write_data_to_sim(); executor.box.write_data_to_sim()
        executor.sim.step(render=False); executor._update_all()
        if step % 5 == 0 or step == int(round(HOLD_S / CONTROL_DT)) - 1:
            state = executor.state(); feet = foot_positions(state)
            samples.append({
                "time_s": float(step * CONTROL_DT), "root_position_w_m": state["root_pos_w"], "root_rpy_rad": [state["roll"], state["pitch"], state["yaw"]], "root_height_m": state["root_height"],
                "fall": bool(state["fall"]), "left_hand_box_force_N": float(state["left_box_contact_force"]), "right_hand_box_force_N": float(state["right_box_contact_force"]), "illegal_box_force_N": float(state["illegal_box_contact_force"]), "illegal_link": state["illegal_box_link"],
                "left_foot_force_N": float(state["left_foot_contact_force"]), "right_foot_force_N": float(state["right_foot_contact_force"]), "feet_world_m": feet,
                "feet_displacement_m": {side: float(np.linalg.norm(feet[side] - initial_feet[side])) for side in feet}, "joint_target_l2_error": float(np.linalg.norm(np.asarray(state["joint_pos_official_29"], dtype=np.float64) - source["q_policy"])),
            })
    max_foot_slip = max(max(value for value in row["feet_displacement_m"].values()) for row in samples)
    reasons = []
    if any(row["fall"] for row in samples): reasons.append("FALL")
    if any(row["left_hand_box_force_N"] > .25 or row["right_hand_box_force_N"] > .25 for row in samples): reasons.append("UNEXPECTED_HAND_CONTACT")
    if any(row["illegal_box_force_N"] > 5.0 for row in samples): reasons.append("NONHAND_BOX_CONTACT")
    if max_foot_slip > .020: reasons.append("FOOT_SLIP_OVER_20MM")
    if any(row["root_height_m"] < .55 for row in samples): reasons.append("ROOT_HEIGHT_COLLAPSE")
    return {"candidate_id": candidate["candidate_id"], "status": "PASS" if not reasons else "FAIL", "reasons": reasons, "direct_initialization": {"policy_action_called_after_init": False, "pd_target": "constant candidate whole-body q", "duration_s": HOLD_S}, "initial_candidate": candidate, "max_foot_slip_m": max_foot_slip, "samples": samples}


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--run-root", type=Path, required=True); args = parser.parse_args(); root = args.run_root.resolve()
    ranking = json.loads((root / "s1s_posture_ranking.json").read_text())
    selected = []
    for identifier in SELECTION:
        candidate = ranking["posture_candidates_full"].get(identifier)
        if candidate is None: raise RuntimeError(f"S1S_SELECTED_CANDIDATE_MISSING:{identifier}")
        selected.append(candidate | {"candidate_id": identifier})
    write_json(root / "s1s_visual_posture_selection.json", {"stage": "S1S_VISUAL_SELECTION", "P1": SELECTION[0], "P2": SELECTION[1], "P3": SELECTION[2], "rationale": "Human review of front/side atlas: retain knees/feet behind rear plane, real palmar arrows and clear elbow bend. The initially selected stance-B P3 and a lower 0.68-m A alternative are retained as hard-rejected direct-physics results; this remaining high posture differs from P1 by palmar separation.", "prior_hard_rejected": [REJECTED_INITIAL_P3, "S1S_STANCE_A_Z0p68_SEP0p41"], "training_started": False, "ppo_updates": 0})
    from falcon_g1.verified_push_executor import VerifiedPushExecutor
    print("S1S_PHYSICS_STAGE=LAUNCH_APP", flush=True)
    # The shared verified executor always constructs its primary camera, even
    # when this no-video sanity keeps rendering disabled.  Isaac therefore
    # still requires camera extensions during scene construction.
    app = VerifiedPushExecutor.launch_app(enable_cameras=True); executor = VerifiedPushExecutor(root, render=False, camera_views=False)
    outcomes = {}
    payload = None
    try:
        print(f"S1S_PHYSICS_STAGE=CONSTRUCT app_running={app.is_running()}", flush=True)
        executor.construct()
        print(f"S1S_PHYSICS_STAGE=CONSTRUCTED app_running={app.is_running()}", flush=True)
        for candidate in selected:
            print(f"S1S_PHYSICS_STAGE=RUN:{candidate['candidate_id']}", flush=True)
            outcomes[candidate["candidate_id"]] = run_candidate(executor, candidate)
            print(f"S1S_PHYSICS_STAGE=DONE:{candidate['candidate_id']}:{outcomes[candidate['candidate_id']]['status']}", flush=True)
        # Isaac's application teardown ends the interpreter on this runtime.
        # Persist the authoritative result before closing it.
        prior_rejections = {}
        previous_path = root / "s1s_physics_sanity.json"
        if previous_path.exists():
            previous = json.loads(previous_path.read_text())
            for identifier, prior in previous.get("outcomes", {}).items():
                if identifier not in SELECTION and prior.get("status") == "FAIL":
                    prior_rejections[identifier] = prior
            for identifier, prior in previous.get("prior_hard_rejections", {}).items():
                if identifier not in SELECTION and prior.get("status") == "FAIL":
                    prior_rejections[identifier] = prior
        payload = {"stage": "S1S_PHYSICS_POSE_SANITY", "status": "PASS" if all(row["status"] == "PASS" for row in outcomes.values()) else "FAIL", "box": "real 5 kg box retained at static reference pose; no contact/task reward", "outcomes": outcomes, "prior_hard_rejections": prior_rejections, "ppo_updates": 0, "training_started": False}
        write_json(root / "s1s_physics_sanity.json", payload)
        print(f"S1S_PHYSICS_SANITY={payload['status']}", flush=True)
    except BaseException:
        print("S1S_PHYSICS_STAGE=EXCEPTION", flush=True)
        traceback.print_exc()
        raise
    finally:
        executor.close()
        for _ in range(3): app.update()
        app.close(wait_for_replicator=False, skip_cleanup=False)
    return 0 if payload is not None and payload["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
