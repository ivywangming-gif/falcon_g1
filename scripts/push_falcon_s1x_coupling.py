#!/usr/bin/env python3
"""S1X 0.2-s official-lower / upper-reference coupling probe.

The static geometry process intentionally runs before Isaac.  This program
therefore loads its Pinocchio/FCL dependencies first, then opens exactly one
mode-specific Isaac scene and performs paired *precontact* rollouts only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
for path in (REPO / "src", REPO / "scripts", FALCON):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from push_falcon_s1w_attach import (
    clearance,
    compose,
    context_from_frozen_geometry,
    hand_state,
)
from push_falcon_s1x_static import clean, dump

DT = .020
STEPS = int(round(.20 / DT))
INITIAL_FORCE_PENETRATION_N = .25


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--mode", choices=("M0", "M1", "M2"), required=True)
    return parser.parse_args()


def write_box_precontact(executor, state: dict, candidate: dict) -> dict:
    """Place the fixed 5-kg box at the candidate S0-relative rear plane."""
    root = np.asarray(state["root_pos_w"], dtype=np.float64)
    rear = float(root[0] + candidate["eta"]["d_surface_m"])
    pose = np.asarray(((rear + .70), root[1], .40, 1., 0., 0., 0.), dtype=np.float32)
    executor.box.write_root_pose_to_sim(executor.torch.as_tensor(pose[None], device=executor.sim.device))
    executor.box.write_root_velocity_to_sim(executor.torch.zeros((1, 6), dtype=executor.torch.float32, device=executor.sim.device))
    executor.box.write_data_to_sim()
    executor.sim.step(render=False)
    executor._update_all()
    return executor.state()


def _mode_geometry(context, state: dict, mode: str, m2: dict, hand_indices: dict[str, int]) -> dict:
    """Mode-correct contact orientation/clearance on the measured state."""
    from falcon_g1.verified_push_executor import rotation_wxyz

    q = np.asarray(state["joint_pos_official_29"], dtype=np.float64)
    root = np.asarray(state["root_pos_w"], dtype=np.float64)
    root_rotation = rotation_wxyz(np.asarray(state["root_quat_wxyz"], dtype=np.float64))
    box = np.asarray(state["box_state_w"], dtype=np.float64)[:3]
    model_q = compose(context, q[:15], q[15:])
    collision = context.auditor.audit(model_q, root, root_rotation, box)
    wrist = clearance(collision, ("wrist", "elbow", "forearm"))
    output = {
        "wrist_forearm_clearance_m": wrist,
        "self_collision": bool(collision["self_collision"]),
        "hands": {},
    }
    if mode != "M2":
        hands, _ = hand_state(context, model_q, root, root_rotation, box)
        expected_distal = np.asarray((0., 0., -1. if mode == "M0" else 1.), dtype=np.float64)
        for side in ("left", "right"):
            surface_b = np.asarray(hands[side]["surface_B"], dtype=np.float64)
            output["hands"][side] = {
                "normal_world": hands[side]["normal"],
                "distal_world": hands[side]["distal"],
                "normal_error_deg": _angle(hands[side]["normal"], (1., 0., 0.)),
                "distal_error_deg": _angle(hands[side]["distal"], expected_distal),
                # Positive means the full hand mesh is in front of the rear
                # plane and therefore penetrating the physical box.
                "rear_plane_penetration_m": float(np.max(surface_b[:, 0]) + .70),
            }
    else:
        body_position = np.asarray(state["body_pos_w"], dtype=np.float64)
        body_quaternion = np.asarray(state["body_quat_wxyz"], dtype=np.float64)
        for side in ("left", "right"):
            hand_rotation = rotation_wxyz(body_quaternion[int(hand_indices[side])])
            pad = m2["pads"][side]
            center = body_position[int(hand_indices[side])] + hand_rotation @ np.asarray(pad["contact_center_link_m"], dtype=np.float64)
            normal = hand_rotation @ np.asarray(pad["normal_link"], dtype=np.float64)
            output["hands"][side] = {
                "support_world_m": center,
                "normal_world": normal,
                "normal_error_deg": _angle(normal, (1., 0., 0.)),
                # The explicit pad support is at 20 mm precontact by static
                # construction.  Sensor force supplies the hard penetration
                # check because the pad mesh, not the old palm mesh, is live.
                "rear_plane_penetration_m": None,
            }
    return output


def _angle(first, second) -> float:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    denominator = max(float(np.linalg.norm(first) * np.linalg.norm(second)), 1.e-12)
    return float(np.degrees(np.arccos(np.clip(float(first @ second) / denominator, -1., 1.))))


def _feet(state: dict) -> dict[str, np.ndarray]:
    body = np.asarray(state["body_pos_w"], dtype=np.float64)
    return {side: body[int(index)].copy() for side, index in state["foot_body_indices"].items()}


def _run(executor, context, candidate: dict, upper: np.ndarray, physical_upper: np.ndarray, settle_upper: np.ndarray, mode: str, m2: dict) -> dict:
    from falcon_g1.verified_push_executor import PushReset

    # Every paired branch first reaches the live, official lower S0 with the
    # same default upper.  Only then is its fixed upper reference injected as
    # the physical precontact initial condition; the measured 0.2-s interval
    # contains official lower actions exclusively.
    state = executor.reset(PushReset(upper_q_14d=np.asarray(settle_upper, dtype=np.float32), rear_face_x_m=4.0))
    for _ in range(100):
        state = executor.step((0., 0., 0.), np.asarray(settle_upper, dtype=np.float32), base_height_command=.75, waist_dofs_command=(0., 0., 0.), stand_command=0.)
    q = np.asarray(state["joint_pos_official_29"], dtype=np.float32).copy()
    q[15:] = np.asarray(physical_upper, dtype=np.float32)
    q_isaac = executor.torch.as_tensor(q[executor.OFFICIAL_TO_ISAACLAB], dtype=executor.robot.data.joint_pos.dtype, device=executor.sim.device).unsqueeze(0)
    executor.robot.write_joint_state_to_sim(q_isaac, executor.torch.zeros_like(q_isaac))
    executor.robot.set_joint_position_target(q_isaac)
    executor.robot.write_data_to_sim()
    initial = write_box_precontact(executor, state, candidate)
    geometry0 = _mode_geometry(context, initial, mode, m2, executor._hand_indices)
    feet0 = _feet(initial)
    initial_penetration = bool(
        max(float(initial["left_box_contact_force"]), float(initial["right_box_contact_force"])) > INITIAL_FORCE_PENETRATION_N
        or any((value["rear_plane_penetration_m"] or -np.inf) > .002 for value in geometry0["hands"].values())
    )
    rows = []
    for index in range(STEPS):
        state = executor.step(
            (0., 0., 0.), np.asarray(upper, dtype=np.float32),
            base_height_command=.75, waist_dofs_command=(0., 0., 0.), stand_command=0.,
        )
        geometry = _mode_geometry(context, state, mode, m2, executor._hand_indices)
        feet = _feet(state)
        normal_drift = max(
            _angle(geometry["hands"][side]["normal_world"], geometry0["hands"][side]["normal_world"])
            for side in ("left", "right")
        )
        rows.append({
            "step": index + 1,
            "time_s": (index + 1) * DT,
            "lower_action_15": np.asarray(state["route"]["lower_action_15"], dtype=np.float64),
            "fall": bool(state["fall"]),
            "root_height_m": float(state["root_height"]),
            "root_pitch_rad": float(state["pitch"]),
            "foot_drift_m": max(float(np.linalg.norm(feet[side] - feet0[side])) for side in feet0),
            "left_hand_force_N": float(state["left_box_contact_force"]),
            "right_hand_force_N": float(state["right_box_contact_force"]),
            "illegal_force_N": float(state["illegal_box_contact_force"]),
            "normal_drift_deg": normal_drift,
            "geometry": geometry,
        })
    catastrophic_self_collision = bool(geometry0["self_collision"] or any(row["geometry"]["self_collision"] for row in rows))
    return {
        "initial": {
            "state": {
                "root_height_m": float(initial["root_height"]),
                "left_hand_force_N": float(initial["left_box_contact_force"]),
                "right_hand_force_N": float(initial["right_box_contact_force"]),
                "illegal_force_N": float(initial["illegal_box_contact_force"]),
            },
            "geometry": geometry0,
            "initial_penetration": initial_penetration,
        },
        "rows": rows,
        "fall": bool(any(row["fall"] for row in rows)),
        "catastrophic_self_collision": catastrophic_self_collision,
        "max_normal_drift_deg": max((row["normal_drift_deg"] for row in rows), default=0.),
        "max_foot_drift_m": max((row["foot_drift_m"] for row in rows), default=0.),
    }


def main() -> int:
    args = parse_args()
    root = args.run_root.resolve()
    payload = json.loads((root / "s1x_static_candidates.json").read_text())
    manifest = json.loads((root / "m2_adapter" / "s1x_m2_adapter_manifest.json").read_text())
    candidates = [row for row in payload["selected"] if row["mode"] == args.mode]
    if not candidates:
        raise RuntimeError(f"S1X_MODE_CANDIDATES_MISSING:{args.mode}")
    eligible = [row for row in candidates if row["hard_pass"]]
    output_path = root / f"s1x_coupling_{args.mode}.json"
    if not eligible:
        dump(output_path, {
            "mode": args.mode,
            "status": "SKIPPED_STATIC_HARD_REJECT",
            "reason": "No candidate passed S1X static hard gates; no physical coupling rollout is permitted.",
            "static_candidates": candidates,
        })
        print(f"S1X_COUPLING_{args.mode}=SKIPPED_STATIC_HARD_REJECT", flush=True)
        return 0

    # Load FCL/Pinocchio before Kit.  Do not import SciPy or new native modules
    # after AppLauncher has opened.
    context = context_from_frozen_geometry()
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS
    from falcon_g1.verified_push_executor import VerifiedPushExecutor

    urdf = Path(manifest["m2_urdf"]) if args.mode == "M2" else None
    app = VerifiedPushExecutor.launch_app(enable_cameras=False)
    executor = VerifiedPushExecutor(root / f"runtime_{args.mode}", render=False, urdf=urdf)
    try:
        executor.construct()
        default_upper = np.asarray(DEFAULT_JOINT_POS[15:], dtype=np.float64)
        results = {}
        for candidate in eligible:
            candidate_upper = np.asarray(candidate["q_upper_14d"], dtype=np.float64)
            reference = _run(executor, context, candidate, candidate_upper, candidate_upper, default_upper, args.mode, manifest)
            default = _run(executor, context, candidate, default_upper, candidate_upper, default_upper, args.mode, manifest)
            distances = [
                float(np.linalg.norm(np.asarray(left["lower_action_15"]) - np.asarray(right["lower_action_15"])))
                for left, right in zip(reference["rows"], default["rows"], strict=True)
            ]
            catastrophic = bool(
                reference["initial"]["initial_penetration"] or default["initial"]["initial_penetration"]
                or reference["fall"] or default["fall"]
                or reference["catastrophic_self_collision"] or default["catastrophic_self_collision"]
            )
            results[candidate["candidate_id"]] = {
                "candidate": candidate,
                "reference_upper": reference,
                "default_upper": default,
                "LOWER_COUPLING_L2": float(np.mean(distances)),
                "lower_coupling_l2_per_20ms": distances,
                "lower_coupling_l2_max": float(np.max(distances)),
                "catastrophic_hard_reject": catastrophic,
                "hard_reject_reasons": (
                    (["REFERENCE_INITIAL_PENETRATION"] if reference["initial"]["initial_penetration"] else [])
                    + (["DEFAULT_INITIAL_PENETRATION"] if default["initial"]["initial_penetration"] else [])
                    + (["REFERENCE_FALL"] if reference["fall"] else [])
                    + (["DEFAULT_FALL"] if default["fall"] else [])
                    + (["REFERENCE_CATASTROPHIC_SELF_COLLISION"] if reference["catastrophic_self_collision"] else [])
                    + (["DEFAULT_CATASTROPHIC_SELF_COLLISION"] if default["catastrophic_self_collision"] else [])
                ),
            }
        dump(output_path, {
            "mode": args.mode,
            "status": "PASS",
            "protocol": {
                "duration_s": .20,
                "steps": STEPS,
                "command": [0., 0., 0.],
                "command_stand": 0.,
                "upper_residual": "zero; selected reference or default upper target is held directly",
                "box": "actual 5 kg at candidate 20-mm precontact; no push command",
                "comparison": "same live official-lower S0 and same injected candidate physical upper/box; only ref_upper differs (selected versus default)",
                "hard_reject_only": ["immediate fall", "initial penetration", "catastrophic self collision"],
            },
            "results": results,
        })
        print(f"S1X_COUPLING_{args.mode}=PASS", flush=True)
        return 0
    finally:
        executor.close()
        for _ in range(3):
            app.update()
        app.close(wait_for_replicator=False, skip_cleanup=False)


if __name__ == "__main__":
    raise SystemExit(main())
