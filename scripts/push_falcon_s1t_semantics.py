#!/usr/bin/env python3
"""S1T phase-0 palm and official-action semantics closure.

No PPO, no contact task, no morphology solve.  The only optional simulator use
is Test C, which invokes the verified official ONNX target path once to prove
that the audited analytical formula matches the historical v_x=0.3 mapping.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
RUN_ROOT_DEFAULT = REPO.parent / "runs" / "push_falcon_s1s_20260815_013358"
for location in (REPO / "src", REPO / "scripts", FALCON):
    if str(location) not in sys.path:
        sys.path.insert(0, str(location))

PICK = {"P1": "S1S_STANCE_A_Z0p75_SEP0p31", "P2": "S1S_STANCE_A_Z0p72_SEP0p36"}
ACTION_SCALE = .25


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT_DEFAULT)
    parser.add_argument("--with-runtime-baseline", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    return parser.parse_args()


def clean(value):
    if isinstance(value, dict): return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)): return [clean(item) for item in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, (np.floating, float)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)): return int(value)
    if isinstance(value, (bool, str)) or value is None: return value
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    denominator = max(float(np.linalg.norm(first) * np.linalg.norm(second)), 1.e-12)
    return float(np.degrees(np.arccos(np.clip(float(np.dot(first, second)) / denominator, -1., 1.))))


def candidate_rows(root: Path) -> dict:
    payload = json.loads((root / "s1s_posture_ranking.json").read_text())
    full = payload["posture_candidates_full"]
    return {posture: full[identifier] | {"candidate_id": identifier} for posture, identifier in PICK.items()}


def _hand_transforms(candidate: dict):
    """Direct static FK from the exact P1/P2 root and joint state, no PhysX."""
    import pinocchio as pin
    import s1m_command_space_wholebody_qualification as s1m
    import s1n_natural_stance_true_palm_qualification as s1n

    components = s1n.load_components()
    model = components["model"]
    q = np.asarray(candidate["q_full_29d"], dtype=np.float64)
    q_model = s1m.compose_model_q(model, components["policy_q_indices"], q[:15], q[15:])
    data = model.createData()
    pin.forwardKinematics(model, data, q_model)
    pin.updateFramePlacements(model, data)
    root = np.asarray(candidate["root_position_w_m"], dtype=np.float64)
    root_rotation = np.asarray(candidate["root_rotation_w"], dtype=np.float64)
    result = {}
    for side in ("left", "right"):
        hand = data.oMf[model.getFrameId(f"{side}_rubber_hand")]
        result[side] = {"position": root + root_rotation @ hand.translation, "rotation": root_rotation @ hand.rotation}
    return result


def atlas_path_normals(candidate: dict) -> dict:
    from falcon_g1.physical_palmar_frame import get_physical_palmar_frame

    output = {}
    for side, hand in _hand_transforms(candidate).items():
        frame = get_physical_palmar_frame(side)
        output[side] = hand["rotation"] @ np.asarray(frame["normal_local"], dtype=np.float64)
    return output


def runtime_path_normals(candidate: dict) -> dict:
    """Runtime formulation: body quaternion/rotation multiplied by local normal."""
    from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload

    _raw, frame, _provenance = physical_palmar_frame_payload()
    output = {}
    for side, hand in _hand_transforms(candidate).items():
        output[side] = hand["rotation"] @ np.asarray(frame[side]["rotation"], dtype=np.float64)[:, 0]
    return output


def palm_regression(root: Path) -> dict:
    from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload

    _raw, _physical, provenance = physical_palmar_frame_payload()
    rows = {}
    for posture, candidate in candidate_rows(root).items():
        atlas = atlas_path_normals(candidate)
        runtime = runtime_path_normals(candidate)
        target = np.asarray((1., 0., 0.), dtype=np.float64)  # candidate box pose is identity
        hands = {}
        for side in ("left", "right"):
            atlas_angle = angle_deg(atlas[side], target)
            runtime_angle = angle_deg(runtime[side], target)
            hands[side] = {
                "atlas_normal_world": atlas[side], "runtime_normal_world": runtime[side],
                "vector_max_abs_difference": float(np.max(np.abs(atlas[side] - runtime[side]))),
                "atlas_angle_to_box_normal_deg": atlas_angle,
                "runtime_angle_to_box_normal_deg": runtime_angle,
                "angle_difference_deg": abs(atlas_angle - runtime_angle),
            }
        rows[posture] = {"candidate_id": candidate["candidate_id"], "hands": hands}
    vector_max = max(hand["vector_max_abs_difference"] for row in rows.values() for hand in row["hands"].values())
    angle_max = max(hand["angle_difference_deg"] for row in rows.values() for hand in row["hands"].values())
    return {
        "stage": "S1T_PALM_FRAME_REGRESSION", "provenance": provenance,
        "inputs": {posture: {"candidate_id": row["candidate_id"], "root_joint_box": "exact static P1/P2 record; no PhysX"} for posture, row in rows.items()},
        "results": rows, "vector_max_abs_difference": vector_max, "angle_difference_max_deg": angle_max,
        "hard_thresholds": {"vector_max_abs_difference": 1.e-6, "angle_difference_deg": 1.e-4},
        "S1T_PALM_FRAME_REGRESSION": "PASS" if vector_max < 1.e-6 and angle_max < 1.e-4 else "FAIL",
    }


def action_composition_static(root: Path) -> dict:
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS
    from falcon_g1.cp1_runtime_constants import JOINT_POS_LOWER, JOINT_POS_UPPER
    from falcon_g1.falcon_action_composition import compose_falcon_position_targets

    candidates = candidate_rows(root)
    lower_action = np.linspace(-.37, .41, 15, dtype=np.float64)
    upper_residual = np.zeros(14, dtype=np.float64)
    targets = {
        posture: compose_falcon_position_targets(DEFAULT_JOINT_POS, lower_action, upper_residual, np.asarray(candidate["q_upper_14d"]), JOINT_POS_LOWER, JOINT_POS_UPPER, ACTION_SCALE)
        for posture, candidate in candidates.items()
    }
    lower_delta = float(np.max(np.abs(targets["P1"][:15] - targets["P2"][:15])))
    upper_errors = {
        posture: float(np.max(np.abs(target[15:] - np.asarray(candidates[posture]["q_upper_14d"], dtype=np.float64))))
        for posture, target in targets.items()
    }
    return {
        "official_formula": {
            "lower": "q_target_lower = clip(default_lower + 0.25 * lower_action, lower_limit, upper_limit)",
            "upper": "q_target_upper = clip(q_ref_upper + 0.25 * upper_residual, lower_limit, upper_limit)",
            "forbidden_s1s_formula": "q_target_29 = candidate_q_29 + 0.25 * action_29",
        },
        "test_A_same_lower_obs_and_action": {"lower_action_15": lower_action, "P1_vs_P2_lower_target_max_abs": lower_delta, "pass": lower_delta == 0.0},
        "test_B_zero_upper_residual": {"P1_upper_target_max_abs_error_rad": upper_errors["P1"], "P2_upper_target_max_abs_error_rad": upper_errors["P2"], "threshold_rad": 1.e-7, "pass": all(value < 1.e-7 for value in upper_errors.values())},
        "sources": {
            "official_training_env": "/root/autodl-tmp/robotics/falcon_sandbox/FALCON/humanoidverse/envs/decoupled_locomotion/decoupled_locomotion_stand_height_waist_wbc_ma.py:98-106",
            "official_sim2real_loco_manip": "/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/rl_policy/loco_manip/loco_manip.py:86-96",
            "official_g1_config": "/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/config/g1/g1_29dof_falcon.yaml (residual_upper_body_action: true)",
            "action_scale": "/root/autodl-tmp/robotics/falcon_sandbox/FALCON/humanoidverse/simulator/isaacsim/isaaclab_cfg.py:48 (0.25)",
        },
    }


def action_composition_baseline(root: Path) -> dict:
    """Test C against the running verified official ONNX target path."""
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS
    from falcon_g1.cp1_runtime_constants import JOINT_POS_LOWER, JOINT_POS_UPPER
    from falcon_g1.falcon_action_composition import compose_falcon_position_targets
    from falcon_g1.verified_push_executor import PushReset, VerifiedPushExecutor

    app = VerifiedPushExecutor.launch_app(enable_cameras=True)
    executor = VerifiedPushExecutor(root, render=False, camera_views=False)
    payload = None
    try:
        executor.construct()
        executor.reset(PushReset(upper_q_14d=np.asarray(DEFAULT_JOINT_POS[15:], dtype=np.float64), standoff_m=.365))
        target_isaac, route = executor._policy_target((.3, .0, .0), np.asarray(DEFAULT_JOINT_POS[15:], dtype=np.float64), base_height_command=.75, waist_dofs_command=(.0, .0, .0), stand_command=1.0)
        action = np.asarray(executor._previous_action, dtype=np.float64)
        expected = compose_falcon_position_targets(DEFAULT_JOINT_POS, action[:15], action[15:], DEFAULT_JOINT_POS[15:], JOINT_POS_LOWER, JOINT_POS_UPPER, executor.ACTION_SCALE)
        actual = np.asarray(target_isaac, dtype=np.float64)[executor.ISAACLAB_TO_OFFICIAL]
        delta = float(np.max(np.abs(actual - expected)))
        payload = {
            "known_good_command": {"vx": .3, "vy": .0, "wz": .0, "stand": 1.0, "base_height": .75},
            "official_lower_action_15": action[:15], "official_upper_residual_14": action[15:],
            "official_target_vs_audited_formula_max_abs_rad": delta,
            "route": route,
            "pass": delta < 1.e-7,
        }
        write_json(root / "s1t_action_test_c.json", payload)
        return payload
    finally:
        # Persisting is handled by the caller before this process exits.  Isaac
        # teardown in this environment may end the interpreter immediately.
        if executor is not None:
            executor.close()
        app.close()


def main() -> int:
    args = parse_args()
    root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    if args.finalize_only and args.with_runtime_baseline:
        raise RuntimeError("S1T_FINALIZE_AND_RUNTIME_BASELINE_MUTUALLY_EXCLUSIVE")
    regression = json.loads((root / "s1t_palm_frame_regression.json").read_text()) if args.finalize_only else palm_regression(root)
    if not args.finalize_only:
        write_json(root / "s1t_palm_frame_regression.json", regression)
    static = action_composition_static(root)
    if args.finalize_only:
        static["test_C_official_baseline_qref_plus_official_policy"] = json.loads((root / "s1t_action_test_c.json").read_text())
    elif not args.with_runtime_baseline:
        static["test_C_official_baseline_qref_plus_official_policy"] = {"status": "NOT_RUN"}
    else:
        # The process can terminate at Isaac close, so a small sidecar is
        # first written by the following dedicated worker path when required.
        static["test_C_official_baseline_qref_plus_official_policy"] = action_composition_baseline(root)
    static["S1T_ACTION_COMPOSITION"] = "PASS" if (
        static["test_A_same_lower_obs_and_action"]["pass"]
        and static["test_B_zero_upper_residual"]["pass"]
        and static["test_C_official_baseline_qref_plus_official_policy"].get("pass", False)
    ) else "FAIL"
    if not args.with_runtime_baseline or args.finalize_only:
        write_json(root / "s1t_official_action_composition.json", static)
    print("S1T_PALM_FRAME_REGRESSION=" + regression["S1T_PALM_FRAME_REGRESSION"], flush=True)
    print("S1T_ACTION_COMPOSITION=" + static["S1T_ACTION_COMPOSITION"], flush=True)
    return 0 if regression["S1T_PALM_FRAME_REGRESSION"] == "PASS" and static["S1T_ACTION_COMPOSITION"] == "PASS" else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BaseException:
        traceback.print_exc()
        raise
