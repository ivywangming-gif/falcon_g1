#!/usr/bin/env python3
"""S1ZH: bounded flexible C1 solve from the S1V vx=.3 gait states.

The search deliberately leaves the twelve leg joints untouched. It may vary
the live upper branch, waist, root height, and robot-relative box placement
only, then stops at the first collision-free bilateral pad near-contact.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
S1ZG = RUNS / "s1zg_minimal_palm_pusher_contact_20260817_135515"
D_MIN = 0.276076482
GAP_TARGET_M = 0.001
for item in (REPO / "src", REPO / "scripts", FALCON):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    return parser.parse_args()


def clean(value):
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)): return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool): return int(value)
    return value if isinstance(value, (str, bool)) or value is None else str(value)


def dump(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    return vector / max(float(np.linalg.norm(vector)), 1.e-12)


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(float(unit(first) @ unit(second)), -1., 1.))))


def safe_b2r_audit(context: dict, row: dict) -> dict:
    import b2r_contact_geometry_closure as b2r
    original = b2r.front_record
    def global_front(points, rear_x, name, source=None, restrict_face=True):
        result = original(points, rear_x, name, source, restrict_face)
        if "global_leading_point_world_m" not in result:
            whole = original(points, rear_x, name, source, False)
            result["global_leading_point_world_m"] = whole["global_leading_point_world_m"]
            result["global_signed_distance_m"] = whole["global_signed_distance_m"]
        return result
    b2r.front_record = global_front
    try: return b2r.compute_fk_and_audit(context, row)
    finally: b2r.front_record = original


def snapshot_rows() -> list[dict]:
    from push_falcon_s1ze_direct_palm_solve import select_snapshots
    selected = [row for row in select_snapshots(RUNS) if int(row["frame"]) in (114, 217)]
    if {int(row["frame"]) for row in selected} != {114, 217}: raise RuntimeError("S1ZH_REQUIRED_S1V_GAIT_STATES_MISSING")
    return selected


def orientation_families() -> dict[str, dict[str, np.ndarray]]:
    from push_falcon_s1ze_direct_palm_solve import data_orientation
    return {"O1_DATA_SUPPORTED_STRAIGHT_PUSH": data_orientation(), "O2_FINGERS_DOWN_CANONICAL": {"left": np.asarray((0., 0., -1.)), "right": np.asarray((0., 0., -1.))}}


def pad_geometry(context) -> dict[str, dict[str, np.ndarray]]:
    config = json.loads((S1ZG / "task_palm_pad_config.json").read_text())
    local = np.asarray(config["footprint_center_s1t_frame_m"], dtype=np.float64); local[0] = float(config["front_plane_s1t_normal_m"])
    output = {}
    for side in ("left", "right"):
        frame = np.asarray(context.physical[side]["rotation"], dtype=np.float64); offset = np.asarray(context.physical[side]["offset"], dtype=np.float64)
        output[side] = {"raw_front_local_m": offset + frame @ local, "normal_raw": frame[:, 0], "distal_raw": frame[:, 2]}
    return output


def hand_pose(context, q_model: np.ndarray, root: np.ndarray, root_R: np.ndarray, pad: dict) -> tuple[dict, object]:
    import pinocchio as pin
    data = context.model.createData(); pin.forwardKinematics(context.model, data, q_model); pin.updateFramePlacements(context.model, data)
    output = {}
    for side in ("left", "right"):
        frame = data.oMf[context.model.getFrameId(f"{side}_rubber_hand")]
        rotation = root_R @ frame.rotation; position = root + root_R @ frame.translation
        output[side] = {"pad_front": position + rotation @ pad[side]["raw_front_local_m"], "normal": rotation @ pad[side]["normal_raw"], "distal": rotation @ pad[side]["distal_raw"]}
    return output, data


def solve_one(context, b2r_context: dict, pad: dict, snapshot: dict, family: str, distal_target: dict[str, np.ndarray], start: tuple[float, float, float]) -> dict:
    from scipy.optimize import least_squares
    from push_falcon_s1w_attach import compose
    from push_falcon_s1zc_preflight import matrix_to_wxyz
    q_lower0 = np.asarray(snapshot["q_lower_15d"], dtype=np.float64); q_upper0 = np.asarray(snapshot["q_upper_original_14d"], dtype=np.float64)
    root0 = np.asarray(snapshot["root_position_world_m"], dtype=np.float64); root_R = np.asarray(snapshot["root_rotation_world"], dtype=np.float64)
    policy = np.asarray(context.policy_indices, dtype=np.int64); waist_low = np.asarray(context.model.lowerPositionLimit[policy[12:15]], dtype=np.float64); waist_high = np.asarray(context.model.upperPositionLimit[policy[12:15]], dtype=np.float64)
    d_start, dz_start, y_start = start
    x0 = np.concatenate((np.clip(q_upper0, context.lower_limits + 1.e-6, context.upper_limits - 1.e-6), np.clip(q_lower0[12:15], waist_low + 1.e-6, waist_high - 1.e-6), np.asarray((d_start, dz_start, y_start, .290, .692, .692))))
    lower = np.concatenate((context.lower_limits + 1.e-6, waist_low + 1.e-6, (D_MIN, -.08, -.06, .16, .30, .30)))
    upper = np.concatenate((context.upper_limits - 1.e-6, waist_high - 1.e-6, (.60, .08, .06, .50, .75, .75)))
    def unpack(value: np.ndarray):
        q_lower = q_lower0.copy(); q_lower[12:15] = value[14:17]; root = root0 + np.asarray((0., 0., value[18]))
        rear = np.asarray((root[0] + value[17], root[1] + value[19], 0.)); box = rear + np.asarray((.70, 0., .40))
        targets = {"left": np.asarray((rear[0] - GAP_TARGET_M, rear[1] + .5 * value[20], value[21])), "right": np.asarray((rear[0] - GAP_TARGET_M, rear[1] - .5 * value[20], value[22]))}
        return q_lower, root, rear, box, targets
    def residual(value: np.ndarray) -> np.ndarray:
        q_lower, root, _rear, _box, targets = unpack(value); poses, _data = hand_pose(context, compose(context, q_lower, value[:14]), root, root_R, pad); result = []
        for side in ("left", "right"):
            result.extend((poses[side]["pad_front"] - targets[side]) / .010); result.extend((poses[side]["normal"] - np.asarray((1., 0., 0.))) / .12); result.extend((poses[side]["distal"] - distal_target[side]) / .20)
        result.extend((value[:14] - q_upper0) / 2.5); result.extend((value[14:17] - q_lower0[12:15]) / .40)
        result.extend(np.asarray(((value[17] - .35) / .20, value[18] / .07, value[19] / .06, (value[20] - .29) / .10, (value[21] - .692) / .15, (value[22] - .692) / .15)))
        return np.asarray(result, dtype=np.float64)
    result = least_squares(residual, np.clip(x0, lower, upper), bounds=(lower, upper), max_nfev=180, ftol=3.e-8, xtol=3.e-8, gtol=3.e-8)
    value = result.x; q_lower, root, rear, box, targets = unpack(value); q29 = np.concatenate((q_lower, value[:14])); poses, _data = hand_pose(context, compose(context, q_lower, value[:14]), root, root_R, pad)
    b2r_context["rear_x"] = float(rear[0]); audit = safe_b2r_audit(b2r_context, {"candidate_id": "C1", "q29": q29, "root_position_m": root, "root_rotation_wxyz": matrix_to_wxyz(root_R), "half_separation_m": .5 * value[20]})
    all_link = audit["all_robot_link_minimums"]; nonhand = [float(row["min_signed_distance_to_box_m"]) for row in all_link.values() if row["group"] != "full_rubber_hand"]
    original_hand = [float(all_link[f"{side}_rubber_hand"]["min_signed_distance_to_box_m"]) for side in ("left", "right")]
    support, reasons = {}, []
    for side in ("left", "right"):
        point = poses[side]["pad_front"]; gap = float(rear[0] - point[0]); in_face = bool(abs(point[1] - rear[1]) <= .35 and .0 <= point[2] <= .80)
        support[side] = {"pad_front_world_m": point, "target_world_m": targets[side], "gap_m": gap, "lateral_m": float(point[1] - rear[1]), "height_m": float(point[2]), "in_rear_face": in_face, "normal_error_deg": angle_deg(poses[side]["normal"], (1., 0., 0.)), "distal_prior_error_deg": angle_deg(poses[side]["distal"], distal_target[side])}
        if not (-.003 <= gap <= .006 and in_face): reasons.append(f"{side.upper()}_PAD_NOT_NEAR_REAR_FACE")
    if float(value[17]) < D_MIN - 1.e-9: reasons.append("STANDOFF_BELOW_D_MIN")
    if min(nonhand, default=float("inf")) < -1.e-5: reasons.append("NONHAND_BOX_PENETRATION")
    if min(original_hand, default=float("inf")) < -1.e-5: reasons.append("ORIGINAL_HAND_BOX_PENETRATION")
    if not audit["joint_limits_pass"]: reasons.append("JOINT_LIMIT")
    hard = sorted(set(reasons))
    return {"candidate_id": f"{snapshot['snapshot_id']}_FRAME_{snapshot['frame']}_{family}", "source_s1v_frame": int(snapshot["frame"]), "source_s1v_time_s": float(snapshot["time_s"]), "orientation_family": family, "q_lower_15d": q_lower, "q_upper_14d": value[:14], "q_ref_29": q29, "root_position_world_m": root, "root_rotation_world": root_R, "box_center_world_m": box, "box_rear_plane_world_x": float(rear[0]), "standoff_m": float(value[17]), "root_height_delta_m": float(value[18]), "box_lateral_offset_m": float(value[19]), "hand_separation_m": float(value[20]), "hand_target_heights_m": {"left": float(value[21]), "right": float(value[22])}, "support": support, "minimum_nonhand_clearance_m": float(min(nonhand, default=float("inf"))), "minimum_original_hand_clearance_m": float(min(original_hand, default=float("inf"))), "joint_margin_rad": float(audit["joint_limit_margin_min_rad"]), "hard_reasons": hard, "hard_pass": not hard, "objective": float(result.cost + 1000. * len(hard)), "solver": {"success": bool(result.success), "nfev": int(result.nfev), "cost": float(result.cost), "variables": "upper14 + waist3 + root-height + relative-standoff/lateral/separation/heights; legs12 fixed"}}


def rank_key(row: dict):
    worst_gap = max(abs(float(item["gap_m"]) - GAP_TARGET_M) for item in row["support"].values())
    return (not row["hard_pass"], len(row["hard_reasons"]), worst_gap, -row["minimum_nonhand_clearance_m"], row["objective"])


def main() -> int:
    args = parse_args(); root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=False)
    from push_falcon_s1w_attach import context_from_frozen_geometry
    import b2r_contact_geometry_closure as b2r
    context = context_from_frozen_geometry(); b2r_context = b2r.load_sources(); pad = pad_geometry(context)
    starts = [(d, dz, y) for d in (D_MIN + .002, .31, .38, .45) for dz in (0., .04) for y in (-.03, .03)]
    if len(starts) * 2 * 2 != 64: raise RuntimeError("S1ZH_MULTISTART_CONTRACT")
    rows, selected = [], None
    for snapshot in snapshot_rows():
        for family, distal in orientation_families().items():
            for start in starts:
                row = solve_one(context, b2r_context, pad, snapshot, family, distal, start); rows.append(row)
                if row["hard_pass"]: selected = row; break
            if selected is not None: break
        if selected is not None: break
    rows.sort(key=rank_key)
    if selected is None: selected = rows[0]
    selected["candidate_label"] = "C1"
    payload = {"status": "PASS" if selected["hard_pass"] else "FAIL", "solve_count": len(rows), "solve_budget": 64, "contract": {"legs": "fixed S1V gait 12D", "allowed_variables": "upper14, waist3, root-height, robot-box relative placement", "d_min_m": D_MIN, "pad_gap_target_m": GAP_TARGET_M, "soft_priors": "height, separation, orientation"}, "C1": selected, "all_candidate_summary": [{key: row[key] for key in ("candidate_id", "source_s1v_frame", "orientation_family", "standoff_m", "hard_pass", "hard_reasons", "minimum_nonhand_clearance_m", "objective")} for row in rows]}
    dump(root / "s1zh_static_c1.json", payload); print("RUN_ROOT=" + str(root)); print("S1ZH_STATIC_SOLVES=" + str(len(rows))); print("S1ZH_STATIC_STATUS=" + payload["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
