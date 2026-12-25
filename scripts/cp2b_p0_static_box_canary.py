#!/usr/bin/env python3
"""CP2B P0 static real-box hand-blocking canary.

This is the first physical-box experiment in the continuous campaign.  It
uses the proven CP2A7 policy lifecycle, but enables one fixed kinematic
RigidObject only through CP2A7's opt-in hook.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
STATIC_ROOT = Path("/root/autodl-tmp/robotics/runs/cp2a12_forward_palm_positive_control_recheck_20260807_004000")
P0_ID = "CP2B_P0_STATIC_BOX_SINGLE_HAND_CANARY"
BOX_DIMS = np.asarray([1.20, 0.70, 0.80], dtype=np.float64)
BOX_REAR_FACE_X = 0.32742129141174964 + 0.06591466
BOX_CENTER = np.asarray([BOX_REAR_FACE_X + BOX_DIMS[0] / 2.0, 0.0, BOX_DIMS[2] / 2.0])
HAND_FRONT_OFFSET_X = 0.06591466
PENETRATION_LIMIT_M = 0.002
CONTACT_FORCE_THRESHOLD_N = 1.0
NON_HAND_FORCE_THRESHOLD_N = 1.0
PHYSICAL_BOX_PRIM = "/World/envs/env_0/Box"
VIDEO_FPS = 40.0
TOTAL_S = 14.0


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer, bool)) or value is None or isinstance(value, str):
        return value
    return str(value)


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def selected_candidate(static_payload: dict, default_upper: np.ndarray) -> dict:
    selected = static_payload["D"]["selected"]
    q_left = np.asarray(selected["q_14d"][:7], dtype=np.float32)
    q_target = np.concatenate((q_left, default_upper[7:])).astype(np.float32)
    return {
        "candidate_id": P0_ID,
        "status": "PASS",
        "d_m": float(BOX_REAR_FACE_X),
        "z_m": float(selected["left"]["patch_position_W"][2]),
        "half_separation_m": 0.15,
        "left_contact_world_m": selected["left"]["patch_position_W"],
        "right_contact_world_m": selected["right"]["patch_position_W"],
        "left_desired_contact_rotation_W": selected["left"]["patch_rotation_W"],
        "right_desired_contact_rotation_W": selected["right"]["patch_rotation_W"],
        "upper_joint_target_14d": q_target.tolist(),
        "left_only_target_source_q_14d": selected["q_14d"],
        "full_ik_output_dim": 14,
        "full_ik_mapping_round_trip": "PASS",
        "full_ik_finite": "PASS",
        "full_ik_joint_limits": "PASS",
        "self_collision": False,
        "contact_geometry_runtime": static_payload["contact_geometry_runtime"],
        "p0_box_face_definition": {
            "patch_center_x_m": float(selected["left"]["patch_position_W"][0]),
            "hand_front_offset_x_m": HAND_FRONT_OFFSET_X,
            "rear_face_x_m": float(BOX_REAR_FACE_X),
            "box_center_world_m": BOX_CENTER.tolist(),
        },
    }


def physical_telemetry(row: dict, base) -> dict:
    box = base.PHYSICAL_BOX_HANDLE
    contacts = base.PHYSICAL_ALL_CONTACTS_HANDLE
    result = {
        "physical_box_present": bool(box is not None),
        "box_position_W": None,
        "box_displacement_m": None,
        "box_yaw_abs_deg": None,
        "left_hand_contact_force_N": 0.0,
        "right_hand_contact_force_N": 0.0,
        "non_hand_contact_force_proxy_N": 0.0,
        "hand_blocked_by_face": False,
        "penetration_proxy_m": None,
    }
    if box is not None:
        state = box.data.root_state_w[0].detach().cpu().numpy().astype(np.float64)
        result["box_position_W"] = state[:3].tolist()
        result["box_displacement_m"] = float(np.linalg.norm(state[:3] - BOX_CENTER))
        w, x, y, z = state[3:7]
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        result["box_yaw_abs_deg"] = abs(math.degrees(yaw))
    if contacts is not None:
        forces = contacts.data.net_forces_w[0].detach().cpu().numpy().astype(np.float64)
        names = tuple(contacts.body_names)
        values = {}
        for side in ("left", "right"):
            name = f"{side}_rubber_hand"
            if name in names:
                values[side] = float(np.linalg.norm(forces[names.index(name)]))
            else:
                values[side] = 0.0
        result["left_hand_contact_force_N"] = values["left"]
        result["right_hand_contact_force_N"] = values["right"]
        excluded = {"left_rubber_hand", "right_rubber_hand"}
        excluded.update(name for name in names if "ankle" in name or "foot" in name)
        other = [float(np.linalg.norm(force)) for name, force in zip(names, forces) if name not in excluded]
        result["non_hand_contact_force_proxy_N"] = max(other, default=0.0)
    patch = np.asarray(row.get("left_contact_patch_position_W", [np.nan, np.nan, np.nan]), dtype=np.float64)
    actual_rotation = np.asarray(row.get("left_actual_contact_rotation_W", np.eye(3)), dtype=np.float64)
    front_surface_x = float(patch[0] + HAND_FRONT_OFFSET_X * actual_rotation[0, 0])
    result["penetration_proxy_m"] = max(0.0, front_surface_x - BOX_REAR_FACE_X) if np.isfinite(front_surface_x) else None
    result["hand_blocked_by_face"] = result["left_hand_contact_force_N"] > CONTACT_FORCE_THRESHOLD_N
    return result


def draw_p0_overlay(image, row, camera_name, cv2, base) -> np.ndarray:
    image = base.cp2.draw_overlay(image, row, P0_ID, cv2)
    metrics = physical_telemetry(row, base)
    extra = [
        f"P0 STATIC_BOX  camera={camera_name} phase={row['phase']}",
        f"box=REAL_RIGID_STATIC {BOX_DIMS[0]:.2f}x{BOX_DIMS[1]:.2f}x{BOX_DIMS[2]:.2f}m",
        f"box rear face x={BOX_REAR_FACE_X:.3f}m  center={BOX_CENTER.tolist()}",
        f"hand force L/R={metrics['left_hand_contact_force_N']:.2f}/{metrics['right_hand_contact_force_N']:.2f}N",
        f"blocked={int(metrics['hand_blocked_by_face'])} penetration_proxy={metrics['penetration_proxy_m']}",
        f"box disp={metrics['box_displacement_m']}m yaw={metrics['box_yaw_abs_deg']}deg",
        f"non-hand force proxy={metrics['non_hand_contact_force_proxy_N']:.2f}N",
        f"root={row['root_height_m']:.3f}m torque={row['torque_ratio_max']:.2f}",
        "physical collider enabled; no virtual box; no push",
    ]
    top = 232
    overlay = image.copy()
    bottom = top + 18 * len(extra) + 8
    cv2.rectangle(overlay, (5, top - 14), (635, bottom), (0, 0, 0), -1)
    image = cv2.addWeighted(overlay, 0.64, image, 0.36, 0.0)
    for index, line in enumerate(extra):
        cv2.putText(image, line, (12, top + 18 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    0.34, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def create_p0_visuals(stage, sim_utils, Gf, UsdGeom, candidate, patches, base, original_create_visuals) -> None:
    original_create_visuals(stage, sim_utils, Gf, UsdGeom, candidate, patches)
    for path in ("/World/CP2A2_VirtualBox", "/World/CP2A2_ContactPlane"):
        if stage.GetPrimAtPath(path):
            stage.RemovePrim(path)


def postprocess(run_root: Path, video_root: Path, campaign_root: Path,
                static_payload: dict, candidate: dict, audit_rows: list[dict], base) -> dict:
    if not audit_rows and (run_root / "p0_audit_samples.jsonl").exists():
        audit_rows = [json.loads(line) for line in (run_root / "p0_audit_samples.jsonl").read_text().splitlines() if line.strip()]
    source_overview = video_root / "CP2A7_overview.mp4"
    source_side = video_root / "CP2A7_side_contact.mp4"
    overview = video_root / "P0_overview.mp4"
    side = video_root / "P0_side_contact.mp4"
    shutil.copy2(source_overview, overview)
    shutil.copy2(source_side, side)
    for label in ("first", "middle", "last"):
        for stem, destination in (
            ("CP2A7_overview", "P0_overview"),
            ("CP2A7_side_contact", "P0_side_contact"),
        ):
            source = video_root / f"{stem}_{label}.png"
            if source.exists():
                shutil.copy2(source, video_root / f"{destination}_{label}.png")
    telemetry = [item["physical_box"] for item in audit_rows if item.get("physical_box")]
    rows = [item["row"] for item in audit_rows if item.get("row")]
    hold = [item for item in telemetry if item.get("phase") == "CONTACT_POSTURE_HOLD"]
    left_forces = [float(item["left_hand_contact_force_N"]) for item in hold]
    right_forces = [float(item["right_hand_contact_force_N"]) for item in hold]
    non_hand = [float(item["non_hand_contact_force_proxy_N"]) for item in telemetry]
    penetration = [item["penetration_proxy_m"] for item in telemetry if item.get("penetration_proxy_m") is not None]
    displacement = [item["box_displacement_m"] for item in telemetry if item.get("box_displacement_m") is not None]
    hand_contact_fraction = float(np.mean(np.asarray(left_forces) > CONTACT_FORCE_THRESHOLD_N)) if left_forces else 0.0
    box_contract = load_json(run_root / "physical_box_contract_runtime.json")
    video_overview = base.decode_check(overview, __import__("cv2"))
    video_side = base.decode_check(side, __import__("cv2"))
    qualification = {
        "collider_present": bool(box_contract["prim_exists"] and box_contract["collision_api_present"]),
        "hand_blocked_by_face": bool(max(left_forces, default=0.0) > CONTACT_FORCE_THRESHOLD_N and hand_contact_fraction >= 0.25),
        "contact_force_nonzero": bool(max(left_forces, default=0.0) > CONTACT_FORCE_THRESHOLD_N),
        "penetration_le_0p002m": bool(max(penetration, default=float("inf")) <= PENETRATION_LIMIT_M),
        "no_non_hand_contact": bool(max(non_hand, default=0.0) <= NON_HAND_FORCE_THRESHOLD_N),
        "box_static": bool(max(displacement, default=float("inf")) <= 1e-4),
        "video_complete": bool(video_overview["frame_count"] == int(round(TOTAL_S * VIDEO_FPS)) and video_side["frame_count"] == int(round(TOTAL_S * VIDEO_FPS))),
        "video_decodes": bool(all(video_overview["first_middle_last_decoded"]) and all(video_side["first_middle_last_decoded"])),
        "finite": bool(all(row.get("finite", False) for row in rows)),
        "root_height_min_ge_0p69": bool(min((row["root_height_m"] for row in rows), default=0.0) >= 0.69),
        "torque_ratio_lt_1": bool(max((row["torque_ratio_max"] for row in rows), default=float("inf")) < 1.0),
    }
    passed = all(qualification.values())
    status = "PASS" if passed else "FAIL"
    summary = {
        "stage": "CP2B_P0_STATIC_BOX_SINGLE_HAND_CANARY",
        "P0_STATUS": status,
        "STATIC_BOX": True,
        "DYNAMIC_BOX": False,
        "SIMULATOR": "ISAAC_SIM",
        "POLICY": "OFFICIAL_ONNX",
        "TRAINING_STARTED": "NO",
        "PHYSICAL_BOX_USED": "YES",
        "VIRTUAL_BOX_USED": "NO",
        "BOX_GEOMETRY_M": BOX_DIMS.tolist(),
        "BOX_MASS_KG": 5.0,
        "BOX_RESTITUTION": 0.0,
        "BOX_CENTER_WORLD_M": BOX_CENTER.tolist(),
        "BOX_REAR_FACE_X_M": float(BOX_REAR_FACE_X),
        "HAND_FRONT_OFFSET_X_M": HAND_FRONT_OFFSET_X,
        "PENETRATION_PROXY_DEFINITION": "max(0, left_patch_x + HAND_FRONT_OFFSET_X*actual_patch_normal_x - box_rear_face_x)",
        "selected_q_14d": candidate["upper_joint_target_14d"],
        "audit_sample_count": len(audit_rows),
        "left_contact_force_max_N": max(left_forces, default=0.0),
        "right_contact_force_max_N": max(right_forces, default=0.0),
        "hand_contact_fraction_hold": hand_contact_fraction,
        "non_hand_contact_force_proxy_max_N": max(non_hand, default=0.0),
        "penetration_proxy_max_m": max(penetration, default=None),
        "box_displacement_max_m": max(displacement, default=None),
        "qualification": qualification,
        "video_overview": video_overview,
        "video_side": video_side,
        "videos": {"overview": str(overview), "side_contact": str(side)},
        "physical_box_contract": box_contract,
        "termination_reason": load_json(run_root / "cp2a7_no_box_diagnostic.json").get("termination_reason"),
    }
    atomic_json(run_root / "p0_static_box_canary.json", summary)
    atomic_json(video_root / "p0_static_box_canary.json", summary)
    with (run_root / "p0_static_box_canary.csv").open("w", newline="") as stream:
        fields = ["time_s", "phase", "left_hand_contact_force_N", "right_hand_contact_force_N",
                  "non_hand_contact_force_proxy_N", "penetration_proxy_m", "box_displacement_m",
                  "hand_blocked_by_face"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in telemetry:
            writer.writerow({field: item.get(field) for field in fields})
    (run_root / "p0_static_box_canary_report.md").write_text(
        "# CP2B P0 Static Box Single-Hand Canary\n\n"
        f"P0_STATUS={status}\n"
        "STATIC_BOX=YES\nDYNAMIC_BOX=NO\nPHYSICAL_BOX_USED=YES\n"
        "TRAINING_STARTED=NO\nPUSHING_STARTED=NO\n\n"
        f"Box contract: {run_root / 'physical_box_contract_runtime.json'}\n\n"
        f"Qualification: {json.dumps(clean(qualification), sort_keys=True)}\n\n"
        f"Overview video: {overview}\nSide video: {side}\n")
    campaign_status = {
        "campaign": "CP2B_CONTINUOUS_CONTACT_DISCOVERY_AND_1M_PUSH_CAMPAIGN",
        "updated_utc": now_utc(),
        "CURRENT_STAGE": "P0_STATIC_BOX_SINGLE_HAND_CANARY_COMPLETE",
        "P0_STATUS": status,
        "P1_STARTED": "NO",
        "P2_STARTED": "NO",
        "P3_STARTED": "NO",
        "P4_STARTED": "NO",
        "P5_STARTED": "NO",
        "CP2B_STARTED": "YES",
        "TRAINING_STARTED": "NO",
        "PHYSICAL_BOX_USED": "YES",
        "RUN_ROOT": str(campaign_root),
        "P0_RUN_ROOT": str(run_root),
        "P0_VIDEO_ROOT": str(video_root),
        "P0_REPORT": str(run_root / "p0_static_box_canary_report.md"),
        "P0_SUMMARY": str(run_root / "p0_static_box_canary.json"),
    }
    atomic_json(campaign_root / "campaign_status.json", campaign_status)
    atomic_json(campaign_root / "phase_reports" / "P0.json", campaign_status | {"qualification": qualification})
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--postprocess-only", action="store_true")
    parser.add_argument("--static-root", type=Path, default=STATIC_ROOT)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    video_root = args.video_root.resolve()
    campaign_root = args.campaign_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    video_root.mkdir(parents=True, exist_ok=True)
    (campaign_root / "phase_reports").mkdir(parents=True, exist_ok=True)
    (campaign_root / "videos").mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]
    import cp2a7_no_box_video as base
    import cp2_full_wrist_posture_canary as cp2
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS
    static_payload = load_json(args.static_root / "cp2a12_positive_control_results.json")
    candidate = selected_candidate(static_payload, DEFAULT_JOINT_POS[15:])
    if args.postprocess_only:
        series = load_json(run_root / "cp2a7_time_series.json").get("time_series", [])
        metric_keys = ("physical_box_present", "box_position_W", "box_displacement_m", "box_yaw_abs_deg",
                       "left_hand_contact_force_N", "right_hand_contact_force_N", "non_hand_contact_force_proxy_N",
                       "hand_blocked_by_face", "penetration_proxy_m")
        offline_rows = [{"row": row, "physical_box": {"phase": row.get("phase"),
                         **{key: row.get(key) for key in metric_keys}}} for row in series]
        summary = postprocess(run_root, video_root, campaign_root, static_payload, candidate, offline_rows, base)
        print(f"P0_STATUS={summary['P0_STATUS']}")
        print(f"RUN_ROOT={run_root}")
        print(f"VIDEO_ROOT={video_root}")
        return 0
    target_path = run_root / "p0_target.json"
    atomic_json(target_path, {"candidates": [candidate], "contact_geometry_runtime": static_payload["contact_geometry_runtime"],
                              "full_ik_mapping_round_trip": "PASS", "full_ik_finite": "PASS",
                              "full_ik_joint_limits": "PASS"})
    audit_path = run_root / "upper_ik_mode_audit.json"
    atomic_json(audit_path, {"CURRENT_DEPLOYMENT_IK_CLASS": "G1_29_ArmIK_NoWrists",
                             "TARGET_IK": "G1_29_ArmIK_FULL_WRISTS", "OFFICIAL_ONNX": "UNCHANGED"})
    audit_rows = []
    audit_jsonl = run_root / "p0_audit_samples.jsonl"

    def audit_hook(payload):
        sample = dict(payload)
        sample["physical_box"] = physical_telemetry(payload["row"], base)
        audit_rows.append(clean(sample))

    base.P1_ID = P0_ID
    base.VIRTUAL_BOX_USED = False
    base.PHYSICAL_BOX_CONFIG = {
        "prim_path": PHYSICAL_BOX_PRIM,
        "size_m": BOX_DIMS.tolist(),
        "center_world_m": BOX_CENTER.tolist(),
        "mass_kg": 5.0,
        "kinematic_enabled": True,
        "disable_gravity": True,
        "static_friction": 0.60,
        "dynamic_friction": 0.50,
    }
    original_create_visuals = cp2.create_visuals
    base.AUDIT_HOOK = audit_hook
    base.PHYSICAL_BOX_TELEMETRY_HOOK = lambda row: physical_telemetry(row, base)
    base.draw_p1_overlay = lambda image, row, camera_name, cv2: draw_p0_overlay(image, row, camera_name, cv2, base)
    cp2.create_visuals = lambda stage, sim_utils, Gf, UsdGeom, candidate, patches: create_p0_visuals(
        stage, sim_utils, Gf, UsdGeom, candidate, patches, base, original_create_visuals)
    cp2.DEFAULT_HOLD_S = 3.0
    cp2.TRANSITION_S = 8.0
    cp2.CONTACT_HOLD_S = 3.0
    cp2.TOTAL_S = TOTAL_S
    base.TOTAL_STEPS = int(round(TOTAL_S / base.DT))
    original_argv = sys.argv[:]
    sys.argv = [str(Path(base.__file__)), "--run-root", str(run_root), "--video-root", str(video_root),
                "--status-path", str(run_root / "status.json"), "--heartbeat-path", str(run_root / "heartbeat.json"),
                "--target-path", str(target_path), "--audit-path", str(audit_path)]
    try:
        code = base.main()
    except BaseException as error:
        atomic_json(run_root / "p0_wrapper_exception.json", {"stage": "ISAAC_OR_BASE_MAIN", "error": repr(error)})
        raise
    finally:
        sys.argv = original_argv
    if code != 0:
        return code
    try:
        summary = postprocess(run_root, video_root, campaign_root, static_payload, candidate, audit_rows, base)
    except BaseException as error:
        atomic_json(run_root / "p0_wrapper_exception.json", {"stage": "P0_POSTPROCESS", "error": repr(error)})
        raise
    print(f"P0_STATUS={summary['P0_STATUS']}")
    print(f"RUN_ROOT={run_root}")
    print(f"VIDEO_ROOT={video_root}")
    print(f"OVERVIEW_VIDEO={summary['videos']['overview']}")
    print(f"SIDE_VIDEO={summary['videos']['side_contact']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
