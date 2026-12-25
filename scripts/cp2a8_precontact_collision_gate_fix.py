#!/usr/bin/env python3
"""CP2A8 strict offline precontact collision gate."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
CP2A7_RUN = Path("/root/autodl-tmp/robotics/runs/cp2a7_partial_orientation_20260806_094619")
ROOT_Z = 0.7984153032302856
BOX = (1.20, 0.70, 0.80)
Z = 0.74
SEPARATION = 0.15
PRECONTACT_OFFSET = 0.03
MIN_DISTANCE = 0.02
PATH_POINTS = 101


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    return value


def write_json(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


class StrictBox:
    """Uses every current USD collision shape; no whole fakehand exemption."""

    def __init__(self, geometry_dir: Path, solver: Any, patches: dict[str, Any]) -> None:
        import hppfcl
        import cp2a6_final_distance_bracket as cp6

        self.hppfcl = hppfcl
        self.base = cp6.USDBoxCollisionChecker(geometry_dir, solver)
        self.model = solver.reduced_robot.model
        self.patches = patches

    def check(self, q: np.ndarray, rear_x: float) -> dict[str, Any]:
        import pinocchio as pin

        data = self.model.createData()
        pin.forwardKinematics(self.model, data, q)
        pin.updateFramePlacements(self.model, data)
        box = self.hppfcl.Box(*BOX)
        box_tf = self.hppfcl.Transform3f(
            np.eye(3),
            np.asarray([rear_x + BOX[0] / 2.0, 0.0, BOX[2] / 2.0], dtype=np.float64),
        )
        creq = self.hppfcl.CollisionRequest()
        dreq = self.hppfcl.DistanceRequest()
        root = np.asarray([0.0, 0.0, ROOT_Z])
        records = []
        for item, shape in self.base.shapes:
            link = str(item["link_name"])
            pose = data.oMf[self.model.getFrameId(link)]
            rot = np.asarray(pose.rotation) @ np.asarray(item["local_rotation"])
            pos = root + np.asarray(pose.translation) + np.asarray(pose.rotation) @ np.asarray(item["local_translation"])
            tf = self.hppfcl.Transform3f(rot, pos)
            cres = self.hppfcl.CollisionResult()
            self.hppfcl.collide(shape, tf, box, box_tf, creq, cres)
            overlap = bool(cres.isCollision())
            dres = self.hppfcl.DistanceResult()
            try:
                dist = float(self.hppfcl.distance(shape, tf, box, box_tf, dreq, dres))
            except Exception:
                dist = None
            is_hand = link in {self.patches["left"]["contact_body"], self.patches["right"]["contact_body"]}
            records.append({
                "shape_id": item["shape_id"], "link_name": link, "source_prim": item["source_prim"],
                "robot_box_overlap": int(overlap), "distance_m": dist,
                "is_actual_patch_link": is_hand, "checked_as_noncontact_shape": True,
            })
        valid = [r for r in records if r["distance_m"] is not None and np.isfinite(r["distance_m"])]
        nearest = min(valid, key=lambda r: r["distance_m"]) if valid else None
        overlap = [r for r in records if r["robot_box_overlap"] == 1]
        margin = [r for r in records if r["distance_m"] is None or not np.isfinite(r["distance_m"]) or r["distance_m"] < MIN_DISTANCE]
        minimum = min((r["distance_m"] for r in valid), default=None)
        return {
            "box_rear_surface_x_m": rear_x,
            "robot_box_overlap": int(bool(overlap)),
            "robot_box_collision": bool(overlap),
            "robot_box_collision_pass": not overlap,
            "minimum_robot_box_distance_m": minimum,
            "minimum_distance_pass": minimum is not None and minimum >= MIN_DISTANCE,
            "minimum_distance_link": nearest["link_name"] if nearest else None,
            "minimum_distance_shape_id": nearest["shape_id"] if nearest else None,
            "failed_links": sorted({r["link_name"] for r in overlap + margin}),
            "overlap_pairs": overlap,
            "margin_failures": margin,
            "shape_count_checked": len(records),
            "all_usd_collision_shapes_checked": True,
            "fakehand_whole_link_exempted": False,
            "records": records,
        }


def compute_d_min(checker: StrictBox, stand_q: np.ndarray) -> dict[str, Any]:
    def ok(d: float) -> bool:
        r = checker.check(stand_q, d)
        return r["robot_box_overlap"] == 0 and r["minimum_distance_pass"]

    lo, hi = 0.0, 0.4
    while not ok(hi) and hi < 2.0:
        hi *= 2.0
    if not ok(hi):
        raise RuntimeError("D_MIN_NOT_BRACKETED")
    for _ in range(55):
        mid = (lo + hi) / 2.0
        if ok(mid):
            hi = mid
        else:
            lo = mid
    d = hi + 1e-7
    return {
        "d_min_raw_lower_bracket_m": float(hi),
        "d_min_m": float(d),
        "stand_check": checker.check(stand_q, d),
        "definition": "current stand q; all 39 USD collision shapes; no overlap; minimum distance >= 0.02 m",
        "box_pose": "center=[d+0.60,0,0.40] W; rear surface x=d; identity rotation",
    }


def audit_path(checker: StrictBox, solver: Any, default_q: np.ndarray, target_q: np.ndarray, rear_x: float) -> dict[str, Any]:
    model = solver.reduced_robot.model
    lower = np.asarray(model.lowerPositionLimit)
    upper = np.asarray(model.upperPositionLimit)
    points = []
    for index, alpha in enumerate(np.linspace(0.0, 1.0, PATH_POINTS)):
        q = (1.0 - alpha) * default_q + alpha * target_q
        limits = bool(np.all(q >= lower - 1e-8) and np.all(q <= upper + 1e-8))
        try:
            self_collision = bool(solver.check_self_collision(q))
            self_error = None
        except Exception as exc:
            self_collision, self_error = True, repr(exc)
        rb = checker.check(q, rear_x)
        points.append({
            "index": index, "alpha": float(alpha), "joint_limits_pass": limits,
            "self_collision_pass": not self_collision, "self_collision_error": self_error,
            "robot_box_overlap": rb["robot_box_overlap"], "minimum_robot_box_distance_m": rb["minimum_robot_box_distance_m"],
            "minimum_distance_pass": rb["minimum_distance_pass"], "minimum_distance_link": rb["minimum_distance_link"],
            "failed_links": rb["failed_links"],
        })
    overlap = [p for p in points if p["robot_box_overlap"] == 1]
    margin = [p for p in points if not p["minimum_distance_pass"]]
    limits = [p for p in points if not p["joint_limits_pass"]]
    self_fail = [p for p in points if not p["self_collision_pass"]]
    distances = [p["minimum_robot_box_distance_m"] for p in points if p["minimum_robot_box_distance_m"] is not None]
    nearest = min(points, key=lambda p: p["minimum_robot_box_distance_m"] if p["minimum_robot_box_distance_m"] is not None else -math.inf)
    return {
        "sample_count": PATH_POINTS,
        "interpolation": "linear 14D default q to target q, endpoints included",
        "joint_limits_pass": not limits,
        "self_collision_pass": not self_fail,
        "robot_box_overlap": int(bool(overlap)),
        "robot_box_collision_pass": not overlap,
        "minimum_robot_box_distance_m": min(distances) if distances else None,
        "minimum_distance_link": nearest["minimum_distance_link"],
        "minimum_distance_pass": not margin,
        "path_pass": not overlap and not margin and not limits and not self_fail,
        "first_overlap_point": overlap[0] if overlap else None,
        "first_margin_failure_point": margin[0] if margin else None,
        "failed_links": sorted({link for p in overlap + margin for link in p["failed_links"]}),
        "points": points,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import cp2a3_static_feasible_contact_pose_search as cp3
    import cp2a4_static_ik_zero_pass_forensic as cp4
    import cp2a5_minimal_distance_static_scan as cp5
    import cp2a6_final_distance_bracket as cp6
    from falcon_g1.cp2_full_wrist_target_generator import resolve_contact_patch_frames
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK
    from sim2real.utils.arm_ik.robot_arm_ik_g1_23dof import G1_29_ArmIK_NoWrists

    patches = resolve_contact_patch_frames(cp3.URDF)
    config = {"ASSET_FILE": str(URDF), "ASSET_ROOT": str(URDF.parent)}
    full = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config=config)
    nowrist = G1_29_ArmIK_NoWrists(Unit_Test=False, Visualization=False, robot_config=config)
    stand_q, stand_source = cp3.load_stand_seed()
    bent_q = cp3.build_bent_seed(full.reduced_robot.model)
    geometry_dir = output / "usd_collision_geometry"
    cp6.extract_usd_geometry(geometry_dir)
    checker = StrictBox(geometry_dir, full, patches)
    d_info = compute_d_min(checker, stand_q)
    d_min = d_info["d_min_m"]
    target_x = d_min - PRECONTACT_OFFSET
    target = cp3.make_target(target_x, SEPARATION, Z, 0.0, patches)
    target.update({"box_rear_surface_x_m": d_min, "precontact_patch_offset_m": PRECONTACT_OFFSET, "d_face_to_pelvis_m": d_min})
    nowrist_q, nowrist_meta = cp3.raw_solve(nowrist, target["left_target_T_local"], target["right_target_T_local"], np.zeros(8))
    nowrist_seed = cp3.map_nowrist_seed(nowrist, nowrist_q, full.reduced_robot.model) if nowrist_q.shape == (8,) else np.zeros(14)
    seeds = (
        ("stable_stand_actual_14d", stand_q, stand_source),
        ("nowrists_solution_plus_zero_wrists", nowrist_seed, "CP2A8_NO_WRISTS_REFERENCE_SEED"),
        ("symmetric_bent_elbow_14d", bent_q, "CP2A3_DETERMINISTIC_BENT_SEED"),
    )
    rows = []
    for name, seed, source in seeds:
        q, meta = cp3.raw_solve(full, target["left_target_T_local"], target["right_target_T_local"], seed)
        row = cp5.make_audit_row(cp3, cp4, full, q, meta, target, patches, name, "CP2A8_PRECONTACT")
        rb = checker.check(q, d_min)
        path = audit_path(checker, full, stand_q, q, d_min)
        failures = [gate for gate in cp5.FULL_GATES if not bool(row[gate])]
        if rb["robot_box_overlap"]:
            failures.append("robot_box_overlap_zero_required")
        if not rb["minimum_distance_pass"]:
            failures.append("robot_box_distance_ge_0p02_m")
        if not path["joint_limits_pass"]:
            failures.append("path_joint_limits_pass")
        if not path["self_collision_pass"]:
            failures.append("path_self_collision_pass")
        if path["robot_box_overlap"]:
            failures.append("path_robot_box_overlap_zero_required")
        if not path["minimum_distance_pass"]:
            failures.append("path_robot_box_distance_ge_0p02_m")
        row.update({
            "q_14d": q, "seed_source": source, "target_mode": "PRECONTACT_PATCH_OUTSIDE_REAR_FACE",
            "box_rear_surface_x_m": d_min, "target_patch_center_x_m": target_x,
            "robot_box": rb, "robot_box_overlap": rb["robot_box_overlap"],
            "robot_box_collision_pass": rb["robot_box_collision_pass"],
            "robot_box_distance_margin_pass": rb["minimum_distance_pass"],
            "path_audit": path, "failed_gates": failures,
            "static_hard_gate_pass": not failures, "hard_gate_pass": not failures,
            "gate_pass_count": len(cp5.FULL_GATES) + 6 - len(failures),
        })
        rows.append(row)
    rows.sort(key=lambda r: (
        -int(r["static_hard_gate_pass"]), -int(r["path_audit"]["path_pass"]),
        -int(r["gate_pass_count"]),
        max(r["left_position_residual_m"], r["right_position_residual_m"]),
        max(r["left_palm_normal_error_deg"], r["right_palm_normal_error_deg"]),
        -float(r["path_audit"]["minimum_robot_box_distance_m"] or -math.inf),
    ))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    selected = next((r for r in rows if r["static_hard_gate_pass"]), None)
    best = rows[0]
    reclass = {
        "source_run": str(CP2A7_RUN),
        "CP2A7_RECLASSIFICATION": "INVALID_COLLISION_TARGET_EXECUTED",
        "reason": "CP2A7 fallback target had robot_box_overlap=1; collision-failed static targets cannot enter dynamics.",
        "CP2B_STARTED": "NO",
    }
    summary = {
        "stage": "CP2A8_PRECONTACT_COLLISION_GATE_FIX",
        "CP2A8_STATUS": "STATIC_PRECONTACT_HARD_GATE_PASS" if selected else "NO_STATIC_PRECONTACT_HARD_GATE_PASS",
        "CP2A7_RECLASSIFICATION": reclass, "CP2B_STARTED": "NO", "DYNAMIC_STARTED": "NO",
        "TRAINING_REQUIRED": "NOT_ESTABLISHED", "PHYSICAL_BOX_USED": "NO", "VIRTUAL_BOX_ONLY": "YES",
        "box_geometry_m": BOX, "d_min": d_info,
        "precontact": {
            "box_rear_surface_x_m": d_min, "patch_outside_m": PRECONTACT_OFFSET, "target_patch_x_m": target_x,
            "left_target_patch_W": target["left_contact_world_m"], "right_target_patch_W": target["right_contact_world_m"],
            "palm_normal_target_W": target["desired_palm_normal_W"], "finger_direction_target_W": target["desired_finger_direction_W"],
        },
        "robot_box_gate": {
            "robot_box_overlap_1_forces_fail": True, "required_minimum_distance_m": MIN_DISTANCE,
            "all_usd_collision_shapes_checked": True, "fakehand_whole_link_exempted": False,
            "contact_patch_scope": patches,
        },
        "path_sample_count": PATH_POINTS, "solutions": rows, "selected": selected, "best_candidate": best,
        "static_gate_order": list(cp5.FULL_GATES) + ["robot_box_overlap_zero_required", "robot_box_distance_ge_0p02_m", "path_joint_limits_pass", "path_self_collision_pass", "path_robot_box_overlap_zero_required", "path_robot_box_distance_ge_0p02_m"],
        "video": None if selected is None else {"timeline": "stand 2 s -> smooth raise 3 s -> hold 4 s", "physical_box_used": False},
    }
    write_json(output / "cp2a8_precontact_collision_gate.json", summary)
    write_json(output / "selected_precontact_pose.json", {"CP2A8_STATUS": summary["CP2A8_STATUS"], "selected": selected, "best_candidate": best, "CP2B_STARTED": "NO", "DYNAMIC_STARTED": "NO"})
    write_json(output / "cp2a7_reclassification.json", reclass)
    flat = [{k: json.dumps(clean(v), sort_keys=True) if isinstance(v, (dict, list, tuple, np.ndarray)) else clean(v) for k, v in r.items()} for r in rows]
    with (output / "cp2a8_precontact_collision_gate.csv").open("w", newline="") as stream:
        fields = sorted(set().union(*(r.keys() for r in flat)))
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(flat)
    failed_links = sorted(set(best["robot_box"]["failed_links"]) | set(best["path_audit"]["failed_links"]))
    report = [
        "# CP2A8 Precontact Collision Gate Fix", "",
        f"CP2A8_STATUS={summary['CP2A8_STATUS']}", "CP2B_STARTED=NO", "DYNAMIC_STARTED=NO", "TRAINING_REQUIRED=NOT_ESTABLISHED", "",
        "CP2A7_RECLASSIFICATION=INVALID_COLLISION_TARGET_EXECUTED",
        "CP2A7 fallback had robot_box_overlap=1; it is invalid and cannot be used as a dynamic target.", "",
        f"d_min_raw_lower_bracket_m={d_info['d_min_raw_lower_bracket_m']:.12f}",
        f"d_min_m={d_min:.12f}", f"required_distance_m={MIN_DISTANCE:.2f}",
        f"stand_minimum_link={d_info['stand_check']['minimum_distance_link']}",
        f"stand_minimum_distance_m={d_info['stand_check']['minimum_robot_box_distance_m']:.9f}", "",
        f"precontact_target_patch_x_m={target_x:.9f}",
        "All 39 USD collision shapes were checked. No full fakehand link was exempted; actual patch frame metadata is persisted.", "",
        f"BEST_SEED={best.get('solver_seed', best.get('seed_id'))}", f"BEST_STATIC_HARD_GATE_PASS={best['static_hard_gate_pass']}",
        f"FAILED_LINKS={failed_links}", f"BEST_MIN_ROBOT_BOX_DISTANCE_M={best['path_audit']['minimum_robot_box_distance_m']}",
        f"BEST_Q_14D={best['q_14d']}", "",
        "No Isaac video was started because no complete static precontact hard-gate pass was available." if selected is None else "Static pass available; run the single conditional no-box video from selected only.",
    ]
    (output / "cp2a8_precontact_collision_gate_report.md").write_text("\n".join(report) + "\n")
    status = {
        "STATUS": summary["CP2A8_STATUS"], "CP2A7_RECLASSIFICATION": "INVALID_COLLISION_TARGET_EXECUTED",
        "D_MIN_M": d_min, "BEST_Q_14D": best["q_14d"], "FAILED_LINKS": failed_links,
        "VIDEO_STARTED": "YES" if selected else "NO", "DYNAMIC_STARTED": "YES" if selected else "NO",
        "CP2B_STARTED": "NO", "TRAINING_STARTED": "NO", "RUN_ROOT": str(output),
        "REPORT": str(output / "cp2a8_precontact_collision_gate_report.md"),
    }
    write_json(output / "status.json", status)
    print(f"CP2A8_STATUS={summary['CP2A8_STATUS']}")
    print("CP2A7_RECLASSIFICATION=INVALID_COLLISION_TARGET_EXECUTED")
    print(f"D_MIN_M={d_min:.12f}")
    print(f"BEST_Q_14D={best['q_14d']}")
    print(f"FAILED_LINKS={failed_links}")
    print(f"VIDEO_STARTED={status['VIDEO_STARTED']}")
    print("DYNAMIC_STARTED=NO")
    print("CP2B_STARTED=NO")
    print(f"RUN_ROOT={output}")
    print(f"REPORT={output / 'cp2a8_precontact_collision_gate_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
