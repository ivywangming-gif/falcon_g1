#!/usr/bin/env python3
"""Offline semantic full-palm orientation control for the calibrated G1 hands.

This stage uses the persisted USD collision meshes only for frame semantics and
the pinned official full-wrist IK for a position-free orientation task.  It
does not create a box, start policy control, or perform dynamic contact.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
CALIBRATION_RUN = Path("/root/autodl-tmp/robotics/runs/cp2b_physical_palm_frame_calibration_20260807_040343")
FRAME_JSON = CALIBRATION_RUN / "physical_palm_frame.json"
POSITIVE_Q = Path("/root/autodl-tmp/robotics/runs/cp2a12_forward_palm_positive_control_recheck_20260807_004000/selected_positive_control_q.json")
STAND_CSV = Path("/root/autodl-tmp/robotics/runs/falcon_proven_cp1_stand_canary_20260805_085255/stand_upper_target_actual.csv")
POSITIVE_RESULTS = Path("/root/autodl-tmp/robotics/runs/cp2a12_forward_palm_positive_control_recheck_20260807_004000/cp2a12_positive_control_results.json")
GEOMETRY_DIR = Path("/root/autodl-tmp/robotics/runs/cp2a8_precontact_collision_gate_20260806_120436/usd_collision_geometry")
UPPER_DOF_ORDER = (
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
DESIRED_NORMAL_W = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
DESIRED_DISTAL_W = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
PALM_GATE_DEG = 3.0
DISTAL_GATE_DEG = 5.0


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


def normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-12 or not np.isfinite(norm):
        raise ValueError("NONFINITE_OR_ZERO_AXIS")
    return vector / norm


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(normalize(first), normalize(second)), -1.0, 1.0))))


def load_calibrated_meshes():
    sys.path.insert(0, str(REPO / "scripts"))
    import cp2b_physical_palm_frame_calibration as calibration

    metadata, meshes = calibration.load_meshes()
    palms = {side: calibration.identify_palm(meshes[f"{side}_rubber_hand"]) for side in ("left", "right")}
    return calibration, metadata, meshes, palms


def semantic_face_audit(meshes: dict, palms: dict) -> dict:
    """Use broad planar area and outward separation to sign palm versus dorsal."""
    import cp2b_physical_palm_frame_calibration as calibration

    results = {}
    for side in ("left", "right"):
        mesh = meshes[f"{side}_rubber_hand"]
        palm = palms[side]
        _, area, normals, centroids = calibration.orient_faces(mesh["points"], mesh["triangles"])
        axis_name, palm_sign = palm["surface_axis"]
        axis = "xyz".index(axis_name)
        cosine = math.cos(math.radians(20.0))
        palm_select = (normals[:, axis] * float(palm_sign) >= cosine) & (area > 1e-12)
        dorsal_select = (normals[:, axis] * -float(palm_sign) >= cosine) & (area > 1e-12)
        palm_area = float(area[palm_select].sum())
        dorsal_area = float(area[dorsal_select].sum())
        palm_center = np.average(centroids[palm_select], axis=0, weights=area[palm_select])
        dorsal_center = np.average(centroids[dorsal_select], axis=0, weights=area[dorsal_select])
        mesh_center = 0.5 * (mesh["points"].min(axis=0) + mesh["points"].max(axis=0))
        n_palm = normalize(palm["n_palm_local"])
        outward_delta = float(np.dot(n_palm, palm_center - mesh_center))
        face_separation = float(np.dot(n_palm, palm_center - dorsal_center))
        # A palmar face is the broad planar side of this fakehand mesh; the
        # opposite face cluster is the dorsal/back side.
        results[side] = {
            "PALMAR_FACE": {
                "axis": axis_name,
                "sign": float(palm_sign),
                "normal_local": n_palm,
                "center_local": palm_center,
                "area_m2": palm_area,
                "triangle_count": int(palm_select.sum()),
            },
            "DORSAL_FACE": {
                "axis": axis_name,
                "sign": float(-palm_sign),
                "normal_local": -n_palm,
                "center_local": dorsal_center,
                "area_m2": dorsal_area,
                "triangle_count": int(dorsal_select.sum()),
            },
            "palm_to_dorsal_separation_m": face_separation,
            "palm_center_outward_signed_distance_m": outward_delta,
            "palmar_area_over_dorsal_area": palm_area / max(dorsal_area, 1e-12),
            "normal_points_from_palmar_interior_to_exterior": outward_delta > 0.0 and face_separation > 0.0,
            "semantic_sign_confirmed": palm_area > dorsal_area and outward_delta > 0.0 and face_separation > 0.0,
        }
    results["both_semantic_signs_confirmed"] = all(item["semantic_sign_confirmed"] for item in results.values())
    results["semantic_rule"] = "PALMAR_FACE=larger broad planar side; DORSAL_FACE=opposite side; normal points outward from mesh center"
    return results


def load_seeds(cp3, cp12, full_solver):
    stable, stable_source = cp3.load_stand_seed()
    old = np.asarray(json.loads(POSITIVE_Q.read_text())["D_selected"]["q_14d"], dtype=np.float64)
    bent = cp3.build_bent_seed(full_solver.reduced_robot.model)
    symmetry = np.asarray([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    return [
        ("stable_stand_actual_14d", stable, stable_source),
        ("prior_comfortable_positive_control_q", old, str(POSITIVE_Q)),
        ("symmetric_bent_elbow_14d", bent, "cp2a3.build_bent_seed"),
    ], symmetry


class SemanticOrientationIK:
    """Full 14-DoF position-free IK with both physical axes as hard tasks."""

    def __init__(self, full_solver, patches, desired_rotation_B, symmetry_signs):
        import casadi
        from pinocchio import casadi as cpin

        self.model = full_solver.reduced_robot.model
        self.cmodel = cpin.Model(self.model)
        self.cdata = self.cmodel.createData()
        self.cq = casadi.SX.sym("cp2b_full_palm_semantic_q", self.model.nq, 1)
        cpin.framesForwardKinematics(self.cmodel, self.cdata, self.cq)
        self.frames = {
            "left": self.cdata.oMf[self.cmodel.getFrameId("L_ee")],
            "right": self.cdata.oMf[self.cmodel.getFrameId("R_ee")],
        }
        self.fk = casadi.Function(
            "cp2b_full_palm_semantic_fk", [self.cq],
            [self.frames["left"].translation, self.frames["left"].rotation,
             self.frames["right"].translation, self.frames["right"].rotation],
        )
        self.opti = casadi.Opti()
        self.q = self.opti.variable(self.model.nq)
        self.q_seed = self.opti.parameter(self.model.nq)
        self.q_last = self.opti.parameter(self.model.nq)
        fk = self.fk(self.q)
        for index, side in enumerate(("left", "right")):
            ee_rotation = fk[1 if side == "left" else 3]
            patch_rotation = casadi.DM(np.asarray(patches[side]["patch_rotation_from_link"], dtype=np.float64))
            actual = ee_rotation @ patch_rotation
            target = np.asarray(desired_rotation_B, dtype=np.float64)
            # Both semantic directions are hard; the lateral axis follows from
            # the right-handed frame and is therefore fixed as well.
            for row in range(3):
                self.opti.subject_to(actual[row, 0] - float(target[row, 0]) == 0.0)
                self.opti.subject_to(actual[row, 2] - float(target[row, 2]) == 0.0)
        self.opti.subject_to(self.opti.bounded(self.model.lowerPositionLimit, self.q, self.model.upperPositionLimit))
        signs = casadi.DM(np.diag(np.asarray(symmetry_signs, dtype=np.float64)))
        delta = self.q - self.q_seed
        symmetric_delta = (self.q[:7] - self.q_seed[:7]) - signs @ (self.q[7:] - self.q_seed[7:])
        self.opti.minimize(casadi.sumsqr(delta) + 0.75 * casadi.sumsqr(symmetric_delta) + 0.05 * casadi.sumsqr(self.q - self.q_last))
        self.opti.solver("ipopt", {"ipopt": {"print_level": 0, "max_iter": 180, "tol": 1e-9}, "print_time": False, "calc_lam_p": False})

    def solve(self, seed):
        self.opti.set_initial(self.q, seed)
        self.opti.set_value(self.q_seed, seed)
        self.opti.set_value(self.q_last, seed)
        try:
            self.opti.solve()
            stats = self.opti.stats()
            return np.asarray(self.opti.value(self.q), dtype=np.float64).reshape(-1), {
                "success": bool(stats.get("success", False)),
                "return_status": str(stats.get("return_status", "UNKNOWN")),
                "solver_mode": "FULL_WRIST_SEMANTIC_NORMAL_AND_DISTAL_HARD_POSITION_FREE",
            }
        except Exception as error:
            return np.asarray(seed, dtype=np.float64), {
                "success": False,
                "return_status": f"EXCEPTION:{error!r}",
                "solver_mode": "FULL_WRIST_SEMANTIC_NORMAL_AND_DISTAL_HARD_POSITION_FREE",
            }


def collision_pairs(full_solver, q: np.ndarray) -> list[dict]:
    import pinocchio as pin

    pin.computeCollisions(full_solver.reduced_robot.model, full_solver.data, full_solver.geom_model, full_solver.geom_data, q, False)
    pairs = []
    for index, pair in enumerate(full_solver.geom_model.collisionPairs):
        result = full_solver.geom_data.collisionResults[index]
        if not result.isCollision():
            continue
        first = full_solver.geom_model.geometryObjects[pair.first]
        second = full_solver.geom_model.geometryObjects[pair.second]
        pairs.append({
            "pair_index": int(index),
            "first_geometry": first.name,
            "second_geometry": second.name,
            "first_link": full_solver.reduced_robot.model.names[first.parentJoint],
            "second_link": full_solver.reduced_robot.model.names[second.parentJoint],
        })
    return pairs


def evaluate_solution(full_solver, q, patches, settled, target_B, solver_meta, seed_name, seed_source):
    import pinocchio as pin
    model = full_solver.reduced_robot.model
    data = model.createData()
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    result = {}
    for side in ("left", "right"):
        ee = data.oMf[model.getFrameId("L_ee" if side == "left" else "R_ee")]
        patch_R_B = ee.rotation @ np.asarray(patches[side]["patch_rotation_from_link"], dtype=np.float64)
        n_W = settled["rotation_W"] @ patch_R_B[:, 0]
        d_W = settled["rotation_W"] @ patch_R_B[:, 2]
        result[side] = {
            "patch_position_B": ee.translation + ee.rotation @ (np.asarray(patches[side]["p_palm_local"]) - np.asarray({"left": [0.15, -0.075, 0.0], "right": [0.15, 0.075, 0.0]}[side])),
            "patch_position_W": settled["position_W"] + settled["rotation_W"] @ (ee.translation + ee.rotation @ (np.asarray(patches[side]["p_palm_local"]) - np.asarray({"left": [0.15, -0.075, 0.0], "right": [0.15, 0.075, 0.0]}[side]))),
            "palm_normal_W": n_W,
            "distal_direction_W": d_W,
            "palm_normal_error_deg": angle_deg(n_W, DESIRED_NORMAL_W),
            "distal_direction_error_deg": angle_deg(d_W, DESIRED_DISTAL_W),
            "target_normal_B": target_B[:, 0],
            "target_distal_B": target_B[:, 2],
            "actual_patch_rotation_B": patch_R_B,
        }
    finite = bool(q.shape == (14,) and np.isfinite(q).all())
    margins = {
        "joint_limit_margin": float(np.min(np.minimum(q - model.lowerPositionLimit, model.upperPositionLimit - q))) if finite else -math.inf,
        "joint_limit_margin_min_rad": float(np.min(np.minimum(q - model.lowerPositionLimit, model.upperPositionLimit - q))) if finite else -math.inf,
        "joint_limits_pass": bool(finite and np.all(q >= model.lowerPositionLimit) and np.all(q <= model.upperPositionLimit)),
    }
    pairs = collision_pairs(full_solver, q) if finite else []
    self_collision = bool(pairs)
    mirror_error = float(np.linalg.norm(q[:7] - np.asarray(seed_source["symmetry_signs"]) * q[7:])) if finite else math.inf
    max_palm = max(result[side]["palm_normal_error_deg"] for side in ("left", "right"))
    max_distal = max(result[side]["distal_direction_error_deg"] for side in ("left", "right"))
    reasons = []
    if not solver_meta.get("success", False): reasons.append("SOLVER_NOT_SUCCESSFUL")
    if not finite: reasons.append("NONFINITE_OR_WRONG_DIMENSION")
    if not margins["joint_limits_pass"]: reasons.append("JOINT_LIMITS")
    if self_collision: reasons.append("SELF_COLLISION")
    if max_palm > PALM_GATE_DEG: reasons.append("PALM_NORMAL_ERROR")
    if max_distal > DISTAL_GATE_DEG: reasons.append("DISTAL_DIRECTION_ERROR")
    return {
        "seed_name": seed_name,
        "seed_source": seed_source["source"],
        "q_14d": q,
        "solver": solver_meta,
        "finite": finite,
        **margins,
        "self_collision": self_collision,
        "self_collision_pairs": pairs,
        "palm_normal_max_error_deg": max_palm,
        "distal_direction_max_error_deg": max_distal,
        "mirror_q_error_l2": mirror_error,
        "fk": result,
        "static_hard_gate_pass": not reasons,
        "hard_gate_reasons": reasons,
    }


def run_static(run_root: Path):
    sys.path.insert(0, str(FALCON))
    sys.path.insert(0, str(REPO / "src"))
    import cp2a3_static_feasible_contact_pose_search as cp3
    import cp2a12_forward_palm_positive_control as cp12
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK

    calibration, metadata, meshes, palms = load_calibrated_meshes()
    semantic = semantic_face_audit(meshes, palms)
    mirror = calibration.mirror_check(palms["left"], palms["right"])
    physical_frames = {side: calibration.strip_geometry(palms[side]) for side in ("left", "right")}
    settled = json.loads(POSITIVE_RESULTS.read_text())
    T_WB = np.asarray(settled["settled_pelvis_T_WB"], dtype=np.float64)
    pose = {"position_W": T_WB[:3, 3], "rotation_W": T_WB[:3, :3], "T_WB": T_WB}
    target_R_W = np.column_stack((DESIRED_NORMAL_W, np.cross(DESIRED_DISTAL_W, DESIRED_NORMAL_W), DESIRED_DISTAL_W))
    target_R_B = pose["rotation_W"].T @ target_R_W
    config = {"ASSET_FILE": str(URDF), "ASSET_ROOT": str(URDF.parent)}
    full_solver = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config=config)
    seeds, symmetry = load_seeds(cp3, cp12, full_solver)
    seed_infos = [{"name": name, "source": source, "values": q} for name, q, source in seeds]
    solver = SemanticOrientationIK(full_solver, {side: {"patch_rotation_from_link": palms[side]["frame_from_link"], "p_palm_local": palms[side]["p_palm_local"]} for side in ("left", "right")}, target_R_B, symmetry)
    rows = []
    symmetry_info = {"symmetry_signs": symmetry, "seed_definitions": seed_infos}
    for name, seed, source in seeds:
        seed_source = {"source": source, "symmetry_signs": symmetry}
        q, meta = solver.solve(np.asarray(seed, dtype=np.float64))
        rows.append(evaluate_solution(full_solver, q, {side: {"patch_rotation_from_link": palms[side]["frame_from_link"], "p_palm_local": palms[side]["p_palm_local"]} for side in ("left", "right")}, pose, target_R_B, meta, name, seed_source))
    passing = sorted((row for row in rows if row["static_hard_gate_pass"]), key=lambda row: (-row["joint_limit_margin"], row["palm_normal_max_error_deg"], row["distal_direction_max_error_deg"], row["mirror_q_error_l2"]))
    selected = passing[0] if passing else min(rows, key=lambda row: (row["palm_normal_max_error_deg"] + row["distal_direction_max_error_deg"], row["mirror_q_error_l2"]))
    status = "PASS" if passing else "NO_FEASIBLE_SEMANTIC_FULL_PALM_POSE"
    payload = {
        "stage": "CP2B_FULL_PALM_SEMANTIC_POSE_CONTROL",
        "status": status,
        "contact_point_search_started": False,
        "dynamic_contact_started": False,
        "training_started": False,
        "physical_box_used": False,
        "official_full_wrist_ik": "G1_29_ArmIK",
        "full_ik_output_dim": 14,
        "position_task": "FREE",
        "semantic_targets": {"palm_normal_W": DESIRED_NORMAL_W, "distal_direction_W": DESIRED_DISTAL_W, "target_rotation_W": target_R_W, "target_rotation_B": target_R_B},
        "calibrated_frame_source": str(FRAME_JSON),
        "geometry_source": str(GEOMETRY_DIR),
        "metadata_shape_count": metadata["shape_count"],
        "palm_semantic_audit": semantic,
        "mirror_check": mirror,
        "settled_pelvis_T_WB": T_WB,
        "symmetry": symmetry_info,
        "hard_gates": {"palm_normal_error_deg_max": PALM_GATE_DEG, "distal_direction_error_deg_max": DISTAL_GATE_DEG, "joint_limits": True, "self_collision": True},
        "solver_seed_count": 3,
        "rows": rows,
        "selected": selected,
        "pass_count": len(passing),
        "video": None,
    }
    atomic_json(run_root / "cp2b_full_palm_semantic_pose_control.json", payload)
    with (run_root / "cp2b_full_palm_semantic_pose_control.csv").open("w", newline="") as stream:
        fields = ["seed_name", "static_hard_gate_pass", "palm_normal_max_error_deg", "distal_direction_max_error_deg", "joint_limit_margin", "joint_limits_pass", "self_collision", "mirror_q_error_l2", "hard_gate_reasons"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for row in rows: writer.writerow({field: row.get(field) for field in fields})
    report = [
        "# CP2B Full Palm Semantic Pose Control", "", f"Status: `{status}`", "", 
        "No contact-point search, dynamic contact, physical box, or training was started.", "",
        "## Semantic frame", "", 
        "PALMAR_FACE is the largest broad planar side in each actual rubber-hand collision mesh; DORSAL_FACE is the opposite side cluster. The calibrated normal is required to point from the mesh interior through PALMAR_FACE to the exterior.", "",
        f"Semantic signs confirmed: `{semantic['both_semantic_signs_confirmed']}`", "",
        "## Static result", "",
        f"Hard-gate pass count: `{len(passing)}` / 3.", "",
        "No static pass exists." if not passing else "A static pass exists; video was generated separately.", "",
        "Failure rows:", "",
    ]
    for row in rows:
        report.append(f"- `{row['seed_name']}`: palm={row['palm_normal_max_error_deg']:.4f} deg, distal={row['distal_direction_max_error_deg']:.4f} deg, self_collision={row['self_collision']}, reasons={row['hard_gate_reasons']}")
        for pair in row["self_collision_pairs"]:
            report.append(f"  - collision: `{pair['first_link']}` / `{pair['second_link']}` ({pair['first_geometry']} / {pair['second_geometry']})")
    report.extend(["", "## Artifacts", "", f"- Frame JSON: `{FRAME_JSON}`", f"- Static JSON: `{run_root / 'cp2b_full_palm_semantic_pose_control.json'}`", f"- CSV: `{run_root / 'cp2b_full_palm_semantic_pose_control.csv'}`"])
    (run_root / "cp2b_full_palm_semantic_pose_control_report.md").write_text("\n".join(report) + "\n")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=None)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_root = (args.run_root or (REPO.parent / "runs" / f"cp2b_full_palm_semantic_pose_control_{stamp}")).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    payload = run_static(run_root)
    print(f"CP2B_FULL_PALM_SEMANTIC_POSE_CONTROL={payload['status']}\nRUN_ROOT={run_root}\nDYNAMIC_CONTACT_STARTED=NO\nTRAINING_REQUIRED=NOT_ESTABLISHED\nPHYSICAL_BOX_USED=NO", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
