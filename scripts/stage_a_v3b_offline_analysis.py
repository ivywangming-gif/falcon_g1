#!/usr/bin/env python3
"""Offline evidence report for the V3B native-dynamics calibration attempt.

This script deliberately distinguishes three data sources:

* the saved PhysX ``RigidContactView`` buffers;
* the ordinary IsaacLab foot ``ContactSensor.net_forces_w`` fallback; and
* a Pinocchio reconstruction that distributes the fallback force over the
  URDF ankle collision spheres.

The last item is diagnostic only.  It is never promoted to a calibrated
contact-wrench source when the filtered PhysX patch data are empty.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
DEFAULT_INPUT = RUNS / "stage_a_v3b_sim_native_dynamics_fast_policy_prep_20260810_152500"
POSTURE = RUNS / "stage_a0_final_pushing_posture_selection_20260809_063251/stage_a0_final_pushing_posture_selection.json"
STATIC_JSON = RUNS / "stage_a_v3_physics_and_base_policy_diagnosis_final_20260810_140500/tables/static_dynamics.json"
REWARD_JSON = RUNS / "stage_a_v3_physics_and_base_policy_diagnosis_final_20260810_140500/tables/reward_forensic.json"
OLD_DYNAMIC_JSON = RUNS / "stage_a_v3_physics_and_base_policy_diagnosis_final_20260810_140500/tables/dynamic_feasibility.json"
ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def parse_vector(value: str, width: int | None = None) -> np.ndarray:
    parsed = ast.literal_eval(value)
    array = np.asarray(parsed, dtype=np.float64)
    if width is not None and array.size != width:
        raise ValueError(f"vector width mismatch: expected {width}, got {array.size}")
    return array.reshape(-1)


def quat_wxyz_to_rotation(quat: np.ndarray) -> np.ndarray:
    """IsaacLab stores wxyz; Pinocchio expects a rotation matrix here."""
    w, x, y, z = np.asarray(quat, dtype=np.float64)
    norm = max(float(w * w + x * x + y * y + z * z), 1.0e-12)
    scale = 2.0 / norm
    return np.asarray(
        (
            (1.0 - scale * (y * y + z * z), scale * (x * y - z * w), scale * (x * z + y * w)),
            (scale * (x * y + z * w), 1.0 - scale * (x * x + z * z), scale * (y * z - x * w)),
            (scale * (x * z - y * w), scale * (y * z + x * w), 1.0 - scale * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def load_static_force_summary(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    cases = []
    # The accepted report has used both names across V3 revisions.  Search
    # recursively so this report remains tied to the actual saved result.
    def visit(value: Any) -> None:
        if isinstance(value, dict):
            if "symmetric_minus_x_reaction_per_hand_N" in value and "feasible" in value:
                cases.append({
                    "force_N_per_hand": float(value["symmetric_minus_x_reaction_per_hand_N"]),
                    "feasible": bool(value["feasible"]),
                    "solver_status": value.get("solver_status"),
                })
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
    visit(payload)
    unique = {}
    for case in cases:
        unique[case["force_N_per_hand"]] = case
    ordered = [unique[key] for key in sorted(unique)]
    passed = [case["force_N_per_hand"] for case in ordered if case["feasible"]]
    failed = [case["force_N_per_hand"] for case in ordered if not case["feasible"]]
    return {
        "source": str(path),
        "source_sha256": sha256(path),
        "sampled_cases": ordered,
        "corrected_conclusion": (
            "10N <= symmetric static capacity < 20N/hand under current QP assumptions"
            if 10.0 in passed and 20.0 in failed
            else "Discrete sweep does not bracket the requested interval"
        ),
        "stage_a_blocker": False,
        "note": "No bisection was performed; this is not a maximum-capacity claim.",
    }


def summarize_reward_forensic(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    configuration = payload.get("configuration", {})
    counter = payload.get(
        "telemetry_counterfactuals",
        payload.get("counterfactual_walk_summary", payload.get("counterfactual", {})),
    )
    # Preserve the exact old report when available, while avoiding assumptions
    # about a historical key name.
    return {
        "source": str(path),
        "source_sha256": sha256(path),
        "classification": payload.get("V2_POLICY_OBJECTIVE_BUG", "YES"),
        "old_objective": {
            "lower_scale": configuration.get("lower_action_rate_scale", -0.1),
            "upper_scale": configuration.get("upper_action_rate_scale", -0.1),
            "penalty_curriculum": configuration.get("FALCON_penalty_curriculum"),
            "termination_scale": configuration.get("termination_scale", -250.0),
            "semantic": "combined frozen-FALCON action rate",
        },
        "counterfactual_saved_summary": counter,
        "note": "Historical V2 telemetry; no replay is performed in V3B.",
    }


def q0_reconstruction(input_root: Path, output_root: Path) -> dict[str, Any]:
    # Importing the existing calibrated G1 helper keeps the exact URDF,
    # official joint order, effort limits, and Pinocchio mapping in one place.
    sys.path.insert(0, str(REPO / "scripts"))
    from stage_a_v3_physics_base_policy_diagnosis import G1Dynamics

    trace_path = input_root / "q0_official_raw_physx_raw_physx_trace.npz"
    contract_path = input_root / "q0_official_raw_physx_raw_physx_contract.json"
    telemetry_path = input_root / "q0_official_raw_physx_telemetry.csv"
    summary_path = input_root / "q0_official_raw_physx.json"
    trace = np.load(trace_path, allow_pickle=False)
    rows = load_rows(telemetry_path)
    contract = json.loads(contract_path.read_text())
    run_summary = json.loads(summary_path.read_text())
    dynamics = G1Dynamics()
    pin = dynamics.pin

    time_s = trace["state__time_s"].astype(np.float64)
    q29 = trace["state__q29_official"].astype(np.float64)
    dq29 = trace["state__dq29_official"].astype(np.float64)
    qdd29 = trace["state__joint_acc29_official"].astype(np.float64)
    root_pos = trace["state__root_pos_w"].astype(np.float64)
    root_quat = trace["state__root_quat_w"].astype(np.float64)
    root_vel = trace["state__root_lin_vel_w"].astype(np.float64)
    root_ang_vel = trace["state__root_ang_vel_w"].astype(np.float64)
    root_acc = trace["state__root_lin_acc_w"].astype(np.float64)
    root_ang_acc = trace["state__root_ang_acc_w"].astype(np.float64)
    applied_tau = trace["state__applied_torque29_official"].astype(np.float64)

    lhs_rows, rhs_rows, residual_rows = [], [], []
    residual_joint_rows = []
    fallback_forces = {side: [] for side in ("left", "right")}
    fallback_force_norms = {side: [] for side in ("left", "right")}
    # This is intentionally a fixed, explicit fallback.  It is not labeled as
    # observed patch data and is excluded from the calibration decision.
    for index in range(len(time_s)):
        rotation = quat_wxyz_to_rotation(root_quat[index])
        q = dynamics.q_free(q29[index], root_pos[index], rotation)
        # The raw root velocities/accelerations are world-frame tensors.  The
        # existing G1 helper expects the free-flyer local/body representation.
        v = dynamics.v_free(dq29[index], rotation.T @ root_vel[index], rotation.T @ root_ang_vel[index])
        a = dynamics.a_free(qdd29[index], rotation.T @ root_acc[index], rotation.T @ root_ang_acc[index])
        dynamics._update(q, v, a)
        lhs = pin.rnea(dynamics.model, dynamics.data, q, v, a).copy()
        rhs = dynamics.selection @ applied_tau[index]
        contact_rhs = np.zeros_like(rhs)
        per_side = {}
        for side in ("left", "right"):
            force = parse_vector(rows[index][f"{side}_foot_net_contact_force_w_N"], width=3)
            contacts = dynamics.contact_points(q, (side,))
            side_rhs = np.zeros_like(rhs)
            for point in contacts:
                side_rhs += dynamics._point_force_map(point.frame_id, point.position) @ (force / len(contacts))
            contact_rhs += side_rhs
            fallback_forces[side].append(force)
            fallback_force_norms[side].append(float(np.linalg.norm(force)))
            per_side[side] = {"force_w_N": force, "sphere_count": len(contacts)}
        rhs = rhs + contact_rhs
        residual = lhs - rhs
        denominator = max(float(np.linalg.norm(lhs)), float(np.linalg.norm(rhs)), 1.0)
        lhs_rows.append(lhs)
        rhs_rows.append(rhs)
        residual_rows.append(float(np.linalg.norm(residual) / denominator))
        residual_joint_rows.append(residual[dynamics.joint_v].copy())

    residual_arr = np.asarray(residual_rows, dtype=np.float64)
    residual_joint_arr = np.asarray(residual_joint_rows, dtype=np.float64)
    lhs_arr = np.asarray(lhs_rows)
    rhs_arr = np.asarray(rhs_rows)
    raw_counts = {
        side: {
            "normal_patch_nonzero_frames": int(np.count_nonzero(trace[f"{side}__contact_count"][:, 0, 0] > 0)),
            "normal_force_scalar_max_N": float(np.max(trace[f"{side}__normal_force_scalar"])),
            "friction_patch_nonzero_frames": int(np.count_nonzero(trace[f"{side}__friction_count"][:, 0, 0] > 0)),
            "contact_count_unique": np.unique(trace[f"{side}__contact_count"]).tolist(),
            "friction_count_unique": np.unique(trace[f"{side}__friction_count"]).tolist(),
        }
        for side in ("left", "right")
    }
    raw_tensor_shapes = {name: list(trace[name].shape) for name in trace.files}
    ordinary = {
        side: {
            "nonzero_frames_over_1N": int(np.count_nonzero(np.asarray(fallback_force_norms[side]) > 1.0)),
            "norm_median_N": float(np.median(fallback_force_norms[side])),
            "norm_p95_N": float(np.percentile(fallback_force_norms[side], 95.0)),
            "norm_max_N": float(np.max(fallback_force_norms[side])),
            "source": "telemetry CSV ContactSensor.net_forces_w, no point/normal/friction patch attribution",
        }
        for side in ("left", "right")
    }
    residual_quality = {
        "frames": int(len(time_s)),
        "physics_dt_s": float(np.median(np.diff(time_s))),
        "normalized_residual_definition": "||M(q)qdd+h - (S^T tau_applied + J^T f_fallback)|| / max(||lhs||,||rhs||,1)",
        "fallback_force_model": "ordinary foot net force distributed equally over each side's URDF ankle-roll collision spheres",
        "fallback_excluded_from_calibration_decision": True,
        "normalized_residual_median": float(np.median(residual_arr)),
        "normalized_residual_p95": float(np.percentile(residual_arr, 95.0)),
        "normalized_residual_max": float(np.max(residual_arr)),
        "normalized_residual_mean": float(np.mean(residual_arr)),
        "joint_residual_rms_Nm_median": float(np.median(np.linalg.norm(residual_joint_arr, axis=1))),
        "lhs_norm_median": float(np.median(np.linalg.norm(lhs_arr, axis=1))),
        "rhs_norm_median": float(np.median(np.linalg.norm(rhs_arr, axis=1))),
        "raw_patch_source_available": False,
        "calibration_status": "FAIL",
        "failure_reason": "RIGID_CONTACT_VIEW_GROUND_FILTER_RETURNED_ZERO_PATCHES; ordinary net force cannot determine contact point, normal, friction, or moment",
    }
    posture_payload = json.loads(POSTURE.read_text())
    target = None
    for entry in posture_payload.get("ranked_candidates", []):
        candidate = entry.get("candidate", entry)
        if candidate.get("candidate_id") == "Z072_BETA06":
            target = candidate
            break
    target_vs_q0 = {
        "status": "UNAVAILABLE_DUE_DYNAMICS_MODEL_CALIBRATION_FAIL",
        "classification": None,
        "fixed_task": {
            "vx_mps": 0.3,
            "waist_pitch_deg": 6.0,
            "upper_posture": "Z072_BETA06",
            "box": 0,
        },
        "target_posture_provenance": {
            "path": str(POSTURE),
            "sha256": sha256(POSTURE),
            "candidate": target,
        },
        "q0_direct_dynamic_evidence": {
            "runner_summary": run_summary,
            "target_comparison": "not executed: q0 contact-wrench calibration failed before target comparison",
        },
        "historical_untrusted_context": {
            "path": str(OLD_DYNAMIC_JSON),
            "note": "Prior offline QP fractions are retained only as historical context and are not used as an infeasibility decision.",
        },
    }
    report = {
        "schema": "stage_a_v3b_native_dynamics_analysis_v1",
        "run_root": str(output_root),
        "inputs": {
            "q0_runner_root": str(input_root),
            "trace": str(trace_path),
            "trace_sha256": sha256(trace_path),
            "contract": str(contract_path),
            "contract_sha256": sha256(contract_path),
            "telemetry": str(telemetry_path),
            "telemetry_sha256": sha256(telemetry_path),
            "official_onnx": str(ONNX),
            "official_onnx_sha256": sha256(ONNX) if ONNX.is_file() else None,
        },
        "q0_full_contact_wrench_provenance": {
            "backend": contract.get("backend"),
            "physics_dt_s": contract.get("physics_dt_s"),
            "raw_buffer_layout": contract.get("buffer_layout"),
            "raw_filter_mapping": {
                "filter_paths": contract.get("filter_paths"),
                "sensor_paths": contract.get("sensor_paths"),
                "body_order_isaaclab": contract.get("robot_body_order_isaaclab"),
                "joint_order_isaaclab": contract.get("robot_joint_order_isaaclab"),
                "joint_order_official": contract.get("robot_joint_order_official"),
                "mapping_isaaclab_to_official": contract.get("mapping_isaaclab_to_official"),
                "mapping_official_to_isaaclab": contract.get("mapping_official_to_isaaclab"),
            },
            "raw_patch_observation": raw_counts,
            "raw_tensor_shapes": raw_tensor_shapes,
            "ordinary_net_force_observation": ordinary,
            "torque_source": "state__applied_torque29_official; computed torque is also present in trace",
            "contact_wrench_reconstruction": "NOT_AVAILABLE_FROM_PHYSX_PATCH; fallback only for diagnostic residual",
        },
        "q0_dynamics_reconstruction_quality": residual_quality,
        "target_vs_q0_dynamics": target_vs_q0,
        "static_force_capacity_corrected": load_static_force_summary(STATIC_JSON),
        "action_rate_old_new": summarize_reward_forensic(REWARD_JSON),
        "figures": {},
        "decision": {
            "DYNAMICS_MODEL_CALIBRATION": "FAIL",
            "offline_qp_dynamic_infeasibility_oracle": "DISABLED_AFTER_CALIBRATION_FAILURE",
            "target_physics_classification": "UNAVAILABLE_DUE_DYNAMICS_MODEL_CALIBRATION_FAIL",
        },
    }
    write_json(output_root / "tables/native_dynamics_analysis.json", report)

    try:
        import matplotlib.pyplot as plt
        output_root.joinpath("figures").mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        axes[0].plot(time_s, root_pos[:, 0], label="root x")
        axes[0].plot(time_s, root_pos[:, 2], label="root z")
        axes[0].set_ylabel("m")
        axes[0].legend()
        axes[0].grid(alpha=0.25)
        axes[1].plot(time_s, fallback_force_norms["left"], label="left net force norm")
        axes[1].plot(time_s, fallback_force_norms["right"], label="right net force norm")
        axes[1].set_xlabel("time (s)")
        axes[1].set_ylabel("N")
        axes[1].legend()
        axes[1].grid(alpha=0.25)
        fig.suptitle("q0 native trace: root state and ordinary foot net force")
        fig.tight_layout()
        state_path = output_root / "figures/q0_root_and_foot_net_force.png"
        fig.savefig(state_path, dpi=140)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(time_s, residual_arr, color="tab:red")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("normalized residual")
        ax.set_title("q0 Pinocchio residual using explicitly-labeled sphere fallback")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        residual_path = output_root / "figures/q0_dynamics_residual_fallback.png"
        fig.savefig(residual_path, dpi=140)
        plt.close(fig)
        report["figures"] = {
            "q0_root_and_foot_net_force": str(state_path),
            "q0_dynamics_residual_fallback": str(residual_path),
            "cop_support": None,
            "note": "No CoP/support plot is emitted because point-resolved PhysX patch data are absent.",
        }
        write_json(output_root / "tables/native_dynamics_analysis.json", report)
    except Exception as exc:
        report["figures"] = {"status": "PLOT_FAILED", "error": repr(exc)}
        write_json(output_root / "tables/native_dynamics_analysis.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    report = q0_reconstruction(args.input_root.resolve(), args.run_root.resolve())
    print(json.dumps({
        "run_root": str(args.run_root.resolve()),
        "DYNAMICS_MODEL_CALIBRATION": report["decision"]["DYNAMICS_MODEL_CALIBRATION"],
        "normalized_residual_median": report["q0_dynamics_reconstruction_quality"]["normalized_residual_median"],
        "normalized_residual_p95": report["q0_dynamics_reconstruction_quality"]["normalized_residual_p95"],
        "static_force_conclusion": report["static_force_capacity_corrected"]["corrected_conclusion"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
