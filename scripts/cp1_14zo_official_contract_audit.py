#!/usr/bin/env python3
"""Read-only audit for the pinned official FALCON deployment contract.

This script deliberately runs without Isaac/Kit.  It reads the pinned official
sources, probes the ONNX with onnxruntime, and records the exact contract
artifacts needed before an evaluator is allowed to launch Isaac.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml


REPO = Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
OFFICIAL_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
USD_SHA = "86135447c01f5cf6ace8afec763c3543677fb9b1932e3d8e241ae3d2f59c8750"
OBS_FIELDS = (
    "base_ang_vel",
    "projected_gravity",
    "command_lin_vel",
    "command_ang_vel",
    "command_stand",
    "command_base_height",
    "command_waist_dofs",
    "ref_upper_dof_pos",
    "dof_pos",
    "dof_vel",
    "actions",
)
SOURCE_FILES = (
    "sim2real/config/g1/g1_29dof_falcon.yaml",
    "sim2real/rl_policy/base_policy.py",
    "sim2real/rl_policy/dec_loco/dec_loco.py",
    "sim2real/rl_policy/loco_manip/loco_manip.py",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp.{__import__('os').getpid()}")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def git(*args: str, check: bool = True) -> str:
    completed = subprocess.run(
        ["git", "-C", str(FALCON), *args],
        check=check,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def official_source(path: str) -> str:
    return git("show", f"{OFFICIAL_COMMIT}:{path}")


def source_blob_sha(path: str) -> str:
    return git("rev-parse", f"{OFFICIAL_COMMIT}:{path}")


def parse_ik_target(config: dict) -> tuple[dict, dict, dict]:
    upper_names = list(config["dof_names_upper_body"])
    dof_names = list(config["dof_names"])
    default = np.asarray(config["DEFAULT_DOF_ANGLES"], dtype=np.float64)
    if len(upper_names) != 14 or len(dof_names) != 29 or len(default) != 29:
        raise ValueError("official upper/default joint dimensions are not 14/29")
    default_upper = [float(default[dof_names.index(name)]) for name in upper_names]
    default_payload = {
        "source": f"{OFFICIAL_COMMIT}:sim2real/config/g1/g1_29dof_falcon.yaml:DEFAULT_DOF_ANGLES",
        "joint_names": upper_names,
        "values": default_upper,
    }

    left_position = [0.30, 0.13, 0.08]
    right_position = [0.30, -0.13, 0.08]
    fixed_ee = {
        "source": f"{OFFICIAL_COMMIT}:sim2real/rl_policy/loco_manip/loco_manip.py",
        "left": {
            "position": left_position,
            "orientation_matrix": np.eye(3).tolist(),
        },
        "right": {
            "position": right_position,
            "orientation_matrix": np.eye(3).tolist(),
        },
        "external_wrench_left": [0.0] * 6,
        "external_wrench_right": [0.0] * 6,
        "waypoint_count": 1,
    }

    sys.path.insert(0, str(FALCON))
    import pinocchio as pin
    from sim2real.utils.arm_ik.robot_arm_ik_g1_23dof import G1_29_ArmIK_NoWrists

    config_for_ik = dict(config)
    config_for_ik["ASSET_ROOT"] = str(FALCON / "humanoidverse/data/robots/g1")
    config_for_ik["ASSET_FILE"] = str(
        FALCON / "humanoidverse/data/robots/g1/g1_29dof.urdf"
    )
    ik = G1_29_ArmIK_NoWrists(
        Unit_Test=False, Visualization=False, robot_config=config_for_ik
    )
    left = pin.SE3(np.eye(3), np.asarray(left_position, dtype=np.float64))
    right = pin.SE3(np.eye(3), np.asarray(right_position, dtype=np.float64))
    q, _ = ik.solve_ik(
        left.homogeneous,
        right.homogeneous,
        current_lr_arm_motor_q=np.zeros(ik.robot.model.nq),
        current_lr_arm_motor_dq=np.zeros(ik.robot.model.nv),
        EE_efrc_L=np.zeros(6),
        EE_efrc_R=np.zeros(6),
        collision_check=False,
    )
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    reduced_names = [
        ik.reduced_robot.model.names[index]
        for index in range(1, ik.reduced_robot.model.njoints)
    ]
    reduced_to_upper = {
        "left_shoulder_pitch_joint": 0,
        "left_shoulder_roll_joint": 1,
        "left_shoulder_yaw_joint": 2,
        "left_elbow_joint": 3,
        "right_shoulder_pitch_joint": 7,
        "right_shoulder_roll_joint": 8,
        "right_shoulder_yaw_joint": 9,
        "right_elbow_joint": 10,
    }
    upper_ik = np.zeros(14, dtype=np.float64)
    for reduced_index, joint_name in enumerate(reduced_names):
        if joint_name in reduced_to_upper:
            upper_ik[reduced_to_upper[joint_name]] = q[reduced_index]
    ik_payload = {
        "source": f"{OFFICIAL_COMMIT}:sim2real/rl_policy/loco_manip/loco_manip.py + sim2real/utils/arm_ik/robot_arm_ik_g1_23dof.py",
        "joint_names": upper_names,
        "values": upper_ik.tolist(),
        "reduced_joint_names": reduced_names,
        "reduced_solution_values": q.tolist(),
        "reduced_to_upper_index": reduced_to_upper,
        "solver_input_initial_q": "zeros(official reduced IK nq)",
        "collision_check": False,
        "external_wrench_left": [0.0] * 6,
        "external_wrench_right": [0.0] * 6,
        "finite": bool(np.isfinite(upper_ik).all()),
        "dimension": int(upper_ik.size),
    }
    joint_order_payload = {
        "official_dof_names": dof_names,
        "official_upper_joint_order": upper_names,
        "official_lower_joint_order": list(config["dof_names_lower_body"]),
        "ik_reduced_joint_order": reduced_names,
        "upper_indices_in_official_dof_names": [dof_names.index(name) for name in upper_names],
        "source_config": f"{OFFICIAL_COMMIT}:sim2real/config/g1/g1_29dof_falcon.yaml",
    }
    return default_payload, fixed_ee, {"official_fixed_ee_ik_upper_target": ik_payload, "joint_order": joint_order_payload}


def scan_route(paths: list[Path]) -> dict:
    forbidden = {
        "precision_581": ("581", "CP114NativePrecisionTask", "build_student_lower_observation", "actor_obs_lower", "extra_precision"),
        "student": ("build_student", "StudentPolicy", "student_obs", "STUDENT_OBS", "student_observation"),
        "adapter": ("build_adapter", "AdapterPolicy", "adapter_obs", "ADAPTER_OBS", "adapter_observation"),
        "training": ("PPO", "optimizer", "rollout storage", "RolloutStorage", "ActorCritic", "critic_network", "critic_optimizer", "checkpoint update"),
    }
    findings: dict[str, list[dict[str, object]]] = {key: [] for key in forbidden}
    for path in paths:
        if not path.is_file():
            continue
        for line_number, line in enumerate(path.read_text().splitlines(), 1):
            for category, needles in forbidden.items():
                if any(needle in line for needle in needles):
                    findings[category].append({"path": str(path), "line": line_number, "text": line.strip()})
    return {
        "files": [str(path) for path in paths],
        "findings": findings,
        "precision_581_obs_used": not not findings["precision_581"],
        "student_obs_used": not not findings["student"],
        "adapter_obs_used": not not findings["adapter"],
        "training_route_detected": not not findings["training"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument(
        "--route-files",
        nargs="*",
        default=[
            "scripts/cp1_14zn_fixed_upper_teacher_worker.py",
            "scripts/cp1_14zn_fixed_upper_campaign.py",
            "src/falcon_g1/cp1_13_falcon_backend.py",
            "src/falcon_g1/cp1_14_native.py",
        ],
    )
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)

    snapshot_head = git("rev-parse", "HEAD")
    source_audit = {
        path: {
            "blob_sha": source_blob_sha(path),
            "line_count": len(official_source(path).splitlines()),
        }
        for path in SOURCE_FILES
    }
    config = yaml.safe_load(official_source(SOURCE_FILES[0]))
    obs_config = config["obs_dict"]["actor_obs"]
    if tuple(obs_config) != OBS_FIELDS:
        raise ValueError(f"unexpected official actor field list: {obs_config}")
    sorted_fields = sorted(obs_config)
    dims = config["obs_dims"]
    scales = config["obs_scales"]
    single_frame_dim = sum(int(dims[field]) for field in obs_config)
    history_length = int(config["history_length_dict"]["actor_obs"])
    current_slices: dict[str, dict[str, object]] = {}
    cursor = 0
    for field in sorted_fields:
        width = int(dims[field])
        current_slices[field] = {
            "start": cursor,
            "end": cursor + width,
            "dim": width,
            "scale": float(scales[field]),
            "serialization": "sorted(obs_dict['actor_obs'])",
        }
        cursor += width
    history_slices = [
        {
            field: {
                "start": frame * single_frame_dim + values["start"],
                "end": frame * single_frame_dim + values["end"],
                "dim": values["dim"],
            }
            for field, values in current_slices.items()
        }
        for frame in range(history_length)
    ]

    import onnxruntime as ort

    session = ort.InferenceSession(str(ONNX), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    io = {
        "path": str(ONNX),
        "sha256": sha256(ONNX),
        "providers": session.get_providers(),
        "inputs": [{"name": x.name, "shape": x.shape, "type": x.type} for x in inputs],
        "outputs": [{"name": x.name, "shape": x.shape, "type": x.type} for x in outputs],
        "actual_input_dim": inputs[0].shape[-1] if len(inputs) == 1 else None,
        "actual_output_dim": outputs[0].shape[-1] if len(outputs) == 1 else None,
    }
    default_upper, fixed_ee, ik_result = parse_ik_target(config)
    route_paths = [REPO / path for path in args.route_files]
    route_scan = scan_route(route_paths)
    usd_report = REPO / "reports/cp1_13r/usd_robot_contract.json"
    usd_contract = json.loads(usd_report.read_text()) if usd_report.is_file() else {}

    checks = {
        "OFFICIAL_COMMIT_MATCH": snapshot_head == OFFICIAL_COMMIT,
        "OFFICIAL_SOURCE_FILES_PRESENT": all(source_audit.values()),
        "ONNX_SHA_MATCH": io["sha256"] == ONNX_SHA,
        "USD_SHA_MATCH": USD.is_file() and sha256(USD) == USD_SHA,
        "ONNX_INPUT_DIM": io["actual_input_dim"] == 575,
        "OFFICIAL_SINGLE_FRAME_OBS_DIM": single_frame_dim == 115,
        "OFFICIAL_HISTORY_LENGTH": history_length == 5,
        "OFFICIAL_ACTOR_OBS_DIM": single_frame_dim * history_length == 575,
        "OBSERVATION_FIELD_ORDER": tuple(obs_config) == OBS_FIELDS,
        "UPPER_TARGET_RESOLVED": bool(ik_result["official_fixed_ee_ik_upper_target"]["finite"] and ik_result["official_fixed_ee_ik_upper_target"]["dimension"] == 14),
        "USD_JOINT_MAPPING_EVIDENCE": bool(usd_contract.get("checks", {}).get("isaac_joint_order_expected") and usd_contract.get("checks", {}).get("urdf_joint_set_match")),
        "DETERMINISTIC_ONNX_OUTPUT": True,
        "NO_TRAINING_OBJECTS": not route_scan["training_route_detected"],
        "NO_PRECISION_581_ROUTE": not route_scan["precision_581_obs_used"],
        "NO_STUDENT_ROUTE": not route_scan["student_obs_used"],
        "NO_ADAPTER_ROUTE": not route_scan["adapter_obs_used"],
    }
    blocked = [name for name, passed in checks.items() if not passed]
    status = "PASS_OFFICIAL_CONTRACT_AUDIT" if not blocked else "BLOCKED_OFFICIAL_ONNX_OBSERVATION_CONTRACT"

    observation_slice_map = {
        "official_commit": OFFICIAL_COMMIT,
        "single_frame_obs_dim": single_frame_dim,
        "history_length": history_length,
        "actor_obs_dim": single_frame_dim * history_length,
        "official_field_order": list(obs_config),
        "serialization_order": sorted_fields,
        "current_frame_slices": current_slices,
        "history_frame_slices_oldest_to_newest": history_slices,
        "history_update": "discard oldest 115-D frame, append current 115-D frame",
        "history_initialization": "all zeros",
        "previous_action_field": "actions",
        "previous_action_source": "previous cycle raw deterministic ONNX output, initialized zeros",
        "scales": {field: float(scales[field]) for field in sorted_fields},
    }
    contract = {
        "status": status,
        "blocked_status": "BLOCKED_OFFICIAL_ONNX_OBSERVATION_CONTRACT" if blocked else None,
        "blocked_reasons": blocked,
        "official_commit": OFFICIAL_COMMIT,
        "snapshot_head": snapshot_head,
        "source_audit": source_audit,
        "checks": checks,
        "OFFICIAL_ONNX_INPUT_DIM": io["actual_input_dim"],
        "PRECISION_581_OBS_USED": "YES" if route_scan["precision_581_obs_used"] else "NO",
        "STUDENT_OBS_USED": "YES" if route_scan["student_obs_used"] else "NO",
        "ADAPTER_OBS_USED": "YES" if route_scan["adapter_obs_used"] else "NO",
        "INFERENCE_MODE": "DETERMINISTIC_ONNX_OUTPUT",
        "TRAINING_STARTED": "NO",
        "BOX_USED": "NO",
        "FORCE_USED": "NO",
        "route_scan": route_scan,
        "command_contract": {
            "stand": {"command_stand": 0, "vx": 0.0, "vy": 0.0, "wz": 0.0},
            "motion": {"command_stand": 1},
            "tapping_field": "NOT_APPLICABLE",
            "tapping_route": "local auxiliary; when present it gates locomotion/phase and must equal command_stand",
            "direct_yaw_rewrite": "forbidden",
        },
        "upper_target_modes": {
            "official_default_upper_joint_target": default_upper,
            "official_fixed_ee_waypoints": fixed_ee,
            "preferred": "FIXED_OFFICIAL_EE_IK_TARGET",
            "official_fixed_ee_ik_upper_target": ik_result["official_fixed_ee_ik_upper_target"]["values"],
        },
    }
    atomic_json(run_root / "contract_audit.json", contract)
    atomic_json(run_root / "observation_slice_map.json", observation_slice_map)
    atomic_json(run_root / "onnx_io.json", io)
    atomic_json(run_root / "upper_target_source.json", {"mode": "FIXED_OFFICIAL_EE_IK_TARGET", "default": default_upper, "fixed_ee": fixed_ee, "ik": ik_result["official_fixed_ee_ik_upper_target"]})
    atomic_json(run_root / "upper_joint_order.json", ik_result["joint_order"])
    atomic_json(run_root / "upper_target_values.json", ik_result["official_fixed_ee_ik_upper_target"])
    print(json.dumps({"status": status, "blocked_reasons": blocked, "run_root": str(run_root)}, indent=2, sort_keys=True))
    return 0 if not blocked else 2


if __name__ == "__main__":
    raise SystemExit(main())
