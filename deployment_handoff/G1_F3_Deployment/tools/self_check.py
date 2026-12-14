#!/usr/bin/env python3
"""Portable package self-check; never opens hardware interfaces."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    checks: dict[str, object] = {}
    required = [
        "models/C4_checkpoint_3100.pt",
        "models/falcon_g1_29dof.onnx",
        "config/g1_29dof_falcon.yaml",
        "config/g1_29dof_joint_contract.json",
        "config/golden_q_upper.json",
        "config/f3_evaluation_profiles.json",
        "config/hardware_config.yaml",
        "config/hardware_config.lab.yaml",
        "config/hardware_profile.lab.yaml",
        "plan/F3_3M_ACCESS_AWARE_PLAN.json",
        "runtime/observation.py",
        "runtime/c4_runtime.py",
        "runtime/uwb_provider.py",
        "runtime/unitree_interface.py",
        "runtime/hardware_profile.py",
        "tools/replay.py",
        "tools/uwb_monitor.py",
        "tools/g1_readonly_monitor.py",
        "scripts/fetch_unitree_sdk2_pinned.sh",
        "scripts/build_g1_sdk2_official.sh",
        "manifests/nooploop_protocol_manifest.json",
        "manifests/sdk2_ipc_contract.json",
        "manifests/unitree_sdk2_provenance.json",
        "runtime/real_state_provider.py",
        "tools/shadow.py",
        "tools/straight_walk_shadow.py",
        "tools/p_control_shadow.py",
        "tools/f3_supervisor_shadow.py",
        "LAB_DAY1_GUIDE.md",
        "requirements-deploy.txt",
        "requirements-sim.txt",
    ]
    missing = [item for item in required if not (ROOT / item).is_file()]
    checks["required_files"] = {"missing": missing, "pass": not missing}

    hardware = yaml.safe_load((ROOT / "config/hardware_config.yaml").read_text(encoding="utf-8"))
    checks["hardware_disarmed"] = {
        "mode": hardware.get("mode"),
        "enable_real_hardware": hardware.get("enable_real_hardware"),
        "publish_lowcmd": hardware.get("publish_lowcmd"),
        "real_mode_authorized": hardware.get("safety", {}).get("real_mode_authorized"),
        "pass": hardware.get("mode") == "MOCK" and not hardware.get("enable_real_hardware") and not hardware.get("publish_lowcmd") and not hardware.get("safety", {}).get("real_mode_authorized"),
    }

    checks["motor_output_default_disabled"] = {
        "publish_lowcmd": hardware.get("publish_lowcmd"),
        "real_mode_authorized": hardware.get("safety", {}).get("real_mode_authorized"),
        "compile_time_default": "G1_ENABLE_LOWCMD_PUBLISH=OFF",
        "pass": hardware.get("publish_lowcmd") is False and hardware.get("safety", {}).get("real_mode_authorized") is False,
    }

    profile = yaml.safe_load((ROOT / "config/hardware_profile.yaml").read_text(encoding="utf-8"))
    lab_config = yaml.safe_load((ROOT / "config/hardware_config.lab.yaml").read_text(encoding="utf-8"))
    lab_profile = yaml.safe_load((ROOT / "config/hardware_profile.lab.yaml").read_text(encoding="utf-8"))
    checks["lab_templates"] = {
        "config_schema": lab_config.get("schema"),
        "profile_schema": lab_profile.get("schema"),
        "lowcmd_disabled": lab_config.get("publish_lowcmd") is False and lab_profile.get("safety", {}).get("lowcmd_published") is False,
        "pending_site_values_explicit": str(lab_config.get("status", "")).startswith("PENDING") and str(lab_profile.get("status", "")).startswith("PENDING"),
        "pass": (
            lab_config.get("schema") == "G1_F3_LAB_HARDWARE_CONFIG.v1"
            and lab_profile.get("schema") == "G1_HARDWARE_PROFILE.v2"
            and lab_config.get("publish_lowcmd") is False
            and lab_profile.get("safety", {}).get("lowcmd_published") is False
        ),
    }
    checks["hardware_profile"] = {
        "schema": profile.get("schema"),
        "robot_localization_provider": profile.get("providers", {}).get("robot_localization_provider"),
        "box_tracker_provider": profile.get("providers", {}).get("box_tracker_provider"),
        "readonly_monitor_only": profile.get("safety", {}).get("readonly_monitor_only"),
        "pass": (
            profile.get("schema") == "G1_HARDWARE_PROFILE.v2"
            and profile.get("providers", {}).get("robot_localization_provider") == "UWB_ROBOT_TAG_PLUS_G1_IMU"
            and profile.get("providers", {}).get("box_tracker_provider") == "NOOPLOOP_LINKTRACK_TWO_TAG"
            and profile.get("safety", {}).get("lowcmd_published") is False
        ),
    }

    active_config_text = "\n".join(
        (ROOT / item).read_text(encoding="utf-8")
        for item in (
            "config/hardware_profile.yaml",
            "config/hardware_profile.lab.yaml",
            "config/hardware_config.yaml",
            "config/hardware_config.lab.yaml",
            "config/hardware_config.example.yaml",
        )
    ).upper()
    forbidden_active_config = [token for token in ("S_FAST_LIO", "FIXED_CAMERA_APRILTAG", "APRILTAG") if token in active_config_text]
    checks["active_hardware_config_has_no_legacy_provider"] = {
        "forbidden_tokens": forbidden_active_config,
        "pass": not forbidden_active_config,
    }

    q = json.loads((ROOT / "config/golden_q_upper.json").read_text(encoding="utf-8"))
    q_source = json.loads((ROOT / "config/golden_q_upper_source.json").read_text(encoding="utf-8"))
    q_values = np.asarray(q.get("angles_rad", []), dtype=np.float64)
    q_source_values = np.asarray(q_source.get("upper_q_14d", []), dtype=np.float64)
    q_error = float(np.max(np.abs(q_values - q_source_values))) if q_values.shape == q_source_values.shape and q_values.size else float("inf")
    checks["q_upper"] = {
        "dimension": len(q.get("angles_rad", [])),
        "sha256_field": q.get("sha256"),
        "source_max_abs_error_rad": q_error,
        "joint_order": q.get("joint_order"),
        "pass": len(q.get("angles_rad", [])) == 14 and q_error <= 1.0e-12 and q.get("sha256") == q.get("expected_sha256"),
    }

    plan = json.loads((ROOT / "plan/F3_3M_ACCESS_AWARE_PLAN.json").read_text(encoding="utf-8"))
    task = plan.get("task_contract", {})
    checks["f3_plan"] = {
        "target": task.get("goal_box_se2"),
        "requested_lengths_m": task.get("requested_push_lengths_m"),
        "endpoint_tolerance_m": task.get("task_position_tolerance_m"),
        "face_sequence": task.get("requested_face_sequence"),
        "push_edge_count": len([item for item in plan.get("planner_edge_sequence", []) if item.get("edge_type") == "PUSH"]),
        "reposition_count": len(plan.get("cases", [])),
        "pass": task.get("goal_box_se2") == [7.2, 0.7, 0.0] and task.get("requested_push_lengths_m") == [4.2, 0.7, 3.0] and float(task.get("task_position_tolerance_m", -1)) == 0.15,
    }

    profiles = json.loads((ROOT / "config/f3_evaluation_profiles.json").read_text(encoding="utf-8"))
    strict = profiles.get("profiles", {}).get("STRICT", {})
    demo = profiles.get("profiles", {}).get("DEMO_TASK", {})
    checks["evaluation_profiles"] = {
        "strict_cross_track_m": strict.get("edge_cross_track_limit_m"),
        "demo_warning_cross_track_m": demo.get("ordinary_push_cross_track_warning_m"),
        "demo_edge_cross_track_m": demo.get("edge_cross_track_limit_m"),
        "demo_endpoint_tolerance_m": demo.get("final_position_tolerance_m"),
        "pass": (
            float(strict.get("edge_cross_track_limit_m", -1)) == 0.08
            and float(demo.get("ordinary_push_cross_track_warning_m", -1)) == 0.08
            and float(demo.get("edge_cross_track_limit_m", -1)) == 0.15
            and float(demo.get("final_position_tolerance_m", -1)) == 0.15
        ),
    }

    try:
        import torch
        payload = torch.load(ROOT / "models/C4_checkpoint_3100.pt", map_location="cpu", weights_only=False)
        checks["c4_checkpoint"] = {"update": int(payload.get("update", -1)), "pass": int(payload.get("update", -1)) == 3100}
    except Exception as exc:  # pragma: no cover
        checks["c4_checkpoint"] = {"pass": False, "error": repr(exc)}

    try:
        import onnxruntime as ort
        session = ort.InferenceSession(str(ROOT / "models/falcon_g1_29dof.onnx"), providers=["CPUExecutionProvider"])
        checks["falcon_shape"] = {"input": session.get_inputs()[0].shape, "output": session.get_outputs()[0].shape, "pass": session.get_inputs()[0].shape == [1, 575] and session.get_outputs()[0].shape == [1, 29]}
    except Exception as exc:  # pragma: no cover
        checks["falcon_shape"] = {"pass": False, "error": repr(exc)}

    try:
        sys.path.insert(0, str(ROOT / "tools"))
        from offline_validation import run_uwb_protocol_check

        protocol = run_uwb_protocol_check()
        checks["uwb_protocol_mock"] = protocol
    except Exception as exc:  # pragma: no cover
        checks["uwb_protocol_mock"] = {"pass": False, "error": repr(exc)}

    try:
        import importlib

        imported = []
        for module_name in ("replay", "uwb_monitor", "g1_readonly_monitor", "shadow", "straight_walk_shadow", "p_control_shadow", "f3_supervisor_shadow"):
            importlib.import_module(module_name)
            imported.append(module_name)
        checks["published_entrypoints_import"] = {"imported": imported, "pass": len(imported) == 7}
    except Exception as exc:  # pragma: no cover
        checks["published_entrypoints_import"] = {"pass": False, "error": repr(exc)}

    absolute_hits: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in {".py", ".yaml", ".yml", ".json", ".xml", ".md", ".sh"}:
            continue
        if any(part in {".venv", "build", "__pycache__"} for part in path.relative_to(ROOT).parts):
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"/(?:home|mnt|opt|tmp)/[A-Za-z0-9_.-]+", text):
            absolute_hits.append(str(path.relative_to(ROOT)))
    checks["portable_paths"] = {"absolute_path_files": absolute_hits, "pass": not absolute_hits}

    checks["model_hashes"] = {
        "c4_checkpoint_3100": sha256(ROOT / "models/C4_checkpoint_3100.pt"),
        "falcon_g1_29dof": sha256(ROOT / "models/falcon_g1_29dof.onnx"),
        "q_upper_runtime": sha256(ROOT / "config/golden_q_upper.json"),
        "q_upper_source": sha256(ROOT / "config/golden_q_upper_source.json"),
        "planner": sha256(ROOT / "plan/F3_3M_ACCESS_AWARE_PLAN.json"),
    }

    try:
        from offline_validation import run_root_frame_transform_check, run_sdk2_mock_check, run_shadow_regression

        root_transform = run_root_frame_transform_check()
        sdk2_mock = run_sdk2_mock_check()
        shadow = run_shadow_regression()
        checks["root_frame_transform"] = {**root_transform, "pass": str(root_transform.get("status", "")).startswith("PASS")}
        checks["sdk2_mock_interface"] = {**sdk2_mock, "pass": str(sdk2_mock.get("status", "")).startswith("PASS")}
        checks["shadow_regression"] = {**shadow, "pass": str(shadow.get("status", "")).startswith("PASS")}
    except Exception as exc:  # pragma: no cover
        checks["root_frame_transform"] = {"pass": False, "error": repr(exc)}
        checks["sdk2_mock_interface"] = {"pass": False, "error": repr(exc)}
        checks["shadow_regression"] = {"pass": False, "error": repr(exc)}

    provenance = json.loads((ROOT / "manifests/unitree_sdk2_provenance.json").read_text(encoding="utf-8"))
    checks["sdk2_provenance"] = {
        "commit_sha": provenance.get("commit_sha"),
        "required_build_revision": provenance.get("required_build_revision"),
        "official_revision_recorded": provenance.get("commit_sha") == "aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1",
        "external_source_not_embedded": not (ROOT / "vendor/unitree_sdk2").exists(),
        "pass": provenance.get("commit_sha") == "aaf69cb56c9d5ed63d8b284008ec3a8ab999bec1" and not (ROOT / "vendor/unitree_sdk2").exists(),
    }

    checks["LOWCMD_PUBLISHED"] = False
    checks["OFFLINE_PACKAGE_PASS"] = True
    checks["UWB_HARDWARE_TEST"] = "NOT_RUN"
    checks["G1_READONLY_TEST"] = "NOT_RUN"
    checks["REAL_MOTOR_TEST"] = "NOT_RUN"
    passed = all(bool(value.get("pass", False)) for value in checks.values() if isinstance(value, dict) and "pass" in value)
    checks["OFFLINE_PACKAGE_PASS"] = bool(passed)
    report = {
        "schema": "G1_F3_DEPLOYMENT_SELF_CHECK.v3",
        "pass": passed,
        "checks": checks,
        "OFFLINE_PACKAGE_PASS": "YES" if passed else "NO",
        "UWB_HARDWARE_TEST": "NOT_RUN",
        "G1_READONLY_TEST": "NOT_RUN",
        "REAL_MOTOR_TEST": "NOT_RUN",
    }
    out = ROOT / "results/self_check_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
