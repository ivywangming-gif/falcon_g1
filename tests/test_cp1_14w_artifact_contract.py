from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from cp1_14v_artifact_contract import atomic_write_json, case_is_valid, completion_summary, failure_payload, resolve_cli_path


ONNX = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
COMMAND = (0.1, 0.0, 0.0)


def valid_payload():
    return {
        "result_complete": True, "status": "PASS", "policy": "teacher", "case": "vx_pos_0.1",
        "requested_command": list(COMMAND), "effective_command_min": list(COMMAND), "effective_command_max": list(COMMAND),
        "post_callback_command_min": list(COMMAND), "post_callback_command_max": list(COMMAND),
        "mode_min": 1.0, "mode_max": 1.0, "tapping_min": 1.0, "tapping_max": 1.0,
        "actor_obs_command_min": list(COMMAND), "actor_obs_command_max": list(COMMAND),
        "reward_command_min": list(COMMAND), "reward_command_max": list(COMMAND),
        "steps": 500, "steady_steps": 300, "actual_mean": [0.0, 0.0, 0.0], "command_error_rmse": [0.0, 0.0, 0.0],
        "command_error_norm": 0.0, "wrong_sign_fraction": 0.0, "root_height_min": 0.7,
        "torque_ratio_max": 0.5, "torque_saturation_fraction": 0.0,
        "timeout_terminations": 0, "root_height_terminations": 0, "orientation_terminations": 0,
        "illegal_contact_terminations": 0, "other_terminations": 0,
        "launch_cwd": str(REPO), "runtime_cwd": "/root/autodl-tmp/robotics/falcon_sandbox/FALCON",
        "resolved_output_path": str(REPO / "out.json"), "onnx_sha256": ONNX,
        "training_started": False, "box_used": False, "force_enabled": False,
    }


def test_relative_output_path_resolves_from_launch_cwd(tmp_path):
    assert resolve_cli_path("runs/a.json", tmp_path) == (tmp_path / "runs/a.json").resolve()


def test_resolution_survives_runtime_chdir(tmp_path):
    path = resolve_cli_path("runs/a.json", tmp_path)
    old = Path.cwd()
    try:
        os.chdir("/")
        atomic_write_json(path, {"ok": True})
    finally:
        os.chdir(old)
    assert json.loads(path.read_text()) == {"ok": True}


def test_absolute_output_path_is_unchanged(tmp_path):
    path = tmp_path / "a.json"
    assert resolve_cli_path(path, Path("/")) == path.resolve()


def test_relative_checkpoint_path_uses_same_launch_cwd(tmp_path):
    assert resolve_cli_path("checkpoints/model.pt", tmp_path) == (tmp_path / "checkpoints/model.pt").resolve()


def test_atomic_write_creates_missing_parent(tmp_path):
    path = tmp_path / "a" / "b" / "result.json"
    atomic_write_json(path, {"status": "PASS"})
    assert path.is_file()


def test_atomic_write_is_valid_json(tmp_path):
    path = tmp_path / "result.json"
    atomic_write_json(path, {"status": "PASS", "result_complete": True})
    assert json.loads(path.read_text())["result_complete"] is True


def test_atomic_write_leaves_no_tmp(tmp_path):
    path = tmp_path / "result.json"
    atomic_write_json(path, {"x": 1})
    assert list(tmp_path.glob("*.tmp.*")) == []


def test_valid_success_contract():
    ok, reasons = case_is_valid(valid_payload(), case="vx_pos_0.1", policy="teacher", command=COMMAND, expected_onnx=ONNX, return_code=0)
    assert ok and reasons == []


def test_missing_status_is_invalid():
    data = valid_payload(); data.pop("status")
    assert not case_is_valid(data, case="vx_pos_0.1", policy="teacher", command=COMMAND, expected_onnx=ONNX, return_code=0)[0]


def test_failure_status_is_invalid():
    data = valid_payload(); data["status"] = "FAIL"
    assert not case_is_valid(data, case="vx_pos_0.1", policy="teacher", command=COMMAND, expected_onnx=ONNX, return_code=1)[0]


def test_failure_payload_has_noncomplete_contract():
    try:
        raise RuntimeError("boom")
    except RuntimeError as exc:
        data = failure_payload({"case": "stand"}, exc)
    assert data["status"] == "FAIL" and data["result_complete"] is False
    assert data["error_type"] == "RuntimeError" and "boom" in data["error_message"]


def test_result_complete_false_is_invalid():
    data = valid_payload(); data["result_complete"] = False
    assert not case_is_valid(data, case="vx_pos_0.1", policy="teacher", command=COMMAND, expected_onnx=ONNX, return_code=0)[0]


def test_case_name_mismatch_is_invalid():
    assert not case_is_valid(valid_payload(), case="stand", policy="teacher", command=(0.0, 0.0, 0.0), expected_onnx=ONNX, return_code=0)[0]


def test_policy_mismatch_is_invalid():
    assert not case_is_valid(valid_payload(), case="vx_pos_0.1", policy="student", command=COMMAND, expected_onnx=ONNX, return_code=0)[0]


def test_onnx_mismatch_is_invalid():
    assert not case_is_valid(valid_payload(), case="vx_pos_0.1", policy="teacher", command=COMMAND, expected_onnx="bad", return_code=0)[0]


def test_nonzero_process_is_invalid():
    assert not case_is_valid(valid_payload(), case="vx_pos_0.1", policy="teacher", command=COMMAND, expected_onnx=ONNX, return_code=1)[0]


def test_missing_json_is_invalid():
    assert not case_is_valid(None, case="vx_pos_0.1", policy="teacher", command=COMMAND, expected_onnx=ONNX, return_code=1)[0]


def test_training_flag_is_invalid():
    data = valid_payload(); data["training_started"] = True
    assert not case_is_valid(data, case="vx_pos_0.1", policy="teacher", command=COMMAND, expected_onnx=ONNX, return_code=0)[0]


def test_box_flag_is_invalid():
    data = valid_payload(); data["box_used"] = True
    assert not case_is_valid(data, case="vx_pos_0.1", policy="teacher", command=COMMAND, expected_onnx=ONNX, return_code=0)[0]


def test_force_flag_is_invalid():
    data = valid_payload(); data["force_enabled"] = True
    assert not case_is_valid(data, case="vx_pos_0.1", policy="teacher", command=COMMAND, expected_onnx=ONNX, return_code=0)[0]


def test_required_telemetry_is_enforced():
    data = valid_payload(); data.pop("actual_mean")
    assert not case_is_valid(data, case="vx_pos_0.1", policy="teacher", command=COMMAND, expected_onnx=ONNX, return_code=0)[0]


def test_driver_script_uses_absolute_run_root():
    source = (REPO / "scripts/cp1_14v_teacher_driver.sh").read_text()
    assert "RUN_ROOT=$(realpath -m \"$1\")" in source


def test_driver_script_has_no_unrecorded_or_true():
    source = (REPO / "scripts/cp1_14v_teacher_driver.sh").read_text()
    assert "|| true" not in source


def test_driver_script_has_canary_before_formal_cases():
    source = (REPO / "scripts/cp1_14v_teacher_driver.sh").read_text()
    assert source.index("ARTIFACT_CANARY") < source.index("TEACHER_CASES")


def test_nine_attempts_zero_valid_means_zero_completed():
    summary = completion_summary([False] * 9, 9)
    assert summary["completed"] == 0
    assert summary["classification"] == "TEACHER_EVALUATION_NO_VALID_RESULTS"


def test_only_nine_valid_allows_completed():
    assert completion_summary([True] * 9, 9)["status"] == "COMPLETED"
    assert completion_summary([True] * 8 + [False], 9)["status"] == "FAILED"


def test_evaluator_freezes_output_before_chdir():
    source = (REPO / "scripts/cp1_14_case_eval.py").read_text()
    assert source.index("output_path=resolve_cli_path") < source.index("os.chdir(FALCON_ROOT)")
    assert "Path(args.output)" not in source
    assert "Path(args.checkpoint)" not in source


def test_evaluator_records_runtime_paths():
    source = (REPO / "scripts/cp1_14_case_eval.py").read_text()
    for key in ("launch_cwd", "runtime_cwd", "resolved_output_path"):
        assert f'"{key}"' in source


def test_evaluator_uses_atomic_write():
    source = (REPO / "scripts/cp1_14_case_eval.py").read_text()
    assert "atomic_write_json(output_path,result)" in source
