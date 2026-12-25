"""Small, CPU-only artifact and completion-contract helpers for CP1.14W."""
from __future__ import annotations

import json
import os
import traceback
from pathlib import Path


def resolve_cli_path(value: str | Path, launch_cwd: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = launch_cwd / path
    return path.resolve(strict=False)


def atomic_write_json(path: str | Path, payload: dict) -> None:
    target = Path(path).resolve(strict=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()


def failure_payload(base: dict, exc: BaseException) -> dict:
    result = dict(base)
    result.update({
        "status": "FAIL",
        "result_complete": False,
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "traceback": traceback.format_exc(),
    })
    return result


def completion_summary(valid_flags: list[bool], planned: int) -> dict:
    valid = sum(int(flag) for flag in valid_flags)
    if valid == planned:
        status, classification = "COMPLETED", "TEACHER_BASELINE_COMPLETE"
    elif valid == 0:
        status, classification = "FAILED", "TEACHER_EVALUATION_NO_VALID_RESULTS"
    else:
        status, classification = "FAILED", "PARTIAL_TEACHER_EVALUATION"
    return {"completed": valid, "valid_cases": valid, "result_complete_count": valid, "status": status, "classification": classification}


def case_is_valid(data: dict | None, *, case: str, policy: str, command: tuple[float, float, float], expected_onnx: str, return_code: int | None = None) -> tuple[bool, list[str]]:
    if data is None:
        return False, ["missing_json"]
    required = (
        "result_complete", "status", "policy", "case", "requested_command",
        "effective_command_min", "effective_command_max", "post_callback_command_min",
        "post_callback_command_max", "mode_min", "mode_max", "tapping_min", "tapping_max",
        "actor_obs_command_min", "actor_obs_command_max", "reward_command_min",
        "reward_command_max", "steps", "steady_steps", "actual_mean", "command_error_rmse",
        "command_error_norm", "wrong_sign_fraction", "root_height_min", "torque_ratio_max",
        "torque_saturation_fraction", "timeout_terminations", "root_height_terminations",
        "orientation_terminations", "illegal_contact_terminations", "other_terminations",
        "launch_cwd", "runtime_cwd", "resolved_output_path", "onnx_sha256",
        "training_started", "box_used", "force_enabled",
    )
    missing = [key for key in required if key not in data]
    failures = [f"missing:{key}" for key in missing]
    if return_code is not None and return_code != 0:
        failures.append(f"return_code:{return_code}")
    if data.get("result_complete") is not True:
        failures.append("result_complete_false")
    if data.get("status") != "PASS":
        failures.append("status_not_pass")
    if data.get("policy") != policy:
        failures.append("policy_mismatch")
    if data.get("case") != case:
        failures.append("case_mismatch")
    if tuple(data.get("requested_command", ())) != tuple(command):
        failures.append("command_mismatch")
    if data.get("onnx_sha256") != expected_onnx:
        failures.append("onnx_sha_mismatch")
    if data.get("training_started") is not False or data.get("box_used") is not False or data.get("force_enabled") is not False:
        failures.append("forbidden_mode_flags")
    return not failures, failures
