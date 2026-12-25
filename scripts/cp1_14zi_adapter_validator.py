#!/usr/bin/env python3
"""Independent CP1.14Z adapter checkpoint validator."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_hash(state: dict) -> str:
    digest = hashlib.sha256()
    for name, value in state.items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def module_hash(module: torch.nn.Module) -> str:
    return state_hash(module.state_dict())


def finite(value) -> bool:
    if torch.is_tensor(value):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(item) for item in value)
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--compute-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-update", type=int, default=1)
    parser.add_argument("--adapter-change-policy", choices=("stand_only", "all"), default="stand_only")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    compute = json.loads(args.compute_result.read_text())
    checks = {}
    reasons: list[str] = []
    report = {}
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    try:
        from falcon_g1.cp1_14z_loader import load_family_policy_checkpoint

        loaded = load_family_policy_checkpoint(checkpoint, purpose="validator", device="cpu")
        report = loaded.report
        checks.update({
            "UNIFIED_LOADER_PASS": report.get("status") == "PASS",
            "POLICY_CLASS_PASS": bool(report.get("policy_class_id")),
            "ARCHITECTURE_VERSION_PASS": bool(report.get("architecture_version")),
            "STRICT_ACTOR_LOAD_PASS": report.get("strict_actor_load_pass") is True,
            "ACTION_STD_LOAD_PASS": report.get("action_std_load_pass") is True,
            "CRITIC_STATE_LOAD_PASS": report.get("critic_state_load_pass") is True,
            "CRITIC_OPTIMIZER_LOAD_PASS": report.get("critic_optimizer_load_pass") is True,
            "ACTOR_OPTIMIZER_LOAD_PASS": report.get("actor_optimizer_load_pass") is True,
            "FROZEN_HASH_PASS": report.get("frozen_hash_pass") is True,
        })
        actor = loaded.actor
        modules = actor.family_adapter_modules()
        after_adapters = {name: module_hash(module) for name, module in modules.items()}
        before_adapters = compute.get("adapter_hashes_before", {})
        recorded_after_adapters = compute.get("adapter_hashes_after", {})
        adapter_changed = {
            name: recorded_after_adapters.get(name) != before_adapters.get(name)
            for name in ("stand", "translation", "yaw")
        }
        checks["STAND_ADAPTER_CHANGED_PASS"] = adapter_changed["stand"] and after_adapters["stand"] == recorded_after_adapters.get("stand")
        if args.adapter_change_policy == "all":
            checks["TRANSLATION_ADAPTER_CHANGED_PASS"] = adapter_changed["translation"] and after_adapters["translation"] == recorded_after_adapters.get("translation")
            checks["YAW_ADAPTER_CHANGED_PASS"] = adapter_changed["yaw"] and after_adapters["yaw"] == recorded_after_adapters.get("yaw")
        else:
            checks["TRANSLATION_ADAPTER_FROZEN_PASS"] = not adapter_changed["translation"] and after_adapters["translation"] == recorded_after_adapters.get("translation")
            checks["YAW_ADAPTER_FROZEN_PASS"] = not adapter_changed["yaw"] and after_adapters["yaw"] == recorded_after_adapters.get("yaw")
        critic_after = {name: state_hash(state) for name, state in payload["critic_model_state_dict"].items()}
        critic_before = compute.get("critic_hashes_before", {})
        checks["CRITIC_CHANGED_PASS"] = bool(critic_before) and all(critic_after.get(name) != critic_before.get(name) for name in critic_before)
        checks["UPDATE_COUNTER_PASS"] = int(payload.get("iter", -1)) == args.expected_update and int(payload.get("adapter_update", -1)) == args.expected_update and int(compute.get("updates_completed", -1)) == args.expected_update
        checks["SCHEMA_PASS"] = payload.get("observation_schema", {}).get("legacy_actor_dim") == 575 and payload.get("observation_schema", {}).get("student_lower_dim") == 581 and payload.get("observation_schema", {}).get("critic_dim") == 128
        checks["FINITE_PASS"] = finite(payload)
        frozen_unchanged = report.get("frozen_hashes", {})
        checks["FROZEN_HASHES_UNCHANGED_PASS"] = all(frozen_unchanged.values())
        with torch.inference_mode():
            torch.manual_seed(1401)
            probe = torch.randn(16, 581) * 0.1
            first = actor.act_inference(probe)
            reloaded = load_family_policy_checkpoint(checkpoint, purpose="evaluation", device="cpu").actor
            second = reloaded.act_inference(probe)
            roundtrip_error = float((first - second).abs().max())
        checks["CHECKPOINT_ACTION_FINGERPRINT_PASS"] = roundtrip_error <= 1e-6
    except Exception as exc:
        reasons.append(f"{type(exc).__name__}: {exc}")
        roundtrip_error = None

    for name, value in checks.items():
        if not value:
            reasons.append(name)
    passed = bool(checks) and all(checks.values()) and not reasons
    output = {
        "status": "PASS" if passed else "FAIL",
        "checkpoint_validated": passed,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha(checkpoint),
        "checkpoint_size_bytes": checkpoint.stat().st_size,
        "checks": checks,
        "manifest_failure_reasons": reasons,
        "loader_report": report,
        "iter": payload.get("iter"),
        "adapter_update": payload.get("adapter_update"),
        "expected_update": args.expected_update,
        "adapter_change_policy": args.adapter_change_policy,
        "adapter_changed": adapter_changed if "adapter_changed" in locals() else {},
        "canary_stand_only_adapter_change": checks.get("STAND_ADAPTER_CHANGED_PASS", False) and checks.get("TRANSLATION_ADAPTER_FROZEN_PASS", False) and checks.get("YAW_ADAPTER_FROZEN_PASS", False),
        "critic_changed": checks.get("CRITIC_CHANGED_PASS", False),
        "frozen_hashes_unchanged": report.get("frozen_hashes", {}),
        "base_unchanged": report.get("frozen_hashes", {}).get("base", False),
        "checkpoint_roundtrip_max_abs_error": roundtrip_error,
        "validator_process_pid": os.getpid(),
        "validator_independent": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if passed:
        temporary = args.output.with_name(args.output.name + ".tmp")
        temporary.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n")
        temporary.replace(args.output)
    else:
        failure = args.output.with_name("checkpoint_validation_failure.json")
        failure.write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
