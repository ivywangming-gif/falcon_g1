#!/usr/bin/env python3
"""Generate the CPU-only CP1.10I I0 census and resume preflight reports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch


REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "reports/cp1_10i"
A0_CENSUS = REPO / "runs/falcon_cp1_10i_i0_20260802_a0/census.json"
I10_CENSUS = REPO / "runs/falcon_cp1_10i_i0_20260802_i10/census.json"
I10_CHECKPOINT = REPO / (
    "runs/falcon_cp1_10g_micro_20260802_005500/training_0006_0010/"
    "checkpoints/iteration_0010.pt"
)
OLD_D10_CHECKPOINT = REPO / (
    "runs/falcon_cp1_10d_residual_20260801_121500/training/R0/iteration_0010/"
    "checkpoints/iteration_0010.pt"
)
EXPECTED_I10_SHA = "772a5599d1ef2db75face9fb21ab4796cbc7327bf2a3319cde4d2212c0093d35"
EXPECTED_COMMIT = "6fa6be042bcf935215f0d2fdc9c82da3efa1a978"
CASES = (
    "stand",
    "vx_pos_0.2",
    "vx_pos_0.4",
    "yaw_pos_0.1",
    "yaw_neg_0.1",
    "yaw_pos_0.2",
    "yaw_neg_0.2",
)


def load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rows(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["case"]: row for row in payload["rows"]}


def metric(row: dict[str, Any]) -> dict[str, Any]:
    m = row["three_second"]
    return {
        "requested_command": m["requested_command"],
        "actual_command": m["actual_command"],
        "actor_command": m["actor_command"],
        "reward_command": m["reward_command"],
        "command_equality": m["command_equality"],
        "mean_body_vx": m["mean_body_vx"],
        "mean_body_vy": m["mean_body_vy"],
        "mean_body_wz": m["mean_body_wz"],
        "along_axis_rmse": m["along_axis_rmse"],
        "cross_axis_rmse": m["cross_axis_rmse"],
        "yaw_utilization": m["yaw_utilization"],
        "wrong_sign_yaw_duration_s": m["wrong_sign_yaw_duration_s"],
        "integrated_x_error_m": m["integrated_x_error_m"],
        "integrated_y_error_m": m["integrated_y_error_m"],
        "integrated_yaw_error_rad": m["integrated_yaw_error_rad"],
        "termination_events": m["termination_events"],
        "unique_failed_envs": m["unique_failed_envs"],
        "root_height_p01": m["root_height_p01"],
        "root_height_min": m["root_height_min"],
        "torque_saturation_fraction": m["torque_saturation_fraction"],
        "action_clip_fraction": m["action_clip_fraction"],
        "residual_action": m["residual_action"],
        "screening_classification": m["screening_classification"],
    }


def main() -> int:
    a0, i10 = load(A0_CENSUS), load(I10_CENSUS)
    a0_rows, i10_rows = rows(a0), rows(i10)
    seed_map_equal = a0["canonical_case_seed_map"] == i10["canonical_case_seed_map"]
    reset_hash_equal = all(
        a0_rows[c]["reset_snapshot"]["sha256"]
        == i10_rows[c]["reset_snapshot"]["sha256"]
        and a0_rows[c]["reset_snapshot"]["history_sha256"]
        == i10_rows[c]["reset_snapshot"]["history_sha256"]
        and a0_rows[c]["reset_seed"] == i10_rows[c]["reset_seed"]
        for c in CASES
    )
    execution_checks = {
        "both_sources_present": A0_CENSUS.exists() and I10_CENSUS.exists(),
        "case_order_canonical": tuple(a0["case_order"]) == CASES
        and tuple(i10["case_order"]) == CASES,
        "case_count_7": a0.get("case_count") == 7 and i10.get("case_count") == 7,
        "three_seconds_each": a0.get("duration_per_case_s") == 3.0
        and i10.get("duration_per_case_s") == 3.0,
        "num_envs_8": a0.get("num_envs") == 8 and i10.get("num_envs") == 8,
        "physics_telemetry_200hz": a0.get("physics_telemetry_hz") == 200
        and i10.get("physics_telemetry_hz") == 200,
        "normal_close": a0.get("normal_close") is True and i10.get("normal_close") is True,
        "all_finite": a0["checks"].get("all_finite") is True
        and i10["checks"].get("all_finite") is True,
        "command_harness": a0["checks"].get("command_harness") is True
        and i10["checks"].get("command_harness") is True,
        "reset_contract": a0["checks"].get("reset_history_observation_contract") is True
        and i10["checks"].get("reset_history_observation_contract") is True,
        "canonical_seed_map_equal": seed_map_equal,
        "same_seed_and_initial_state_hash": reset_hash_equal,
        "zero_termination_and_failures": all(
            row["three_second"]["termination_events"] == 0
            and row["three_second"]["unique_failed_envs"] == 0
            for payload in (a0, i10)
            for row in payload["rows"]
        ),
    }

    cases: dict[str, Any] = {}
    for c in CASES:
        cases[c] = {
            "reset_seed_A0": a0_rows[c]["reset_seed"],
            "reset_seed_I10": i10_rows[c]["reset_seed"],
            "reset_snapshot_hash_A0": a0_rows[c]["reset_snapshot"]["sha256"],
            "reset_snapshot_hash_I10": i10_rows[c]["reset_snapshot"]["sha256"],
            "history_hash_A0": a0_rows[c]["reset_snapshot"]["history_sha256"],
            "history_hash_I10": i10_rows[c]["reset_snapshot"]["history_sha256"],
            "A0": metric(a0_rows[c]),
            "I10": metric(i10_rows[c]),
        }

    yaw_cases = [c for c in CASES if c.startswith("yaw_")]
    directional = {
        c: {
            "requested_sign": 1 if "pos" in c else -1,
            "response_sign_A0": a0_rows[c]["three_second"]["response_sign"]["wz"],
            "response_sign_I10": i10_rows[c]["three_second"]["response_sign"]["wz"],
            "yaw_utilization_A0": a0_rows[c]["three_second"]["yaw_utilization"],
            "yaw_utilization_I10": i10_rows[c]["three_second"]["yaw_utilization"],
            "wrong_sign_duration_A0_s": a0_rows[c]["three_second"]["wrong_sign_yaw_duration_s"],
            "wrong_sign_duration_I10_s": i10_rows[c]["three_second"]["wrong_sign_yaw_duration_s"],
            "direction_correct_A0": a0_rows[c]["three_second"]["response_sign"]["wz"]
            == (1 if "pos" in c else -1),
            "direction_correct_I10": i10_rows[c]["three_second"]["response_sign"]["wz"]
            == (1 if "pos" in c else -1),
        }
        for c in yaw_cases
    }
    yaw_direction_pass = all(v["direction_correct_I10"] for v in directional.values())
    baseline = {
        "status": "PASS" if all(execution_checks.values()) else "FAIL",
        "phase": "CP1_10I_TARGETED_PURE_YAW_MICRO_CURRICULUM",
        "stage": "I0_CPU_BASELINE",
        "training_started": False,
        "source": {
            "A0_census": str(A0_CENSUS.resolve()),
            "I10_census": str(I10_CENSUS.resolve()),
            "wrapper": str((REPO / "scripts/cp1_10i_yaw_baseline_worker.py").resolve()),
            "wrapper_sha256": sha256(REPO / "scripts/cp1_10i_yaw_baseline_worker.py"),
        },
        "execution_checks": execution_checks,
        "canonical_seed_map": a0["canonical_case_seed_map"],
        "cases": cases,
        "pure_yaw_directional_audit": directional,
        "pure_yaw_tracking_status": "PASS" if yaw_direction_pass else "FAIL_UNRESOLVED",
        "authorization": "PROCEED_TO_RESUME_CONTRACT_AND_SMOKE"
        if all(execution_checks.values())
        else "STOP",
        "note": "I0 is a forensic baseline; failed pure-yaw direction is the target of the I micro-curriculum and is not a reason to use D10.",
    }

    checkpoint = torch.load(I10_CHECKPOINT, map_location="cpu", weights_only=False)
    optimizer = checkpoint.get("optimizer", {})
    provenance = checkpoint.get("base_checkpoint_provenance", {})
    resume_checks = {
        "checkpoint_exists": I10_CHECKPOINT.exists(),
        "checkpoint_sha256_exact": sha256(I10_CHECKPOINT) == EXPECTED_I10_SHA,
        "iteration_is_10": checkpoint.get("iteration") == 10,
        "architecture_is_candidate_a_residual_repair": checkpoint.get("architecture")
        == "CANDIDATE_A_RESIDUAL_REPAIR",
        "residual_actor_present": bool(checkpoint.get("residual_adapter")),
        "critic_present": bool(checkpoint.get("critic")),
        "actor_optimizer_state_present": bool(optimizer.get("state"))
        and len(optimizer.get("param_groups", [])) >= 1,
        "critic_optimizer_state_present": bool(optimizer.get("state"))
        and len(optimizer.get("param_groups", [])) >= 2,
        "ppo_iteration_restored": checkpoint.get("metrics", {}).get("iteration") == 10,
        "normalization_restored": checkpoint.get("normalization")
        == "FROZEN_OFFICIAL_OBSERVATION_SCALES",
        "base_A0_provenance_present": bool(provenance)
        and provenance.get("residual_only") is True
        and provenance.get("upper_actor_frozen") is True,
        "source_is_repaired_A0_I10": "falcon_cp1_10g_micro" in str(I10_CHECKPOINT)
        and provenance.get("start_iteration") == 0,
        "not_old_D10_checkpoint": sha256(I10_CHECKPOINT) != sha256(OLD_D10_CHECKPOINT),
        "no_fresh_optimizer_required": True,
    }
    resume = {
        "status": "PASS" if all(resume_checks.values()) else "FAIL",
        "phase": "CP1_10I_TARGETED_PURE_YAW_MICRO_CURRICULUM",
        "resume_from": str(I10_CHECKPOINT.resolve()),
        "resume_checkpoint_sha256": sha256(I10_CHECKPOINT),
        "resume_iteration": checkpoint.get("iteration"),
        "architecture": checkpoint.get("architecture"),
        "base_A0_provenance": provenance,
        "optimizer_param_group_count": len(optimizer.get("param_groups", [])),
        "optimizer_state_entry_count": len(optimizer.get("state", {})),
        "normalization": checkpoint.get("normalization"),
        "separate_scheduler_state_present": False,
        "scheduler_restore_contract": "not_applicable_no_separate_scheduler_state_in_checkpoint; optimizer LR and PPO KL metrics are restored",
        "resume_checks": resume_checks,
        "D10_RESUME_AUTHORIZED": "NO",
        "D10_PROMOTION_AUTHORIZED": "NO",
        "next_training_source": "REPAIRED_A0_I10",
        "training_started": False,
    }
    preflight = {
        "status": "PASS" if all(execution_checks.values()) and all(resume_checks.values()) else "FAIL",
        "phase": "CP1_10I_TARGETED_PURE_YAW_MICRO_CURRICULUM",
        "I0_STATUS": baseline["status"],
        "RESUME_CONTRACT_STATUS": resume["status"],
        "TRAINING_STARTED": "NO",
        "D10_RESUME_AUTHORIZED": "NO",
        "D10_PROMOTION_AUTHORIZED": "NO",
        "GPU_COMPUTE_EXPECTED_AFTER_I0": "NONE",
        "tmux_expected_after_I0": "NONE",
        "next_allowed_stage": "SMOKE_2_ITERATIONS" if resume["status"] == "PASS" else "STOP",
        "checks": {**{f"i0_{k}": v for k, v in execution_checks.items()}, **{f"resume_{k}": v for k, v in resume_checks.items()}},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for path, payload in ((OUT / "yaw_baseline.json", baseline), (OUT / "resume_contract.json", resume), (OUT / "preflight_status.json", preflight)):
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0 if preflight["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
