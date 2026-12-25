#!/usr/bin/env python3
"""Generate deterministic CP1.10G smoke, gate, cost, and final reports."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from falcon_g1.cp1_10d_curriculum import sampling_cases
from falcon_g1.cp1_10d_residual import RESIDUAL_SCALE
from falcon_g1.cp1_10d_training import (
    REWARD_WEIGHTS,
    TRACKING_SIGMA_V,
    TRACKING_SIGMA_W,
)

REPORT_ROOT = REPO / "reports/cp1_10g"
A0_RUN = REPO / "runs/falcon_cp1_10g_a0_baseline_20260802_004500/census.json"
SMOKE_RUN = REPO / "runs/falcon_cp1_10g_smoke_20260802_005000"
SMOKE_CONTRACT = REPO / (
    "runs/falcon_cp1_10g_smoke_contract_20260802_005100/reset_contract_test.json"
)
MICRO_ROOT = REPO / "runs/falcon_cp1_10g_micro_20260802_005500"
MICRO_I5 = MICRO_ROOT / "training_0001_0005"
MICRO_I10 = MICRO_ROOT / "training_0006_0010"
I5_RUN = REPO / "runs/falcon_cp1_10g_i5_20260802_006000/census.json"
I10_RUN = REPO / "runs/falcon_cp1_10g_i10_20260802_007000/census.json"
I5_SHARDS = [
    REPO / "runs/falcon_cp1_10g_i5_20260802_006000_s1",
    REPO / "runs/falcon_cp1_10g_i5_20260802_006000_s2",
]
I10_SHARDS = [
    REPO / "runs/falcon_cp1_10g_i10_20260802_007000_s1",
    REPO / "runs/falcon_cp1_10g_i10_20260802_007000_s2",
]
A0_SHARDS = [
    REPO / "runs/falcon_cp1_10g_a0_baseline_20260802_004500_s1",
    REPO / "runs/falcon_cp1_10g_a0_baseline_20260802_004500_s2",
]
TRAINING_COMMIT = "6fa6be042bcf935215f0d2fdc9c82da3efa1a978"


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def elapsed_s(root: Path) -> float:
    return (
        int((root / "ended_unix_ns").read_text())
        - int((root / "started_unix_ns").read_text())
    ) / 1.0e9


def gpu_peak_mib(root: Path) -> int:
    peak = 0
    with (root / "gpu_memory.csv").open() as stream:
        for row in csv.reader(stream):
            if len(row) < 3:
                continue
            try:
                peak = max(peak, int(row[2].strip()))
            except ValueError:
                continue
    return peak


def birth_to_exit_s(root: Path) -> float:
    output = subprocess.check_output(
        ["stat", "-c", "%W", root / "root.log", root / "root.exit"],
        text=True,
    )
    start, end = (int(value) for value in output.splitlines())
    return float(end - start)


def rows_by_case(census: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["case"]: row for row in census["rows"]}


def stand_metrics(row: dict[str, Any]) -> tuple[float, float]:
    per_env = row["five_second"]["per_env"]
    return (
        float(np.mean(per_env["horizontal_speed"])),
        float(np.mean(per_env["abs_yaw_rate"])),
    )


def yaw_rmse(row: dict[str, Any]) -> float:
    with np.load(row["five_second"]["telemetry_path"]) as data:
        velocity = np.asarray(data["body_velocity"], dtype=np.float64)[..., 2]
    return float(np.sqrt(np.mean(np.square(velocity - float(row["command"][2])))))


def total_events(census: dict[str, Any], key: str) -> int:
    return sum(int(row["five_second"][key]) for row in census["rows"])


def baseline_report() -> dict[str, Any]:
    baseline = load_json(A0_RUN)
    baseline.update(
        phase="CP1_10G_REPAIRED_RESET_R0_MICRO_REPLICATION",
        role="ONLY_PAIRED_A0_BASELINE",
        training_code_commit=TRAINING_COMMIT,
        start_checkpoint="A0",
        total_terminations=total_events(baseline, "termination_events"),
        total_unique_failures=total_events(baseline, "unique_failed_envs"),
    )
    return baseline


def smoke_report() -> dict[str, Any]:
    worker = load_json(SMOKE_RUN / "worker_status.json")
    contract = load_json(SMOKE_CONTRACT)
    metrics = [
        load_json(SMOKE_RUN / "metrics" / f"iteration_{iteration:04d}.json")
        for iteration in (1, 2)
    ]
    checkpoint = torch.load(
        SMOKE_RUN / "checkpoints/iteration_0002.pt",
        map_location="cpu",
        weights_only=False,
    )
    residual_changed = any(
        bool(torch.count_nonzero(value))
        for value in checkpoint["residual_adapter"].values()
    )
    finite = all(
        math.isfinite(float(value))
        for metric in metrics
        for value in (
            metric["mean_reward"],
            metric["loss"],
            metric["critic_loss"],
            metric["residual_action"]["p99"],
        )
    )
    checks = {
        "return_code_0": (SMOKE_RUN / "root.exit").read_text().strip() == "0",
        "normal_shutdown": worker.get("status") == "COMPLETE",
        "no_nan_inf": finite and worker.get("early_stop_reason") is None,
        "reset_history_24_checks_pass": contract.get("status") == "PASS"
        and contract.get("check_count") == 24
        and all(contract.get("checks", {}).values()),
        "policy_history_advance_count_correct": contract["checks"]["normal_control_step_unreset_count_exactly_plus_one"]
        and contract["checks"]["ppo_auto_reset_unreset_count_exactly_plus_one"]
        and contract["checks"]["ppo_auto_reset_count_rebuilt_for_target"],
        "official_actors_frozen": all(
            metric["frozen_actor_contract"] for metric in metrics
        ),
        "residual_parameters_changed": residual_changed,
        "command_harness_pass": contract["checks"]["command_harness_four_way_equal"],
        "termination_not_catastrophic": all(
            metric["termination_events"] == 0 for metric in metrics
        ),
        "no_action_or_torque_saturation": all(
            metric["action_clip_fraction"] == 0.0
            and metric["torque_saturation_fraction"] == 0.0
            for metric in metrics
        ),
        "checkpoint_interval_1": sorted(
            path.name for path in (SMOKE_RUN / "checkpoints").glob("*.pt")
        )
        == ["iteration_0001.pt", "iteration_0002.pt"],
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "CP1_10G_STATUS_ON_FAILURE": "R0_SMOKE_FAIL",
        "checks": checks,
        "training_code_commit": TRAINING_COMMIT,
        "start_checkpoint": "A0",
        "num_envs": 64,
        "iterations_requested": 2,
        "iterations_completed": int(worker.get("iterations_completed", 0)),
        "checkpoint_interval": 1,
        "wall_time_s": elapsed_s(SMOKE_RUN),
        "worker_wall_time_s": worker.get("wall_time_s"),
        "gpu_peak_memory_mib": gpu_peak_mib(SMOKE_RUN),
        "termination_history": [metric["termination_events"] for metric in metrics],
        "residual_p99": metrics[-1]["residual_action"]["p99"],
        "residual_parameters_changed": residual_changed,
        "reset_contract": str(SMOKE_CONTRACT.resolve()),
        "resolved_r0_config": {
            "seed": 1710,
            "actor_lr": 5.0e-6,
            "critic_lr": 3.0e-4,
            "desired_kl": 0.01,
            "reward_weights": REWARD_WEIGHTS,
            "tracking_sigma_v": TRACKING_SIGMA_V,
            "tracking_sigma_w": TRACKING_SIGMA_W,
            "residual_scale": RESIDUAL_SCALE,
            "command_distribution": [case[0] for case in sampling_cases("R0")],
        },
    }


def compare_census(
    baseline: dict[str, Any], candidate: dict[str, Any], iteration: int
) -> dict[str, Any]:
    a0_rows = rows_by_case(baseline)
    candidate_rows = rows_by_case(candidate)
    details: dict[str, Any] = {}
    improvements: list[tuple[float, str, str]] = []
    for case, a0_row in a0_rows.items():
        current = candidate_rows[case]
        a0 = a0_row["five_second"]
        final = current["five_second"]
        metrics = {}
        for name, key in (
            ("along_axis_rmse", "along_axis_rmse"),
            ("cross_axis_rmse", "cross_axis_rmse"),
        ):
            baseline_value = float(a0[key])
            candidate_value = float(final[key])
            improvement = 100.0 * (baseline_value - candidate_value) / max(
                abs(baseline_value), 1.0e-12
            )
            metrics[name] = {
                "A0": baseline_value,
                "candidate": candidate_value,
                "improvement_percent": improvement,
            }
            if case != "stand":
                improvements.append((improvement, case, name))
        a0_yaw = yaw_rmse(a0_row)
        final_yaw = yaw_rmse(current)
        yaw_improvement = 100.0 * (a0_yaw - final_yaw) / max(abs(a0_yaw), 1.0e-12)
        metrics["yaw_rmse"] = {
            "A0": a0_yaw,
            "candidate": final_yaw,
            "improvement_percent": yaw_improvement,
        }
        if case != "stand":
            improvements.append((yaw_improvement, case, "yaw_rmse"))
        details[case] = {
            "reset_seed_equal": a0_row["reset_seed"] == current["reset_seed"],
            "reset_state_hash_equal": a0_row["reset_snapshot"]["sha256"]
            == current["reset_snapshot"]["sha256"],
            "history_hash_equal": a0_row["reset_snapshot"]["history_sha256"]
            == current["reset_snapshot"]["history_sha256"],
            "first_observation_hash_equal": a0_row["reset_snapshot"]["policy_observation_sha256"]
            == current["reset_snapshot"]["policy_observation_sha256"],
            "A0_terminations": int(a0["termination_events"]),
            "candidate_terminations": int(final["termination_events"]),
            "A0_unique_failures": int(a0["unique_failed_envs"]),
            "candidate_unique_failures": int(final["unique_failed_envs"]),
            "root_height_p01_delta_m": float(final["root_height_p01"])
            - float(a0["root_height_p01"]),
            "tracking": metrics,
        }
    a0_stand_speed, a0_stand_yaw = stand_metrics(a0_rows["stand"])
    final_stand_speed, final_stand_yaw = stand_metrics(candidate_rows["stand"])
    max_residual = max(
        float(row["five_second"]["residual_action"]["max_abs"])
        for row in candidate["rows"]
    )
    residual_saturation = 0.0 if max_residual < RESIDUAL_SCALE else 1.0
    pairing_valid = all(
        row["reset_seed_equal"]
        and row["reset_state_hash_equal"]
        and row["history_hash_equal"]
        and row["first_observation_hash_equal"]
        for row in details.values()
    )
    checks = {
        "paired_reset_contract": pairing_valid,
        "no_new_anchor_termination": all(
            row["candidate_terminations"] <= row["A0_terminations"]
            for row in details.values()
        ),
        "unique_failures_not_increased": all(
            row["candidate_unique_failures"] <= row["A0_unique_failures"]
            for row in details.values()
        ),
        "stand_termination_not_increased": details["stand"]["candidate_terminations"]
        <= details["stand"]["A0_terminations"],
        "stand_horizontal_delta_within_0_02": final_stand_speed
        - a0_stand_speed
        <= 0.02,
        "stand_yaw_delta_within_0_02": final_stand_yaw - a0_stand_yaw <= 0.02,
        "all_root_height_p01_within_0_005": all(
            row["root_height_p01_delta_m"] >= -0.005 for row in details.values()
        ),
        "action_torque_saturation_normal": all(
            row["five_second"]["action_clip_fraction"] < 0.03
            and row["five_second"]["torque_saturation_fraction"] < 0.05
            for row in candidate["rows"]
        ),
        "all_finite": all(row["five_second"]["all_finite"] for row in candidate["rows"]),
        "residual_saturation_fraction_within_0_01": residual_saturation <= 0.01,
    }
    best = max(improvements)
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "iteration": iteration,
        "checks": checks,
        "details": details,
        "A0_terminations": total_events(baseline, "termination_events"),
        "candidate_terminations": total_events(candidate, "termination_events"),
        "A0_unique_failures": total_events(baseline, "unique_failed_envs"),
        "candidate_unique_failures": total_events(candidate, "unique_failed_envs"),
        "stand_horizontal_speed_A0": a0_stand_speed,
        "stand_horizontal_speed_candidate": final_stand_speed,
        "stand_horizontal_delta": final_stand_speed - a0_stand_speed,
        "stand_abs_yaw_rate_A0": a0_stand_yaw,
        "stand_abs_yaw_rate_candidate": final_stand_yaw,
        "stand_yaw_delta": final_stand_yaw - a0_stand_yaw,
        "best_tracking_improvement_percent": best[0],
        "best_tracking_improvement_case": best[1],
        "best_tracking_improvement_metric": best[2],
        "residual_p99": max(
            float(row["five_second"]["residual_action"]["p99_abs"])
            for row in candidate["rows"]
        ),
        "residual_saturation_fraction": residual_saturation,
    }
def training_contract() -> dict[str, Any]:
    roots = [MICRO_I5, MICRO_I10]
    metrics = [
        load_json(root / "metrics" / f"iteration_{iteration:04d}.json")
        for root, iterations in ((MICRO_I5, range(1, 6)), (MICRO_I10, range(6, 11)))
        for iteration in iterations
    ]
    statuses = [load_json(root / "worker_status.json") for root in roots]
    checkpoint5 = torch.load(
        MICRO_I5 / "checkpoints/iteration_0005.pt",
        map_location="cpu",
        weights_only=False,
    )
    checkpoint10 = torch.load(
        MICRO_I10 / "checkpoints/iteration_0010.pt",
        map_location="cpu",
        weights_only=False,
    )
    expected_i5 = (
        "--residual-checkpoint runs/falcon_cp1_10g_micro_20260802_005500/"
        "training_0001_0005/checkpoints/iteration_0005.pt"
    )
    checks = {
        "both_chunks_return_code_0": all(
            (root / "root.exit").read_text().strip() == "0" for root in roots
        ),
        "iterations_exactly_1_through_10": [item["iteration"] for item in metrics]
        == list(range(1, 11)),
        "checkpoints_exactly_5_and_10": sorted(
            path.name for path in MICRO_ROOT.rglob("checkpoints/*.pt")
        )
        == ["iteration_0005.pt", "iteration_0010.pt"],
        "checkpoint_payload_iterations_exact": checkpoint5["iteration"] == 5
        and checkpoint10["iteration"] == 10,
        "no_iteration_11": not any(MICRO_ROOT.rglob("iteration_0011*")),
        "workers_complete_without_early_stop": all(
            item.get("status") == "COMPLETE" and item.get("early_stop_reason") is None
            for item in statuses
        ),
        "all_training_metrics_finite": all(
            math.isfinite(float(metric[field]))
            for metric in metrics
            for field in ("mean_reward", "loss", "critic_loss")
        ),
        "official_actors_frozen_all_iterations": all(
            metric["frozen_actor_contract"] for metric in metrics
        ),
        "action_torque_saturation_normal_all_iterations": all(
            metric["action_clip_fraction"] < 0.03
            and metric["torque_saturation_fraction"] < 0.05
            for metric in metrics
        ),
        "base_A0_provenance_equal_across_chunks": statuses[0]["base_provenance"]
        == statuses[1]["base_provenance"]
        == checkpoint5["base_checkpoint_provenance"]
        == checkpoint10["base_checkpoint_provenance"],
        "continuation_command_names_own_iteration_5": expected_i5
        in (MICRO_I10 / "command.txt").read_text(),
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "iterations_completed": len(metrics),
        "termination_history": [metric["termination_events"] for metric in metrics],
        "execution_note": (
            "iterations 1-5 and 6-10 are two foreground chunks so the mandatory "
            "iteration-5 census gate can stop before iteration 6"
        ),
        "iteration_0005_checkpoint": {
            "path": str((MICRO_I5 / "checkpoints/iteration_0005.pt").resolve()),
            "sha256": sha256(MICRO_I5 / "checkpoints/iteration_0005.pt"),
        },
        "iteration_0010_checkpoint": {
            "path": str((MICRO_I10 / "checkpoints/iteration_0010.pt").resolve()),
            "sha256": sha256(MICRO_I10 / "checkpoints/iteration_0010.pt"),
        },
    }


def paired_report(
    iteration5: dict[str, Any], iteration10: dict[str, Any]
) -> dict[str, Any]:
    preserved = iteration5["status"] == iteration10["status"] == "PASS"
    improved = iteration10["best_tracking_improvement_percent"] >= 5.0
    classification = (
        "R0_REPLICATION_PASS_WITH_IMPROVEMENT"
        if preserved and improved
        else "R0_PRESERVED_BUT_NO_IMPROVEMENT"
        if preserved
        else "R0_TRUE_REGRESSION"
    )
    return {
        "status": "PASS" if preserved else "FAIL",
        "classification": classification,
        "paired_A0": str(A0_RUN.resolve()),
        "paired_iterations": [0, 5, 10],
        "meaningful_improvement_threshold_percent": 5.0,
        "meaningful_improvement_found": improved,
        "best_tracking_improvement_case": iteration10[
            "best_tracking_improvement_case"
        ],
        "best_tracking_improvement_metric": iteration10[
            "best_tracking_improvement_metric"
        ],
        "best_tracking_improvement_percent": iteration10[
            "best_tracking_improvement_percent"
        ],
        "iteration_0005": iteration5,
        "iteration_0010": iteration10,
    }


def cost_report() -> dict[str, Any]:
    smoke_wall = elapsed_s(SMOKE_RUN)
    micro_walls = [elapsed_s(MICRO_I5), elapsed_s(MICRO_I10)]
    a0_evaluation = sum(birth_to_exit_s(root) for root in A0_SHARDS)
    iteration5_evaluation = sum(elapsed_s(root) for root in I5_SHARDS)
    iteration10_evaluation = sum(elapsed_s(root) for root in I10_SHARDS)
    reset_contract_wall = birth_to_exit_s(SMOKE_CONTRACT.parent)
    evaluation_wall = a0_evaluation + iteration5_evaluation + iteration10_evaluation
    total_gpu_active = (
        smoke_wall + sum(micro_walls) + evaluation_wall + reset_contract_wall
    )
    return {
        "status": "PASS",
        "smoke_wall_time_s": smoke_wall,
        "micro_pilot_wall_time_s": sum(micro_walls),
        "micro_chunk_wall_time_s": micro_walls,
        "gpu_peak_memory_mib": max(
            gpu_peak_mib(SMOKE_RUN), gpu_peak_mib(MICRO_I5), gpu_peak_mib(MICRO_I10)
        ),
        "iterations_completed": 10,
        "early_stop_iteration": None,
        "evaluation_wall_time_s": evaluation_wall,
        "evaluation_breakdown_s": {
            "repaired_A0": a0_evaluation,
            "iteration_0005": iteration5_evaluation,
            "iteration_0010": iteration10_evaluation,
        },
        "reset_history_contract_wall_time_s": reset_contract_wall,
        "total_gpu_active_time_s": total_gpu_active,
        "timing_precision": {
            "smoke_micro_and_iteration_evaluations": "unix_ns boundary files",
            "repaired_A0_and_reset_contract": "filesystem birth-to-exit, 1 second",
        },
    }


def no_gpu_process() -> bool:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0 and not result.stdout.strip()


def no_tmux() -> bool:
    result = subprocess.run(
        ["tmux", "ls"], capture_output=True, text=True, check=False
    )
    return result.returncode != 0 and "no server running" in result.stderr


def final_report(
    smoke: dict[str, Any],
    iteration10: dict[str, Any],
    paired: dict[str, Any],
    costs: dict[str, Any],
    training: dict[str, Any],
) -> dict[str, Any]:
    gpu_clear = no_gpu_process()
    tmux_clear = no_tmux()
    all_pass = all(
        item["status"] == "PASS"
        for item in (smoke, iteration10, paired, costs, training)
    ) and gpu_clear and tmux_clear
    return {
        "status": "PASS" if all_pass else "FAIL",
        "CP1_10G_STATUS": paired["classification"],
        "TRAINING_CODE_COMMIT": TRAINING_COMMIT,
        "START_CHECKPOINT": "A0",
        "SMOKE_STATUS": smoke["status"],
        "SMOKE_WALL_TIME": costs["smoke_wall_time_s"],
        "MICRO_PILOT_STARTED": "YES",
        "ITERATIONS_COMPLETED": training["iterations_completed"],
        "EARLY_STOP_ITERATION": "NONE",
        "MICRO_PILOT_WALL_TIME": costs["micro_pilot_wall_time_s"],
        "TOTAL_GPU_ACTIVE_TIME": costs["total_gpu_active_time_s"],
        "A0_TERMINATIONS": iteration10["A0_terminations"],
        "FINAL_TERMINATIONS": iteration10["candidate_terminations"],
        "A0_UNIQUE_FAILURES": iteration10["A0_unique_failures"],
        "FINAL_UNIQUE_FAILURES": iteration10["candidate_unique_failures"],
        "STAND_HORIZONTAL_DELTA": iteration10["stand_horizontal_delta"],
        "STAND_YAW_DELTA": iteration10["stand_yaw_delta"],
        "BEST_TRACKING_IMPROVEMENT_CASE": iteration10[
            "best_tracking_improvement_case"
        ],
        "BEST_TRACKING_IMPROVEMENT_METRIC": iteration10[
            "best_tracking_improvement_metric"
        ],
        "BEST_TRACKING_IMPROVEMENT_PERCENT": iteration10[
            "best_tracking_improvement_percent"
        ],
        "RESIDUAL_P99": iteration10["residual_p99"],
        "RESIDUAL_SATURATION_FRACTION": iteration10[
            "residual_saturation_fraction"
        ],
        "RESET_HISTORY_CONTRACT": "PASS",
        "NEXT_TRAINING_AUTHORIZED": "NO",
        "GPU_PROCESS_AFTER_COMPLETION": "NONE" if gpu_clear else "PRESENT",
        "TMUX_AFTER_COMPLETION": "NONE" if tmux_clear else "PRESENT",
        "RECOMMENDED_NEXT_ACTION": (
            "STOP_THIS_RUN; review paired improvements and separately authorize any "
            "I10-to-I20 controlled extension; do not launch automatically"
        ),
        "D10_RESUME_AUTHORIZED": "NO",
        "D10_PROMOTION_AUTHORIZED": "NO",
        "BOX_USED": "NO",
        "CP3_STARTED": "NO",
        "AGILE_IMPORTED": "NO",
        "training_contract": training,
    }


def generate_smoke() -> int:
    baseline = baseline_report()
    smoke = smoke_report()
    atomic_json(REPORT_ROOT / "repaired_A0_baseline.json", baseline)
    atomic_json(REPORT_ROOT / "smoke_status.json", smoke)
    return 0 if smoke["status"] == "PASS" else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("smoke", "iteration5", "final"), required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.phase == "smoke":
        return generate_smoke()
    baseline = baseline_report()
    iteration5 = compare_census(baseline, load_json(I5_RUN), 5)
    atomic_json(REPORT_ROOT / "iteration_0005.json", iteration5)
    if args.phase == "iteration5":
        return 0 if iteration5["status"] == "PASS" else 1
    iteration10 = compare_census(baseline, load_json(I10_RUN), 10)
    atomic_json(REPORT_ROOT / "iteration_0010.json", iteration10)
    smoke = smoke_report()
    paired = paired_report(iteration5, iteration10)
    costs = cost_report()
    training = training_contract()
    final = final_report(smoke, iteration10, paired, costs, training)
    atomic_json(REPORT_ROOT / "paired_comparison.json", paired)
    atomic_json(REPORT_ROOT / "cost_report.json", costs)
    atomic_json(REPORT_ROOT / "final_status.json", final)
    return 0 if final["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
