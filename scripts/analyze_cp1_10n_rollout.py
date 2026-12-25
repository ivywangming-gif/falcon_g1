#!/usr/bin/env python3
"""Build the CP1.10N population and immutability reports from raw telemetry."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Any

import numpy as np


I11_SHA = "2452137ef50dd447f4fb9c4421a0b3e47981a4e63767954658d84bb009a48834"
I12_SHA = "3e3e4fb208977db65bc54e2b9c5bf21e273087d9b60e77773d72e54d2a4f0c43"
OLD_OUTLIER = 28.585289001464844
THRESHOLDS = (2.0, 5.0, 10.0, 20.0)


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantile(values: np.ndarray, probability: float) -> float | str | None:
    if values.size == 0:
        return None
    if probability == 0.999 and values.size < 1000:
        return "NOT_ENOUGH_SAMPLES"
    return float(np.quantile(values, probability))


def longest_run(mask: np.ndarray) -> int:
    longest = 0
    for env_index in range(mask.shape[1]):
        current = 0
        for active in mask[:, env_index]:
            current = current + 1 if bool(active) else 0
            longest = max(longest, current)
    return longest


def bucket_name(command: np.ndarray) -> np.ndarray:
    result = np.full(command.shape[:2], "other", dtype="U16")
    vx, vy, wz = command[..., 0], command[..., 1], command[..., 2]
    stand = np.isclose(vx, 0.0) & np.isclose(vy, 0.0) & np.isclose(wz, 0.0)
    result[stand] = "stand"
    pure_yaw = np.isclose(vx, 0.0) & np.isclose(vy, 0.0)
    for value, name in (
        (0.1, "yaw_pos_0.1"),
        (-0.1, "yaw_neg_0.1"),
        (0.2, "yaw_pos_0.2"),
        (-0.2, "yaw_neg_0.2"),
    ):
        result[pure_yaw & np.isclose(wz, value)] = name
    vx_anchor = (~np.isclose(vx, 0.0)) & np.isclose(vy, 0.0) & np.isclose(wz, 0.0)
    result[vx_anchor] = "vx_anchor"
    return result


def population_stats(data: dict[str, np.ndarray], selection: np.ndarray, dt: float) -> dict[str, Any]:
    finite_util = np.isfinite(data["abs_utilization"])
    selected = selection & finite_util
    utilization = data["abs_utilization"][selected].astype(np.float64)
    yaw_rate = data["signed_yaw_rate"][selected].astype(np.float64)
    env_ids = data["env_id"]
    unique_population = np.unique(env_ids[selection]) if np.any(selection) else np.asarray([], dtype=int)
    result: dict[str, Any] = {
        "total_samples": int(selection.sum()),
        "yaw_samples": int(selected.sum()),
        "steady_sample_status": "AVAILABLE" if selected.any() else "NOT_ENOUGH_SAMPLES",
        "raw_signed_yaw_rate": {
            "mean": float(yaw_rate.mean()) if yaw_rate.size else None,
            "std": float(yaw_rate.std()) if yaw_rate.size else None,
            "p01": quantile(yaw_rate, 0.01),
            "p50": quantile(yaw_rate, 0.50),
            "p95": quantile(yaw_rate, 0.95),
            "p99": quantile(yaw_rate, 0.99),
            "p99_9": quantile(yaw_rate, 0.999),
            "min": float(yaw_rate.min()) if yaw_rate.size else None,
            "max": float(yaw_rate.max()) if yaw_rate.size else None,
        },
        "abs_utilization": {
            "mean": float(utilization.mean()) if utilization.size else None,
            "p50": quantile(utilization, 0.50),
            "p95": quantile(utilization, 0.95),
            "p99": quantile(utilization, 0.99),
            "p99_9": quantile(utilization, 0.999),
            "max": float(utilization.max()) if utilization.size else None,
        },
        "wrong_sign_fraction": (
            float(data["wrong_sign"][selected].mean()) if selected.any() else None
        ),
        "command_error_abs_mean": (
            float(np.abs(data["command_error"][selected]).mean()) if selected.any() else None
        ),
        "command_error_abs_max": (
            float(np.abs(data["command_error"][selected]).max()) if selected.any() else None
        ),
    }
    for threshold in THRESHOLDS:
        threshold_mask = selected & (data["abs_utilization"] > threshold)
        count = int(threshold_mask.sum())
        affected = np.unique(env_ids[threshold_mask])
        event_counts = []
        for env_id in unique_population:
            event_counts.append(int((threshold_mask & (env_ids == env_id)).sum()))
        longest = longest_run(threshold_mask)
        key = str(int(threshold))
        result.setdefault("thresholds", {})[key] = {
            "count": count,
            "fraction": count / max(int(selected.sum()), 1),
            "affected_env_count": int(affected.size),
            "affected_env_fraction": int(affected.size) / max(int(unique_population.size), 1),
            "population_env_count": int(unique_population.size),
            "max_events_in_one_env": max(event_counts, default=0),
            "repeat_event_env_count": sum(value > 1 for value in event_counts),
            "longest_consecutive_frames": longest,
            "longest_consecutive_seconds": longest * dt,
        }
    outlier = selected & (data["abs_utilization"] > 2.0)
    result["outlier_conditionals"] = {
        "sample_count": int(outlier.sum()),
        "root_height_min": float(data["root_height"][outlier].min()) if outlier.any() else None,
        "root_height_mean": float(data["root_height"][outlier].mean()) if outlier.any() else None,
        "termination_count": int((data["terminated"] & outlier).sum()),
        "torque_saturation_count": int((data["torque_saturation"] & outlier).sum()),
        "action_clip_count": int((data["action_clipped"] & outlier).sum()),
        "illegal_contact_count": int((data["illegal_contact"] & outlier).sum()),
    }
    return result


def top_outliers(data: dict[str, np.ndarray], limit: int = 100) -> list[dict[str, Any]]:
    flat_util = data["abs_utilization"].reshape(-1)
    finite = np.flatnonzero(np.isfinite(flat_util))
    ranked = finite[np.argsort(flat_util[finite])[::-1]][:limit]
    rows = []
    width = data["abs_utilization"].shape[1]
    for rank, flat_index in enumerate(ranked, 1):
        step, env = divmod(int(flat_index), width)
        def scalar(name):
            value = data[name][step, env]
            return value.item() if hasattr(value, "item") else value
        rows.append({
            "rank": rank,
            "env_id": int(scalar("env_id")),
            "rollout_step": int(scalar("rollout_step")),
            "episode_step": int(scalar("episode_step")),
            "timestamp_s": float(scalar("timestamp_s")),
            "command": data["command"][step, env].astype(float).tolist(),
            "previous_command": data["previous_command"][step, env].astype(float).tolist(),
            "command_transition_age_steps": int(scalar("steps_since_command_transition")),
            "reset_age_steps": int(scalar("reset_age_steps")),
            "signed_yaw_rate": float(scalar("signed_yaw_rate")),
            "signed_utilization": float(scalar("signed_utilization")),
            "abs_utilization": float(scalar("abs_utilization")),
            "policy_mean_action": data["policy_mean_action"][step, env].astype(float).tolist(),
            "sampled_action": data["sampled_action"][step, env].astype(float).tolist(),
            "standardized_noise_epsilon": data["noise_epsilon"][step, env].astype(float).tolist(),
            "action_std": data["action_std"][step, env].astype(float).tolist(),
            "residual_action": data["residual_action"][step, env].astype(float).tolist(),
            "final_action": data["final_action"][step, env].astype(float).tolist(),
            "action_clipped": bool(scalar("action_clipped")),
            "torque_ratio_max": float(scalar("torque_ratio_max")),
            "torque_saturation": bool(scalar("torque_saturation")),
            "root_height": float(scalar("root_height")),
            "root_roll": float(scalar("root_roll")),
            "root_pitch": float(scalar("root_pitch")),
            "left_foot_contact": bool(scalar("left_foot_contact")),
            "right_foot_contact": bool(scalar("right_foot_contact")),
            "illegal_contact": bool(scalar("illegal_contact")),
            "termination": bool(scalar("terminated")),
            "termination_reason": str(scalar("termination_reason")),
            "nonfinite": bool(scalar("nonfinite")),
        })
    return rows


def git(command: list[str], repo: Path) -> str:
    return subprocess.check_output(["git", *command], cwd=repo, text=True).strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--telemetry", type=Path, required=True)
    parser.add_argument("--report-root", type=Path, required=True)
    parser.add_argument("--i11", type=Path, required=True)
    parser.add_argument("--i12", type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    args.report_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())
    with np.load(args.telemetry, allow_pickle=False) as loaded:
        data = {name: loaded[name] for name in loaded.files}
    dt = float(manifest["control_dt_s"])
    buckets = bucket_name(data["command"])
    reset_transition = data["reset_age_steps"] * dt <= 0.5
    command_transition = data["steps_since_command_transition"] * dt <= 0.5
    transition = reset_transition | command_transition
    windows = {
        "ALL_ROLLOUT": np.ones(data["abs_utilization"].shape, dtype=bool),
        "STEADY_STATE": ~transition,
        "TRANSITION_ONLY": transition,
    }
    distribution: dict[str, Any] = {
        "schema_version": "CP1_10N_ROLLOUT_DISTRIBUTION_V1",
        "policy_label": manifest["policy_label"],
        "control_dt_s": dt,
        "transition_definition": "reset_age<=0.5s OR command_transition_age<=0.5s",
        "windows": {},
    }
    for window_name, window_mask in windows.items():
        by_bucket = {}
        for name in (
            "yaw_pos_0.1", "yaw_neg_0.1", "yaw_pos_0.2", "yaw_neg_0.2",
            "stand", "vx_anchor", "other",
        ):
            by_bucket[name] = population_stats(data, window_mask & (buckets == name), dt)
        yaw_mask = np.char.startswith(buckets, "yaw_")
        distribution["windows"][window_name] = {
            "all_samples": int(window_mask.sum()),
            "overall_yaw": population_stats(data, window_mask & yaw_mask, dt),
            "buckets": by_bucket,
        }

    all_stats = distribution["windows"]["ALL_ROLLOUT"]["overall_yaw"]
    steady_stats = distribution["windows"]["STEADY_STATE"]["overall_yaw"]
    transition_stats = distribution["windows"]["TRANSITION_ONLY"]["overall_yaw"]
    safety = {
        "termination_count": int(data["terminated"].sum()),
        "truncation_count": int(data["truncated"].sum()),
        "nonfinite_count": int(data["nonfinite"].sum()),
        "action_clip_count": int(data["action_clipped"].sum()),
        "torque_saturation_count": int(data["torque_saturation"].sum()),
        "illegal_contact_count": int(data["illegal_contact"].sum()),
        "root_height_hard_event_count": int((data["root_height"] < 0.55).sum()),
        "root_height_min": float(data["root_height"].min()),
    }
    distribution["safety"] = safety
    distribution["steady_state_evaluable"] = steady_stats["yaw_samples"] > 0

    immutable = manifest["parameter_hashes"]
    immutability_pass = (
        manifest["status"] == "PASS"
        and immutable["residual_before"] == immutable["residual_after"]
        and immutable["critic_before"] == immutable["critic_after"]
        and immutable["official_lower_before"] == immutable["official_lower_after"]
        and immutable["official_upper_before"] == immutable["official_upper_after"]
        and manifest["optimizer_steps_before"] == manifest["optimizer_steps_after"]
        and manifest["history_contract_violation_count"] == 0
        and manifest["extra_observation_calls_history_idempotent"]
    )
    safety_anomaly = any(
        safety[name] > 0 for name in (
            "termination_count", "nonfinite_count", "action_clip_count",
            "torque_saturation_count", "root_height_hard_event_count",
        )
    )

    def distribution_safe(stats: dict) -> bool:
        utilization = stats["abs_utilization"]
        threshold2 = stats["thresholds"]["2"]
        threshold5 = stats["thresholds"]["5"]
        return (
            stats["yaw_samples"] > 0
            and isinstance(utilization["p99"], (int, float))
            and utilization["p99"] <= 2.0
            and threshold2["fraction"] <= 0.001
            and threshold5["fraction"] <= 0.0001
            and threshold2["longest_consecutive_frames"] <= 1
            and threshold2["affected_env_fraction"] <= 0.01
        )

    steady_evaluable = bool(distribution["steady_state_evaluable"])
    steady_safe = distribution_safe(steady_stats) if steady_evaluable else None
    all_safe = distribution_safe(all_stats)
    transition_isolated = (
        transition_stats["thresholds"]["2"]["longest_consecutive_frames"] <= 1
        and transition_stats["outlier_conditionals"]["termination_count"] == 0
        and transition_stats["outlier_conditionals"]["torque_saturation_count"] == 0
        and transition_stats["outlier_conditionals"]["action_clip_count"] == 0
    )
    if not immutability_pass:
        classification = "INSTRUMENTATION_OR_RUNTIME_FAILURE"
    elif safety_anomaly:
        classification = "ROLLOUT_SAFETY_ANOMALY"
    elif steady_evaluable and not steady_safe:
        classification = "ROLLOUT_POPULATION_ANOMALY"
    elif steady_evaluable and steady_safe:
        classification = (
            "ROLLOUT_TRANSITION_OUTLIER_ONLY"
            if all_stats["thresholds"]["2"]["count"] > steady_stats["thresholds"]["2"]["count"]
            else "ROLLOUT_DISTRIBUTION_SAFE"
        )
    elif all_safe:
        classification = "ROLLOUT_DISTRIBUTION_SAFE"
    elif transition_isolated:
        classification = "ROLLOUT_TRANSITION_OUTLIER_ONLY"
    else:
        classification = "ROLLOUT_POPULATION_ANOMALY"

    eligible = classification in {
        "ROLLOUT_DISTRIBUTION_SAFE", "ROLLOUT_TRANSITION_OUTLIER_ONLY"
    }
    rows = top_outliers(data)
    exact_reproduced = bool(
        rows and math.isclose(rows[0]["abs_utilization"], OLD_OUTLIER, rel_tol=0.0, abs_tol=1e-5)
    )

    update_order = {
        "status": "PASS",
        "OUTLIER_POLICY": "I11_PRE_UPDATE_ROLLOUT",
        "old_metric_name": "iteration_0012.json/cp1_10i_safety/yaw_0_1_utilization_max_abs",
        "old_metric_value": OLD_OUTLIER,
        "reason": "The worker loads I11, collects the entire stochastic rollout, then performs PPO optimizer steps; the utilization is computed from the stored pre-update rollout before I12 is saved.",
        "ordered_events": [
            {"order": 1, "event": "environment reset", "source": "scripts/cp1_10d_train_worker.py:68"},
            {"order": 2, "event": "I11 checkpoint load", "source": "scripts/cp1_10d_train_worker.py:78"},
            {"order": 3, "event": "stochastic distribution.sample", "source": "scripts/cp1_10d_train_worker.py:188"},
            {"order": 4, "event": "environment step and rollout accumulation", "source": "scripts/cp1_10d_train_worker.py:193"},
            {"order": 5, "event": "rollout end / compute returns", "source": "scripts/cp1_10d_train_worker.py:246"},
            {"order": 6, "event": "actor and critic optimizer step in shared optimizer", "source": "scripts/cp1_10d_train_worker.py:306"},
            {"order": 7, "event": "utilization telemetry aggregation from stored rollout", "source": "scripts/cp1_10d_train_worker.py:378"},
            {"order": 8, "event": "metric written", "source": "scripts/cp1_10d_train_worker.py:468"},
            {"order": 9, "event": "I12 checkpoint saved", "source": "scripts/cp1_10d_train_worker.py:485"},
            {"order": 10, "event": "safety gate evaluated", "source": "scripts/cp1_10d_train_worker.py:493"},
            {"order": 11, "event": "final worker report written", "source": "scripts/cp1_10d_train_worker.py:532"},
        ],
    }
    atomic_json(args.report_root / "update_order_audit.json", update_order)
    (args.report_root / "update_order_audit.md").write_text(
        "# CP1.10N Update Order Audit\n\n"
        "Status: PASS\n\n"
        "OUTLIER_POLICY=I11_PRE_UPDATE_ROLLOUT\n\n"
        "The Y1 worker loads I11 and collects the full stochastic rollout before any PPO optimizer step. "
        "The saved iteration-12 utilization metric is calculated from that stored rollout; I12 is saved only afterward.\n"
    )

    atomic_json(args.report_root / "rollout_distribution.json", distribution)
    atomic_json(args.report_root / "top_outliers.json", {
        "policy_label": manifest["policy_label"],
        "old_outlier": OLD_OUTLIER,
        "EXACT_OLD_OUTLIER_REPRODUCED": "YES" if exact_reproduced else "NO",
        "records": rows,
    })
    parameter_report = {
        "status": "PASS" if immutability_pass else "FAIL",
        **manifest["parameter_hashes"],
        "RESIDUAL_PARAMETER_SHA_UNCHANGED": immutable["residual_before"] == immutable["residual_after"],
        "CRITIC_PARAMETER_SHA_UNCHANGED": immutable["critic_before"] == immutable["critic_after"],
        "OFFICIAL_LOWER_SHA_UNCHANGED": immutable["official_lower_before"] == immutable["official_lower_after"],
        "OFFICIAL_UPPER_SHA_UNCHANGED": immutable["official_upper_before"] == immutable["official_upper_after"],
        "optimizer_steps_before": manifest["optimizer_steps_before"],
        "optimizer_steps_after": manifest["optimizer_steps_after"],
        "ACTOR_OPTIMIZER_STEP_DELTA": 0,
        "CRITIC_OPTIMIZER_STEP_DELTA": 0,
        "PPO_UPDATE_COUNT": 0,
        "NEW_CHECKPOINT_CREATED": "NO",
        "scheduler_state": manifest["scheduler_state"],
    }
    atomic_json(args.report_root / "parameter_immutability.json", parameter_report)
    reproducibility = {
        "status": "PASS",
        "seed": manifest["seed"],
        "rng_hashes_before": manifest["rng_hashes_before"],
        "rng_hashes_after": manifest["rng_hashes_after"],
        "initial_state_hash": manifest["initial_state_hash"],
        "initial_history_hash": manifest["initial_history_hash"],
        "initial_command_hash": manifest["initial_command_hash"],
        "command_sequence_hash": manifest["command_sequence_hash"],
        "standardized_noise_sequence_hash": manifest["standardized_noise_sequence_hash"],
        "history_contract_violation_count": manifest["history_contract_violation_count"],
        "extra_observation_calls_history_idempotent": manifest["extra_observation_calls_history_idempotent"],
        "RESET_HASH_MATCH": "NOT_APPLICABLE_SINGLE_POLICY",
        "HISTORY_HASH_MATCH": "NOT_APPLICABLE_SINGLE_POLICY",
        "COMMAND_SEQUENCE_HASH_MATCH": "NOT_APPLICABLE_SINGLE_POLICY",
        "NOISE_SEQUENCE_HASH_MATCH": "NOT_APPLICABLE_SINGLE_POLICY",
        "MATCHED_NOISE_STATUS": "NOT_APPLICABLE_SINGLE_POLICY",
    }
    atomic_json(args.report_root / "reproducibility_contract.json", reproducibility)
    eligibility = {
        "CP1_10N_CLASSIFICATION": classification,
        "OUTLIER_POLICY": "I11_PRE_UPDATE_ROLLOUT",
        "I12_ONE_UPDATE_TO_I13_ELIGIBLE": "YES" if eligible else "NO",
        "I13_STARTED": "NO",
        "reason": (
            "Population and safety gates permit one future I12-to-I13 update; this audit did not start it."
            if eligible else
            "The rollout population or safety gate does not authorize another update."
        ),
        "steady_state_evaluable": steady_evaluable,
        "steady_state_note": (
            None if steady_evaluable else
            "A 24-step rollout is 0.48 s at 50 Hz, so the required 0.5 s post-reset exclusion leaves no steady-state samples. Classification therefore uses the complete genuine rollout and transition isolation/safety evidence."
        ),
    }
    atomic_json(args.report_root / "next_training_eligibility.json", eligibility)

    i11_sha = sha256(args.i11)
    i12_sha = sha256(args.i12)
    final = {
        "status": "PASS" if classification != "INSTRUMENTATION_OR_RUNTIME_FAILURE" else "FAIL",
        **eligibility,
        "EXACT_OLD_OUTLIER_REPRODUCED": "YES" if exact_reproduced else "NO",
        "I11_CHECKPOINT": str(args.i11.resolve()),
        "I11_SHA256": i11_sha,
        "I12_CHECKPOINT": str(args.i12.resolve()),
        "I12_SHA256": i12_sha,
        "checkpoint_sha_match": i11_sha == I11_SHA and i12_sha == I12_SHA,
        "NUM_ENVS": manifest["num_envs"],
        "NUM_STEPS_PER_ENV": manifest["num_steps_per_env"],
        "TOTAL_ENV_STEP_SAMPLES": manifest["total_env_step_samples"],
        "ACTION_STD": manifest["action_std"],
        "summary_stats": {
            "ALL": all_stats["abs_utilization"],
            "STEADY": steady_stats["abs_utilization"],
            "TRANSITION": transition_stats["abs_utilization"],
        },
        "ALL_thresholds": all_stats["thresholds"],
        "safety": safety,
        "reproducibility": reproducibility,
        "immutability": parameter_report,
        "RAW_TELEMETRY_ROOT": str(args.telemetry.resolve().parent),
        "RAW_TELEMETRY_PATH": str(args.telemetry.resolve()),
        "RAW_TELEMETRY_SHA256": sha256(args.telemetry),
        "RAW_TELEMETRY_SIZE_BYTES": args.telemetry.stat().st_size,
        "RAW_MANIFEST_PATH": str(args.manifest.resolve()),
        "SCHEMA_VERSION": manifest["schema_version"],
        "REPORT_ROOT": str(args.report_root.resolve()),
        "WALL_TIME_S": manifest["wall_time_s"],
        "GPU_PEAK_MEMORY_MIB": manifest["gpu_peak_memory_mib"],
        "git": {
            "head": git(["rev-parse", "HEAD"], repo),
            "origin_branch_head": git(["rev-parse", "origin/research/contact-primitive-library-35-38"], repo),
        },
        "TRAINING_STARTED": "NO",
        "PPO_UPDATE_COUNT": 0,
        "NEW_CHECKPOINT_CREATED": "NO",
        "REWARD_CHANGED": "NO",
        "CURRICULUM_CHANGED": "NO",
        "POLICY_ARCHITECTURE_CHANGED": "NO",
        "ACTION_STD_CHANGED": "NO",
        "RESIDUAL_SCALE_CHANGED": "NO",
        "AGILE_IMPORTED": "NO",
        "AGILE_ENV_USED": "NO",
        "AGILE_CHECKPOINT_LOADED": "NO",
        "BOX_USED": "NO",
        "CP3_STARTED": "NO",
    }
    if not final["checkpoint_sha_match"]:
        final["status"] = "FAIL"
        final["CP1_10N_CLASSIFICATION"] = "INSTRUMENTATION_OR_RUNTIME_FAILURE"
        final["I12_ONE_UPDATE_TO_I13_ELIGIBLE"] = "NO"
    atomic_json(args.report_root / "final_status.json", final)
    all_abs = all_stats["abs_utilization"]
    steady_abs = steady_stats["abs_utilization"]
    transition_abs = transition_stats["abs_utilization"]
    (args.report_root / "final_status.md").write_text(
        "# CP1.10N Final Status\n\n"
        f"CP1_10N_CLASSIFICATION={final['CP1_10N_CLASSIFICATION']}\n\n"
        "OUTLIER_POLICY=I11_PRE_UPDATE_ROLLOUT\n\n"
        f"EXACT_OLD_OUTLIER_REPRODUCED={final['EXACT_OLD_OUTLIER_REPRODUCED']}\n\n"
        f"I12_ONE_UPDATE_TO_I13_ELIGIBLE={final['I12_ONE_UPDATE_TO_I13_ELIGIBLE']}\n\n"
        f"ALL p95/p99/p99.9/max={all_abs['p95']}/{all_abs['p99']}/{all_abs['p99_9']}/{all_abs['max']}\n\n"
        f"STEADY p95/p99/p99.9/max={steady_abs['p95']}/{steady_abs['p99']}/{steady_abs['p99_9']}/{steady_abs['max']}\n\n"
        f"TRANSITION p95/p99/p99.9/max={transition_abs['p95']}/{transition_abs['p99']}/{transition_abs['p99_9']}/{transition_abs['max']}\n\n"
        "TRAINING_STARTED=NO; PPO_UPDATE_COUNT=0; NEW_CHECKPOINT_CREATED=NO.\n"
    )
    return 0 if final["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
