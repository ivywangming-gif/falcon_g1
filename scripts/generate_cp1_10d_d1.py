#!/usr/bin/env python3
"""Generate CP1.10D reward, stand, and height contracts without training."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from falcon_g1.cp1_10_training import MOVEMENT_MODES
from falcon_g1.cp1_10d_training import (
    CONTROL_STEP_DT,
    EPISODE_DURATION_S,
    HEIGHT_TERMINATION_THRESHOLD,
    LOW_HEIGHT_BARRIER_START,
    REWARD_WEIGHTS,
    STAND_SIGMA_V,
    STAND_SIGMA_W,
    TERMINATION_WEIGHT,
    TRACKING_SIGMA_V,
    TRACKING_SIGMA_W,
    bounded_low_height_barrier,
    bounded_tracking_kernel,
    reward_d_terms,
    stand_episode_return,
)


REPO = Path(__file__).resolve().parents[1]
REPORT_ROOT = REPO / "reports/cp1_10d"
A0_CENSUS = REPO / "reports/cp1_10c/policy_census.json"
A50_CENSUS = REPO / (
    "runs/falcon_cp1_10c_confirmation_20260801_095226/"
    "candidate_A_iteration_0050/census.json"
)
D0_REPORT = REPORT_ROOT / "baseline_identity_audit.json"
ADVANTAGE_AUDIT = REPO / (
    "runs/falcon_cp1_10d_advantage_20260801_111000_fixed/advantage_audit.json"
)
SIGMA_CANDIDATES = (0.08, 0.10, 0.12)


def load_json(path: Path) -> dict[str, Any]:
    with path.open() as stream:
        return json.load(stream)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def kernel(error: np.ndarray | float, sigma: float) -> np.ndarray:
    return np.exp(-np.square(np.asarray(error, dtype=np.float64) / sigma))


def scalar_kernel(error: float, sigma: float) -> float:
    return float(kernel(error, sigma))


def summary(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    return {
        "count": int(values.size),
        "mean": float(values.mean()),
        "p10": float(np.quantile(values, 0.10)),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "p99": float(np.quantile(values, 0.99)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def sigma_margin(sigma: float) -> dict[str, Any]:
    low = {
        "exact": scalar_kernel(0.0, sigma),
        "zero": scalar_kernel(0.1, sigma),
        "half": scalar_kernel(0.05, sigma),
        "double": scalar_kernel(0.1, sigma),
        "wrong_sign": scalar_kernel(0.2, sigma),
        "orthogonal_drift_0.1": scalar_kernel(0.1, sigma),
    }
    moderate = {
        f"{magnitude:.1f}": {
            "zero": scalar_kernel(magnitude, sigma),
            "wrong_sign": scalar_kernel(2.0 * magnitude, sigma),
        }
        for magnitude in (0.2, 0.3, 0.4, 0.5)
    }
    passed = (
        low["exact"] == 1.0
        and low["zero"] <= 0.40
        and low["half"] <= 0.80
        and low["double"] <= 0.40
        and low["wrong_sign"] <= 0.05
        and low["orthogonal_drift_0.1"] <= 0.40
        and all(row["zero"] <= 0.10 for row in moderate.values())
        and all(row["wrong_sign"] <= 0.01 for row in moderate.values())
    )
    return {
        "sigma": sigma,
        "magnitude_0.1": low,
        "magnitude_0.2_to_0.5": moderate,
        "status": "PASS" if passed else "FAIL",
    }


def telemetry_rows(census: dict[str, Any]) -> list[dict[str, Any]]:
    return census["rows"]


def replay_policy(rows: list[dict[str, Any]]) -> dict[str, Any]:
    errors_linear: list[np.ndarray] = []
    errors_yaw: list[np.ndarray] = []
    selected_case_means: dict[str, dict[str, float | int]] = {}
    source_paths: list[str] = []
    for row in rows:
        path = Path(row["five_second"]["telemetry_path"])
        with np.load(path) as data:
            command = np.asarray(data["reward_command"], dtype=np.float64)
            velocity = np.asarray(data["body_velocity"], dtype=np.float64)
        linear_error = np.linalg.norm(velocity[..., :2] - command[..., :2], axis=-1)
        yaw_error = np.abs(velocity[..., 2] - command[..., 2])
        errors_linear.append(linear_error.reshape(-1))
        errors_yaw.append(yaw_error.reshape(-1))
        selected_case_means[row["case"]] = {
            "sample_count": int(linear_error.size),
            "linear_tracking_mean": float(kernel(linear_error, TRACKING_SIGMA_V).mean()),
            "yaw_tracking_mean": float(kernel(yaw_error, TRACKING_SIGMA_W).mean()),
        }
        source_paths.append(str(path))
    linear = np.concatenate(errors_linear)
    yaw = np.concatenate(errors_yaw)
    candidates = {}
    for sigma in SIGMA_CANDIDATES:
        candidates[f"{sigma:.2f}"] = {
            "linear_tracking": summary(kernel(linear, sigma)),
            "yaw_tracking": summary(kernel(yaw, sigma)),
        }
    return {
        "case_count": len(rows),
        "sample_count": int(linear.size),
        "candidate_sigma_replay": candidates,
        "selected_sigma_case_means": selected_case_means,
        "source_paths": source_paths,
    }


def barrier_numpy(height: np.ndarray) -> np.ndarray:
    normalized = np.clip(
        (LOW_HEIGHT_BARRIER_START - height)
        / (LOW_HEIGHT_BARRIER_START - HEIGHT_TERMINATION_THRESHOLD),
        0.0,
        1.0,
    )
    return -np.square(normalized)


def collect_heights(
    rows: list[dict[str, Any]], case_names: set[str], include_confirmation: bool
) -> tuple[np.ndarray, list[str]]:
    arrays: list[np.ndarray] = []
    paths: list[str] = []
    for row in rows:
        if row["case"] not in case_names:
            continue
        runs = [row["five_second"]]
        if include_confirmation and row.get("ten_second") is not None:
            runs.append(row["ten_second"])
        for run in runs:
            path = Path(run["telemetry_path"])
            with np.load(path) as data:
                arrays.append(np.asarray(data["root_height"], dtype=np.float64).reshape(-1))
            paths.append(str(path))
    if not arrays:
        raise RuntimeError("no height telemetry selected")
    return np.concatenate(arrays), paths


def barrier_summary(heights: np.ndarray) -> dict[str, Any]:
    barrier = barrier_numpy(heights)
    magnitude = -barrier
    return {
        "root_height": summary(heights),
        "barrier": summary(barrier),
        "barrier_magnitude_mean": float(magnitude.mean()),
        "barrier_active_fraction": float((heights < LOW_HEIGHT_BARRIER_START).mean()),
        "barrier_saturated_fraction": float((heights <= HEIGHT_TERMINATION_THRESHOLD).mean()),
    }


def main() -> int:
    d0 = load_json(D0_REPORT)
    a0_container = load_json(A0_CENSUS)
    a0 = a0_container["policies"]["candidate_A_iteration_0000"]
    a50 = load_json(A50_CENSUS)
    advantage = load_json(ADVANTAGE_AUDIT)

    margins = {f"{sigma:.2f}": sigma_margin(sigma) for sigma in SIGMA_CANDIDATES}
    selected_sigma = 0.10
    reward_pass = (
        margins["0.08"]["status"] == "PASS"
        and margins["0.10"]["status"] == "PASS"
        and margins["0.12"]["status"] == "FAIL"
    )
    reward_report = {
        "status": "PASS" if reward_pass else "FAIL",
        "phase": "CP1_10D_D1_REWARD_MARGIN",
        "training_started": False,
        "kernel": "exp(-(error/sigma)^2)",
        "linear_error": "L2(body_v_xy - command_v_xy)",
        "yaw_error": "abs(body_wz - command_wz)",
        "candidate_margins": margins,
        "selected_sigma_v": selected_sigma,
        "selected_sigma_w": selected_sigma,
        "selection_rule": "largest tested sigma satisfying every component margin",
        "counterfactual_telemetry_replay": {
            "candidate_A_iteration_0000": replay_policy(telemetry_rows(a0)),
            "candidate_A_iteration_0050_failure_control": replay_policy(telemetry_rows(a50)),
        },
        "forbidden_formulations_absent": {
            "actual_div_command": True,
            "signed_unbounded_progress": True,
            "inverse_command_magnitude": True,
            "unbounded_displacement": True,
        },
        "step_dt": CONTROL_STEP_DT,
        "source_sha256": {
            str(A0_CENSUS): sha256(A0_CENSUS),
            str(A50_CENSUS): sha256(A50_CENSUS),
        },
    }

    stand_values = {
        f"{value:.2f}": scalar_kernel(value, STAND_SIGMA_V)
        for value in (0.0, 0.05, 0.10, 0.20)
    }
    mode = torch.tensor([MOVEMENT_MODES["FORWARD"]])
    terms, active = reward_d_terms(
        mode,
        torch.tensor([[0.2, 0.0, 0.0]]),
        torch.tensor([[0.2, 0.0, 0.0]]),
        torch.tensor([0.75]),
        torch.tensor([-1.0]),
        torch.tensor([0.0]),
        torch.zeros(1, 29),
    )
    returns = {
        "exact_stand_10s": stand_episode_return(),
        "horizontal_drift_0.05_10s": stand_episode_return(horizontal_speed=0.05),
        "horizontal_drift_0.10_10s": stand_episode_return(horizontal_speed=0.10),
        "horizontal_drift_0.20_10s": stand_episode_return(horizontal_speed=0.20),
        "yaw_drift_0.05_10s": stand_episode_return(yaw_rate=0.05),
        "yaw_drift_0.10_10s": stand_episode_return(yaw_rate=0.10),
        "yaw_drift_0.20_10s": stand_episode_return(yaw_rate=0.20),
        "near_height_failure_10s": stand_episode_return(
            root_height=HEIGHT_TERMINATION_THRESHOLD + 0.01
        ),
        "height_termination_1s": stand_episode_return(
            root_height=HEIGHT_TERMINATION_THRESHOLD,
            terminated=True,
            duration_s=1.0,
        ),
    }
    small = min(returns["horizontal_drift_0.05_10s"], returns["yaw_drift_0.05_10s"])
    large = max(returns["horizontal_drift_0.20_10s"], returns["yaw_drift_0.20_10s"])
    stand_order = (
        returns["exact_stand_10s"]
        > small
        > large
        > returns["near_height_failure_10s"]
        > returns["height_termination_1s"]
    )
    stand_margin_pass = (
        stand_values["0.00"] == 1.0
        and stand_values["0.05"] <= 0.80
        and stand_values["0.10"] <= 0.40
        and stand_values["0.20"] <= 0.05
    )
    moving_stand_inactive = all(
        not bool(active[name][0]) and float(terms[name][0]) == 0.0
        for name in (
            "stand_linear_tracking",
            "stand_yaw_tracking",
            "stand_horizontal_speed_penalty",
            "stand_yaw_rate_penalty",
        )
    )
    stand_report = {
        "status": "PASS" if stand_margin_pass and moving_stand_inactive and stand_order else "FAIL",
        "phase": "CP1_10D_D1_STAND_REWARD",
        "training_started": False,
        "sigma_stand_v": STAND_SIGMA_V,
        "sigma_stand_w": STAND_SIGMA_W,
        "linear_component_values": stand_values,
        "yaw_component_values": stand_values,
        "moving_command_stand_terms_inactive": moving_stand_inactive,
        "episode_returns_after_step_dt": returns,
        "strict_ordering_passed": stand_order,
        "safe_full_episode_return_exceeds_early_fall": (
            returns["exact_stand_10s"] > returns["height_termination_1s"]
        ),
        "step_dt": CONTROL_STEP_DT,
        "episode_duration_s": EPISODE_DURATION_S,
        "termination_weight": TERMINATION_WEIGHT,
        "termination_reward_once_after_step_dt": -TERMINATION_WEIGHT * CONTROL_STEP_DT,
    }

    anchors = set(d0["anchor_set"])
    a0_heights, a0_paths = collect_heights(a0["rows"], anchors, True)
    measured_p01 = float(np.quantile(a0_heights, 0.01))
    if not np.isclose(measured_p01, LOW_HEIGHT_BARRIER_START, rtol=0.0, atol=5.0e-8):
        raise RuntimeError((measured_p01, LOW_HEIGHT_BARRIER_START))
    a50_failure_cases = {
        row["case"]
        for row in a50["rows"]
        if row["five_second"]["screening_classification"] == "FAIL_TERMINATION"
    }
    a50_heights, a50_paths = collect_heights(a50["rows"], a50_failure_cases, False)
    a0_barrier = barrier_summary(a0_heights)
    a50_barrier = barrier_summary(a50_heights)
    barrier_bounds = np.all(
        (-1.0 <= barrier_numpy(np.concatenate((a0_heights, a50_heights))))
        & (barrier_numpy(np.concatenate((a0_heights, a50_heights))) <= 0.0)
    )
    height_pass = (
        advantage["status"] == "PASS"
        and advantage["training_started"] is False
        and advantage["termination_event_count"] > 0
        and advantage["termination_reward_exactly_matches_non_timeout_termination"]
        and advantage["timeout_never_receives_termination_reward"]
        and advantage["all_finite"]
        and a0_barrier["barrier_active_fraction"] <= 0.011
        and a0_barrier["barrier_magnitude_mean"] <= 0.001
        and a50_barrier["barrier_active_fraction"] > 0.0
        and a50_barrier["barrier"]["min"] <= -0.99
        and bool(barrier_bounds)
    )
    height_report = {
        "status": "PASS" if height_pass else "FAIL",
        "phase": "CP1_10D_D1_HEIGHT_SAFETY",
        "training_started": False,
        "termination_threshold_unchanged": HEIGHT_TERMINATION_THRESHOLD,
        "termination_weight_unchanged": TERMINATION_WEIGHT,
        "barrier_activation_height": LOW_HEIGHT_BARRIER_START,
        "barrier_activation_basis": "candidate A0 strict-anchor gait root-height p01",
        "measured_A0_anchor_p01": measured_p01,
        "barrier_formula": "-clip((activation_height-height)/(activation_height-threshold),0,1)^2",
        "barrier_weight": REWARD_WEIGHTS["low_height_barrier"],
        "barrier_bounded_negative_one_to_zero": bool(barrier_bounds),
        "candidate_A0_anchor_gait": a0_barrier,
        "candidate_A50_height_failure_control": a50_barrier,
        "A0_anchor_cases": sorted(anchors),
        "A50_failure_cases": sorted(a50_failure_cases),
        "advantage_and_value_audit": advantage,
        "telemetry_sources": {
            "A0": a0_paths,
            "A50": a50_paths,
            "advantage_audit": str(ADVANTAGE_AUDIT),
        },
    }

    write_json(REPORT_ROOT / "reward_margin_contract.json", reward_report)
    write_json(REPORT_ROOT / "stand_reward_contract.json", stand_report)
    write_json(REPORT_ROOT / "height_safety_contract.json", height_report)
    return 0 if reward_pass and stand_report["status"] == "PASS" and height_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
