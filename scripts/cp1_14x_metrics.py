"""CP1.14X per-environment metric semantics and action-delta helpers."""
from __future__ import annotations

import numpy as np

METRIC_SEMANTICS_VERSION = "CP1.14X_PER_ENV_METRICS_V2"


def aggregate(values: np.ndarray) -> dict:
    x = np.asarray(values, dtype=np.float64)
    return {
        "raw": x.tolist(), "mean": np.mean(x, axis=0).tolist(),
        "median": np.median(x, axis=0).tolist(), "min": np.min(x, axis=0).tolist(),
        "max": np.max(x, axis=0).tolist(), "p90": np.quantile(x, 0.9, axis=0).tolist(),
        "max_abs": np.max(np.abs(x), axis=0).tolist(),
    }


def compute_per_env_metrics(actual_twist, command_twist, *, control_dt: float, steady_start_s: float, requested_command) -> dict:
    actual = np.asarray(actual_twist, dtype=np.float64)
    command = np.asarray(command_twist, dtype=np.float64)
    if actual.ndim != 3 or actual.shape[-1] != 3 or command.shape != actual.shape:
        raise ValueError("actual_twist and command_twist must both be [steps, num_envs, 3]")
    if control_dt <= 0 or steady_start_s < 0:
        raise ValueError("invalid timing contract")
    steady_start_step = int(round(steady_start_s / control_dt))
    if steady_start_step >= actual.shape[0]:
        raise ValueError("steady interval is empty")
    actual = actual[steady_start_step:]
    command = command[steady_start_step:]
    error = actual - command
    actual_mean = actual.mean(axis=0)
    rmse = np.sqrt(np.mean(error ** 2, axis=0))
    integrated_actual = actual.sum(axis=0) * control_dt
    integrated_error = error.sum(axis=0) * control_dt
    translation = np.linalg.norm(integrated_actual[:, :2], axis=1)
    yaw_abs = np.abs(integrated_actual[:, 2])
    requested = np.asarray(requested_command, dtype=np.float64)
    active = np.flatnonzero(np.abs(requested) > 1e-12)
    if len(active):
        axis = int(active[np.argmax(np.abs(requested[active]))])
        axis_mean = actual_mean[:, axis]
        axis_bias = np.abs(axis_mean - requested[axis])
        # Zero counts as wrong sign, identically for teacher and student.
        wrong_sign = np.mean(actual[:, :, axis] * requested[axis] <= 0.0, axis=0)
        utilization = axis_mean / requested[axis]
        cross_axes = [idx for idx in range(3) if idx != axis]
        cross_rmse = np.sqrt(np.mean(actual[:, :, cross_axes] ** 2, axis=(0, 2)))
    else:
        axis = None
        axis_mean = np.linalg.norm(actual_mean[:, :2], axis=1)
        axis_bias = axis_mean.copy()
        wrong_sign = np.zeros(actual.shape[1])
        utilization = axis_mean.copy()
        cross_rmse = np.sqrt(np.mean(actual ** 2, axis=(0, 2)))
    return {
        "metric_semantics_version": METRIC_SEMANTICS_VERSION,
        "wrong_sign_zero_counts_as_wrong": True,
        "actual_twist_shape": list(np.asarray(actual_twist).shape),
        "command_twist_shape": list(np.asarray(command_twist).shape),
        "steady_start_step": steady_start_step,
        "steady_steps": int(actual.shape[0]),
        "actual_mean_per_env": actual_mean.tolist(),
        "command_error_rmse_per_env": rmse.tolist(),
        "integrated_actual_per_env": integrated_actual.tolist(),
        "integrated_error_per_env": integrated_error.tolist(),
        "translation_drift_per_env": translation.tolist(),
        "yaw_drift_abs_per_env": yaw_abs.tolist(),
        "command_axis": axis,
        "command_axis_mean_per_env": axis_mean.tolist(),
        "command_axis_bias_abs_per_env": axis_bias.tolist(),
        "wrong_sign_fraction_per_env": wrong_sign.tolist(),
        "command_axis_utilization_per_env": utilization.tolist(),
        "cross_axis_rmse_per_env": cross_rmse.tolist(),
        "actual_mean_per_env_aggregate": aggregate(actual_mean),
        "command_error_rmse_per_env_aggregate": aggregate(rmse),
        "translation_drift_per_env_aggregate": aggregate(translation),
        "yaw_drift_abs_per_env_aggregate": aggregate(yaw_abs),
        "command_axis_bias_abs_per_env_aggregate": aggregate(axis_bias),
        "wrong_sign_fraction_per_env_aggregate": aggregate(wrong_sign),
        "command_axis_utilization_per_env_aggregate": aggregate(utilization),
        "cross_axis_rmse_per_env_aggregate": aggregate(cross_rmse),
        "actual_mean": actual.mean(axis=(0, 1)).tolist(),
        "command_error_rmse": np.sqrt(np.mean(error ** 2, axis=(0, 1))).tolist(),
        "command_error_norm": float(np.sqrt(np.mean(np.sum(error ** 2, axis=2)))),
    }


def action_delta_metrics(delta, prefix: str) -> dict:
    values = np.asarray(delta, dtype=np.float64)
    if values.ndim != 3:
        raise ValueError("action delta must be [steps, num_envs, joints]")
    flat = values.reshape(-1)
    return {
        f"{prefix}_action_delta_mean": float(np.mean(flat)),
        f"{prefix}_action_delta_p50": float(np.quantile(flat, 0.50)),
        f"{prefix}_action_delta_p95": float(np.quantile(flat, 0.95)),
        f"{prefix}_action_delta_p99": float(np.quantile(flat, 0.99)),
        f"{prefix}_action_delta_max": float(np.max(flat)),
        f"{prefix}_action_delta_per_joint_mean": np.mean(values, axis=(0, 1)).tolist(),
        f"{prefix}_action_delta_per_joint_p99": np.quantile(values, 0.99, axis=(0, 1)).tolist(),
    }
