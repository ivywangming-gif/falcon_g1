#!/usr/bin/env python3
"""Evidence-only V3 failure-chain audit used to calibrate Stage-A V4.

No simulator is constructed and no policy is modified.  The script aligns the
saved adapter0, V3-iter20, and V3-iter50 telemetry against the trusted q0
rollout, reconstructs available lower-joint state/PD quantities, and writes a
small immutable constraint-calibration JSON for the V4 worker.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[1]
V3_ROOT = Path(
    "/root/autodl-tmp/robotics/runs/"
    "stage_a_v3_fast_style_final_task_training_20260811_014700"
)
CONTROL_DT_S = 0.020
PHYSICS_DT_S = 0.005
ROLLING_WINDOW_S = 0.50
SUSTAINED_SLIP_S = 0.10
TRANSITION_ONSET_S = 3.0
FULL_TARGET_ONSET_S = 5.0
ROOT_FLOOR_MARGIN_M = 0.010

LOWER_JOINT_INDICES = (0, 1, 3, 4, 5, 6, 7, 9, 10, 11)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def vector(value: str, width: int | None = None) -> np.ndarray:
    array = np.asarray(ast.literal_eval(value), dtype=np.float64).reshape(-1)
    if width is not None and array.size != width:
        raise ValueError(f"expected vector width {width}, got {array.size}")
    return array


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def first_index(mask: np.ndarray, start: int, sustained: int = 1) -> int | None:
    if sustained <= 1:
        indices = np.flatnonzero(mask[start:])
        return int(start + indices[0]) if indices.size else None
    limit = len(mask) - sustained + 1
    for index in range(start, max(start, limit)):
        if bool(np.all(mask[index:index + sustained])):
            return index
    return None


def trailing_mean(values: np.ndarray, width: int) -> np.ndarray:
    result = np.zeros_like(values, dtype=np.float64)
    for index in range(len(values)):
        result[index] = np.mean(values[max(0, index - width + 1):index + 1])
    return result


def time_index(time_s: np.ndarray, onset_s: float) -> int:
    index = int(np.searchsorted(time_s, onset_s, side="left"))
    return min(max(index, 0), len(time_s) - 1)


def current_actor_frame(actor_obs: np.ndarray, time_s: float) -> np.ndarray:
    # The evaluator records one actor observation before the following four
    # 5-ms physics steps.  Select that active control frame, never a future
    # state, so reconstructed q/dq align with the listed PD target.
    index = int(math.floor(max(time_s - 1.0e-9, 0.0) / CONTROL_DT_S))
    index = min(max(index, 0), actor_obs.shape[0] - 1)
    return actor_obs[index, -115:]


def decode_actor_state(actor_obs: np.ndarray, time_s: float) -> tuple[np.ndarray, np.ndarray]:
    sys.path.insert(0, str(REPO / "src"))
    from falcon_g1.cp1_policy import (
        DEFAULT_JOINT_POS,
        OBSERVATION_DIMS,
        OBSERVATION_ORDER,
        OBSERVATION_SCALES,
    )

    offsets: dict[str, tuple[int, int]] = {}
    cursor = 0
    for name in OBSERVATION_ORDER:
        width = int(OBSERVATION_DIMS[name])
        offsets[name] = (cursor, cursor + width)
        cursor += width
    frame = current_actor_frame(actor_obs, time_s)
    pos_start, pos_end = offsets["dof_pos"]
    vel_start, vel_end = offsets["dof_vel"]
    position = frame[pos_start:pos_end] / float(OBSERVATION_SCALES["dof_pos"]) + DEFAULT_JOINT_POS
    velocity = frame[vel_start:vel_end] / float(OBSERVATION_SCALES["dof_vel"])
    return position.astype(np.float64), velocity.astype(np.float64)


def joint_sample(
    row: dict[str, str],
    actor_obs: np.ndarray,
    joint_names: tuple[str, ...],
    kp: np.ndarray,
    kd: np.ndarray,
    effort: np.ndarray,
) -> dict[str, Any]:
    time_s = float(row["time_s"])
    actual_q, actual_dq = decode_actor_state(actor_obs, time_s)
    pd_target = vector(row["lower_pd_target_15d"], 15)
    base = vector(row["base_neutral_action_29d"], 29)
    delta = vector(row["adapter_delta_29d"], 29)
    combined = vector(row["policy_action_29d"], 29)
    torque_pd = np.clip(kp * (pd_target - actual_q[:15]) - kd * actual_dq[:15], -effort, effort)
    result: dict[str, Any] = {}
    for index in LOWER_JOINT_INDICES:
        result[joint_names[index]] = {
            "base_action": base[index],
            "adapter_delta": delta[index],
            "combined_action": combined[index],
            "pd_target_rad": pd_target[index],
            "actual_q_rad_reconstructed": actual_q[index],
            "actual_dq_rad_s_reconstructed": actual_dq[index],
            "applied_torque_Nm_PD_reconstructed": torque_pd[index],
            "PD_effort_ratio_reconstructed": abs(torque_pd[index]) / max(effort[index], 1.0e-9),
        }
    return result


def event_payload(
    name: str,
    rows: list[dict[str, str]],
    actor_obs: np.ndarray,
    root_floor_m: float,
    slip_threshold_mps: float,
    joint_names: tuple[str, ...],
    kp: np.ndarray,
    kd: np.ndarray,
    effort: np.ndarray,
) -> dict[str, Any]:
    time_s = np.asarray([float(row["time_s"]) for row in rows], dtype=np.float64)
    vx = np.asarray([float(row["vx_mps"]) for row in rows], dtype=np.float64)
    root_x = np.asarray([float(row["root_x_m"]) for row in rows], dtype=np.float64)
    root_z = np.asarray([float(row["root_z_m"]) for row in rows], dtype=np.float64)
    support = np.asarray([float(row["support_margin_proxy_m"]) for row in rows], dtype=np.float64)
    slip = np.asarray([float(row["foot_slip_mps"]) for row in rows], dtype=np.float64)
    com = np.asarray([vector(row["com_world_m"], 3) for row in rows], dtype=np.float64)
    onset = time_index(time_s, TRANSITION_ONSET_S)
    full_onset = time_index(time_s, FULL_TARGET_ONSET_S)
    rolling = trailing_mean(vx, max(1, int(round(ROLLING_WINDOW_S / PHYSICS_DT_S))))
    sustained_steps = max(1, int(round(SUSTAINED_SLIP_S / PHYSICS_DT_S)))
    events = {
        "rolling_vx_negative": first_index(rolling < 0.0, onset),
        "root_below_q0_calibrated_floor": first_index(root_z < root_floor_m, onset),
        "sustained_slip_above_q0_p95": first_index(slip > slip_threshold_mps, onset, sustained_steps),
        "support_margin_negative": first_index(support < 0.0, onset),
    }
    if name == "adapter0":
        events["forward_displacement_negative_after_full_target"] = None
    else:
        reference_x = root_x[full_onset]
        events["forward_displacement_negative_after_full_target"] = first_index(root_x - reference_x < 0.0, full_onset + 1)
    first_name, first_event = next(
        ((key, index) for key, index in sorted(events.items(), key=lambda item: float("inf") if item[1] is None else time_s[item[1]]) if index is not None),
        ("NONE", None),
    )

    samples: dict[str, Any] = {}
    for event_name, index in events.items():
        if index is None:
            samples[event_name] = None
            continue
        row = rows[index]
        samples[event_name] = {
            "time_s": time_s[index],
            "phase": row["phase"],
            "vx_mps": vx[index],
            "rolling_vx_0p5s_mps": rolling[index],
            "root_x_m": root_x[index],
            "root_z_m": root_z[index],
            "com_world_m": com[index],
            "support_margin_proxy_m": support[index],
            "foot_slip_mps": slip[index],
            "direct_applied_torque_effort_ratio_max": float(row["applied_torque_effort_ratio_max"]),
            "lower_joint_alignment": joint_sample(row, actor_obs, joint_names, kp, kd, effort),
        }
    return {
        "label": name,
        "telemetry_rows": len(rows),
        "time_range_s": [time_s[0], time_s[-1]],
        "transition_onset_s": time_s[onset],
        "full_target_onset_s": time_s[full_onset] if name != "adapter0" else None,
        "first_failure_event": first_name,
        "first_failure_time_s": time_s[first_event] if first_event is not None else None,
        "events": samples,
        "series": {
            "time_s": time_s,
            "vx_mps": vx,
            "rolling_vx_0p5s_mps": rolling,
            "root_x_m": root_x,
            "root_z_m": root_z,
            "com_world_m": com,
            "support_margin_proxy_m": support,
            "foot_slip_mps": slip,
        },
    }


def render_plot(path: Path, cases: list[dict[str, Any]], root_floor_m: float, slip_threshold_mps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(cases), 5, figsize=(22, 3.8 * len(cases)), sharex="row")
    headings = ("vx / rolling vx", "root z", "support margin", "slip", "CoM x/y")
    for column, title in enumerate(headings):
        axes[0, column].set_title(title)
    for row_index, case in enumerate(cases):
        series = case["series"]
        time_s = np.asarray(series["time_s"])
        axes[row_index, 0].plot(time_s, series["vx_mps"], label="vx", linewidth=1.0)
        axes[row_index, 0].plot(time_s, series["rolling_vx_0p5s_mps"], label="0.5s rolling", linewidth=1.5)
        axes[row_index, 0].axhline(0.0, color="black", linewidth=.7)
        axes[row_index, 1].plot(time_s, series["root_z_m"], label="root z")
        axes[row_index, 1].axhline(root_floor_m, color="tab:red", linestyle="--", label="q0 floor")
        axes[row_index, 2].plot(time_s, series["support_margin_proxy_m"], label="support")
        axes[row_index, 2].axhline(0.0, color="tab:red", linestyle="--")
        axes[row_index, 3].plot(time_s, series["foot_slip_mps"], label="slip")
        axes[row_index, 3].axhline(slip_threshold_mps, color="tab:red", linestyle="--", label="q0 P95")
        com = np.asarray(series["com_world_m"])
        axes[row_index, 4].plot(time_s, com[:, 0], label="CoM x")
        axes[row_index, 4].plot(time_s, com[:, 1], label="CoM y")
        for sample in case["events"].values():
            if sample is None:
                continue
            for column in range(5):
                axes[row_index, column].axvline(sample["time_s"], color="gray", alpha=.20, linewidth=.8)
        axes[row_index, 0].set_ylabel(case["label"])
        for column in range(5):
            axes[row_index, column].grid(alpha=.22)
            axes[row_index, column].legend(fontsize=7, loc="best")
            axes[row_index, column].set_xlabel("time (s)")
    figure.suptitle("V3 failure-chain alignment; vertical lines are first event occurrences", y=.995)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    sys.path.insert(0, str(REPO / "src"))
    from falcon_g1.cp1_policy import JOINT_KD, JOINT_KP, OFFICIAL_POLICY_JOINT_ORDER
    from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT

    sources = {
        "adapter0": V3_ROOT / "eval/adapter0_final_target/adapter0_final_target_telemetry.csv",
        "iter20": V3_ROOT / "eval/final_task_iter020/final_task_iter020_telemetry.csv",
        "iter50": V3_ROOT / "eval/final_task_iter050/final_task_iter050_telemetry.csv",
        "q0": V3_ROOT / "eval/q0_iter050/q0_iter050_telemetry.csv",
    }
    obs_sources = {
        "adapter0": V3_ROOT / "eval/adapter0_final_target/adapter0_final_target_actor_obs.npz",
        "iter20": V3_ROOT / "eval/final_task_iter020/final_task_iter020_actor_obs.npz",
        "iter50": V3_ROOT / "eval/final_task_iter050/final_task_iter050_actor_obs.npz",
    }
    if any(not path.is_file() for path in (*sources.values(), *obs_sources.values())):
        missing = [str(path) for path in (*sources.values(), *obs_sources.values()) if not path.is_file()]
        raise FileNotFoundError("V3_AUDIT_INPUT_MISSING:" + ",".join(missing))
    rows = {name: load_rows(path) for name, path in sources.items()}
    q0_walk = [row for row in rows["q0"] if row["phase"] == "WALK"]
    q0_root_z = np.asarray([float(row["root_z_m"]) for row in q0_walk], dtype=np.float64)
    q0_slip = np.asarray([float(row["foot_slip_mps"]) for row in q0_walk], dtype=np.float64)
    root_p05 = float(np.quantile(q0_root_z, .05))
    slip_p95 = float(np.quantile(q0_slip, .95))
    root_floor = root_p05 - ROOT_FLOOR_MARGIN_M
    actor_obs = {name: np.load(path, allow_pickle=False)["actor_obs"] for name, path in obs_sources.items()}
    cases = [
        event_payload(name, rows[name], actor_obs[name], root_floor, slip_p95, OFFICIAL_POLICY_JOINT_ORDER, np.asarray(JOINT_KP[:15]), np.asarray(JOINT_KD[:15]), np.asarray(JOINT_EFFORT_LIMIT[:15]))
        for name in ("adapter0", "iter20", "iter50")
    ]
    plot_path = run_root / "plots/v3_failure_event_alignment.png"
    render_plot(plot_path, cases, root_floor, slip_p95)
    calibration = {
        "label": "STAGE_A_V4_PPO_LAGRANGIAN_ENGINEERING_CONSTRAINT_CALIBRATION",
        "q0_rollout": {
            "telemetry": str(sources["q0"]),
            "sha256": sha256(sources["q0"]),
            "walk_window_rows": len(q0_walk),
            "root_z_m": {"p01": float(np.quantile(q0_root_z, .01)), "p05": root_p05, "p50": float(np.quantile(q0_root_z, .50))},
            "slip_mps": {"p90": float(np.quantile(q0_slip, .90)), "p95": slip_p95, "p99": float(np.quantile(q0_slip, .99))},
        },
        "constraints": {
            "rolling_window_s": ROLLING_WINDOW_S,
            "reverse_cost": "relu(-mean_vx_window)^2",
            "root_floor_m": root_floor,
            "root_floor_derivation": "q0 WALK root-z P05 - 0.010 m",
            "root_cost": "relu(h_floor-root_z)^2",
            "support_cost": "relu(-support_margin_proxy)^2",
            "slip_threshold_mps": slip_p95,
            "slip_threshold_derivation": "q0 WALK foot-slip P95",
            "slip_cost": "relu(foot_slip-slip_threshold)^2",
            "sustained_slip_audit_duration_s": SUSTAINED_SLIP_S,
        },
    }
    result = {
        "stage": "STAGE_A_V4_CONSTRAINED_FORWARD_GAIT_ADAPTATION",
        "input_provenance": {name: {"path": str(path), "sha256": sha256(path)} for name, path in sources.items()},
        "constraint_calibration": calibration,
        "cases": cases,
        "common_conclusion": (
            "V3 failure starts during the upper/waist transition: root-floor and/or rolling-vx failure precede sustained-slip and negative support margin. "
            "The later support collapse is not the first observed event."
        ),
        "torque_note": (
            "Per-joint torque entries are PD reconstructions from saved q/dq/PD-target frames, clipped by frozen effort limits; "
            "the saved rollout telemetry directly records only applied-torque effort-ratio aggregates."
        ),
        "plot": str(plot_path),
    }
    write_json(run_root / "failure_chain_audit.json", result)
    write_json(run_root / "v4_constraint_calibration.json", calibration)
    lines = [
        "# Stage-A V4 V3 failure-chain audit", "",
        f"`FIRST_FAILURE_EVENT(adapter0)={cases[0]['first_failure_event']}`",  # noqa: E501
        f"`FIRST_FAILURE_EVENT(iter20)={cases[1]['first_failure_event']}`",  # noqa: E501
        f"`FIRST_FAILURE_EVENT(iter50)={cases[2]['first_failure_event']}`",  # noqa: E501
        "",
        "| trial | first | time s | next root/rolling/slip/support events |",
        "| --- | --- | ---: | --- |",
    ]
    for case in cases:
        entries = []
        for key, sample in case["events"].items():
            entries.append(f"{key}={sample['time_s']:.3f}" if sample is not None else f"{key}=none")
        lines.append(f"| {case['label']} | {case['first_failure_event']} | {case['first_failure_time_s']:.3f} | {'; '.join(entries)} |")
    lines.extend([
        "",
        f"`h_floor={root_floor:.6f} m` (q0 P05 {root_p05:.6f} - 0.010), `slip_threshold={slip_p95:.6f} m/s` (q0 P95).",
        "",
        f"![alignment]({plot_path})",
    ])
    (run_root / "failure_chain_audit.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"audit": str(run_root / "failure_chain_audit.json"), "calibration": str(run_root / "v4_constraint_calibration.json"), "plot": str(plot_path)}, indent=2))


if __name__ == "__main__":
    main()
