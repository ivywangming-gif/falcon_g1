#!/usr/bin/env python3
"""Build a read-only report for the Stage-A residual-adapter campaign."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


DEFAULT_Q0_BASELINE = Path(
    "/root/autodl-tmp/robotics/runs/"
    "stage_a_falcon_onnx_bootstrap_and_isaaclab_finetune_20260809_074657/"
    "eval/official_q0/official_q0_deployment_regression.json"
)

LOWER_ADAPTER = (0, 3, 4, 6, 9, 10, 14)
UPPER_ADAPTER = tuple(range(15, 29))
ACTION_SCALE = 0.25
TARGET_Z = 0.72
TARGET_ROOT_Z = 0.75


def read_json(path: Path) -> dict:
    with path.open() as stream:
        return json.load(stream)


def parse_record(value: str):
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def finite_float(value, default=float("nan")) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def line_error(report: dict) -> float:
    geometry = report.get("pushing_geometry", {})
    if "e_push_line_m" in geometry:
        return finite_float(geometry["e_push_line_m"])
    displacement = report.get("displacement", {})
    dy = finite_float(displacement.get("delta_y_m"), 0.0)
    dyaw = abs(finite_float(displacement.get("delta_yaw_rad"), 0.0))
    radius_diameter = math.sqrt(1.4 * 1.4 + 0.7 * 0.7)
    return abs(dy) + radius_diameter * math.sin(dyaw / 2.0)


def parse_palm_xyz_errors(report: dict) -> dict:
    """Compute relative-to-root XYZ error from the saved physical-palm telemetry."""
    posture = report.get("posture", {})
    static = posture.get("static_palm_xyz_m")
    telemetry_path = report.get("telemetry_csv")
    if not static or not telemetry_path or not Path(telemetry_path).is_file():
        return {"available": False}
    target = {
        side: np.asarray(static[side], dtype=np.float64) - np.asarray([0.0, 0.0, TARGET_ROOT_Z])
        for side in ("left", "right")
    }
    errors = {side: [] for side in ("left", "right")}
    try:
        with Path(telemetry_path).open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row.get("phase") != "WALK":
                    continue
                try:
                    root = np.asarray(
                        [float(row["root_x_m"]), float(row["root_y_m"]), float(row["root_z_m"])],
                        dtype=np.float64,
                    )
                    palms = parse_record(row["physical_palm"])
                    for side in ("left", "right"):
                        actual = np.asarray(palms[side]["xyz_W"], dtype=np.float64) - root
                        errors[side].append(float(np.linalg.norm(actual - target[side])))
                except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                    continue
    except OSError:
        return {"available": False}
    if not errors["left"] or not errors["right"]:
        return {"available": False}
    all_errors = np.asarray(errors["left"] + errors["right"], dtype=np.float64)
    return {
        "available": True,
        "left_median_m": float(np.median(errors["left"])),
        "right_median_m": float(np.median(errors["right"])),
        "worst_m": float(np.max(all_errors)),
    }


def _action_summary(array: np.ndarray) -> dict:
    flat = np.asarray(array, dtype=np.float64).reshape(-1)
    return {
        "mean_abs_action": float(np.mean(np.abs(flat))),
        "p95_abs_action": float(np.percentile(np.abs(flat), 95)),
        "max_abs_action": float(np.max(np.abs(flat))),
        "mean_abs_target_delta_rad": float(ACTION_SCALE * np.mean(np.abs(flat))),
        "max_abs_target_delta_rad": float(ACTION_SCALE * np.max(np.abs(flat))),
    }


def action_magnitude(report: dict, checkpoint: Path | None = None) -> dict:
    """Measure adapter delta directly; never mix in the frozen base action."""
    if checkpoint is not None and checkpoint.is_file() and report.get("actor_obs_npz"):
        try:
            repo = Path(__file__).resolve().parents[1]
            falcon = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
            sys.path[:0] = [str(repo / "scripts"), str(repo / "src"), str(falcon)]
            import torch

            from stage_a_onnx_actor_recovery import make_official_actor
            from falcon_g1.stage_a_residual_adapter import FrozenBaseResidualAdapterActor

            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            lower = FrozenBaseResidualAdapterActor(
                make_official_actor(15, 0.8), 15, LOWER_ADAPTER
            )
            upper = FrozenBaseResidualAdapterActor(
                make_official_actor(14, 0.8), 14, tuple(range(14))
            )
            lower.load_state_dict(payload["actor_model_state_dict"]["lower_body"], strict=True)
            upper.load_state_dict(payload["actor_model_state_dict"]["upper_body"], strict=True)
            observations = np.asarray(np.load(report["actor_obs_npz"])["actor_obs"], dtype=np.float32)
            telemetry_path = Path(report["telemetry_csv"])
            telemetry_rows = list(csv.DictReader(telemetry_path.open(newline="")))
            # The evaluator emits one telemetry row per physics step and one
            # actor observation every four steps, beginning at row zero.
            control_phases = [row.get("phase") for row in telemetry_rows[::4]][: len(observations)]
            walk_indices = np.asarray(
                [index for index, phase in enumerate(control_phases) if phase == "WALK"],
                dtype=np.int64,
            )
            if len(walk_indices):
                batch = torch.from_numpy(observations[walk_indices])
                with torch.no_grad():
                    lower_delta = lower.adapter(batch).cpu().numpy()
                    upper_delta = upper.adapter(batch).cpu().numpy()
                lower_values = lower_delta[:, LOWER_ADAPTER]
                upper_values = upper_delta
                all_values = np.concatenate((lower_values, upper_values), axis=1)
                return {
                    "available": True,
                    "source": "checkpoint adapter forward on saved walk actor_obs; frozen base excluded",
                    "walk_rows": int(len(walk_indices)),
                    "lower_sagittal_allowed": _action_summary(lower_values),
                    "waist_plus_upper_adapter_channels": _action_summary(
                        np.concatenate((lower_delta[:, [14]], upper_delta), axis=1)
                    ),
                    "all_allowed_channels": _action_summary(all_values),
                }
        except Exception as exc:  # Keep the report useful if an optional import is unavailable.
            fallback_reason = f"true_delta_measurement_failed:{type(exc).__name__}:{exc}"
        else:
            fallback_reason = "true_delta_measurement_empty"
    else:
        fallback_reason = "checkpoint_or_actor_obs_missing"

    telemetry_path = report.get("telemetry_csv")
    if not telemetry_path or not Path(telemetry_path).is_file():
        return {"available": False, "source": fallback_reason}
    rows = []
    with Path(telemetry_path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("phase") != "WALK":
                continue
            try:
                rows.append(np.abs(np.asarray(parse_record(row["raw_policy_action_29d"]), dtype=np.float64)))
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                pass
    if not rows:
        return {"available": False, "source": fallback_reason}
    values = np.asarray(rows, dtype=np.float64)
    lower = values[:, LOWER_ADAPTER]
    custom = values[:, (14,) + UPPER_ADAPTER]
    allowed = values[:, LOWER_ADAPTER + UPPER_ADAPTER]

    return {
        "available": True,
        "source": f"fallback effective policy action (base included):{fallback_reason}",
        "walk_rows": int(len(rows)),
        "lower_sagittal_allowed": _action_summary(lower),
        "waist_plus_upper_adapter_channels": _action_summary(custom),
        "all_allowed_channels": _action_summary(allowed),
    }


def control_diagnostics(report: dict) -> dict:
    telemetry_path = report.get("telemetry_csv")
    if not telemetry_path or not Path(telemetry_path).is_file():
        return {"available": False}
    rows = list(csv.DictReader(Path(telemetry_path).open(newline="")))[::4]
    actions, torques = [], []
    for row in rows:
        if row.get("phase") != "WALK":
            continue
        try:
            actions.append(np.asarray(parse_record(row["policy_action_29d"]), dtype=np.float64))
            torques.append(float(row["waist_torque_Nm"]))
        except (KeyError, TypeError, ValueError, SyntaxError, json.JSONDecodeError):
            continue
    if len(actions) < 2:
        return {"available": False}
    action_rate = np.abs(np.diff(np.asarray(actions), axis=0))
    torque = np.abs(np.asarray(torques, dtype=np.float64))
    return {
        "available": True,
        "action_rate_mean_abs": float(action_rate.mean()),
        "action_rate_p95_abs": float(np.percentile(action_rate, 95)),
        "action_rate_max_abs": float(action_rate.max()),
        "waist_torque_median_Nm": float(np.median(torques)),
        "waist_torque_max_abs_Nm": float(torque.max()),
    }


def candidate_row(label: str, report: dict, baseline: dict, checkpoint: Path | None = None) -> dict:
    displacement = report.get("displacement", {})
    root = report.get("root_tracking", {})
    upper = report.get("upper_tracking", {})
    waist = report.get("waist_tracking", {})
    palm = report.get("physical_palm", {}).get("walk", {})
    left, right = palm.get("left", {}), palm.get("right", {})
    dx = finite_float(displacement.get("delta_x_m"))
    dy = finite_float(displacement.get("delta_y_m"))
    dyaw = finite_float(displacement.get("delta_yaw_rad"))
    e_line = line_error(report)
    base_dx = finite_float(baseline.get("displacement", {}).get("delta_x_m"), 1.0)
    base_root = finite_float(baseline.get("root_tracking", {}).get("E_root"), 1.0)
    base_upper = finite_float(baseline.get("upper_tracking", {}).get("E_q_MAE_rad"), 1.0)
    base_line = line_error(baseline)
    ddrop = finite_float(report.get("physical_palm", {}).get("Ddrop_m"))
    fall = bool(report.get("fall"))
    contact = bool(report.get("unexpected_nonfoot_contact_over5N", {}).get("present"))
    walk_valid = bool(report.get("walk_window", {}).get("valid"))
    semantic = bool(report.get("physical_palm", {}).get("semantic_valid_existing_10deg_and_front"))
    front_path = report.get("videos", {}).get("front", {}).get("path")
    if not front_path:
        iteration = label.replace("adapter_iter", "")
        if iteration in {"025", "100"}:
            sidecar = Path(report.get("telemetry_csv", "")).parents[1] / f"best_iter{iteration}_front" / f"adapter_best_iter{iteration}.json"
            if sidecar.is_file():
                front_path = read_json(sidecar).get("videos", {}).get("front", {}).get("path")
    row = {
        "label": label,
        "iteration": int(label.replace("adapter_iter", "")) if label.startswith("adapter_iter") else label,
        "status": report.get("status"),
        "fall": fall,
        "fall_reason": report.get("fall_reason"),
        "walk_window_valid": walk_valid,
        "delta_x_m": dx,
        "delta_y_m": dy,
        "delta_yaw_rad": dyaw,
        "E_vx": finite_float(root.get("E_vx")),
        "E_vy": finite_float(root.get("E_vy")),
        "E_wz": finite_float(root.get("E_wz")),
        "E_root": finite_float(root.get("E_root")),
        "E_q_MAE_rad": finite_float(upper.get("E_q_MAE_rad")),
        "E_q_P95_rad": finite_float(upper.get("E_q_P95_rad")),
        "max_q_error_rad": finite_float(upper.get("max_q_error_rad")),
        "E_waist_pitch_rad": finite_float(waist.get("E_waist_pitch_rad")),
        "waist_actual_median_rad": finite_float(waist.get("actual_rad_median")),
        "waist_pd_target_median_rad": finite_float(waist.get("pd_target_rad_median")),
        "palm_left_z_median": finite_float(left.get("z_median_m")),
        "palm_left_z_min": finite_float(left.get("z_min_m")),
        "palm_left_z_max": finite_float(left.get("z_max_m")),
        "palm_right_z_median": finite_float(right.get("z_median_m")),
        "palm_right_z_min": finite_float(right.get("z_min_m")),
        "palm_right_z_max": finite_float(right.get("z_max_m")),
        "palm_normal_median_deg": max(
            finite_float(left.get("normal_error_deg", {}).get("median")),
            finite_float(right.get("normal_error_deg", {}).get("median")),
        ),
        "palm_normal_worst_deg": max(
            finite_float(left.get("normal_error_deg", {}).get("worst")),
            finite_float(right.get("normal_error_deg", {}).get("worst")),
        ),
        "palm_distal_median_deg": max(
            finite_float(left.get("distal_error_deg", {}).get("median")),
            finite_float(right.get("distal_error_deg", {}).get("median")),
        ),
        "palm_distal_worst_deg": max(
            finite_float(left.get("distal_error_deg", {}).get("worst")),
            finite_float(right.get("distal_error_deg", {}).get("worst")),
        ),
        "Ddrop_m": ddrop,
        "palm_semantics": semantic,
        "nonfoot_contact": contact,
        "nonfoot_links": report.get("unexpected_nonfoot_contact_over5N", {}).get("links", []),
        "e_push_line_m": e_line,
        "Rx": dx / base_dx if abs(base_dx) > 1.0e-9 else float("nan"),
        "Rupper": finite_float(upper.get("E_q_MAE_rad")) / base_upper if abs(base_upper) > 1.0e-9 else float("nan"),
        "Rroot": finite_float(root.get("E_root")) / base_root if abs(base_root) > 1.0e-9 else float("nan"),
        "Rline": e_line / base_line if abs(base_line) > 1.0e-9 else float("nan"),
        "Delta_push_line_m": e_line - base_line,
        "video_overview": report.get("videos", {}).get("overview", {}).get("path"),
        "video_side": report.get("videos", {}).get("side", {}).get("path"),
        "video_front": front_path,
        "policy_onnx": report.get("policy_onnx"),
        "policy_onnx_sha256": report.get("policy_onnx_sha256"),
    }
    row["palm_xyz_error"] = parse_palm_xyz_errors(report)
    row["adapter_action_magnitude"] = action_magnitude(report, checkpoint)
    row["control_diagnostics"] = control_diagnostics(report)
    row["gate_pass"] = bool(
        walk_valid
        and not fall
        and not contact
        and row["Rx"] >= 0.90
        and row["Rroot"] <= 1.25
        and row["Rline"] <= 1.25
        and ddrop <= 0.03
        and semantic
    )
    return row


def retention_row(report: dict, baseline: dict) -> dict:
    row = candidate_row("q0_retention", report, baseline)
    row["Retain_forward"] = row["delta_x_m"] / finite_float(baseline["displacement"]["delta_x_m"], 1.0)
    row["Retain_root"] = row["E_root"] / finite_float(baseline["root_tracking"]["E_root"], 1.0)
    row["Retain_line"] = row["e_push_line_m"] / line_error(baseline)
    row["retention_gate_pass"] = bool(
        row["Retain_forward"] >= 0.95
        and row["Retain_root"] <= 1.15
        and row["Retain_line"] <= 1.25
        and not row["fall"]
        and not row["nonfoot_contact"]
    )
    return row


def write_csv(path: Path, rows: list[dict]) -> None:
    flat_rows = []
    for row in rows:
        flat = dict(row)
        flat.pop("palm_xyz_error", None)
        flat.pop("adapter_action_magnitude", None)
        flat["nonfoot_links"] = ";".join(flat.get("nonfoot_links", []))
        flat_rows.append(flat)
    fields = sorted({key for row in flat_rows for key in row})
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat_rows)


def plot_curve(path: Path, stats: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    iterations = [int(item["iteration"]) for item in stats]
    lower_returns = [finite_float(item["critic_diagnostics"]["lower_body"]["return_mean"]) for item in stats]
    upper_returns = [finite_float(item["critic_diagnostics"]["upper_body"]["return_mean"]) for item in stats]
    lower_kl = [finite_float(item["loss"]["KL_lower_body"]) for item in stats]
    upper_kl = [finite_float(item["loss"]["KL_upper_body"]) for item in stats]
    lower_grad = [finite_float(item["grad_norm"]["lower_body"]["actor"]) for item in stats]
    upper_grad = [finite_float(item["grad_norm"]["upper_body"]["actor"]) for item in stats]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    axes[0, 0].plot(iterations, lower_returns, label="lower return")
    axes[0, 0].plot(iterations, upper_returns, label="upper return")
    axes[0, 0].set_title("critic return mean")
    axes[0, 0].legend()
    axes[0, 1].plot(iterations, lower_kl, label="lower KL")
    axes[0, 1].plot(iterations, upper_kl, label="upper KL")
    axes[0, 1].set_title("PPO KL")
    axes[0, 1].legend()
    axes[1, 0].plot(iterations, lower_grad, label="lower actor grad")
    axes[1, 0].plot(iterations, upper_grad, label="upper actor grad")
    axes[1, 0].set_title("actor gradient norm")
    axes[1, 0].legend()
    adaptation_fraction = [
        item["distribution"].get("residual_adapter_adaptation", 0)
        / max(1, sum(item["distribution"].values()))
        for item in stats
    ]
    axes[1, 1].plot(iterations, adaptation_fraction, label="adaptation fraction")
    axes[1, 1].axhline(0.40, color="tab:red", linestyle="--", label="40% floor")
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].set_title("training distribution")
    axes[1, 1].legend()
    for axis in axes.flat:
        axis.set_xlabel("iteration")
        axis.grid(alpha=0.25)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--q0-baseline", type=Path, default=DEFAULT_Q0_BASELINE)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    baseline = read_json(args.q0_baseline.resolve())
    candidate_paths = {
        "adapter_iter025": run_root / "eval/iter025/adapter_iter025.json",
        "adapter_iter050": run_root / "eval/iter050/adapter_iter050.json",
        "adapter_iter075": run_root / "eval/iter075/adapter_iter075.json",
        "adapter_iter100": run_root / "eval/iter100/adapter_iter100.json",
    }
    rows = []
    for label, path in candidate_paths.items():
        if not path.is_file():
            continue
        iteration = int(label.replace("adapter_iter", ""))
        checkpoint = run_root / f"checkpoints/adapter_train_0_100_iter{iteration:04d}.pt"
        rows.append(candidate_row(label, read_json(path), baseline, checkpoint))
    retention_path = run_root / "eval/q0_retention/adapter_q0_retention.json"
    retention = retention_row(read_json(retention_path), baseline) if retention_path.is_file() else None
    stats_payload = read_json(run_root / "training/adapter_train_0_100/iteration_stats.json")
    stats = stats_payload["stats"]
    train_log = run_root / "logs/adapter_train_0_100.log"
    log_start, log_end = None, None
    if train_log.is_file():
        timestamps = []
        for line in train_log.read_text(errors="replace").splitlines():
            if not line[:4].isdigit() or " | " not in line:
                continue
            stamp = line.split(" | ", 1)[0]
            try:
                timestamps.append(datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S.%f"))
            except ValueError:
                continue
        if timestamps:
            log_start, log_end = timestamps[0], timestamps[-1]
    train_wall_s = (log_end - log_start).total_seconds() if log_start and log_end else None
    write_csv(run_root / "checkpoint_metrics.csv", rows)
    plot_curve(run_root / "training_curve.png", stats)
    best = min(rows, key=lambda row: (not row["gate_pass"], row["E_root"], row["e_push_line_m"])) if rows else None
    output = {
        "run_root": str(run_root),
        "official_onnx": baseline.get("official_onnx"),
        "official_onnx_sha256": baseline.get("official_onnx_sha256"),
        "q0_baseline": str(args.q0_baseline.resolve()),
        "q0_baseline_metrics": {
            "delta_x_m": baseline.get("displacement", {}).get("delta_x_m"),
            "delta_y_m": baseline.get("displacement", {}).get("delta_y_m"),
            "delta_yaw_rad": baseline.get("displacement", {}).get("delta_yaw_rad"),
            "E_vx": baseline.get("root_tracking", {}).get("E_vx"),
            "E_vy": baseline.get("root_tracking", {}).get("E_vy"),
            "E_wz": baseline.get("root_tracking", {}).get("E_wz"),
            "E_root": baseline.get("root_tracking", {}).get("E_root"),
            "E_q_MAE_rad": baseline.get("upper_tracking", {}).get("E_q_MAE_rad"),
            "E_q_P95_rad": baseline.get("upper_tracking", {}).get("E_q_P95_rad"),
            "max_q_error_rad": baseline.get("upper_tracking", {}).get("max_q_error_rad"),
            "e_push_line_m": line_error(baseline),
        },
        "checkpoint_rows": rows,
        "q0_retention": retention,
        "best_failure_or_pass_candidate": best["label"] if best else None,
        "best_selection_rule": "gate pass first; otherwise lowest E_root then e_push_line among measured failures",
        "final_diagnostic_checkpoint": str(run_root / "checkpoints/adapter_train_0_100_iter0100.pt"),
        "final_diagnostic_onnx": str(run_root / "artifacts/onnx/adapter_iter0100.onnx"),
        "reference_canary": {
            "report": str(run_root / "reference_canary_direct_ref/adapter0_reference_canary_direct.json"),
            "overview": str(run_root / "reference_canary_direct_ref/videos/adapter0_reference_canary_direct_overview.mp4"),
            "side": str(run_root / "reference_canary_direct_ref/videos/adapter0_reference_canary_direct_side.mp4"),
        },
        "custom_reward_independent_logging": False,
        "custom_reward_logging_note": "iteration_stats.json contains aggregate diagnostics only; independent custom reward means were not emitted in this run.",
        "training": {
            "iterations": len(stats),
            "wall_clock_s_from_log": train_wall_s,
            "wall_clock_start_local": log_start.isoformat(" ") if log_start else None,
            "wall_clock_end_local": log_end.isoformat(" ") if log_end else None,
            "iteration_stats": str(run_root / "training/adapter_train_0_100/iteration_stats.json"),
            "curve_png": str(run_root / "training_curve.png"),
        },
        "status": "FAIL_NO_ADAPTATION" if not any(row["gate_pass"] for row in rows) else "PASS_ADAPTATION",
    }
    (run_root / "final_report.json").write_text(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
    print(json.dumps({
        "report": str(run_root / "final_report.json"),
        "csv": str(run_root / "checkpoint_metrics.csv"),
        "curve": str(run_root / "training_curve.png"),
        "best": output["best_failure_or_pass_candidate"],
        "status": output["status"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
