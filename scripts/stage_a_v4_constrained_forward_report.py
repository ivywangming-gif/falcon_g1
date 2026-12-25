#!/usr/bin/env python3
"""Read-only closure report for STAGE_A_V4_CONSTRAINED_FORWARD_GAIT_ADAPTATION.

The script performs no simulation, export, or policy mutation.  It combines
the already-saved deterministic rollouts and PPO statistics into the V4
failure/constraint evidence requested by the campaign contract.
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
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
ACTION_SCALE = 0.25
LOWER_SELECTED = (0, 1, 3, 4, 5, 6, 7, 9, 10, 11, 14)
ORIGINAL_Q0 = {
    "delta_x_m": 1.0986912251,
    "E_root": 0.2194904762,
    "e_push_line_m": 0.1780784575,
    "provenance": "established Stage-A q0 engineering baseline",
}


def read_json(path: Path) -> dict[str, Any]:
    with path.open() as stream:
        return json.load(stream)


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=False) + "\n")


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def nested(value: dict[str, Any], *keys: str, default: Any = None) -> Any:
    current: Any = value
    for key in keys:
        if not isinstance(current, dict):
            return default
        current = current.get(key, default)
    return current


def numeric(value: Any, default: float | None = None) -> float | None:
    try:
        item = float(value)
    except (TypeError, ValueError):
        return default
    return item if math.isfinite(item) else default


def display(value: Any, precision: int = 4) -> str:
    item = numeric(value)
    return "—" if item is None else f"{item:.{precision}f}"


def parse_record(value: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def eval_row(label: str, report: dict[str, Any]) -> dict[str, Any]:
    displacement = report.get("displacement", {})
    root = report.get("root_tracking", {})
    palm = report.get("physical_palm", {})
    walk_palm = palm.get("walk", {})
    stability = report.get("stability", {})
    torque = report.get("torque", {})
    line = numeric(nested(report, "pushing_geometry", "e_push_line_m"))
    dx = numeric(displacement.get("delta_x_m"))
    eroot = numeric(root.get("E_root"))
    return {
        "label": label,
        "delta_x_m": dx,
        "delta_y_m": numeric(displacement.get("delta_y_m")),
        "delta_yaw_rad": numeric(displacement.get("delta_yaw_rad")),
        "mean_vx_mps": numeric(root.get("mean_vx_mps")),
        "E_vx": numeric(root.get("E_vx")),
        "E_vy": numeric(root.get("E_vy")),
        "E_wz": numeric(root.get("E_wz")),
        "E_root": eroot,
        "E_q_MAE_rad": numeric(nested(report, "upper_tracking", "E_q_MAE_rad")),
        "E_q_P95_rad": numeric(nested(report, "upper_tracking", "E_q_P95_rad")),
        "max_q_error_rad": numeric(nested(report, "upper_tracking", "max_q_error_rad")),
        "waist_actual_rad": numeric(nested(report, "waist_tracking", "actual_rad_median")),
        "waist_error_rad": numeric(nested(report, "waist_tracking", "E_waist_pitch_rad")),
        "Ddrop_m": numeric(palm.get("Ddrop_m")),
        "palm_semantics": bool(palm.get("semantic_valid_existing_10deg_and_front", 0)),
        "left_z_median_m": numeric(nested(walk_palm, "left", "z_median_m")),
        "left_z_min_m": numeric(nested(walk_palm, "left", "z_min_m")),
        "right_z_median_m": numeric(nested(walk_palm, "right", "z_median_m")),
        "right_z_min_m": numeric(nested(walk_palm, "right", "z_min_m")),
        "left_normal_median_deg": numeric(nested(walk_palm, "left", "normal_error_deg", "median")),
        "left_normal_worst_deg": numeric(nested(walk_palm, "left", "normal_error_deg", "worst")),
        "right_normal_median_deg": numeric(nested(walk_palm, "right", "normal_error_deg", "median")),
        "right_normal_worst_deg": numeric(nested(walk_palm, "right", "normal_error_deg", "worst")),
        "left_distal_median_deg": numeric(nested(walk_palm, "left", "distal_error_deg", "median")),
        "left_distal_worst_deg": numeric(nested(walk_palm, "left", "distal_error_deg", "worst")),
        "right_distal_median_deg": numeric(nested(walk_palm, "right", "distal_error_deg", "median")),
        "right_distal_worst_deg": numeric(nested(walk_palm, "right", "distal_error_deg", "worst")),
        "e_push_line_m": line,
        "R_x": dx / ORIGINAL_Q0["delta_x_m"] if dx is not None else None,
        "R_root": eroot / ORIGINAL_Q0["E_root"] if eroot is not None else None,
        "R_line": line / ORIGINAL_Q0["e_push_line_m"] if line is not None else None,
        "support_margin_median_m": numeric(nested(stability, "support_margin_proxy_m", "median")),
        "support_margin_min_m": numeric(nested(stability, "support_margin_proxy_m", "min")),
        "com_cop_median_m": numeric(nested(stability, "com_cop_xy_distance_m", "median")),
        "com_cop_max_m": numeric(nested(stability, "com_cop_xy_distance_m", "max")),
        "slip_mean_mps": numeric(nested(stability, "foot_slip_mps", "mean")),
        "slip_max_mps": numeric(nested(stability, "foot_slip_mps", "max")),
        "torque_ratio_max": numeric(torque.get("effort_ratio_max")),
        "fall": bool(report.get("fall", True)),
        "fall_reason": report.get("fall_reason"),
        "unexpected_nonfoot_contact": bool(nested(report, "unexpected_nonfoot_contact_over5N", "present", default=1)),
        "unexpected_links": nested(report, "unexpected_nonfoot_contact_over5N", "links", default=[]),
        "walk_window": report.get("walk_window", {}),
        "videos": report.get("videos", {}),
        "telemetry_csv": report.get("telemetry_csv"),
        "actor_obs_npz": report.get("actor_obs_npz"),
        "generic_evaluator_status": report.get("status"),
    }


def final_task_gate(row: dict[str, Any]) -> dict[str, bool]:
    return {
        "delta_x_positive": bool(row["delta_x_m"] is not None and row["delta_x_m"] > 0.0),
        "mean_vx_positive": bool(row["mean_vx_mps"] is not None and row["mean_vx_mps"] > 0.0),
        "Rx_ge_0p90": bool(row["R_x"] is not None and row["R_x"] >= 0.90),
        "Rroot_le_1p25": bool(row["R_root"] is not None and row["R_root"] <= 1.25),
        "Rline_le_1p25": bool(row["R_line"] is not None and row["R_line"] <= 1.25),
        "Ddrop_le_0p03": bool(row["Ddrop_m"] is not None and row["Ddrop_m"] <= 0.03),
        "no_fall": not row["fall"],
        "no_unexpected_nonfoot_contact": not row["unexpected_nonfoot_contact"],
        "physical_palm_semantics": bool(row["palm_semantics"]),
    }


def read_stats(root: Path, segment: str) -> list[dict[str, Any]]:
    return read_json(root / "training" / segment / "iteration_stats.json")["stats"]


def lambda_series(stats: list[dict[str, Any]], branch: str) -> list[dict[str, Any]]:
    result = []
    for stat in stats:
        terms = stat.get("reward_terms", {})
        result.append({
            "branch": branch,
            "iteration": int(stat["iteration"]),
            "lambda_reverse": numeric(terms.get("stage_a_v4_lambda_reverse"), 0.0),
            "lambda_root": numeric(terms.get("stage_a_v4_lambda_root"), 0.0),
            "lambda_support": numeric(terms.get("stage_a_v4_lambda_support"), 0.0),
            "lambda_slip": numeric(terms.get("stage_a_v4_lambda_slip"), 0.0),
            "cost_reverse_mean": numeric(terms.get("stage_a_v4_cost_reverse_mean"), 0.0),
            "cost_root_mean": numeric(terms.get("stage_a_v4_cost_root_mean"), 0.0),
            "cost_support_mean": numeric(terms.get("stage_a_v4_cost_support_mean"), 0.0),
            "cost_slip_mean": numeric(terms.get("stage_a_v4_cost_slip_mean"), 0.0),
            "reverse_termination_fraction": numeric(terms.get("stage_a_v4_reverse_termination"), 0.0),
        })
    return result


def walk_series(report: dict[str, Any]) -> dict[str, np.ndarray]:
    telemetry = Path(report["telemetry_csv"])
    values: dict[str, list[float]] = {key: [] for key in (
        "time_s", "root_x_m", "root_z_m", "vx_mps", "support_margin_proxy_m",
        "foot_slip_mps", "com_cop_xy_distance_m",
    )}
    with telemetry.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("phase") != "WALK":
                continue
            for key in values:
                item = numeric(row.get(key))
                if item is not None:
                    values[key].append(item)
    return {key: np.asarray(items, dtype=np.float64) for key, items in values.items()}


def action_observations(report: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    observations = np.asarray(np.load(report["actor_obs_npz"])["actor_obs"], dtype=np.float32)
    with Path(report["telemetry_csv"]).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    # One actor observation is produced every control step (four physics rows).
    phase = np.asarray([row.get("phase") for row in rows[::4]][: len(observations)])
    return observations, phase == "WALK"


def base_actor_from_state(action_dim: int, state: dict[str, Any]):
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    from stage_a_onnx_actor_recovery import make_official_actor
    import torch

    actor = make_official_actor(action_dim, 0.8)
    actor.load_state_dict(state, strict=True)
    return actor.eval(), torch


def reconstruct_lower(checkpoint: Path):
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import torch
    from falcon_g1.stage_a_residual_adapter import FrozenBaseResidualAdapterActor

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload["actor_model_state_dict"]["lower_body"]
    base, torch = base_actor_from_state(15, {
        key.removeprefix("base_actor."): value
        for key, value in state.items() if key.startswith("base_actor.")
    })
    allowed = tuple(torch.nonzero(state["adapter.output_mask"] > 0.5, as_tuple=False).flatten().tolist())
    bounds = state["adapter.max_action"].detach().cpu().tolist()
    wrapped = FrozenBaseResidualAdapterActor(
        base, 15, allowed, max_adapter_action=bounds,
        custom_action_std=float(state["custom_action_std"].item()),
        cancel_base_reference_channels=True,
    ).eval()
    wrapped.load_state_dict(state, strict=True)
    return wrapped, torch


def selected_delta_rows(values: np.ndarray, names: list[str], source: str) -> list[dict[str, Any]]:
    return [
        {
            "joint": names[index],
            "action_index": int(index),
            "source": source,
            "mean_signed_action": float(np.mean(values[:, index])),
            "mean_abs_action": float(np.mean(np.abs(values[:, index]))),
            "p95_abs_action": float(np.percentile(np.abs(values[:, index]), 95.0)),
            "max_abs_action": float(np.max(np.abs(values[:, index]))),
            "p95_abs_pd_target_delta_rad": float(ACTION_SCALE * np.percentile(np.abs(values[:, index]), 95.0)),
        }
        for index in LOWER_SELECTED
    ]


def residual_adapter_delta_table(checkpoint: Path, report: dict[str, Any], names: list[str]) -> list[dict[str, Any]]:
    wrapped, torch = reconstruct_lower(checkpoint)
    obs, mask = action_observations(report)
    selected = obs[mask]
    if len(selected) == 0:
        return []
    with torch.no_grad():
        delta = wrapped.adapter(torch.from_numpy(selected)).cpu().numpy().astype(np.float64)
    return selected_delta_rows(delta, names, "residual_adapter_delta")


def partial_base_delta_table(
    checkpoint: Path, report: dict[str, Any], exact_recovered: Path, names: list[str]
) -> list[dict[str, Any]]:
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import torch
    from falcon_g1.stage_a_residual_adapter import neutralize_reference_observation

    wrapped, torch = reconstruct_lower(checkpoint)
    exact_payload = torch.load(exact_recovered, map_location="cpu", weights_only=False)
    teacher, torch = base_actor_from_state(15, exact_payload["actor_state_dict"])
    obs, mask = action_observations(report)
    selected = torch.from_numpy(obs[mask])
    if selected.numel() == 0:
        return []
    with torch.no_grad():
        neutral = neutralize_reference_observation(selected)
        actual = wrapped.base_actor.act_inference(neutral).cpu().numpy().astype(np.float64)
        reference = teacher.act_inference(neutral).cpu().numpy().astype(np.float64)
    return selected_delta_rows(actual - reference, names, "partial_lower_base_minus_exact_teacher")


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(row) + " |" for row in rows),
    ])


def plot_lambda_curves(path: Path, residual: list[dict[str, Any]], partial: list[dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    series = [("reverse", "lambda_reverse", "cost_reverse_mean"), ("root", "lambda_root", "cost_root_mean"),
              ("support", "lambda_support", "cost_support_mean"), ("slip", "lambda_slip", "cost_slip_mean")]
    for axis, (name, lambda_key, cost_key) in zip(axes.flat, series):
        for label, records, color in (("V4 residual", residual, "#b04a5a"), ("partial lower", partial, "#237a57")):
            xs = [record["iteration"] for record in records]
            axis.plot(xs, [record[lambda_key] for record in records], label=f"{label} λ", color=color, lw=2)
            axis.plot(xs, [record[cost_key] for record in records], label=f"{label} cost", color=color, lw=1, ls="--")
        axis.set_title(name)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    axes[1, 0].set_xlabel("PPO iteration")
    axes[1, 1].set_xlabel("PPO iteration")
    fig.suptitle("V4 PPO-Lagrangian engineering-constraint duals and raw costs")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_stability(path: Path, final_report: dict[str, Any], q0_report: dict[str, Any], root_floor: float, slip_threshold: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    final = walk_series(final_report)
    q0 = walk_series(q0_report)
    fig, axes = plt.subplots(5, 1, figsize=(12, 11), sharex=True)
    fields = [
        ("vx_mps", "vx (m/s)", 0.0),
        ("root_z_m", "root z (m)", root_floor),
        ("support_margin_proxy_m", "support margin proxy (m)", 0.0),
        ("com_cop_xy_distance_m", "CoM-to-CoP proxy (m)", 0.0),
        ("foot_slip_mps", "foot slip (m/s)", slip_threshold),
    ]
    for axis, (field, title, threshold) in zip(axes, fields):
        axis.plot(final["time_s"], final[field], label="partial lower final", color="#b04a5a", lw=1.7)
        axis.plot(q0["time_s"], q0[field], label="same checkpoint q0", color="#237a57", lw=1.3)
        axis.axhline(threshold, color="#333333", lw=0.9, ls="--")
        axis.set_ylabel(title)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    axes[-1].set_xlabel("walk phase time (s)")
    fig.suptitle("Final-task versus q0: forward, root, support, CoM-to-CoP, and slip")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def write_delta_csv(path: Path, sections: dict[str, list[dict[str, Any]]]) -> None:
    fields = ["checkpoint", "joint", "action_index", "source", "mean_signed_action", "mean_abs_action", "p95_abs_action", "max_abs_action", "p95_abs_pd_target_delta_rad"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for checkpoint, rows in sections.items():
            for row in rows:
                writer.writerow({"checkpoint": checkpoint, **row})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    plots = root / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    reports = {
        "residual_iter20": read_json(root / "eval/v4_iter020_final/v4_iter020_final.json"),
        "residual_iter40": read_json(root / "eval/v4_iter040_final/v4_iter040_final.json"),
        "residual_iter50": read_json(root / "eval/v4_iter050_final/v4_iter050_final.json"),
        "partial_iter20": read_json(root / "eval/v4_partial_lower_iter020_final/v4_partial_lower_iter020_final.json"),
        "partial_iter50": read_json(root / "eval/v4_partial_lower_iter050_final/v4_partial_lower_iter050_final.json"),
        "partial_q0_iter20": read_json(root / "eval/v4_partial_lower_iter020_q0/v4_partial_lower_iter020_q0.json"),
        "partial_q0_iter50": read_json(root / "eval/v4_partial_lower_iter050_q0/v4_partial_lower_iter050_q0.json"),
    }
    rows = {label: eval_row(label, report) for label, report in reports.items()}
    gates = {label: final_task_gate(rows[label]) for label in (
        "residual_iter20", "residual_iter40", "residual_iter50", "partial_iter20", "partial_iter50"
    )}

    calibration = read_json(root / "v4_constraint_calibration.json")
    constraint = calibration["constraints"]
    residual_stats = sum((read_stats(root, part) for part in ("v4_iter020", "v4_iter040", "v4_iter050")), [])
    partial_stats = sum((read_stats(root, part) for part in ("v4_partial_lower_iter020", "v4_partial_lower_iter050")), [])
    residual_lambda = lambda_series(residual_stats, "residual")
    partial_lambda = lambda_series(partial_stats, "partial_lower")
    plot_lambda_curves(plots / "v4_lambda_curves.png", residual_lambda, partial_lambda)
    plot_stability(
        plots / "v4_partial_iter050_stability.png",
        reports["partial_iter50"], reports["partial_q0_iter50"],
        float(constraint["root_floor_m"]), float(constraint["slip_threshold_mps"]),
    )

    sys.path[:0] = [str(REPO / "src"), str(FALCON)]
    from falcon_g1.cp1_policy import OFFICIAL_POLICY_JOINT_ORDER
    names = list(OFFICIAL_POLICY_JOINT_ORDER[:15])
    residual20_ckpt = root / "checkpoints/v4_iter020_iter0020.pt"
    residual50_ckpt = root / "checkpoints/v4_iter050_iter0050.pt"
    partial20_ckpt = root / "checkpoints/v4_partial_lower_iter020_iter0020.pt"
    partial50_ckpt = root / "checkpoints/v4_partial_lower_iter050_iter0050.pt"
    partial20_meta = read_json(partial20_ckpt.with_suffix(partial20_ckpt.suffix + ".json"))
    exact_actor = Path(partial20_meta["actor_provenance"]["lower"]["path"])
    delta_sections = {
        "residual_iter20": residual_adapter_delta_table(residual20_ckpt, reports["residual_iter20"], names),
        "residual_iter50": residual_adapter_delta_table(residual50_ckpt, reports["residual_iter50"], names),
        "partial_iter20": partial_base_delta_table(partial20_ckpt, reports["partial_iter20"], exact_actor, names),
        "partial_iter50": partial_base_delta_table(partial50_ckpt, reports["partial_iter50"], exact_actor, names),
    }
    write_delta_csv(root / "v4_lower_joint_delta_table.csv", delta_sections)

    q0_retention = {}
    for label in ("partial_q0_iter20", "partial_q0_iter50"):
        row = rows[label]
        q0_retention[label] = {
            "Retain_forward": row["R_x"], "Retain_root": row["R_root"], "Retain_line": row["R_line"],
            "no_fall": not row["fall"], "no_unexpected_nonfoot_contact": not row["unexpected_nonfoot_contact"],
        }
        q0_retention[label]["pass"] = bool(
            q0_retention[label]["Retain_forward"] >= 0.95
            and q0_retention[label]["Retain_root"] <= 1.15
            and q0_retention[label]["Retain_line"] <= 1.25
            and q0_retention[label]["no_fall"]
            and q0_retention[label]["no_unexpected_nonfoot_contact"]
        )

    failure = read_json(root / "failure_chain_audit.json")
    failure_timeline = [
        {
            "label": item.get("label"),
            "first_failure_event": item.get("first_failure_event"),
            "first_failure_time_s": item.get("first_failure_time_s"),
            "events": {
                key: (value.get("time_s") if isinstance(value, dict) else None)
                for key, value in item.get("events", {}).items()
            },
        }
        for item in failure.get("cases", [])
    ]

    videos = {
        label: {view: info.get("path") for view, info in row["videos"].items()}
        for label, row in rows.items()
    }
    artifacts = {
        "diagnostic_checkpoints": {
            "partial_iter20": {"path": str(partial20_ckpt), "sha256": sha256(partial20_ckpt)},
            "partial_iter50": {"path": str(partial50_ckpt), "sha256": sha256(partial50_ckpt)},
        },
        "diagnostic_onnx": {
            "partial_iter20": str(root / "exports/v4_partial_lower_iter020_combined.onnx"),
            "partial_iter50": str(root / "exports/v4_partial_lower_iter050_combined.onnx"),
        },
        "export_reports": {
            "partial_iter20": str(root / "exports/v4_partial_lower_iter020_export.json"),
            "partial_iter50": str(root / "exports/v4_partial_lower_iter050_export.json"),
        },
    }
    closure = {
        "stage": "STAGE_A_V4_CONSTRAINED_FORWARD_GAIT_ADAPTATION",
        "RUN_ROOT": str(root),
        "fixed_task": "vx=.3, vy=wz=0; waist forward=6deg; upper=Z072_BETA06; calibrated physical-palm world z=.72; no box/no force",
        "failure_event_timeline": failure_timeline,
        "policy": {
            "residual_phase": "exact recovered official FALCON frozen + zero lower residual adapter; upper custom-reference output frozen zero",
            "fallback": "PARTIAL_LOWER_FINETUNE: separate exact lower teacher; only actual lower base final hidden and output linear layers trainable; lower residual held zero; upper remains frozen zero",
            "lower_channels": [names[index] for index in LOWER_SELECTED],
            "final_task_teacher_ratio": 0.0,
            "q0_anchor_teacher": "strong lower preservation",
        },
        "constraint": {
            "label": "PPO_LAGRANGIAN_ENGINEERING_CONSTRAINT",
            "calibration": calibration,
            "duals_residual": residual_lambda,
            "duals_partial_lower": partial_lambda,
            "hard_reverse_guard": "transition+0.25s then 0.5s sustained rolling vx<0 and negative forward displacement",
        },
        "dynamic_rows": rows,
        "project_final_task_gates": gates,
        "q0_retention": q0_retention,
        "lower_joint_delta": delta_sections,
        "plots": {
            "lambda_curves": str(plots / "v4_lambda_curves.png"),
            "final_vs_q0_stability": str(plots / "v4_partial_iter050_stability.png"),
        },
        "videos": videos,
        "artifacts": artifacts,
        "best_checkpoint": None,
        "best_onnx": None,
        "failure_classification": "PARTIAL_LOWER_FINETUNE_FAIL",
        "STAGE_A_STATUS": "PARTIAL_LOWER_FINETUNE_FAIL",
        "decision": "No final-task candidate produced positive forward gait. Stop posture/policy search in this campaign; diagnostic artifacts are not promotable.",
    }
    write_json(root / "stage_a_v4_constrained_forward_closure.json", closure)

    metrics_rows = []
    for label in ("residual_iter20", "residual_iter40", "residual_iter50", "partial_iter20", "partial_iter50"):
        row, gate = rows[label], gates[label]
        metrics_rows.append([
            label, display(row["delta_x_m"]), display(row["mean_vx_mps"]), display(row["E_root"]),
            display(row["e_push_line_m"]), display(row["Ddrop_m"]), display(row["support_margin_min_m"]),
            display(row["slip_mean_mps"]), "YES" if row["fall"] else "NO",
            "YES" if row["unexpected_nonfoot_contact"] else "NO",
            "PASS" if all(gate.values()) else "FAIL",
        ])
    delta_rows = []
    for checkpoint, section in delta_sections.items():
        for item in section:
            delta_rows.append([
                checkpoint, item["joint"], display(item["mean_abs_action"], 5),
                display(item["p95_abs_action"], 5), display(item["p95_abs_pd_target_delta_rad"], 5),
            ])
    q0_rows = [[
        label, display(record["Retain_forward"]), display(record["Retain_root"]), display(record["Retain_line"]),
        "YES" if record["no_fall"] else "NO", "YES" if record["no_unexpected_nonfoot_contact"] else "NO",
        "PASS" if record["pass"] else "FAIL",
    ] for label, record in q0_retention.items()]
    timeline_rows = [[
        str(item["label"]), str(item["first_failure_event"]), display(item["first_failure_time_s"], 3),
        display(item["events"].get("rolling_vx_negative"), 3), display(item["events"].get("root_below_q0_calibrated_floor"), 3),
        display(item["events"].get("sustained_slip_above_q0_p95"), 3),
    ] for item in failure_timeline]
    video_rows = [[label, "<br>".join(path for path in views.values() if path)] for label, views in videos.items()]
    md = "\n".join([
        "# Stage-A V4 constrained forward-gait closure",
        "",
        f"`RUN_ROOT={root}`",
        "",
        "`STAGE_A_STATUS=PARTIAL_LOWER_FINETUNE_FAIL`",
        "",
        "The final task was unchanged throughout: vx=.3, waist=+6°, Z072_BETA06, calibrated palm world-z=.72, no box/no force.  The generic evaluator's rollout-complete status is not the project gait gate; the table below applies the V4 gate directly.",
        "",
        "## Failure-event timeline",
        "",
        markdown_table(["trial", "first event", "t first", "rolling vx<0", "root floor", "slip>q0 P95"], timeline_rows),
        "",
        "## V4 policy and constraint",
        "",
        "Residual stage: frozen exact recovered FALCON + zero residual adapter, with full custom upper PD reference and frozen-zero upper residual.  Fallback: only the actual lower base's final hidden and output linear layers were trainable; a separate exact lower teacher stayed immutable, the lower residual remained zero, and upper stayed frozen.  This is `PPO_LAGRANGIAN_ENGINEERING_CONSTRAINT`, not CPO.",
        "",
        f"q0-calibrated floor={constraint['root_floor_m']:.6f} m; q0 slip P95={constraint['slip_threshold_mps']:.6f} m/s.  Constraint plots: `{plots / 'v4_lambda_curves.png'}` and `{plots / 'v4_partial_iter050_stability.png'}`.",
        "",
        "## Dynamic results",
        "",
        markdown_table(["candidate", "Δx", "mean vx", "Eroot", "line", "Ddrop", "support min", "slip mean", "fall", "non-foot", "project gate"], metrics_rows),
        "",
        "## q0 retention",
        "",
        markdown_table(["checkpoint", "Retain forward", "Retain root", "Retain line", "no fall", "no non-foot", "gate"], q0_rows),
        "",
        "## Lower joint changes",
        "",
        "For residual checkpoints the values are adapter deltas.  For partial checkpoints they are actual lower-base action change versus the separate exact recovered teacher on saved final-task WALK observations.",
        "",
        markdown_table(["checkpoint", "joint", "mean |Δa|", "P95 |Δa|", "P95 PD Δq (rad)"], delta_rows),
        "",
        f"Machine-readable table: `{root / 'v4_lower_joint_delta_table.csv'}`.",
        "",
        "## Videos",
        "",
        markdown_table(["rollout", "videos"], video_rows),
        "",
        "## Decision",
        "",
        "`best_checkpoint=NONE`  ",
        "`best_onnx=NONE`  ",
        "`FAILURE_CLASSIFICATION=PARTIAL_LOWER_FINETUNE_FAIL`  ",
        "`STAGE_A_STATUS=PARTIAL_LOWER_FINETUNE_FAIL`",
        "",
        "The bounded residual and partial-lower branches both remained in reverse gait under the fixed task.  No box, force, Stage B, or additional posture search was started.",
    ])
    (root / "stage_a_v4_constrained_forward_closure.md").write_text(md + "\n")


if __name__ == "__main__":
    main()
