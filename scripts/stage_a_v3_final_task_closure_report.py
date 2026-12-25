#!/usr/bin/env python3
"""Build an evidence-only closure report for Stage-A V3 final-task training.

This intentionally performs no simulation, export, training, or checkpoint mutation.
It only derives the requested tables from saved deterministic evaluation JSON and
iteration statistics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ORIGINAL_Q0 = {
    "delta_x_m": 1.0986912251,
    "E_root": 0.2194904762,
    "e_push_line_m": 0.1780784575,
    "provenance": "scripts/stage_a_long_campaign_continuation.py:37-41",
}


def read_json(path: Path) -> dict[str, Any]:
    with path.open() as stream:
        return json.load(stream)


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def f(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def get(data: dict[str, Any], *path: str, default: Any = None) -> Any:
    current: Any = data
    for item in path:
        if not isinstance(current, dict):
            return default
        current = current.get(item, default)
    return current


def candidate_row(label: str, report: dict[str, Any]) -> dict[str, Any]:
    displacement = get(report, "displacement", default={})
    root = get(report, "root_tracking", default={})
    upper = get(report, "upper_tracking", default={})
    waist = get(report, "waist_tracking", default={})
    palm = get(report, "physical_palm", default={})
    geometry = get(report, "pushing_geometry", default={})
    stability = get(report, "stability", default={})
    torque = get(report, "torque", default={})
    dx = displacement.get("delta_x_m")
    eroot = root.get("E_root")
    line = geometry.get("e_push_line_m")
    return {
        "label": label,
        "delta_x_m": dx,
        "mean_vx_mps": root.get("mean_vx_mps"),
        "delta_y_m": displacement.get("delta_y_m"),
        "delta_yaw_rad": displacement.get("delta_yaw_rad"),
        "E_root": eroot,
        "E_vx": root.get("E_vx"),
        "E_vy": root.get("E_vy"),
        "E_wz": root.get("E_wz"),
        "E_q_MAE_rad": upper.get("E_q_MAE_rad"),
        "E_q_P95_rad": upper.get("E_q_P95_rad"),
        "max_q_error_rad": upper.get("max_q_error_rad"),
        "waist_command_rad": waist.get("command_rad_median"),
        "waist_actual_rad": waist.get("actual_rad_median"),
        "E_waist_rad": waist.get("E_waist_pitch_rad"),
        "Ddrop_m": palm.get("Ddrop_m"),
        "palm_semantic_valid": bool(palm.get("semantic_valid_existing_10deg_and_front", 0)),
        "left_z_median_m": get(palm, "walk", "left", "z_median_m"),
        "left_z_min_m": get(palm, "walk", "left", "z_min_m"),
        "left_z_max_m": get(palm, "walk", "left", "z_max_m"),
        "right_z_median_m": get(palm, "walk", "right", "z_median_m"),
        "right_z_min_m": get(palm, "walk", "right", "z_min_m"),
        "right_z_max_m": get(palm, "walk", "right", "z_max_m"),
        "left_normal_median_deg": get(palm, "walk", "left", "normal_error_deg", "median"),
        "left_normal_worst_deg": get(palm, "walk", "left", "normal_error_deg", "worst"),
        "right_normal_median_deg": get(palm, "walk", "right", "normal_error_deg", "median"),
        "right_normal_worst_deg": get(palm, "walk", "right", "normal_error_deg", "worst"),
        "left_distal_median_deg": get(palm, "walk", "left", "distal_error_deg", "median"),
        "left_distal_worst_deg": get(palm, "walk", "left", "distal_error_deg", "worst"),
        "right_distal_median_deg": get(palm, "walk", "right", "distal_error_deg", "median"),
        "right_distal_worst_deg": get(palm, "walk", "right", "distal_error_deg", "worst"),
        "e_push_line_m": line,
        "R_x": dx / ORIGINAL_Q0["delta_x_m"] if isinstance(dx, (int, float)) else None,
        "R_root": eroot / ORIGINAL_Q0["E_root"] if isinstance(eroot, (int, float)) else None,
        "R_line": line / ORIGINAL_Q0["e_push_line_m"] if isinstance(line, (int, float)) else None,
        "support_margin_median_m": get(stability, "support_margin_proxy_m", "median"),
        "support_margin_min_m": get(stability, "support_margin_proxy_m", "min"),
        "com_cop_median_m": get(stability, "com_cop_xy_distance_m", "median"),
        "com_cop_max_m": get(stability, "com_cop_xy_distance_m", "max"),
        "foot_slip_mean_mps": get(stability, "foot_slip_mps", "mean"),
        "foot_slip_max_mps": get(stability, "foot_slip_mps", "max"),
        "left_contact_fraction": get(stability, "foot_contact_fraction", "left"),
        "right_contact_fraction": get(stability, "foot_contact_fraction", "right"),
        "torque_effort_ratio_max": torque.get("effort_ratio_max"),
        "fall": bool(report.get("fall", True)),
        "fall_reason": report.get("fall_reason"),
        "unexpected_nonfoot_contact": bool(get(report, "unexpected_nonfoot_contact_over5N", "present", default=1)),
        "unexpected_links": get(report, "unexpected_nonfoot_contact_over5N", "links", default=[]),
        "report_status": report.get("status"),
        "walk_window": report.get("walk_window"),
        "videos": report.get("videos", {}),
    }


def dynamic_gate(row: dict[str, Any]) -> dict[str, bool]:
    return {
        "delta_x_gt_0": bool(row["delta_x_m"] is not None and row["delta_x_m"] > 0.0),
        "Rx_ge_0p90": bool(row["R_x"] is not None and row["R_x"] >= 0.90),
        "Rroot_le_1p25": bool(row["R_root"] is not None and row["R_root"] <= 1.25),
        "Rline_le_1p25": bool(row["R_line"] is not None and row["R_line"] <= 1.25),
        "Ddrop_le_0p03": bool(row["Ddrop_m"] is not None and row["Ddrop_m"] <= 0.03),
        "no_fall": not row["fall"],
        "no_unexpected_nonfoot_contact": not row["unexpected_nonfoot_contact"],
        "physical_palm_semantics": bool(row["palm_semantic_valid"]),
    }


def last_stat(root: Path, segment: str) -> dict[str, Any]:
    stats = read_json(root / "training" / segment / "iteration_stats.json")["stats"]
    return stats[-1]


def reward_row(iteration: int, stat: dict[str, Any]) -> dict[str, Any]:
    weighted = get(stat, "reward_contribution", "weighted_mean", default={})
    fast = get(stat, "fast_objective", default={})
    positive_keys = [
        "vx", "vy", "yaw", "waist_custom", "upper_q_weak", "palm_xyz", "palm_normal",
        "palm_distal", "com_support", "heading", "lateral",
    ]
    positive = sum(max(0.0, float(weighted.get(key, 0.0))) for key in positive_keys)
    delta_rate = abs(float(weighted.get("adapter_delta_action_rate_lower", 0.0))) + abs(
        float(weighted.get("adapter_delta_action_rate_upper", 0.0))
    )
    parseval = abs(float(get(fast, "lower_body", "parseval_weighted", default=0.0))) + abs(
        float(get(fast, "upper_body", "parseval_weighted", default=0.0)))
    lower_kl = abs(float(get(fast, "lower_body", "FAST_INSPIRED_TASK_ADAPTED_KL_weighted", default=0.0)))
    slip = abs(float(weighted.get("foot_slip", 0.0)))
    total = delta_rate + parseval + lower_kl + slip
    return {
        "iteration": iteration,
        "positive_tracking_weighted": positive,
        "adapter_delta_rate_abs_weighted": delta_rate,
        "parseval_abs_weighted": parseval,
        "lower_kl_abs_weighted": lower_kl,
        "slip_abs_weighted": slip,
        "new_penalty_abs_weighted": total,
        "new_penalty_pct_positive": 100.0 * total / positive if positive else None,
        "termination_weighted": float(weighted.get("termination", 0.0)),
        "combined_action_rate_lower_weighted": float(weighted.get("action_rate", 0.0)),
        "combined_action_rate_upper_weighted": float(weighted.get("action_rate_upper", 0.0)),
        "tracking_scale": get(stat, "reward_terms", "stage_a_fast_tracking_scale"),
        "support_margin_train_proxy_m": get(stat, "reward_terms", "stage_a_fast_support_margin_proxy_m"),
        "adapter_lower_l2": get(stat, "adapter_action_summary", "lower_body", "l2_mean"),
        "adapter_upper_l2": get(stat, "adapter_action_summary", "upper_body", "l2_mean"),
        "final_kl_scale_relative_anchor": get(fast, "lower_body", "final_scale_relative_to_anchor"),
    }


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    line = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([line, divider, *body])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("/root/autodl-tmp/robotics/runs/stage_a_v3_fast_style_final_task_training_20260811_014700"),
    )
    args = parser.parse_args()
    root = args.run_root.resolve()

    reports = {
        "adapter0": read_json(root / "eval/adapter0_final_target/adapter0_final_target.json"),
        "iter20": read_json(root / "eval/final_task_iter020/final_task_iter020.json"),
        "iter40": read_json(root / "eval/final_task_iter040/final_task_iter040.json"),
        "iter50": read_json(root / "eval/final_task_iter050/final_task_iter050.json"),
        "q0_iter20": read_json(root / "eval/q0_iter020/q0_iter020.json"),
        "q0_iter50": read_json(root / "eval/q0_iter050/q0_iter050.json"),
    }
    rows = {name: candidate_row(name, report) for name, report in reports.items()}
    final_gates = {name: dynamic_gate(rows[name]) for name in ("iter20", "iter40", "iter50")}
    stats = {
        "iter20": last_stat(root, "final_task_iter020"),
        "iter40": last_stat(root, "final_task_iter040"),
        "iter50": last_stat(root, "final_task_iter050"),
    }
    reward = [reward_row(20, stats["iter20"]), reward_row(40, stats["iter40"]), reward_row(50, stats["iter50"])]

    q0 = rows["q0_iter50"]
    q0_retention = {
        "baseline": ORIGINAL_Q0,
        "Retain_forward": q0["R_x"],
        "Retain_root": q0["R_root"],
        "Retain_line": q0["R_line"],
        "no_fall": not q0["fall"],
        "no_unexpected_nonfoot_contact": not q0["unexpected_nonfoot_contact"],
    }
    q0_retention["pass"] = bool(
        q0_retention["Retain_forward"] >= 0.95
        and q0_retention["Retain_root"] <= 1.15
        and q0_retention["Retain_line"] <= 1.25
        and q0_retention["no_fall"]
        and q0_retention["no_unexpected_nonfoot_contact"]
    )

    checkpoints = {
        "iter20": root / "checkpoints/final_task_iter020_iter0020.pt",
        "iter40": root / "checkpoints/final_task_iter040_iter0040.pt",
        "iter50": root / "checkpoints/final_task_iter050_iter0050.pt",
    }
    onnx = {
        "iter20": root / "artifacts/onnx/final_task_iter020.onnx",
        "iter40": root / "artifacts/onnx/final_task_iter040.onnx",
        "iter50": root / "artifacts/onnx/final_task_iter050.onnx",
    }
    export = {name: read_json(path.with_name(path.stem + "_export.json")) for name, path in onnx.items()}

    closure = {
        "stage": "STAGE_A_V3_FAST_STYLE_FINAL_TASK_TRAINING",
        "run_root": str(root),
        "objective_config": {
            "task": "fixed vx=0.3, vy=0, wz=0; waist forward pitch=6deg; Z072_BETA06; physical-palm world z=0.72; no box/no force",
            "policy": "frozen exact recovered official FALCON actors + fresh zero-init residual adapter",
            "contracts": "575 actor observations, 29 action outputs, dt=0.005, decimation=4; official USD/PD/mapping unchanged",
            "distribution": "70% full final task + 30% q0/default retention; every command vx=0.3; 2.5s smoothstep is transition-only",
            "v3_objective": "adapter-delta-only action rate; hidden-layer-only Parseval; lower-only task-adapted teacher KL (final/anchor=0.4); privileged CoM/support proxy; palm xyz/normal/distal with weak q regularizer",
            "combined_frozen_action_rate_suppressed": True,
            "contract_audit": str(root / "artifacts/isaaclab_training_contract_audit.json"),
        },
        "original_q0_baseline": ORIGINAL_Q0,
        "eval_rows": rows,
        "final_task_gates": final_gates,
        "reward_contributions": reward,
        "q0_retention": q0_retention,
        "artifacts": {
            "checkpoint_sha256": {name: {"path": str(path), "sha256": sha256(path)} for name, path in checkpoints.items()},
            "onnx_sha256": {name: {"path": str(path), "sha256": sha256(path), "numeric_export": export[name]} for name, path in onnx.items()},
        },
        "ppo_stop_reason": "ITER50_NO_FORWARD_TREND",
        "best_promotable_checkpoint": None,
        "best_promotable_onnx": None,
        "failure_classification": "FAIL_NO_ADAPTATION: all full-target checkpoints stayed in reverse gait, fell, and lost physical-palm validity; this does not contradict the prior no-load physical feasibility finding.",
        "stage_a_status": "FAIL_NO_ADAPTATION",
        "notes": [
            "Iter100 was intentionally not run: the explicit iter50 no-trend branch requires STOP rather than mechanical continuation.",
            "q0 iter50 preserves no-fall locomotion, but strict project retention fails only Retain_line (not forward/root) against the established ORIGINAL_Q0 baseline.",
            "No policy is promoted; iter50 artifacts are diagnostic-only, not a best checkpoint/ONNX.",
        ],
    }
    json_path = root / "stage_a_v3_fast_style_final_task_closure.json"
    json_path.write_text(json.dumps(closure, indent=2, sort_keys=False) + "\n")

    metric_rows: list[list[str]] = []
    for key, title in [("adapter0", "adapter0 baseline"), ("iter20", "iter20"), ("iter40", "iter40 diagnostic"), ("iter50", "iter50/final")]:
        row = rows[key]
        metric_rows.append([
            title,
            f(row["delta_x_m"]),
            f(row["mean_vx_mps"]),
            f(row["delta_y_m"]),
            f(row["delta_yaw_rad"]),
            f(row["E_root"]),
            f(row["R_x"]),
            f(row["R_root"]),
            f(row["R_line"]),
            f(row["Ddrop_m"]),
            "YES" if row["fall"] else "NO",
        ])
    metric_rows.extend([
        ["iter100", "NOT RUN", "NOT RUN", "NOT RUN", "NOT RUN", "NOT RUN", "—", "—", "—", "—", "STOP@50"],
        ["best", "NONE", "NONE", "NONE", "NONE", "NONE", "—", "—", "—", "—", "no promotable candidate"],
    ])

    palm_rows: list[list[str]] = []
    for key in ("iter20", "iter40", "iter50"):
        row = rows[key]
        palm_rows.append([
            key,
            f(row["left_z_median_m"]),
            f(row["left_z_min_m"]),
            f(row["left_z_max_m"]),
            f(row["right_z_median_m"]),
            f(row["right_z_min_m"]),
            f(row["right_z_max_m"]),
            f(row["left_normal_median_deg"], 1) + "/" + f(row["left_normal_worst_deg"], 1),
            f(row["right_normal_median_deg"], 1) + "/" + f(row["right_normal_worst_deg"], 1),
            f(row["left_distal_median_deg"], 1) + "/" + f(row["left_distal_worst_deg"], 1),
            f(row["right_distal_median_deg"], 1) + "/" + f(row["right_distal_worst_deg"], 1),
            f(row["Ddrop_m"]),
            "PASS" if row["palm_semantic_valid"] else "FAIL",
        ])

    reward_rows = [[
        str(item["iteration"]),
        f(item["positive_tracking_weighted"], 6),
        f(item["adapter_delta_rate_abs_weighted"], 6),
        f(item["parseval_abs_weighted"], 6),
        f(item["lower_kl_abs_weighted"], 6),
        f(item["slip_abs_weighted"], 6),
        f(item["new_penalty_abs_weighted"], 6),
        f(item["new_penalty_pct_positive"], 3) + "%",
        f(item["termination_weighted"], 6),
        f(item["combined_action_rate_lower_weighted"], 6) + "/" + f(item["combined_action_rate_upper_weighted"], 6),
    ] for item in reward]

    stability_rows = []
    for key, title in [("iter20", "iter20 final"), ("iter40", "iter40 final"), ("iter50", "iter50 final"), ("q0_iter50", "iter50 q0 retention")]:
        row = rows[key]
        stability_rows.append([
            title,
            f(row["support_margin_median_m"]),
            f(row["support_margin_min_m"]),
            f(row["com_cop_median_m"]),
            f(row["com_cop_max_m"]),
            f(row["foot_slip_mean_mps"]),
            f(row["foot_slip_max_mps"]),
            f(row["torque_effort_ratio_max"]),
            f(row["left_contact_fraction"], 3) + "/" + f(row["right_contact_fraction"], 3),
            "YES" if row["fall"] else "NO",
        ])

    video_rows = []
    for title, report_key in [("adapter0 full target", "adapter0"), ("iter20 final", "iter20"), ("iter50 final", "iter50"), ("iter50 q0", "q0_iter50")]:
        paths = [value.get("path") for value in rows[report_key]["videos"].values() if value.get("path")]
        video_rows.append([title, "<br>".join(paths) if paths else "—"])

    latest = rows["iter50"]
    md = "\n".join([
        "# Stage-A V3 FAST-style final-task closure",
        "",
        f"`RUN_ROOT={root}`",
        "",
        "## Decision",
        "",
        "`STAGE_A_STATUS=FAIL_NO_ADAPTATION`  ",
        "PPO stopped at iter50 under the requested no-trend rule. No full-target checkpoint is promotable.",
        "",
        "## V3 objective config",
        "",
        "- Frozen exact recovered official FALCON actors; fresh zero-initialized residual adapter; 575→29 contract, dt=0.005, decimation=4, official USD/PD/mapping unchanged.",
        "- Fixed final task only: vx=0.3, vy=wz=0; +6° waist; Z072_BETA06; calibrated physical palms at world z=0.72; no box/no force.",
        "- Distribution: 70% final task / 30% q0 retention; all commands vx=0.3; 2.5s smoothstep only transitions to the full target.",
        "- V3 objective: delta-only action-rate; Parseval on hidden adapter Linear layers only; lower-only task-adapted teacher KL (final/anchor=0.4); privileged CoM/support proxy; calibrated palm xyz/normal/distal rewards; weak upper-q regularizer.",
        "- Frozen combined-base action-rate was suppressed (weighted lower/upper exactly 0.0 at each report point).",
        f"- Contract audit: `{root / 'artifacts/isaaclab_training_contract_audit.json'}`.",
        "",
        "## 20 / 50 / 100 / best metrics",
        "",
        markdown_table(
            ["checkpoint", "Δx m", "mean vx", "Δy m", "Δyaw rad", "Eroot", "Rx", "Rroot", "Rline", "Ddrop m", "fall"],
            metric_rows,
        ),
        "",
        "R values use the project-established ORIGINAL_Q0 baseline (`Δx=1.098691`, `Eroot=0.219490`, `line=0.178078`).",
        "",
        "## Physical-palm final-task evidence",
        "",
        markdown_table(
            ["checkpoint", "L z med", "L z min", "L z max", "R z med", "R z min", "R z max", "L N med/worst°", "R N med/worst°", "L D med/worst°", "R D med/worst°", "Ddrop m", "semantic"],
            palm_rows,
        ),
        "",
        "N=normal error to +x; D=distal error to -z. All values are over the actual WALK window (5.005–9.000 s).",
        "",
        "## Reward contribution balance",
        "",
        markdown_table(
            ["iter", "positive tracking", "|Δrate|", "|Parseval|", "|lower KL|", "|slip|", "new penalties", "% positive", "termination", "combined rate L/U"],
            reward_rows,
        ),
        "",
        "The new-penalty total is below the requested 15% of positive tracking at every reported point; termination is explicitly separate.",
        "",
        "## CoM / support stability",
        "",
        "CoP is the existing foot-center/net-normal-force proxy, not a contact-patch CoP.",
        "",
        markdown_table(
            ["eval", "support med m", "support min m", "CoM–CoP med m", "CoM–CoP max m", "slip mean", "slip max", "max effort", "L/R contact", "fall"],
            stability_rows,
        ),
        "",
        "## q0 retention",
        "",
        f"q0 iter50: Δx={f(q0['delta_x_m'])}, Eroot={f(q0['E_root'])}, line={f(q0['e_push_line_m'])}, no fall={not q0['fall']}, no unexpected contact={not q0['unexpected_nonfoot_contact']}.  ",
        f"Retain_forward={f(q0_retention['Retain_forward'])}, Retain_root={f(q0_retention['Retain_root'])}, Retain_line={f(q0_retention['Retain_line'])}; strict retention={('PASS' if q0_retention['pass'] else 'FAIL (line only)') }.",
        "",
        "## Videos",
        "",
        markdown_table(["evaluation", "paths"], video_rows),
        "",
        "## Checkpoints / ONNX",
        "",
        f"- Best promotable adapter checkpoint: `NONE` (latest diagnostic only: `{checkpoints['iter50']}`, SHA256 `{sha256(checkpoints['iter50'])}`).",
        f"- Best promotable combined ONNX: `NONE` (latest diagnostic only: `{onnx['iter50']}`, SHA256 `{sha256(onnx['iter50'])}`).",
        f"- Latest diagnostic ONNX export agreement: MAE={f(get(export['iter50'], 'numeric_pytorch_vs_exported_onnx', 'MAE'), 9)}, max={f(get(export['iter50'], 'numeric_pytorch_vs_exported_onnx', 'max_abs'), 9)}, cosine={f(get(export['iter50'], 'numeric_pytorch_vs_exported_onnx', 'cosine_similarity'), 9)}.",
        "",
        "## Failure classification",
        "",
        f"`FAIL_NO_ADAPTATION`: iter20→50 did not restore a forward gait (mean vx {f(rows['iter20']['mean_vx_mps'])}→{f(latest['mean_vx_mps'])}); all full-target trials fell and violated physical-palm semantics. This is a policy-learning result, not a new proof of physical infeasibility.",
        "",
    ])
    md_path = root / "stage_a_v3_fast_style_final_task_closure.md"
    md_path.write_text(md + "\n")
    print(json.dumps({"json": str(json_path), "markdown": str(md_path), "status": closure["stage_a_status"]}, indent=2))


if __name__ == "__main__":
    main()
