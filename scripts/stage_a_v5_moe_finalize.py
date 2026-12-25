#!/usr/bin/env python3
"""Assemble the evidence-only closure report for Stage-A V5.

This script neither trains nor evaluates.  It reads the immutable V5
artifacts and applies the project's pre-existing dynamic palm validity
checks (height droop <= 0.03 m, normal/distal semantics, no fall/contact)
to make a promotability decision explicit.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np


def read_json(path: Path):
    if not path.is_file():
        raise RuntimeError(f"REQUIRED_ARTIFACT_MISSING:{path}")
    return json.loads(path.read_text())


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def maybe(value, default=None):
    return default if value is None else value


def palm_summary(report: dict) -> dict:
    palm = report["physical_palm"]
    walk = palm["walk"]
    result = {"Ddrop_m": palm["Ddrop_m"], "semantic_valid_existing_10deg_and_front": bool(palm["semantic_valid_existing_10deg_and_front"])}
    for side in ("left", "right"):
        value = walk[side]
        result[side] = {
            "z_median_m": value["z_median_m"],
            "z_min_m": value["z_min_m"],
            "z_max_m": value["z_max_m"],
            "normal_median_deg": value["normal_error_deg"]["median"],
            "normal_worst_deg": value["normal_error_deg"]["worst"],
            "distal_median_deg": value["distal_error_deg"]["median"],
            "distal_worst_deg": value["distal_error_deg"]["worst"],
        }
    return result


def eval_summary(report: dict, name: str) -> dict:
    return {
        "name": name,
        "checkpoint_iteration": maybe(report.get("v5_moe_checkpoint", {}).get("iteration")),
        "delta_x_m": report["displacement"]["delta_x_m"],
        "delta_y_m": report["displacement"]["delta_y_m"],
        "delta_yaw_rad": report["displacement"]["delta_yaw_rad"],
        "mean_vx_mps": report["root_tracking"]["mean_vx_mps"],
        "E_root": report["root_tracking"]["E_root"],
        "e_push_line_m": report["pushing_geometry"]["e_push_line_m"],
        "support_margin_proxy_min_m": report["stability"]["support_margin_proxy_m"]["min"],
        "fall": bool(report["fall"]),
        "nonfoot_contact_over5N": bool(report["unexpected_nonfoot_contact_over5N"]["present"]),
        "waist_MAE_rad": report["waist_tracking"]["E_waist_pitch_rad"],
        "upper_MAE_rad": report["upper_tracking"]["E_q_MAE_rad"],
        "palm": palm_summary(report),
        "videos": {key: value["path"] for key, value in report.get("videos", {}).items() if value.get("exists")},
    }


def touchdown_table(report: dict, name: str) -> list[dict]:
    gait = report["gait"]
    capture = report["stability"]["capture_point_world_xy_m"]
    records = []
    for side in ("left", "right"):
        values = gait["touchdown_foot_placement"][side]["x_relative_root_m"]
        records.append({
            "evaluation": name,
            "side": side,
            "touchdown_count": len(values),
            "touchdown_x_relative_root_m_mean": float(statistics.fmean(values)) if values else None,
            "touchdown_x_relative_root_m_min": float(min(values)) if values else None,
            "touchdown_x_relative_root_m_max": float(max(values)) if values else None,
            "step_frequency_hz": gait["step_frequency_hz"][side],
            "capture_point_x_median_m": capture["median"][0],
            "capture_point_y_median_m": capture["median"][1],
            "support_margin_proxy_min_m": report["stability"]["support_margin_proxy_m"]["min"],
        })
    return records


def train_iteration_diagnostic(worker_result: dict, iteration: int) -> dict:
    record = worker_result["checkpoint_records"][str(iteration)]
    stat = record["iteration_stat"]
    return {
        "iteration": int(iteration),
        "actor_updates": stat.get("actor_updates_by_key"),
        "actor_lr": stat.get("actor_lr"),
        "advantage": stat.get("v5_multi_critic"),
        "routing": stat.get("v5_routing"),
        "critic": stat.get("critic_diagnostics"),
    }


def table_row(value: dict) -> str:
    palm = value["palm"]
    return (
        f"| {value['name']} | {value['delta_x_m']:.3f} | {value['mean_vx_mps']:.3f} | "
        f"{value['delta_y_m']:.3f} | {value['delta_yaw_rad']:.3f} | {value['e_push_line_m']:.3f} | "
        f"{value['support_margin_proxy_min_m']:.3f} | {palm['left']['z_median_m']:.3f}/{palm['right']['z_median_m']:.3f} | "
        f"{palm['Ddrop_m']:.3f} | {int(value['fall'])}/{int(value['nonfoot_contact_over5N'])} |"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--export-report", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-md", required=True, type=Path)
    args = parser.parse_args()
    run = args.run_root.resolve()

    eval20 = read_json(run / "v5_iter020_direct_final_eval_retry.json")
    eval50 = read_json(run / "v5_iter050_direct_final_eval.json")
    best = read_json(run / "v5_iter070_upperonly_direct_final_eval.json")
    q0 = read_json(run / "v5_iter070_q0_retention_eval.json")
    # The simulator is deterministic when the same trusted gait-bank frame
    # is used.  These two final no-training checks deliberately vary that
    # verified q0 gait phase instead of presenting duplicate seed-35 traces
    # as independent evidence.
    seed71 = read_json(run / "v5_iter070_push_phase200_seed71.json")
    seed107 = read_json(run / "v5_iter070_push_phase600_seed107.json")
    diagnosis = read_json(run / "transition_vs_direct_diagnosis.json")
    audit = read_json(run / "artifacts" / "v5_moe_contract_audit.json")
    export = read_json(args.export_report.resolve())
    lower20 = read_json(run / "training" / "v5_push_lower_iter020_postreset" / "worker_result.json")
    lower50 = read_json(run / "training" / "v5_push_lower_iter020_to050" / "worker_result.json")
    upper70 = read_json(run / "training" / "v5_push_upperonly_iter060_to070_recover2" / "worker_result.json")

    metric_table = [
        eval_summary(eval20, "iter20 lower PUSH"),
        eval_summary(eval50, "iter50 lower PUSH"),
        eval_summary(best, "iter70 upper-only PUSH (best gait-preserving)"),
    ]
    multi_seed = [
        eval_summary(best, "seed35"),
        eval_summary(seed71, "seed71 / gait-bank phase200"),
        eval_summary(seed107, "seed107 / gait-bank phase600"),
    ]
    foot_table = []
    for name, report in (("seed35 / gait-bank phase400", best), ("seed71 / gait-bank phase200", seed71), ("seed107 / gait-bank phase600", seed107)):
        foot_table.extend(touchdown_table(report, name))
    multi_critic = [
        train_iteration_diagnostic(lower20, 20),
        train_iteration_diagnostic(lower50, 50),
        train_iteration_diagnostic(upper70, 70),
    ]

    best_palm = palm_summary(best)
    failures = []
    if best_palm["Ddrop_m"] > 0.03:
        failures.append(f"Ddrop={best_palm['Ddrop_m']:.6f}m exceeds existing Stage-A 0.03m engineering gate")
    if not best_palm["semantic_valid_existing_10deg_and_front"]:
        failures.append("dynamic physical-palm semantic check fails (normal/front validity is false)")
    if best["fall"] or best["unexpected_nonfoot_contact_over5N"]["present"]:
        failures.append("fall or non-foot contact present")
    # The V5 final task requires both steady forward gait and valid physical
    # palms.  The best MoE rollout has the first, but fails the latter.
    status = "FAIL_PHYSICAL_PALM_DYNAMIC_VALIDITY" if failures else "PASS"

    report = {
        "run_root": str(run),
        "stage": "STAGE_A_V5_MOE_PUSHING_LOCOMOTION_EXPERT",
        "frozen_final_task": {
            "command": [0.3, 0.0, 0.0],
            "waist_forward_deg": 6.0,
            "upper": "Z072_BETA06",
            "physical_palm_world_z_target_m": 0.72,
            "box": False,
            "force": False,
        },
        "transition_vs_direct_reset": diagnosis["analysis"],
        "failure_classification_before_moe": diagnosis["failure_classification"],
        "plots": diagnosis["plots"],
        "moe_architecture": {
            "q0_expert": "exact recovered official 15-D lower + 14-D upper, immutable, hard-routed",
            "push_lower_expert": "full copied recovered lower MLP with 11-D zero-init live stability branch",
            "push_upper": "PUSH-only 575->128->14 residual around direct Z072_BETA06 reference",
            "gate": audit["hard_routing"]["hard_gate"],
            "official_onnx_modified": False,
        },
        "expert_routing_proof": audit["hard_routing"],
        "metrics_20_50_best": metric_table,
        "foot_placement_capture_point": foot_table,
        "multi_seed_best": multi_seed,
        "multi_critic_diagnostics": multi_critic,
        "q0_retention_direct_rollout": eval_summary(q0, "q0 expert direct gait reset"),
        "q0_numeric_retention": {
            "contract_audit": audit["q0_moe_vs_official_onnx"],
            "export_audit": export["q0_moe_vs_official_onnx"],
        },
        "best_push_checkpoint": best["v5_moe_checkpoint"],
        "combined_deployment_onnx": {
            "path": export["onnx"],
            "sha256": export["onnx_sha256"],
            "io": export["io"],
            "numeric": export["wrapper_pytorch_vs_exported_onnx"],
        },
        "video_paths": {
            "iter20": metric_table[0]["videos"],
            "iter50": metric_table[1]["videos"],
            "best_iter70": metric_table[2]["videos"],
            "q0_retention": eval_summary(q0, "q0")["videos"],
        },
        "decision": {
            "status": status,
            "best_gait_checkpoint_is_not_promotable": bool(status != "PASS"),
            "reasons": failures,
            "training_after_this_report": "none",
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(clean(report), indent=2, sort_keys=True) + "\n")

    lines = [
        "# Stage-A V5 MoE closure",
        "",
        f"Status: `{status}`.",
        "",
        "## 20 / 50 / best direct-final PUSH rollouts",
        "",
        "| checkpoint | dx m | mean vx m/s | dy m | dyaw rad | push-line m | min support m | L/R palm z median m | Ddrop m | fall/nonfoot |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *(table_row(item) for item in metric_table),
        "",
        "## Decision",
        "",
        *([f"- {reason}" for reason in failures] if failures else ["- All V5 task checks passed."]),
        "",
        "## Artifact paths",
        "",
        f"- best checkpoint: `{best['v5_moe_checkpoint']['path']}`",
        f"- combined wrapper ONNX: `{export['onnx']}`",
        f"- transition/direct CoM-CAM-capture plot: `{diagnosis['plots'][0]}`",
        f"- transition/direct foot-capture plot: `{diagnosis['plots'][1]}`",
    ]
    args.output_md.write_text("\n".join(lines) + "\n")
    print(args.output_json)
    print(args.output_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
