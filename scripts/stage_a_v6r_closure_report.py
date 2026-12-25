#!/usr/bin/env python3
"""Build the bounded V6R closure artifacts without launching simulation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


ROWS = (
    ("frozen_baseline", "v6r_critic_warmup_frozen_baseline.json", "actor-frozen baseline; pre reward-ordering calibration"),
    ("joint_5", "v6r_final_joint_iter005.json", "joint 50-Hz, phase +5"),
    ("joint_10", "v6r_final_joint_iter010.json", "joint 50-Hz, phase +10"),
    ("joint_15", "v6r_final_joint_iter015.json", "joint 50-Hz, phase +15; Case C"),
    ("upper_only_5", "v6r_final_upper_only_iter005.json", "shared rollout, lower actor frozen"),
    ("upper_only_10", "v6r_final_upper_only_iter010.json", "shared rollout, lower actor frozen; selected non-promotable"),
    ("rejoin_5", "v6r_final_rejoin_iter005.json", "joint rejoin; velocity-drift branch stopped"),
    ("vx_repair_5", "v6r_vx_repair_joint_iter005.json", "lower-LR/vx-scale repair; hard overspeed watchdog"),
)


def load_json(path: Path) -> dict:
    with path.open() as stream:
        return json.load(stream)


def scalar(value):
    return "" if value is None else value


def dynamic_row(name: str, source: Path, note: str) -> dict:
    payload = load_json(source)
    root = payload["root_tracking"]
    palm = payload["physical_palm"]
    left = palm["walk"]["left"]
    right = palm["walk"]["right"]
    overspeed = root["mean_vx_mps"] > 0.45 or root["E_vx"] > 0.20
    if overspeed:
        reason = "OVERSPEED_DIVERGENCE"
    elif payload["fall"]:
        reason = "FALL"
    elif payload["unexpected_nonfoot_contact_over5N"]["present"]:
        reason = "NONFOOT_CONTACT"
    elif palm["Ddrop_m"] > 0.04:
        reason = "Ddrop>0.04m"
    else:
        reason = "NO_FORCE_READY_CHECK_REQUIRED"
    return {
        "row": name,
        "note": note,
        "source": str(source),
        "mean_vx_mps": root["mean_vx_mps"],
        "E_vx": root["E_vx"],
        "E_root": root["E_root"],
        "dx_m": payload["displacement"]["delta_x_m"],
        "dy_m": payload["displacement"]["delta_y_m"],
        "dyaw_rad": payload["displacement"]["delta_yaw_rad"],
        "upper_q_MAE_rad": payload["upper_tracking"]["E_q_MAE_rad"],
        "upper_q_P95_rad": payload["upper_tracking"]["E_q_P95_rad"],
        "upper_q_max_rad": payload["upper_tracking"]["max_q_error_rad"],
        "waist_MAE_rad": payload["waist_tracking"]["E_waist_pitch_rad"],
        "left_palm_z_median_m": left["z_median_m"],
        "right_palm_z_median_m": right["z_median_m"],
        "Ddrop_m": palm["Ddrop_m"],
        "left_normal_median_deg": left["normal_error_deg"]["median"],
        "right_normal_median_deg": right["normal_error_deg"]["median"],
        "left_distal_median_deg": left["distal_error_deg"]["median"],
        "right_distal_median_deg": right["distal_error_deg"]["median"],
        "fall": payload["fall"],
        "nonfoot_contact": payload["unexpected_nonfoot_contact_over5N"]["present"],
        "status": "FAIL" if reason != "NO_FORCE_READY_CHECK_REQUIRED" else payload["status"],
        "reason": reason,
        "side_video": payload["videos"]["side"]["path"],
        "overview_video": payload["videos"]["overview"]["path"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    args = parser.parse_args()
    root = args.run_root.resolve()
    artifacts = root / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)

    rows = [dynamic_row(name, root / filename, note) for name, filename, note in ROWS]
    final_warmup = load_json(root / "training" / "v6r_final_ordered_critic_warmup_25" / "worker_result.json")
    frequency = load_json(artifacts / "frequency_contract_audit.json")
    overspeed = load_json(artifacts / "v6_overspeed_root_cause_audit.json")
    onnx = load_json(artifacts / "v6r_best_nonpromotable_q0verified_onnx_audit.json")
    best = next(row for row in rows if row["row"] == "upper_only_10")
    report = {
        "stage": "STAGE_A_V6R_FAITHFUL_FALCON_JOINT_REPAIR",
        "status": "FAIL_NO_ADAPTATION",
        "failure_classification": "OVERSPEED_DIVERGENCE_AFTER_CONSERVATIVE_REPAIR_AND_PALM_HEIGHT_NONRECOVERY",
        "ready_for_force_curriculum": False,
        "best_nonpromotable": {
            "dynamic_row": best,
            "checkpoint": onnx["checkpoint"],
            "onnx": onnx["onnx"],
            "onnx_audit": str(artifacts / "v6r_best_nonpromotable_q0verified_onnx_audit.json"),
        },
        "v6_overspeed_root_cause": overspeed,
        "frequency_contract": frequency,
        "critic_warmup": final_warmup["critic_warmup_gate"],
        "dynamic_rows": rows,
        "not_run": {
            "rejoin_10": "not dynamically evaluated: rejoin_5 had velocity-drift and branch was stopped",
            "iter_30_50_continuation": "not run: full task did not show simultaneous palm-height recovery and stable velocity",
            "upper_100hz_ablation": "not eligible: faithful 50-Hz joint policy did not satisfy the precondition",
            "force_curriculum": "not eligible: Ddrop never approached 0.04 m and final velocity branch hit hard overspeed",
        },
    }
    (artifacts / "v6r_closure_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    fields = [
        "row", "note", "mean_vx_mps", "E_vx", "E_root", "dx_m", "dy_m", "dyaw_rad",
        "upper_q_MAE_rad", "upper_q_P95_rad", "upper_q_max_rad", "waist_MAE_rad",
        "left_palm_z_median_m", "right_palm_z_median_m", "Ddrop_m",
        "left_normal_median_deg", "right_normal_median_deg", "left_distal_median_deg", "right_distal_median_deg",
        "fall", "nonfoot_contact", "status", "reason", "side_video", "overview_video", "source",
    ]
    with (artifacts / "v6r_dynamic_checkpoint_table.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: scalar(row.get(key)) for key in fields} for row in rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stats = final_warmup["critic_warmup_gate"]["keys"]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=160)
    for name, color in (("lower_body", "#16697a"), ("upper_body", "#c25b1b")):
        values = stats[name]["ev_series"]
        ax.plot(range(1, len(values) + 1), values, label=name.replace("_", " "), color=color, linewidth=2)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("critic-only PPO iteration")
    ax.set_ylabel("explained variance")
    ax.set_title("V6R final actor-frozen critic warm-up")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(artifacts / "v6r_final_critic_warmup_curve.png")
    plt.close(fig)
    print(json.dumps({"report": str(artifacts / "v6r_closure_report.json"), "rows": len(rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
