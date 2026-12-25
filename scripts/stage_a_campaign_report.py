#!/usr/bin/env python3
"""Build the final evidence summary for the bounded Stage-A campaign."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median


def read_json(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def metric(report: dict, *keys: str, default=None):
    value = report
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def report_files(eval_root: Path):
    for path in sorted(eval_root.rglob("*.json")):
        if path.name.endswith("_export.json"):
            continue
        payload = read_json(path)
        if isinstance(payload, dict) and "displacement" in payload and "root_tracking" in payload:
            yield path, payload


def row(path: Path, payload: dict, baseline: dict | None):
    dx = metric(payload, "displacement", "delta_x_m")
    dy = metric(payload, "displacement", "delta_y_m")
    dyaw = metric(payload, "displacement", "delta_yaw_rad")
    e_line = metric(payload, "pushing_geometry", "e_push_line_m")
    values = {
        "label": payload.get("label", path.stem),
        "report": str(path),
        "seed": payload.get("seed"),
        "status": payload.get("status"),
        "fall": payload.get("fall"),
        "fall_reason": payload.get("fall_reason"),
        "unexpected_nonfoot_contact": metric(payload, "unexpected_nonfoot_contact_over5N", "present", default=False),
        "delta_x_m": dx,
        "delta_y_m": dy,
        "delta_yaw_rad": dyaw,
        "E_vx": metric(payload, "root_tracking", "E_vx"),
        "E_vy": metric(payload, "root_tracking", "E_vy"),
        "E_wz": metric(payload, "root_tracking", "E_wz"),
        "E_root": metric(payload, "root_tracking", "E_root"),
        "E_q_MAE_rad": metric(payload, "upper_tracking", "E_q_MAE_rad"),
        "E_q_P95_rad": metric(payload, "upper_tracking", "E_q_P95_rad"),
        "max_q_error_rad": metric(payload, "upper_tracking", "max_q_error_rad"),
        "E_waist_pitch_rad": metric(payload, "waist_tracking", "E_waist_pitch_rad"),
        "d_yaw_m": metric(payload, "pushing_geometry", "d_yaw_m"),
        "e_push_line_m": e_line,
        "Ddrop_m": metric(payload, "physical_palm", "Ddrop_m"),
        "physical_palm_semantics": metric(payload, "physical_palm", "semantic_valid_existing_10deg_and_front"),
        "videos": metric(payload, "videos", default={}),
    }
    if baseline is not None:
        base_dx = metric(baseline, "displacement", "delta_x_m")
        base_upper = metric(baseline, "upper_tracking", "E_q_MAE_rad")
        base_root = metric(baseline, "root_tracking", "E_root")
        base_line = metric(baseline, "pushing_geometry", "e_push_line_m")
        row_values = {
            "R_x": dx / base_dx if base_dx not in (None, 0) and dx is not None else None,
            "R_upper": metric(payload, "upper_tracking", "E_q_MAE_rad") / base_upper if base_upper not in (None, 0) else None,
            "R_root": metric(payload, "root_tracking", "E_root") / base_root if base_root not in (None, 0) else None,
            "R_line": e_line / base_line if base_line not in (None, 0) and e_line is not None else None,
        }
        row_values["adaptation_gate"] = {
            "no_fall": not bool(values.get("fall")),
            "no_unexpected_nonfoot_contact": not bool(values.get("unexpected_nonfoot_contact")),
            "Rx_ge_0.90": row_values["R_x"] is not None and row_values["R_x"] >= 0.90,
            "Rroot_le_1.25": row_values["R_root"] is not None and row_values["R_root"] <= 1.25,
            "Rupper_le_2.0": row_values["R_upper"] is not None and row_values["R_upper"] <= 2.0,
            "Rline_le_1.25": row_values["R_line"] is not None and row_values["R_line"] <= 1.25,
            "Ddrop_le_0.03m": values.get("Ddrop_m") is not None and values["Ddrop_m"] <= 0.03,
            "physical_palm_valid": bool(values.get("physical_palm_semantics")),
        }
        row_values["adaptation_pass"] = all(row_values["adaptation_gate"].values())
        row_values["R_x"] = row_values["R_x"]
        row_values["R_upper"] = row_values["R_upper"]
        row_values["R_root"] = row_values["R_root"]
        row_values["R_line"] = row_values["R_line"]
        row_values["baseline_report"] = "matched q0 bootstrap deployment"
        values.update(row_values)
    return values


def q0_retention(payload: dict, baseline: dict):
    dx = metric(payload, "displacement", "delta_x_m")
    root = metric(payload, "root_tracking", "E_root")
    line = metric(payload, "pushing_geometry", "e_push_line_m")
    base_dx = metric(baseline, "displacement", "delta_x_m")
    base_root = metric(baseline, "root_tracking", "E_root")
    base_line = metric(baseline, "pushing_geometry", "e_push_line_m")
    values = {
        "delta_x_m": dx,
        "E_root": root,
        "e_push_line_m": line,
        "Retain_forward": dx / base_dx if base_dx else None,
        "Retain_root": root / base_root if base_root else None,
        "Retain_line": line / base_line if base_line else None,
        "no_fall": not bool(payload.get("fall")),
        "no_unexpected_nonfoot_contact": not bool(metric(payload, "unexpected_nonfoot_contact_over5N", "present", default=False)),
    }
    values["retention_pass"] = all((
        values["Retain_forward"] is not None and values["Retain_forward"] >= 0.95,
        values["Retain_root"] is not None and values["Retain_root"] <= 1.15,
        values["Retain_line"] is not None and values["Retain_line"] <= 1.25,
        values["no_fall"], values["no_unexpected_nonfoot_contact"],
    ))
    return values


def seed_summary(rows: list[dict]):
    if not rows:
        return {"count": 0, "reports": []}
    numeric = (
        "delta_x_m", "delta_y_m", "delta_yaw_rad", "E_vx", "E_vy", "E_wz", "E_root",
        "E_q_MAE_rad", "E_q_P95_rad", "max_q_error_rad", "e_push_line_m", "Ddrop_m",
        "R_x", "R_upper", "R_root", "R_line",
    )
    aggregate = {"count": len(rows), "reports": [item["report"] for item in rows]}
    for key in numeric:
        values = [item[key] for item in rows if item.get(key) is not None]
        if values:
            aggregate[f"{key}_median"] = median(values)
            aggregate[f"{key}_worst"] = max(values) if key not in ("delta_x_m", "R_x") else min(values)
    aggregate["all_adaptation_pass"] = all(bool(item.get("adaptation_pass")) for item in rows)
    aggregate["any_fall"] = any(bool(item.get("fall")) for item in rows)
    aggregate["any_nonfoot_contact"] = any(bool(item.get("unexpected_nonfoot_contact")) for item in rows)
    aggregate["all_physical_palm_valid"] = all(bool(item.get("physical_palm_semantics")) for item in rows)
    return aggregate


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    baseline = read_json(args.baseline.resolve())
    if not isinstance(baseline, dict):
        raise SystemExit(f"baseline missing or invalid: {args.baseline}")
    reports = []
    for path, payload in report_files(run_root / "eval"):
        reports.append(row(path, payload, baseline))
    nominal = [item for item in reports if "nominal" in item["label"]]
    q0 = [item for item in reports if "_q0_" in item["label"]]
    grouped = {}
    for item in nominal:
        label = item["label"]
        stem = label.rsplit("_seed", 1)[0] if "_seed" in label else label
        grouped.setdefault(stem, []).append(item)
    q0_payloads = []
    for item in q0:
        payload = read_json(Path(item["report"]))
        q0_payloads.append({"label": item["label"], "report": item["report"], "retention": q0_retention(payload, baseline)})
    payload = {
        "run_root": str(run_root),
        "baseline": {"report": str(args.baseline.resolve()), "metrics": {
            "delta_x_m": metric(baseline, "displacement", "delta_x_m"),
            "E_root": metric(baseline, "root_tracking", "E_root"),
            "e_push_line_m": metric(baseline, "pushing_geometry", "e_push_line_m"),
            "E_q_MAE_rad": metric(baseline, "upper_tracking", "E_q_MAE_rad"),
        }},
        "reports": reports,
        "nominal_groups": {key: seed_summary(value) for key, value in sorted(grouped.items())},
        "q0_retention_reports": q0_payloads,
        "training_checkpoints": sorted(str(path) for path in (run_root / "checkpoints").glob("*.pt")),
        "exports": sorted(str(path) for path in (run_root / "artifacts" / "onnx").glob("*.onnx")),
    }
    out = run_root / "stage_a_campaign_report.json"
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
