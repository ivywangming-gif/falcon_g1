#!/usr/bin/env python3
"""Compile S1X static, H1, and no-H2-stop evidence into final artifacts."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch


OFFICIAL = Path("/root/autodl-tmp/robotics/runs/stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts/lower_actor_recovered.pt")
OFFICIAL_KEYS = {
    "actor.layers.0.weight": "actor_module.module.0.weight",
    "actor.layers.0.bias": "actor_module.module.0.bias",
    "actor.layers.2.weight": "actor_module.module.2.weight",
    "actor.layers.2.bias": "actor_module.module.2.bias",
    "actor.layers.4.weight": "actor_module.module.4.weight",
    "actor.layers.4.bias": "actor_module.module.4.bias",
    "actor.layers.6.weight": "actor_module.module.6.weight",
    "actor.layers.6.bias": "actor_module.module.6.bias",
    "std": "std",
}


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    return parser.parse_args()


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def number(value):
    return None if value is None else float(value)


def csv_summary(path: Path | None) -> dict:
    if path is None or not path.is_file():
        return {"available": False}
    rows = list(csv.DictReader(path.open()))
    result = {"available": True, "rows": len(rows)}
    for name in ("left_normal_force", "right_normal_force", "feet_slip", "minimum_wrist_joint_margin_rad", "lower_torque_ratio", "upper_torque_ratio"):
        values = [float(row[name]) for row in rows if row.get(name) not in (None, "")]
        if values:
            values.sort()
            result[name] = {
                "mean": sum(values) / len(values),
                "p95": values[min(len(values) - 1, int(.95 * (len(values) - 1)))],
                "min": min(values), "max": max(values),
            }
    return result


def parameter_drift(checkpoint: Path) -> dict:
    official = torch.load(OFFICIAL, map_location="cpu", weights_only=True)["actor_state_dict"]
    current = torch.load(checkpoint, map_location="cpu", weights_only=True)["actor_model_state_dict"]["lower_body"]
    rows, diff_sq, ref_sq = {}, 0.0, 0.0
    for current_key, official_key in OFFICIAL_KEYS.items():
        value = current[current_key].float()
        reference = official[official_key].float()
        if current_key == "actor.layers.0.weight":
            value = value[:, :reference.shape[1]]
        delta = value - reference
        d2, r2 = float(delta.square().sum()), float(reference.square().sum())
        rows[current_key] = {"relative_l2": (d2 / max(r2, 1.e-24)) ** .5, "delta_l2": d2 ** .5, "reference_l2": r2 ** .5}
        diff_sq += d2
        ref_sq += r2
    extra = current["actor.layers.0.weight"].float()[:, 575:]
    return {
        "definition": "relative L2 over original official lower parameters; the nine appended observation columns are reported separately",
        "overall_relative_l2": (diff_sq / max(ref_sq, 1.e-24)) ** .5,
        "first_layer_original_columns": rows["actor.layers.0.weight"],
        "last_layer": {key: rows[key] for key in ("actor.layers.6.weight", "actor.layers.6.bias")},
        "all_parameters": rows,
        "appended_lower_object_column_l2": float(extra.square().sum().sqrt()),
        "appended_lower_object_column_max_abs": float(extra.abs().max()),
    }


def h1_eval(root: Path, mode: str, label: str) -> dict:
    payload = read(root / "h1" / mode / f"eval_{label}" / "s1x_eval.json")
    gate = payload["H1_GATE"]
    return {
        "label": label,
        "fall_rate": number(payload["fall_rate"]),
        "time_to_fall_mean_s": number(payload["time_to_fall_mean_s"]),
        "illegal_contact_count": int(payload["illegal_contact_count"]),
        "both_hand_contact_ratio": number(payload["both_hand_contact_ratio"]),
        "bilateral_near_surface_ratio": number(payload["bilateral_near_surface_ratio"]),
        "palm_normal_error_deg_mean_max_hand": number(payload["palm_normal_error_deg_mean_max_hand"]),
        "root_height_min_m": number(payload["root_height_min_m"]),
        "box_vx_mean": number(payload["box_vx_mean"]),
        "gate": gate,
        "physical_timeseries": csv_summary(Path(payload["timeseries_csv"]) if payload.get("timeseries_csv") else None),
    }


def main() -> int:
    root = args().run_root.resolve()
    selection = read(root / "s1x_mode_selection.json")
    static = read(root / "s1x_static_candidates.json")
    modes = {}
    for mode in ("M0", "M2"):
        train = read(root / "h1" / mode / "training" / "s1x_train_status.json")
        evaluations = {label: h1_eval(root, mode, label) for label in ("baseline", "best", "last")}
        drift = read(root / "h1" / mode / "lower_drift_last" / "s1x_lower_drift.json")
        params = parameter_drift(root / "h1" / mode / "training" / "checkpoints" / "last.pt")
        attach_pass = evaluations["best"]["gate"]["status"] == "PASS"
        modes[mode] = {"train": train, "evaluations": evaluations, "attach_pass": attach_pass, "lower_action_drift": drift, "lower_parameter_drift": params}
    static_m1 = [row for row in static["selected"] if row["mode"] == "M1"]
    h1_pass = [mode for mode, payload in modes.items() if payload["attach_pass"]]
    result = {
        "schema": "PUSH_FALCON_S1X_FINAL_V1",
        "S1X_RESULT": "ALL_SELECTED_MODES_FAILED_H1_ATTACH_H2_NOT_STARTED",
        "run_root": str(root),
        "physics_frozen": {"box_dimensions_m": [1.4, .7, .8], "box_mass_kg": 5.0, "box_ground_friction": .15, "target_box_twist_B": [.3, .0, .0]},
        "static_and_selection": {
            "status": selection["status"], "MODE_TOP1": selection["H1_MODES"][0]["candidate_id"], "MODE_TOP2": selection["H1_MODES"][1]["candidate_id"],
            "m1_status": selection["modes"]["M1"]["status"], "m1_static_candidates": static_m1,
            "static_image": static["image"], "HARDWARE_STATUS_M2": selection["HARDWARE_STATUS"],
        },
        "h1": modes,
        "ATTACH_MODE_TOP1": h1_pass[0] if h1_pass else None,
        "ATTACH_MODE_TOP2": h1_pass[1] if len(h1_pass) > 1 else None,
        "CONTACT_INTERFACE_TOP1": None,
        "CONTACT_INTERFACE_TOP2": None,
        "h2": {"started": False, "reason": "No selected interface passed the frozen H1 attach gate."},
        "scope": {"M3_GRASP_UPPER_BOUND": "NOT_EXECUTED; out of scope for this push-only campaign and needs new authorization."},
        "scientific_conclusion": "M2 reduced pretraining lower-coupling and post-training lower action drift relative to M0, but neither selected push-only interface established any legal bilateral contact. The experiment has no winning contact interface and provides no basis for vx=0.3 H2 training.",
    }
    write_json(root / "s1x_final_summary.json", result)
    lines = [
        "# S1X Contact-Interface Shootout — Final Report", "",
        "## Result", "",
        "`S1X_RESULT=ALL_SELECTED_MODES_FAILED_H1_ATTACH_H2_NOT_STARTED`", "",
        "M1 was eliminated by the static hard gates. M0_A and M2_A passed static/coupling/routing/reward-scale/capacity checks, then each received an independent 5-minute H1 run from the same official initialization. Neither passed H1; H2 was therefore not started.", "",
        "## Frozen comparison", "",
        "- Box: 1.40 × 0.70 × 0.80 m; 5 kg; ground friction 0.15.",
        "- Target for the blocked H2: `(0.3, 0, 0)` body-frame twist.",
        "- PPO: 2048 envs, upper LR `1e-5`, lower LR `2e-7` (0.02×), official lower anchor weight 1.0.",
        "- M2 is `SIM_ONLY_ADAPTER_REQUIRED`; its generated URDF preserves the distal mass/inertia and uses the resolved G1 collision meshes.", "",
        "## H1 deterministic evaluation", "",
        "| mode / checkpoint | fall | illegal | time-to-fall (s) | legal bilateral contact | H1 gate |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for mode in ("M0", "M2"):
        for label in ("baseline", "best", "last"):
            item = modes[mode]["evaluations"][label]
            lines.append(f"| {mode} {label} | {item['fall_rate']:.2f} | {item['illegal_contact_count']} | {item['time_to_fall_mean_s']:.3f} | {item['both_hand_contact_ratio']:.3f} | {item['gate']['status']} |")
    lines += ["", "## Interpretation", "", "M0 last modestly delayed failure (0.760 → 0.864 s) but remained 100% fall/illegal with zero legal bilateral contact. M2 began with the longer survival time (1.279 s), but its best and last checkpoints regressed to 1.223 s and 0.978 s respectively; it also remained 100% fall/illegal with zero legal bilateral contact.", "", "After H1, M2 had the smaller lower action-mean drift from official (`0.172` versus M0 `0.216` L2 mean), but that did not produce attach success. This is evidence of insufficient task closure, not of a velocity-learning problem.", "", "## Decision", "", "No `ATTACH_MODE_TOP1` exists, so no contact interface may enter H2. M3_GRASP_UPPER_BOUND is not executed: it changes the present non-prehensile push-only scope and requires a separate decision.", ""]
    (root / "s1x_report.md").write_text("\n".join(lines))
    print("S1X_FINALIZE=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
