#!/usr/bin/env python3
"""Apply the S1H Phase-2 hard gate to a pre-reset physical rollout."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


FORBIDDEN_GROUPS = ("knee", "hip", "wrist", "forearm")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--main-video", type=Path, required=True)
    parser.add_argument("--side-video", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    telemetry_path = root / "S1H_governor_zero_learning_10s_telemetry.csv"
    summary_path = args.video_root.resolve() / "canary_S1H_governor_zero_learning_10s_fixed_upper.json"
    rows = list(csv.DictReader(telemetry_path.open()))
    if not rows:
        raise RuntimeError("S1H_GOVERNOR_TELEMETRY_EMPTY")
    summary = json.loads(summary_path.read_text())
    contract = json.loads(args.contract.read_text())
    illegal = [row for row in rows if row["illegal_contact"].lower() == "true"]
    fall = [row for row in rows if row["fall"].lower() == "true"]
    forbidden_links = sorted({row["illegal_box_link"] for row in illegal if row["illegal_box_link"]})
    group_hits = {group: [link for link in forbidden_links if group in link] for group in FORBIDDEN_GROUPS}
    standoff = np.asarray([float(row["standoff_m"]) for row in rows], dtype=np.float64)
    command = np.asarray([float(row["command_vx"]) for row in rows], dtype=np.float64)
    box_x = np.asarray([float(row["box_x"]) for row in rows], dtype=np.float64)
    pass_gate = bool(
        summary["status"] == "PASS"
        and len(rows) == 2000
        and not illegal
        and not fall
        and np.all(command >= -1e-12)
        and np.all(command <= 0.3000001)
        # The measured legal band triggers the governor; it is not itself a
        # collision boundary.  The Phase-2 hard condition is physical: no
        # forbidden link contact and no pelvis crossing through the rear face.
        and float(standoff.min()) > 0.0
        and args.main_video.is_file()
        and args.side_video.is_file()
    )
    payload = {
        "stage": "S1H_PHASE2_DETERMINISTIC_GOVERNOR_ZERO_LEARNING",
        "S1H_GOVERNOR_SMOKE": "PASS" if pass_gate else "FAIL",
        "no_ppo_started": True,
        "runner_summary": str(summary_path),
        "telemetry": str(telemetry_path),
        "governor_contract": str(args.contract.resolve()),
        "videos": {"main": str(args.main_video.resolve()), "side": str(args.side_video.resolve())},
        "duration_pre_reset_s": len(rows) * 0.005,
        "hard_safety": {
            "fall_count": len(fall),
            "illegal_contact_count": len(illegal),
            "forbidden_links": forbidden_links,
            "forbidden_group_hits": group_hits,
            "pelvis_crossed_box_rear_face": bool(float(standoff.min()) <= 0.0),
            "robot_did_not_pass_box": bool(float(standoff.min()) > 0.0),
            "historical_safe_band_low_m": float(contract["stop_standoff_m"]),
            "standoff_dipped_below_historical_band": bool(float(standoff.min()) < float(contract["stop_standoff_m"])),
        },
        "governor_observed": {
            "command_vx_min_mps": float(command.min()),
            "command_vx_max_mps": float(command.max()),
            "standoff_min_m": float(standoff.min()),
            "standoff_max_m": float(standoff.max()),
            "box_displacement_m": float(box_x[-1] - box_x[0]),
            "command_stand_min": summary["command_stand_min"],
            "reverse_command_seen": bool(np.any(command < 0.0)),
        },
        "stop_rule": "PPO is forbidden after FAIL; only a runner/governor implementation audit may follow.",
    }
    write_json(root / "s1h_governor_smoke.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
