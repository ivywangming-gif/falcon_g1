#!/usr/bin/env python3
"""Finalize the non-training S1D D10 validation artifact."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics


RUN = Path("/root/autodl-tmp/robotics/runs/push_falcon_s1d_d10_20260813_112239_strict")
TELEMETRY = RUN / "D10_zero_learning_push_telemetry.csv"


def values(rows, key):
    result = []
    for row in rows:
        try:
            result.append(float(row[key]))
        except (KeyError, TypeError, ValueError):
            pass
    return result


rows = list(csv.DictReader(TELEMETRY.open()))
first_illegal = next((row for row in rows if row.get("illegal_contact") == "True"), None)
box_x = values(rows, "box_x")
box_vx = values(rows, "box_vx_B")
base_vx = values(rows, "base_vx_b")
illegal_force = values(rows, "illegal_box_contact_force")
feet_slip = values(rows, "feet_slip_mps")
summary = {
    "S1D_STATUS": "D10_BASELINE_FAIL",
    "classification": "D10_FAIL_ILLEGAL_NONHAND_BOX_CONTACT",
    "phase": "PHASE_0_D10",
    "training_started": False,
    "ppo_started": False,
    "authoritative_reference_run": "/root/autodl-tmp/robotics/runs/push_falcon_s1p0_20260813_083831",
    "run_root": str(RUN),
    "duration_requested_s": 10.0,
    "duration_recorded_s": len(rows) * 0.005,
    "steps_recorded": len(rows),
    "policy": "official recovered FALCON ONNX",
    "upper_posture_source": "/root/autodl-tmp/robotics/runs/push_falcon_s1p0_20260813_083831/alpha_nobox/ALPHA_0p75.json",
    "historical_D_upper_target_provenance_note": "Historical D artifact target values are rank1_q_14d.json; this strict D10 invocation used those values because S1D requires only duration to change.",
    "command": {"vx": 0.3, "vy": 0.0, "wz": 0.0, "command_stand": 1.0},
    "physics": {"dt_s": 0.005, "decimation": 4, "box_mass_kg": 5.0, "box_dimensions_m": [1.4, 0.7, 0.8], "friction": 0.15, "precontact_gap_m": 0.01},
    "gates": {
        "full_10s": False,
        "no_fall": not any(row.get("fall") == "True" for row in rows),
        "no_illegal_nonhand_box_contact": not any(row.get("illegal_contact") == "True" for row in rows),
        "robot_forward_not_backward": statistics.mean(base_vx[-max(1, len(base_vx)//5):]) > 0 if base_vx else False,
        "box_net_displacement_positive": (box_x[-1] - box_x[0]) > 0 if box_x else False,
        "positive_box_velocity_second_half": statistics.mean(box_vx[len(box_vx)//2:]) > 0 if box_vx else False,
        "acceptable_bimanual_posture": False,
    },
    "first_illegal_event": first_illegal,
    "metrics": {
        "box_x_first_m": box_x[0], "box_x_last_m": box_x[-1], "box_net_displacement_m": box_x[-1] - box_x[0],
        "box_vx_B_mean_mps": statistics.mean(box_vx), "box_vx_B_tail_mean_mps": statistics.mean(box_vx[-max(1, len(box_vx)//5):]),
        "base_vx_mean_mps": statistics.mean(base_vx), "base_vx_tail_mean_mps": statistics.mean(base_vx[-max(1, len(base_vx)//5):]),
        "illegal_box_contact_force_max_N": max(illegal_force), "feet_slip_max_mps": max(feet_slip),
    },
    "artifacts": {
        "main_video": str(RUN / "D10_zero_learning_push.mp4"),
        "side_video": str(RUN / "D10_zero_learning_push_side.mp4"),
        "telemetry": str(TELEMETRY),
        "upper_target_actual": str(RUN / "D10_zero_learning_push_upper_target_actual.csv"),
    },
}
(RUN / "s1d_d10_result.json").write_text(json.dumps(summary, indent=2) + "\n")

report = f"""# S1D D10 Validation

S1D_STATUS=D10_BASELINE_FAIL

No PPO or training worker was started. The strict historical-D invocation used the official ONNX, command_stand=1, 5 ms physics, decimation 4, calibrated 10 mm precontact, and the historical D frozen target from `rank1_q_14d.json`; only duration was changed to 10 s.

The run stopped at {summary['duration_recorded_s']:.3f} s ({len(rows)} physics steps) because forbidden non-hand box contact reached {max(illegal_force):.3f} N. The first recorded illegal event is at {float(first_illegal['time_s']):.3f} s. The robot had not fallen at that point, but the D10 hard gate requires no illegal non-hand box contact, so the run fails and PPO is prohibited.

Observed before termination: box displacement {box_x[-1] - box_x[0]:+.6f} m, tail body-frame box vx {statistics.mean(box_vx[-max(1, len(box_vx)//5):]):+.6f} m/s, tail base vx {statistics.mean(base_vx[-max(1, len(base_vx)//5):]):+.6f} m/s.

The ALPHA_0p75 attempt is retained separately at `/root/autodl-tmp/robotics/runs/push_falcon_s1d_d10_20260813_112239_retry3`; it also terminated early on illegal non-hand box contact and is not treated as a pass.

Required stop condition satisfied: no Phase 1 parity test and no PPO was started.
"""
(RUN / "s1d_report.md").write_text(report)
print(json.dumps(summary, indent=2))
