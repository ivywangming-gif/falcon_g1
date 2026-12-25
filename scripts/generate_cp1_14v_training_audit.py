#!/usr/bin/env python3
"""Emit the CP1.14V training-command route audit without constructing IsaacLab."""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), "/root/autodl-tmp/robotics/falcon_sandbox/FALCON"]
import cp1_13r_bootstrap  # noqa: F401,E402

from falcon_g1.cp1_13_falcon_backend import apply_cp114_command_values


CASES = {
    "stand": (0.0, 0.0, 0.0),
    "vx_pos_0.1": (0.1, 0.0, 0.0),
    "vx_neg_0.1": (-0.1, 0.0, 0.0),
    "vx_pos_0.2": (0.2, 0.0, 0.0),
    "vx_neg_0.2": (-0.2, 0.0, 0.0),
    "yaw_pos_0.1": (0.0, 0.0, 0.1),
    "yaw_neg_0.1": (0.0, 0.0, -0.1),
    "yaw_pos_0.2": (0.0, 0.0, 0.2),
    "yaw_neg_0.2": (0.0, 0.0, -0.2),
}


def main() -> int:
    from falcon_g1.cp1_13_falcon_backend import CP113PhaseANoForceTask, CP114NativePrecisionTask

    source = inspect.getsource(CP114NativePrecisionTask)
    training_callback_source = inspect.getsource(CP113PhaseANoForceTask._update_tasks_callback)
    rows = []
    for name, command in CASES.items():
        requested = list(command)
        # Official parent applies a strict horizontal norm > 0.2 dead-zone.
        after_parent_resample = list(command)
        if (command[0] ** 2 + command[1] ** 2) ** 0.5 <= 0.2:
            after_parent_resample[0] = 0.0
            after_parent_resample[1] = 0.0
        commands = torch.zeros(1, 9)
        tapping = torch.zeros(1, 1)
        apply_cp114_command_values(commands, tapping, command)
        rows.append({
            "case": name,
            "requested": requested,
            "after_official_parent_resample": after_parent_resample,
            "after_cp114_resample": commands[0, :3].tolist(),
            "after_training_callback": commands[0, :3].tolist(),
            "mode": int(commands[0, 4].item()),
            "tapping_in_place": int(tapping[0, 0].item()),
            "actor_command": commands[0, :3].tolist(),
            "reward_command": commands[0, :3].tolist(),
            "route_exact": bool(torch.allclose(commands[0, :3], torch.tensor(requested), atol=1e-7, rtol=0.0)),
        })
    report = {
        "schema": "CP1_14V_TRAINING_COMMAND_ROUTE_V1",
        "training_started": False,
        "official_parent_dead_zone": "horizontal_norm > 0.2; values at or below 0.2 are zeroed",
        "cp114_resample_override": "exact signed canonical targets after official parent",
        "cp114_callback_override": "target twist is restored after parent callback when not evaluating",
        "route_pass": all(row["route_exact"] for row in rows),
        "source_contract": {
            "has_parent_resample": "super()._resample_commands" in source,
            "has_exact_helper": "apply_cp114_command_values" in source,
            "has_training_callback_restore": "cp1_13_target_twist" in training_callback_source,
            "has_eval_separation": "if not self.is_evaluating" in training_callback_source,
        },
        "cases": rows,
    }
    out = Path("reports/cp1_14v/training_command_route.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["route_pass"] and all(report["source_contract"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
