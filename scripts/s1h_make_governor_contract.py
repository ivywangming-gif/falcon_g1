#!/usr/bin/env python3
"""Freeze the S1H relative-standoff governor from the Phase-0 measurement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnosis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    diagnosis = json.loads(args.diagnosis.read_text())
    reference = diagnosis["legal_4s_reference"]
    low, high = map(float, reference["standoff_safe_band_m"])
    activation = float(reference["governor_activation_standoff_m"])
    closing_v95 = float(reference["observed_failure_closing_speed_v95_mps"])
    response_horizon = float(reference["response_horizon_s"])
    if not (0.0 < low < activation <= high):
        raise RuntimeError("S1H_GOVERNOR_STANDOFF_INTERVAL_INVALID")
    if closing_v95 <= 0.0 or response_horizon <= 0.0:
        raise RuntimeError("S1H_GOVERNOR_RESPONSE_MEASUREMENT_INVALID")

    payload = {
        "stage": "S1H_RELATIVE_STANDOFF_GOVERNOR_FROZEN",
        "source_diagnosis": str(args.diagnosis.resolve()),
        "sign_contract": {
            "standoff_s_m": "s = -0.70 - x_base_in_box_frame; larger is farther behind the rear face",
            "error_e_s_m": "e_s = s - standoff_ref; positive too far, negative too close",
        },
        "standoff_ref_m": float(reference["standoff_ref_m"]),
        "standoff_safe_band_m": [low, high],
        "activation_standoff_m": activation,
        "stop_standoff_m": low,
        "nominal_lower_vx_mps": 0.3,
        "min_lower_vx_mps": 0.0,
        "control_period_s": 0.02,
        "command_rate_limit_mps2": closing_v95 / response_horizon,
        "command_target": (
            "0.3 * smoothstep((s - stop_standoff) / "
            "(activation_standoff - stop_standoff)); clipped to [0, 0.3]"
        ),
        "rate_limit_derivation": {
            "observed_failure_closing_speed_v95_mps": closing_v95,
            "measured_response_horizon_s": response_horizon,
            "required_vx_command_change_rate_mps2": closing_v95 / response_horizon,
        },
        "invariants": {
            "official_lower_actor": "read-only ONNX; no parameter or architecture change",
            "command_stand": 1.0,
            "reverse_command_forbidden": True,
            "box_target_vx_mps": 0.3,
            "box_physics_changed": False,
            "upper_anchor": "D_LEGAL fixed; zero upper residual",
        },
    }
    write_json(args.output.resolve(), payload)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
