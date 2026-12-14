#!/usr/bin/env python3
"""Read and aggregate Nooploop LinkTrack tags without touching G1 control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.uwb_provider import LinkTrackSerialProvider, LinkTrackTagAggregator  # noqa: E402


def _pending(value) -> bool:
    if isinstance(value, (list, tuple)):
        return any(_pending(item) for item in value)
    return value is None or value == "" or str(value).upper().startswith("PENDING")


def _config(payload: dict) -> dict:
    if isinstance(payload.get("uwb"), dict):
        section = dict(payload["uwb"])
        section.setdefault("provider", payload.get("uwb_provider", ""))
        section.setdefault("serial_device", payload.get("serial_device", ""))
        return section
    return payload


def _state_json(state) -> dict:
    return {
        "timestamp_s": state.timestamp_s,
        "robot_tag_id": state.robot_tag_id,
        "robot_position_m": state.robot_position_m.tolist(),
        "robot_velocity_mps": state.robot_velocity_mps.tolist(),
        "robot_yaw_rad": state.robot_yaw_rad,
        "box_tag_ids": list(state.box_tag_ids),
        "box_center_m": state.box_center_m.tolist(),
        "box_velocity_mps": state.box_velocity_mps.tolist(),
        "box_yaw_rad": state.box_yaw_rad,
        "box_yaw_rate_radps": state.box_yaw_rate_radps,
        "source": state.source,
        "robot_yaw_note": "single UWB tag does not measure yaw; use G1 IMU when null",
        "robot_root_note": "robot_position_m is the UWB tag position; apply configured robot_tag_offset_root_m with G1 IMU yaw in Shadow mode",
        "robot_root_position_m": None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/hardware_config.yaml")
    parser.add_argument("--device", help="override configured serial device")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()
    payload = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit("hardware config must be a mapping")
    cfg = _config(payload)
    provider_name = str(cfg.get("provider", payload.get("uwb_provider", ""))).upper()
    if provider_name in {"", "MOCK"}:
        raise SystemExit("UWB monitor refused: set uwb_provider/provider to NOOPLOOP_LINKTRACK_SERIAL before opening hardware")
    device = args.device or cfg.get("serial_device")
    if _pending(device):
        raise SystemExit("UWB monitor refused: configure serial_device or pass --device")
    robot_tag_id = cfg.get("robot_tag_id")
    box_tag_ids = cfg.get("box_tag_ids")
    if _pending(robot_tag_id) or _pending(box_tag_ids) or not isinstance(box_tag_ids, (list, tuple)) or len(box_tag_ids) != 2:
        raise SystemExit("UWB monitor refused: configure robot_tag_id and two box_tag_ids")
    offsets = cfg.get("box_tag_offsets_local_m")
    if offsets is None:
        half = float(cfg.get("box_tag_half_length_m", 0.28))
        offsets = {str(box_tag_ids[0]): [-half, 0.0, 0.0], str(box_tag_ids[1]): [half, 0.0, 0.0]}
    elif isinstance(offsets, dict) and not all(str(tag) in offsets for tag in box_tag_ids):
        # The lab template names the two entries tag_a/tag_b before IDs are
        # known. Preserve that order when the operator fills the IDs.
        values = list(offsets.values())
        if len(values) == 2:
            offsets = {str(box_tag_ids[0]): values[0], str(box_tag_ids[1]): values[1]}
    translation = cfg.get("uwb_to_world_translation_m", cfg.get("world_to_uwb_translation_m", (0.0, 0.0, 0.0)))
    yaw = cfg.get("uwb_to_world_yaw_rad", cfg.get("world_to_uwb_yaw_rad", 0.0))
    if _pending(translation) or _pending(yaw):
        raise SystemExit("UWB monitor refused: configure the UWB-to-WORLD calibration")
    aggregator = LinkTrackTagAggregator(
        robot_tag_id=int(robot_tag_id),
        box_tag_ids=tuple(int(item) for item in box_tag_ids),
        uwb_to_world_translation_m=translation,
        uwb_to_world_yaw_rad=float(yaw),
        box_tag_offsets_local_m=offsets,
        max_tag_age_s=float(cfg.get("max_tag_age_s", 0.20)),
    )
    provider = LinkTrackSerialProvider(
        str(device),
        baudrate=int(cfg.get("baudrate", cfg.get("uwb_baudrate", 921600))),
        timeout_s=float(cfg.get("timeout_s", cfg.get("uwb_timeout_s", 0.10))),
        timestamp_scale_s=float(cfg.get("timestamp_scale_s", cfg.get("uwb_timestamp_scale_s", 0.001))),
    )
    print("UWB_HARDWARE_TEST=RUNNING", flush=True)
    count = 0
    try:
        for state in provider.states(aggregator, duration_s=args.duration):
            print(json.dumps(_state_json(state), separators=(",", ":")), flush=True)
            count += 1
            if args.max_samples > 0 and count >= args.max_samples:
                break
    finally:
        provider.close()
    print(json.dumps({"samples": count, "lowcmd_published": False, "motor_test": "NOT_RUN"}, separators=(",", ":")))
    return 0 if count else 2


if __name__ == "__main__":
    raise SystemExit(main())
