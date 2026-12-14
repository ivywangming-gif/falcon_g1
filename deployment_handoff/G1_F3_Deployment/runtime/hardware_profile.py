"""Hardware binding configuration and fail-closed validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


PENDING = "PENDING"
SUPPORTED_SCHEMAS = {"G1_HARDWARE_PROFILE.v1", "G1_HARDWARE_PROFILE.v2"}
SCHEMA = "G1_HARDWARE_PROFILE.v2"


def load_hardware_profile(path: str | Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema") not in SUPPORTED_SCHEMAS:
        raise ValueError(f"unsupported hardware profile schema; expected one of {sorted(SUPPORTED_SCHEMAS)}")
    return payload


def unresolved_fields(profile: dict[str, Any]) -> list[str]:
    network = profile.get("network", {})
    providers = profile.get("providers", {})
    uwb = profile.get("uwb", {})
    required = {
        "status": profile.get("status"),
        "robot_network_interface": network.get("robot_network_interface"),
        "dds_domain": network.get("dds_domain"),
        "robot_localization_provider": providers.get("robot_localization_provider"),
        "robot_localization_host_or_topic": providers.get("robot_localization_host_or_topic"),
        "box_tracker_provider": providers.get("box_tracker_provider"),
        "box_tracker_host_or_topic": providers.get("box_tracker_host_or_topic"),
        "world_frame_name": profile.get("frames", {}).get("world_frame_name"),
        "uwb.serial_device": uwb.get("serial_device"),
        "uwb.robot_tag_id": uwb.get("robot_tag_id"),
        "uwb.box_tag_ids": uwb.get("box_tag_ids"),
        "uwb.world_transform": uwb.get("uwb_to_world_translation_m"),
        "uwb.robot_tag_offset_root_m": uwb.get("robot_tag_offset_root_m"),
    }
    def contains_pending(value: Any) -> bool:
        if isinstance(value, (list, tuple, dict)):
            values = value.values() if isinstance(value, dict) else value
            return any(contains_pending(item) for item in values)
        return value in (None, "", PENDING) or str(value).upper().startswith(PENDING)

    unresolved = []
    for name, value in required.items():
        if contains_pending(value):
            unresolved.append(name)
            continue
        if name == "uwb.box_tag_ids" and (not isinstance(value, list) or len(value) != 2 or any(str(item).upper().startswith(PENDING) for item in value)):
            unresolved.append(name)
    return unresolved


def require_real_mode(profile: dict[str, Any]) -> None:
    missing = unresolved_fields(profile)
    if missing:
        raise RuntimeError("REAL mode refused; unresolved hardware profile fields: " + ", ".join(missing))
    if not bool(profile.get("safety", {}).get("real_mode_authorized", False)):
        raise RuntimeError("REAL mode refused; safety.real_mode_authorized is false")


def require_readonly_monitor_mode(profile: dict[str, Any]) -> None:
    network = profile.get("network", {})
    required = {
        "robot_network_interface": network.get("robot_network_interface"),
        "dds_domain": network.get("dds_domain"),
        "state_topic": network.get("state_topic"),
        "sdk2.bridge_command": profile.get("sdk2", {}).get("bridge_command"),
    }
    missing = [name for name, value in required.items() if value in (None, "", PENDING) or str(value).upper().startswith(PENDING) or (name == "sdk2.bridge_command" and (not isinstance(value, list) or not value or any(str(item).upper().startswith(PENDING) for item in value)))]
    if missing:
        raise RuntimeError("read-only monitor refused; unresolved hardware profile fields: " + ", ".join(missing))


def binding_summary(profile: dict[str, Any]) -> dict[str, Any]:
    missing = unresolved_fields(profile)
    return {
        "schema": profile.get("schema", SCHEMA),
        "status": profile.get("status", PENDING),
        "unresolved_fields": missing,
        "HARDWARE_BINDING_CHECK_PASS": "YES" if not missing else "PENDING",
        "real_mode_refused": bool(missing) or not bool(profile.get("safety", {}).get("real_mode_authorized", False)),
    }
