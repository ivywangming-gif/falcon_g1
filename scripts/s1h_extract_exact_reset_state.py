#!/usr/bin/env python3
"""Extract the immutable pre-policy D_LEGAL state from the exact runner."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    payload = json.loads(source.read_text())
    routes = payload.get("command_route")
    if not isinstance(routes, list) or not routes:
        raise RuntimeError("S1H_EXACT_RESET_ROUTE_MISSING")
    state = routes[0].get("pre_action_physical_state")
    if not isinstance(state, dict):
        raise RuntimeError("S1H_EXACT_RESET_STATE_MISSING")
    expected = {
        "root_pos_w": 3,
        "root_quat_wxyz": 4,
        "root_lin_vel_w": 3,
        "root_ang_vel_w": 3,
        "joint_pos_official_29": 29,
        "joint_vel_official_29": 29,
        "box_root_state_w": 13,
    }
    for name, width in expected.items():
        value = state.get(name)
        if not isinstance(value, list) or len(value) != width:
            raise RuntimeError(f"S1H_EXACT_RESET_SHAPE_INVALID:{name}:{value}")
    output = {
        "schema": "S1H_EXACT_DLEGAL_PRE_POLICY_RESET_V1",
        "source": str(source),
        "source_sha256": digest(source),
        "zero_residual": True,
        "command_vx_mps": 0.3,
        "box_delta_x_m": 0.15,
        "state": state,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
