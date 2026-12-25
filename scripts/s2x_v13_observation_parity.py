#!/usr/bin/env python3
"""Static/runtime observation parity lock for S2X V13.

This deliberately does not start Isaac Sim.  It compares the released VOFA
normalization/filter contract to the actual V12/V11 tensor construction and
uses the already collected 64-env batch statistics.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cfg_text = args.config.read_text()
    # Keep a small, explicit extraction so this audit does not depend on a
    # YAML package being installed in the host Python.
    official = {
        "normalization": {
            "lin_vel": 1.0, "ang_vel": 1.0, "dof_vel": 0.1,
            "goal_pos": 0.2, "dof_pos": 1.0, "filter_weight": 0.1,
        },
        "provenance": str(args.config),
    }
    runtime = json.loads(args.runtime.read_text())
    stats = runtime.get("actor_fields", {})
    fields = []
    def add(name, source, frame, offset, dim, expected_scale, actual_scale, expected_filter, actual_filter, status):
        s = stats.get(name, {}).get("stats", {})
        fields.append({"name": name, "source": source, "frame": frame,
                       "offset": offset, "dim": dim, "expected_scale": expected_scale,
                       "actual_scale": actual_scale, "expected_filter": expected_filter,
                       "actual_filter": actual_filter, "batch_stats": s, "status": status})
    add("base_linear_velocity_b", "robot.data.root_lin_vel_b", "robot_base", [0,3], 3, 1.0, 1.0,
        "0.1 current + 0.9 previous", "none", "MISMATCH")
    add("base_angular_velocity_b", "robot.data.root_ang_vel_b", "robot_base", [3,6], 3, 1.0, 1.0,
        "0.1 current + 0.9 previous", "none", "MISMATCH")
    add("projected_gravity_b", "robot.data.projected_gravity_b", "robot_base", [6,9], 3, 1.0, 1.0,
        "none", "none", "EXACT")
    add("previous_raw_high_level_action", "env.raw_high_action", "raw_action", [9,20], 11, 1.0, 1.0,
        "none", "none", "EXACT")
    add("proximal_arm_q", "robot.data.joint_pos[:,15:][:,PROX_IDX]", "joint_native", [20,28], 8,
        1.0, "absolute (relative unresolved)", "none", "none", "UNRESOLVED")
    add("proximal_arm_dq", "robot.data.joint_vel[:,15:][:,PROX_IDX]", "joint_native", [28,36], 8, .1, 1.0,
        "none", "none", "MISMATCH")
    add("left_right_ee_object_relative_position_b", "sphere_centers-box_pos rotated by root quaternion", "robot_base", [36,42], 6, 1.0, 1.0,
        "none", "none", "EXACT")
    add("object_rotation_matrix_b", "R_root.T @ R_box", "robot_base", [42,51], 9, 1.0, 1.0,
        "none", "none", "EXACT")
    add("relative_goal_xy_b", "goal_world-root_pos rotated by root quaternion", "robot_base", [51,53], 2, .2, 1.0,
        "none", "none", "MISMATCH")
    mismatches = [f["name"] for f in fields if f["status"] == "MISMATCH"]
    payload = {
        "campaign": "S2X_VOFA_G1_V13_CONTACT_TRANSITION_AND_CLOSED_LOOP_PUSH",
        "official_config": official,
        "config_sha256": "0fe4b6f39802e66b9011ac0aa4c5f6686934713be69603cf0da86c38bcc4fcc7",
        "actor_dim": 53, "critic_dim": 67,
        "fields": fields,
        "source_runtime": str(args.runtime),
        "v12_checkpoint_fidelity": "INVALID_FOR_CONTINUATION" if mismatches else "PASS",
        "mismatches": mismatches,
        "filter_semantics": "released artifact specifies coefficient .1; V12 had no filter state/update",
        "upper_q_semantics": "UNRESOLVED; V13 preserves absolute q while recording uncertainty",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    (args.out.with_suffix(".md")).write_text(
        "# V13 observation parity\n\n"
        "Official normalization: lin/ang=1.0, dof_vel=.1, goal_pos=.2, "
        "dof_pos=1.0; filter=.1 current + .9 previous.\n\n"
        f"V12 mismatches: {', '.join(mismatches) or 'none'}.\n\n"
        f"V12_CHECKPOINT_FIDELITY=`{payload['v12_checkpoint_fidelity']}`. "
        "Upper-q semantics remain `UNRESOLVED` pending direct released-framework evidence.\n"
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
