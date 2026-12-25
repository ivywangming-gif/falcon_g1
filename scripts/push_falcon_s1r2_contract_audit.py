#!/usr/bin/env python3
"""Write the source-backed S1R2 native command contract.

This is intentionally an audit, not a controller.  In particular, it rejects
the tempting but unsupported interpretation that a waist-pitch observation
field proves that nonzero pitch was covered by the recovered FALCON policy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
ENV_CONFIG = FALCON / "humanoidverse/config/env/decoupled_locomotion_stand_height_waist_wbc_ma_diff_force.yaml"
REWARD_CONFIG = FALCON / "humanoidverse/config/rewards/dec_loco/reward_dec_loco_stand_height_ma_diff_force.yaml"
SIM2REAL_CONFIG = FALCON / "sim2real/config/g1/g1_29dof_falcon.yaml"
OFFICIAL_ENV = FALCON / "humanoidverse/envs/decoupled_locomotion/decoupled_locomotion_stand_height_waist_wbc_ma.py"
RUNNER = REPO / "src/falcon_g1/verified_push_executor.py"
POLICY = REPO / "src/falcon_g1/cp1_policy.py"
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def pair(text: str, name: str) -> list[float]:
    match = re.search(rf"^\s*{re.escape(name)}:\s*\[\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\]", text, re.MULTILINE)
    if match is None:
        raise RuntimeError(f"S1R2_CONTRACT_MISSING:{name}")
    return [float(match.group(1)), float(match.group(2))]


def scalar(text: str, name: str) -> float:
    match = re.search(rf"^\s*{re.escape(name)}:\s*([-+0-9.eE]+)", text, re.MULTILINE)
    if match is None:
        raise RuntimeError(f"S1R2_CONTRACT_MISSING:{name}")
    return float(match.group(1))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)

    env_text = ENV_CONFIG.read_text()
    reward_text = REWARD_CONFIG.read_text()
    sim2real_text = SIM2REAL_CONFIG.read_text()
    official_env_text = OFFICIAL_ENV.read_text()
    runner_text = RUNNER.read_text()
    policy_text = POLICY.read_text()

    base_offset_range = pair(env_text, "base_height")
    default_height = scalar(reward_text, "desired_base_height")
    base_range = [default_height + base_offset_range[0], default_height + base_offset_range[1]]
    pitch_range = pair(env_text, "fix_waist_pitch_range")
    yaw_range = pair(env_text, "fix_waist_yaw_range")
    roll_range = pair(env_text, "fix_waist_roll_range")
    nonzero_pitch_covered = bool(abs(pitch_range[0]) > 1.0e-12 or abs(pitch_range[1]) > 1.0e-12)

    required_fragments = {
        "official_command_order": "self.commands[env_ids, 5]",
        "official_pitch_index": "self.commands[env_ids, 7]",
        "official_base_height_index": "self.commands[env_ids, 8]",
        "runner_raw_base_height": '"command_base_height": np.asarray([height]',
        "runner_raw_waist": '"command_waist_dofs": waist',
        "runner_observation_echo": '"onnx_observation_waist_dofs"',
        "policy_base_height_scale": '"command_base_height": 2.0',
        "policy_waist_scale": '"command_waist_dofs": 1.0',
        "sim2real_base_height_scale": "command_base_height: 2.0",
        "sim2real_waist_scale": "command_waist_dofs: 1.0",
    }
    sources = {
        "official_env": official_env_text,
        "runner": runner_text,
        "policy": policy_text,
        "sim2real": sim2real_text,
    }
    checks = {
        name: any(fragment in source for source in sources.values())
        for name, fragment in required_fragments.items()
    }
    if not all(checks.values()):
        failed = sorted(name for name, passed in checks.items() if not passed)
        raise RuntimeError(f"S1R2_CONTRACT_SOURCE_CHECK_FAILED:{failed}")

    payload = {
        "stage": "S1R2_NATIVE_COMMAND_CONTRACT_AUDIT",
        "status": "BLOCKED_OFFICIAL_WAIST_PITCH_RANGE_IS_DEGENERATE" if not nonzero_pitch_covered else "PASS",
        "ppo_started": False,
        "training_started": False,
        "physics_modified": False,
        "official_onnx": str(ONNX),
        "official_onnx_sha256": digest(ONNX),
        "command_base_height": {
            "physical_unit": "absolute desired base height in metres",
            "default_base_height_m": default_height,
            "official_training_offset_range_m": base_offset_range,
            "valid_base_height_range_m": base_range,
            "deployment_normalization_scale": 2.0,
            "runner_behavior": "raw metre value is placed in the command field, then the official 2.0 observation scale is applied",
            "legal_S1R2_levels_m": [default_height - 0.03, default_height, default_height],
            "deduplicated_legal_S1R2_levels_m": sorted(set([round(max(base_range[0], default_height - 0.03), 10), round(default_height, 10)])),
        },
        "command_waist_dofs": {
            "official_order": ["waist_yaw", "waist_roll", "waist_pitch"],
            "physical_unit": "joint-position command in radians",
            "default_rad": [0.0, 0.0, 0.0],
            "official_training_ranges_rad": {"yaw": yaw_range, "roll": roll_range, "pitch": pitch_range},
            "deployment_normalization_scale": 1.0,
            "runner_behavior": "raw radian triplet is placed in the command field, then the official 1.0 observation scale is applied",
            "valid_waist_pitch_range_rad": pitch_range,
            "positive_pitch_physical_direction": "UNDETERMINED: no nonzero in-range pitch exists for this recovered checkpoint, so an in-range physical sign probe has zero amplitude.",
            "forward_waist_pitch_sign": "UNAVAILABLE",
        },
        "command_stand": {
            "S1R2_value": 0.0,
            "semantics": "official environment gates stance-only base-height and waist commands by (1-command_stand); 0.0 is the standing/stance branch",
        },
        "hard_gate": {
            "waist_pitch_sign_probe": "SKIPPED_NO_NONZERO_OFFICIAL_RANGE",
            "native_18_candidate_stance_sweep": "NOT_AUTHORIZED: the required forward_small and forward_medium collapse to 0 rad; testing +/-0.05 or +/-0.10 rad would be out of the checkpoint's official training range.",
            "next_phase": "STOP_BEFORE_STANCE_SWEEP",
            "reason": "S1R2 expressly prohibits guessing the sign or exceeding official training/deployment range.",
        },
        "source_evidence": {
            "training_environment_config": str(ENV_CONFIG),
            "reward_default_height_config": str(REWARD_CONFIG),
            "official_training_environment": str(OFFICIAL_ENV),
            "official_sim2real_g1_config": str(SIM2REAL_CONFIG),
            "verified_runner": str(RUNNER),
            "local_policy_contract": str(POLICY),
            "line_evidence": {
                "env_ranges": [17, 39],
                "command_index_order": [183, 192],
                "sim2real_observation_scales": [281, 289],
                "runner_raw_command_routing": [360, 391],
                "policy_build_frame_scaling": [187, 205],
            },
            "source_checks": checks,
        },
    }
    target = run_root / "s1r2_native_command_contract.json"
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(target)
    print(f"S1R2_NATIVE_COMMAND_CONTRACT={payload['status']}")
    print(f"RUN_ROOT={run_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
