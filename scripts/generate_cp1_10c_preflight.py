#!/usr/bin/env python3
"""Generate the gated CP1.10C reward contract and repair-pilot preflight."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys

import torch

REPO = Path(__file__).resolve().parents[1]
REPORT_ROOT = REPO / "reports/cp1_10c"
CENSUS_REPORT = REPORT_ROOT / "policy_census.json"
REWARD_REPORT = REPORT_ROOT / "reward_contract.json"
PREFLIGHT_REPORT = REPORT_ROOT / "preflight_status.json"
CONTACT_REPORT = REPO / "reports/cp1_10/contact_sensor_contract.json"
CANDIDATE_A_ITERATION_0 = REPO / (
    "runs/falcon_cp1_10b_lower_actor_v2_20260801_031205/"
    "candidate_A/checkpoints/iteration_0000.pt"
)

from falcon_g1.cp1_10_training import (  # noqa: E402
    MOVEMENT_MODES,
    bounded_velocity_tracking,
    reward_safety_terms,
)
from falcon_g1.cp1_10c_training import (  # noqa: E402
    CONTROL_STEP_DT,
    EPISODE_DURATION_S,
    LINEAR_TRACKING_WEIGHT,
    MAX_MOVING_POSITIVE_REWARD_RATE,
    MAX_SAFE_FULL_EPISODE_RETURN,
    REPAIR_COMMANDS,
    REWARD_WEIGHTS,
    RepairPilotConfig,
    TERMINATION_SAFETY_FACTOR,
    TERMINATION_WEIGHT,
    YAW_TRACKING_WEIGHT,
    validate_repair_config,
)


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command(case: str, magnitude: float) -> torch.Tensor:
    values = {
        "vx": (magnitude, 0.0, 0.0),
        "vy": (0.0, magnitude, 0.0),
        "yaw": (0.0, 0.0, magnitude),
        "arc_pos": (magnitude, 0.0, magnitude),
        "arc_neg": (magnitude, 0.0, -magnitude),
    }
    return torch.tensor([values[case]], dtype=torch.float64)


def post_step_tracking_reward(desired: torch.Tensor, response: torch.Tensor) -> float:
    linear, yaw = bounded_velocity_tracking(desired, response)
    value = (
        LINEAR_TRACKING_WEIGHT * linear + YAW_TRACKING_WEIGHT * yaw
    ) * CONTROL_STEP_DT
    return float(value.item())


def build_reward_contract() -> dict:
    pytest_command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "tests/test_cp1_10c_reward_contract.py",
        "tests/test_cp1_10_mode_rewards.py",
        "tests/test_cp1_10_progress_reward.py",
        "tests/test_cp1_10_mirror_rewards.py",
        "tests/test_cp1_10_stall_penalty.py",
    ]
    test_result = subprocess.run(
        pytest_command, cwd=REPO, text=True, capture_output=True, check=False
    )
    rows = []
    all_inequalities_pass = True
    for case in ("vx", "vy", "yaw", "arc_pos", "arc_neg"):
        for magnitude in (0.1, 0.2, 0.3, 0.4, 0.5):
            desired = command(case, magnitude)
            responses = {
                "exact": desired,
                "zero": torch.zeros_like(desired),
                "half": 0.5 * desired,
                "double": 2.0 * desired,
                "five_x": 5.0 * desired,
                "wrong_sign": -desired,
            }
            values = {
                name: post_step_tracking_reward(desired, response)
                for name, response in responses.items()
            }
            drift = desired.clone()
            drift[:, 0 if case == "vy" else 1] += 0.2
            values["cross_drift"] = post_step_tracking_reward(desired, drift)
            checks = {
                "exact_gt_zero": values["exact"] > values["zero"],
                "exact_gt_half": values["exact"] > values["half"],
                "exact_gt_double": values["exact"] > values["double"],
                "exact_gt_five_x": values["exact"] > values["five_x"],
                "exact_gt_wrong_sign": values["exact"] > values["wrong_sign"],
                "no_cross_drift_gt_cross_drift": values["exact"] > values["cross_drift"],
            }
            all_inequalities_pass &= all(checks.values())
            rows.append(
                {
                    "case": case,
                    "magnitude": magnitude,
                    "command": desired[0].tolist(),
                    "post_step_dt_values": values,
                    "checks": checks,
                }
            )

    modes = torch.tensor([MOVEMENT_MODES["STAND"], MOVEMENT_MODES["FORWARD"]])
    terms, active = reward_safety_terms(
        modes,
        torch.tensor([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]]),
        torch.tensor([[0.2, 0.1, 0.1], [0.3, 0.0, 0.0]]),
        projected_gravity_z=torch.ones(2),
        base_height_error=torch.zeros(2),
        action_rate=torch.zeros(2, 29),
    )
    stand_contract = {
        "stand_horizontal_penalty_active": bool(
            active["stand_horizontal_speed_penalty"][0]
        ),
        "stand_yaw_penalty_active": bool(active["stand_yaw_rate_penalty"][0]),
        "moving_horizontal_stand_penalty_inactive": not bool(
            active["stand_horizontal_speed_penalty"][1]
        ),
        "moving_yaw_stand_penalty_inactive": not bool(
            active["stand_yaw_rate_penalty"][1]
        ),
        "stand_linear_tracking_value": float(terms["linear_velocity_tracking"][0]),
        "stand_yaw_tracking_value": float(terms["yaw_rate_tracking"][0]),
        "moving_has_no_stand_bonus": (
            float(terms["stand_horizontal_speed_penalty"][1]) == 0.0
            and float(terms["stand_yaw_rate_penalty"][1]) == 0.0
        ),
    }
    stand_pass = (
        all(value for key, value in stand_contract.items() if isinstance(value, bool))
        and stand_contract["stand_linear_tracking_value"] == 0.0
        and stand_contract["stand_yaw_tracking_value"] == 0.0
    )

    steps = round(EPISODE_DURATION_S / CONTROL_STEP_DT)
    safe_return = MAX_MOVING_POSITIVE_REWARD_RATE * CONTROL_STEP_DT * steps
    early_fall_return = safe_return - TERMINATION_WEIGHT * CONTROL_STEP_DT
    termination_contract = {
        "control_step_dt": CONTROL_STEP_DT,
        "episode_duration_s": EPISODE_DURATION_S,
        "episode_steps": steps,
        "max_positive_reward_rate": MAX_MOVING_POSITIVE_REWARD_RATE,
        "safe_full_episode_return_after_step_dt": safe_return,
        "registered_safe_full_episode_return": MAX_SAFE_FULL_EPISODE_RETURN,
        "termination_raw_weight": TERMINATION_WEIGHT,
        "termination_penalty_after_step_dt": -TERMINATION_WEIGHT * CONTROL_STEP_DT,
        "safety_factor": TERMINATION_SAFETY_FACTOR,
        "latest_possible_early_fall_return_after_step_dt": early_fall_return,
        "safe_full_episode_return_gt_early_fall_return": safe_return > early_fall_return,
        "termination_penalty_magnitude_gt_safe_full_episode_return": (
            TERMINATION_WEIGHT * CONTROL_STEP_DT > safe_return
        ),
    }
    positive_fractions = {
        "linear_velocity_tracking": (
            LINEAR_TRACKING_WEIGHT / MAX_MOVING_POSITIVE_REWARD_RATE
        ),
        "yaw_rate_tracking": YAW_TRACKING_WEIGHT / MAX_MOVING_POSITIVE_REWARD_RATE,
    }
    active_reward_source = "\n".join(
        (
            inspect.getsource(bounded_velocity_tracking),
            inspect.getsource(reward_safety_terms),
        )
    )
    forbidden_reward_tokens = (
        "signed_progress",
        "stall_penalty",
        "wrong_direction_penalty",
        "yaw_utilization",
        "reward_v3",
    )
    found_forbidden = [
        token for token in forbidden_reward_tokens if token in active_reward_source
    ]
    status = (
        "PASS"
        if test_result.returncode == 0
        and all_inequalities_pass
        and stand_pass
        and termination_contract["safe_full_episode_return_gt_early_fall_return"]
        and termination_contract[
            "termination_penalty_magnitude_gt_safe_full_episode_return"
        ]
        and max(positive_fractions.values()) < 0.5
        and not found_forbidden
        else "FAIL"
    )
    return {
        "phase": "CP1_10C_BASE_VELOCITY_TRACKING_REWARD_SAFETY_REPAIR",
        "status": status,
        "reward_api": "bounded vector linear velocity tracking plus independent yaw tracking",
        "tracking_range": [0.0, 1.0],
        "step_dt_applied_to_all_recorded_values": True,
        "pytest": {
            "command": pytest_command,
            "return_code": test_result.returncode,
            "stdout": test_result.stdout.strip(),
            "stderr": test_result.stderr.strip(),
        },
        "inequality_matrix": rows,
        "all_inequalities_pass": all_inequalities_pass,
        "stand_contract": stand_contract,
        "stand_contract_status": "PASS" if stand_pass else "FAIL",
        "termination_contract": termination_contract,
        "positive_reward_term_ideal_fractions": positive_fractions,
        "positive_reward_term_fraction_status": (
            "PASS" if max(positive_fractions.values()) < 0.5 else "FAIL"
        ),
        "active_reward_forbidden_tokens_found": found_forbidden,
        "reward_weights": REWARD_WEIGHTS,
    }


def build_preflight(reward: dict) -> dict:
    validate_repair_config()
    census = json.loads(CENSUS_REPORT.read_text())
    contact = json.loads(CONTACT_REPORT.read_text())
    checkpoint = torch.load(CANDIDATE_A_ITERATION_0, map_location="cpu", weights_only=False)
    config = RepairPilotConfig().resolved()
    gates = {
        "policy_census": census.get("status") == "PASS",
        "command_harness": census.get("command_harness_status") == "PASS",
        "census_training_started_no": census.get("training_started") is False,
        "reward_contract": reward.get("status") == "PASS",
        "contact_contract": contact.get("FOOT_CONTACT_SENSOR_STATUS") == "PASS",
        "candidate_a_iteration_0_exists": CANDIDATE_A_ITERATION_0.is_file(),
        "candidate_a_source_iteration_zero": checkpoint.get("iteration") == 0,
        "case_count_41": len(REPAIR_COMMANDS) == 41,
        "num_envs_512": config["num_envs"] == 512,
        "iterations_250": config["iterations"] == 250,
        "checkpoint_interval_50": config["checkpoint_interval"] == 50,
        "eval_interval_50": config["eval_interval"] == 50,
        "upper_actor_frozen": config["upper_actor_frozen"] is True,
        "candidate_a_only": (
            config["candidate"] == "A" and config["candidate_b_enabled"] is False
        ),
        "box_disabled": config["box_used"] is False,
        "cp3_not_started": config["cp3_started"] is False,
        "agile_not_imported": config["agile_imported"] is False,
        "under_1000_iterations": config["iterations"] < 1000,
    }
    status = "PASS" if all(gates.values()) else "FAIL"
    return {
        "phase": "CP1_10C_BASE_VELOCITY_TRACKING_REWARD_SAFETY_REPAIR",
        "status": status,
        "training_authorized": status == "PASS",
        "gates": gates,
        "pilot_config": config,
        "repair_command_count": len(REPAIR_COMMANDS),
        "repair_commands": [
            {"name": name, "command": list(values), "mode": mode}
            for name, values, mode in REPAIR_COMMANDS
        ],
        "candidate_a_iteration_0": {
            "path": str(CANDIDATE_A_ITERATION_0),
            "sha256": sha256(CANDIDATE_A_ITERATION_0),
            "source_iteration": checkpoint.get("iteration"),
        },
        "contact_contract": {
            "path": str(CONTACT_REPORT),
            "status": contact.get("FOOT_CONTACT_SENSOR_STATUS"),
        },
        "forbidden": {
            "candidate_B": "DISABLED",
            "candidate_C": "DISABLED",
            "observation_590D": "NOT_USED",
            "RNN": "NOT_USED",
            "box": "NOT_USED",
            "CP3": "NOT_STARTED",
            "AGILE": "NOT_IMPORTED",
            "official_FALCON_modification": "NONE",
            "Isaac_Lab_modification": "NONE",
            "1000_iteration_training": "FORBIDDEN",
        },
        "early_stop_contract": {
            "termination_consecutively_worsening": True,
            "command_0_1_utilization_max": 2.0,
            "stand_horizontal_speed_max": 0.1,
            "single_positive_reward_term_max_fraction": 0.5,
            "nan_or_inf": "STOP",
        },
    }


def main() -> int:
    reward = build_reward_contract()
    atomic_json(REWARD_REPORT, reward)
    preflight = build_preflight(reward)
    atomic_json(PREFLIGHT_REPORT, preflight)
    print(json.dumps({"reward": reward["status"], "preflight": preflight["status"]}))
    return 0 if reward["status"] == preflight["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
