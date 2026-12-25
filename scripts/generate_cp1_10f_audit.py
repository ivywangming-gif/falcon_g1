#!/usr/bin/env python3
"""Generate the CP1.10F blast-radius and prior-evidence audit reports."""

from __future__ import annotations

import json
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
REPORT_ROOT = REPO / "reports/cp1_10f"
CONTRACT_REPORT = REPO / (
    "runs/falcon_cp1_10f_contract_20260801_233500/reset_contract_test.json"
)
ALLOWED_VALIDITY = {
    "VALID",
    "VALID_FIRST_CASE_ONLY",
    "INVALID_CROSS_CASE_HISTORY_LEAK",
    "TRAINING_CHECKPOINT_POTENTIALLY_CONTAMINATED",
    "TRAINING_CHECKPOINT_NOT_AFFECTED_WITH_PROOF",
}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def blast_radius(contract: dict) -> dict:
    return {
        "status": "PASS",
        "classification": "TRAINING_AND_EVALUATOR_LEAK",
        "training_started": False,
        "pinned_implementation": {
            "direct_rl_env": "third_party/IsaacLab/source/isaaclab/isaaclab/envs/direct_rl_env.py",
            "rsl_rl_wrapper": "third_party/IsaacLab/source/isaaclab_rl/isaaclab_rl/rsl_rl/vecenv_wrapper.py",
            "rsl_rl_runner": "/root/autodl-tmp/conda/envs/falcon_isaaclab/lib/python3.11/site-packages/rsl_rl/runners/on_policy_runner.py",
            "personal_environment": "scripts/cp1_10_worker.py",
            "official_sim2real_contract": "/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/rl_policy/base_policy.py:105,290",
        },
        "official_history_contract": {
            "initial_buffer": "all_zero",
            "first_policy_input": "zero_then_one_current_no_action_frame",
            "normal_update": "left_shift_then_append_current_frame_once_per_policy_tick",
            "official_action_reset": "actions_last_actions_and_delayed_actions_zero",
        },
        "pre_fix_call_chains": {
            "A_manual_census_case_reset": {
                "calls": [
                    "census.run_case -> env.reset",
                    "DirectRLEnv.reset -> local _reset_idx -> local _get_observations",
                    "census.set_fixed_commands -> local _get_observations again",
                ],
                "observation_computations": 2,
                "history_advances": 2,
                "self_actions_assignment": "_pre_physics_step of the preceding case",
                "actions_cleared_on_reset": False,
                "dying_or_prior_case_action_leaks": True,
                "command_leaks": False,
                "history_leaks": True,
                "residual_state_leaks": "residual was model-side only; no explicit environment reset buffer existed",
            },
            "B_rsl_rl_initial_reset": {
                "calls": [
                    "RslRlVecEnvWrapper.__init__ -> env.reset",
                    "DirectRLEnv.reset -> local _reset_idx -> local _get_observations",
                    "OnPolicyRunner.__init__ -> wrapper.get_observations -> local _get_observations",
                ],
                "observation_computations": 2,
                "history_advances": 2,
                "self_actions_assignment": "DirectRLEnv initialization; initially zero",
                "actions_cleared_on_reset": False,
                "dying_or_prior_case_action_leaks": False,
                "command_leaks": False,
                "history_leaks": "duplicate initial current frame violates official one-frame reset contract",
                "residual_state_leaks": "no explicit environment residual buffer",
            },
            "C_ppo_auto_reset_after_termination": {
                "calls": [
                    "DirectRLEnv.step -> local _pre_physics_step assigns self.actions",
                    "DirectRLEnv.step -> dones/reward -> local _reset_idx for terminated envs",
                    "DirectRLEnv.step -> local _get_observations",
                    "next DirectRLEnv.step -> local _get_observations",
                ],
                "observation_computations_per_step": 1,
                "history_advances_per_step": 1,
                "self_actions_assignment": "_pre_physics_step before physics",
                "actions_cleared_on_reset": False,
                "dying_or_prior_case_action_leaks": True,
                "leak_timing": "first returned reset frame used zero previous_action, then get_observations copied the dying self.actions; the next episode's second frame contained it",
                "command_leaks": False,
                "history_leaks": True,
                "residual_state_leaks": "model-side residual was stateless, but its final action was present in stale self.actions",
            },
        },
        "post_fix_contract": {
            "reset_actions_zero": True,
            "reset_previous_action_zero": True,
            "reset_residual_action_zero": True,
            "history_initialization": "zero_then_one_current_no_action_frame",
            "get_observations_pure": True,
            "history_advance_site": "FalconGroundedEnv._advance_policy_history_once is requested at the end of _get_rewards but gated by a unique DirectRLEnv.step token",
            "extra_get_rewards_advances_history": False,
            "extra_get_observations_advances_history": False,
            "unreset_control_step_count_delta": 1,
            "manual_census_uses_reset_return": True,
            "rsl_rl_second_read_is_idempotent": True,
            "auto_reset_dying_action_removed": True,
        },
        "simulator_contract_test": contract,
    }


def evidence_matrix() -> dict:
    stages = {
        "CP1.10B": [
            ("architecture_and_observation_contracts", "VALID"),
            ("sequential_policy_evaluator_first_case", "VALID_FIRST_CASE_ONLY"),
            ("sequential_policy_evaluator_motion_cases", "INVALID_CROSS_CASE_HISTORY_LEAK"),
            ("Candidate_A_iteration_1000", "TRAINING_CHECKPOINT_POTENTIALLY_CONTAMINATED"),
        ],
        "CP1.10C": [
            ("reward_safety_pure_function_contract", "VALID"),
            ("41_case_policy_census_first_case_per_process", "VALID_FIRST_CASE_ONLY"),
            ("41_case_policy_census_cross_case_rows", "INVALID_CROSS_CASE_HISTORY_LEAK"),
            ("Candidate_A_repair_checkpoint_iteration_50", "TRAINING_CHECKPOINT_POTENTIALLY_CONTAMINATED"),
        ],
        "CP1.10D": [
            ("residual_architecture_reward_and_safety_contracts", "VALID"),
            ("A0_D0_static_zero_residual_identity", "VALID"),
            ("R0_sequential_baseline_and_gate_first_stand", "VALID_FIRST_CASE_ONLY"),
            ("R0_sequential_motion_rows", "INVALID_CROSS_CASE_HISTORY_LEAK"),
            ("D10_residual_checkpoint", "TRAINING_CHECKPOINT_POTENTIALLY_CONTAMINATED"),
        ],
        "CP1.10E": [
            ("finding_that_A0_D10_pairing_was_invalid", "VALID"),
            ("stand_first_case_metrics", "VALID_FIRST_CASE_ONLY"),
            ("motion_delta_and_cross_case_pairing", "INVALID_CROSS_CASE_HISTORY_LEAK"),
            ("D10_training_checkpoint", "TRAINING_CHECKPOINT_POTENTIALLY_CONTAMINATED"),
        ],
    }
    entries = []
    for stage, items in stages.items():
        for result, validity in items:
            if validity not in ALLOWED_VALIDITY:
                raise ValueError(validity)
            entries.append({"stage": stage, "result": result, "validity": validity})
    return {
        "status": "PASS",
        "blast_radius_classification": "TRAINING_AND_EVALUATOR_LEAK",
        "entries": entries,
        "valid_prior_evidence": [
            item for item in entries if item["validity"] in {"VALID", "VALID_FIRST_CASE_ONLY"}
        ],
        "invalid_prior_evidence": [
            item for item in entries if item["validity"] not in {"VALID", "VALID_FIRST_CASE_ONLY"}
        ],
        "training_checkpoint_conclusion": "D10 is potentially contaminated by the proven PPO auto-reset stale-action leak and cannot be used as a continuation checkpoint",
        "D10_RESUME_AUTHORIZED": "NO",
        "D10_PROMOTION_AUTHORIZED": "NO",
    }


def main() -> int:
    contract = json.loads(CONTRACT_REPORT.read_text())
    if contract.get("status") != "PASS" or contract.get("training_started"):
        raise RuntimeError("simulator reset contract did not pass")
    blast = blast_radius(contract)
    matrix = evidence_matrix()
    write_json(REPORT_ROOT / "blast_radius_audit.json", blast)
    write_json(REPORT_ROOT / "evidence_validity_matrix.json", matrix)
    by_stage = {}
    for entry in matrix["entries"]:
        by_stage.setdefault(entry["stage"], []).append(entry)
    for stage, entries in by_stage.items():
        directory = REPO / "reports" / stage.lower().replace(".", "_")
        write_json(
            directory / "cp1_10f_validity.json",
            {
                "status": "SUPERSEDED_IN_PART_BY_CP1_10F",
                "superseding_report": str((REPORT_ROOT / "evidence_validity_matrix.json").resolve()),
                "entries": entries,
                "old_reports_deleted": False,
            },
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
