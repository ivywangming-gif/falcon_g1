#!/usr/bin/env python3
"""Simulator-backed, no-training reset/history contract checks for CP1.10F."""

from __future__ import annotations

import traceback

import torch

import cp1_10_worker as base
from falcon_g1.cp1_10d_residual import build_candidate_a_residual_repair
from falcon_g1.cp1_10f_reset import tensor_sha256


CASE_NAMES = (
    "stand",
    "vx_pos_0.2",
    "vx_pos_0.4",
    "vy_neg_0.4",
    "vy_neg_0.5",
    "vy_pos_0.5",
    "arc_neg_0.2",
    "arc_neg_0.3",
    "arc_pos_0.3",
    "arc_pos_0.4",
)


def selected_cases():
    catalog = {case[0]: case for case in base.CENSUS_CASES}
    return [catalog[name] for name in CASE_NAMES]


def reset_case(env, case, seed: int):
    _, desired, mode = case
    command = torch.tensor(desired, device=env.device).expand(env.num_envs, -1).clone()
    modes = torch.full((env.num_envs,), mode, dtype=torch.long, device=env.device)
    env.set_fixed_commands(command, modes)
    observations, _ = env.reset(seed=seed)
    return observations, command


def max_abs(value: torch.Tensor) -> float:
    return float(value.detach().abs().max())


def main() -> int:
    if not base.ARGS.cp1_10f_contract:
        raise ValueError("contract worker requires --cp1-10f-contract")
    if base.ARGS.num_envs != 16:
        raise ValueError("contract worker requires 16 environments")
    if base.ARGS.checkpoint is None:
        raise ValueError("contract worker requires Candidate A iteration 0")

    env = None
    result = {"status": "FAIL", "training_started": False, "normal_close": False}
    return_code = 1
    try:
        torch.manual_seed(base.ARGS.seed)
        env = base.create_env()
        cases = selected_cases()

        cold_obs, stand_command = reset_case(env, cases[0], base.ARGS.seed)
        cold_policy = cold_obs["policy"].clone()
        cold_history = env.history.clone()
        first_read = env._get_observations()
        history_after_first_read = env.history.clone()
        second_read = env._get_observations()
        history_after_second_read = env.history.clone()
        extra_reward_count_before = env.policy_history_advance_count.clone()
        extra_reward_history_before = env.history.clone()
        env._get_rewards()
        env._get_rewards()
        extra_reward_count_after = env.policy_history_advance_count.clone()
        extra_reward_history_after = env.history.clone()
        reset_case(env, cases[0], base.ARGS.seed)
        normal_count_before = env.policy_history_advance_count.clone()
        _, _, normal_terminated, normal_truncated, _ = env.step(
            torch.zeros(env.num_envs, 29, device=env.device)
        )
        normal_count_after = env.policy_history_advance_count.clone()
        normal_reset_mask = (normal_terminated | normal_truncated).clone()
        reset_case(env, cases[0], base.ARGS.seed)

        nonzero_action = torch.full((env.num_envs, 29), 0.75, device=env.device)
        env.residual_action.fill_(0.25)
        for _ in range(3):
            env.step(nonzero_action)
        reset_obs, _ = reset_case(env, cases[0], base.ARGS.seed)
        manual_reset_state = {
            "actions": max_abs(env.actions),
            "previous_action": max_abs(env.previous_action),
            "residual_action": max_abs(env.residual_action),
        }

        isolated_b, _ = reset_case(env, cases[2], base.ARGS.seed + 2)
        isolated_b_hash = tensor_sha256(isolated_b["policy"])
        reset_case(env, cases[1], base.ARGS.seed + 1)
        env.residual_action.fill_(0.5)
        env.step(nonzero_action)
        after_a_b, _ = reset_case(env, cases[2], base.ARGS.seed + 2)

        forward_hashes = {}
        for index, case in enumerate(cases):
            observations, _ = reset_case(env, case, base.ARGS.seed + CASE_NAMES.index(case[0]))
            forward_hashes[case[0]] = tensor_sha256(observations["policy"])
        reverse_hashes = {}
        for case in reversed(cases):
            index = CASE_NAMES.index(case[0])
            observations, _ = reset_case(env, case, base.ARGS.seed + index)
            reverse_hashes[case[0]] = tensor_sha256(observations["policy"])

        identity_obs, _ = reset_case(env, cases[0], base.ARGS.seed)
        model, _ = build_candidate_a_residual_repair(
            identity_obs["critic"].shape[-1],
            base.ARGS.checkpoint,
            base.ARGS.onnx or base.DEFAULT_OFFICIAL_ONNX,
        )
        model = model.to(env.device).eval()
        with torch.no_grad():
            final_action, official_action, residual = model.actor.forward_with_components(
                identity_obs["policy_v2"]
            )

        auto_cold = identity_obs["policy"].clone()
        env.step(nonzero_action)
        count_before_auto_reset_step = env.policy_history_advance_count.clone()
        target_env = torch.tensor([0], device=env.device, dtype=torch.long)
        pose = env.robot.data.root_state_w[target_env, :7].clone()
        pose[:, 2] = 0.40
        env.robot.write_root_pose_to_sim(pose, target_env)
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.residual_action.fill_(0.5)
        auto_obs, _, terminated, _, _ = env.step(nonzero_action)
        count_after_auto_reset_step = env.policy_history_advance_count.clone()

        actor_frame = env._actor_frame()
        actor_command = torch.cat((actor_frame[:, 34:36], actor_frame[:, 32:33]), dim=-1)
        command_error = max(
            max_abs(stand_command - env.command),
            max_abs(stand_command - actor_command),
            max_abs(stand_command - env.telemetry_desired_command),
        )

        checks = {
            "reset_actions_zero": manual_reset_state["actions"] == 0.0,
            "reset_previous_action_zero": manual_reset_state["previous_action"] == 0.0,
            "reset_residual_action_zero": manual_reset_state["residual_action"] == 0.0,
            "repeated_get_observations_hash_equal": tensor_sha256(first_read["policy"]) == tensor_sha256(second_read["policy"]),
            "repeated_get_observations_history_unchanged": tensor_sha256(cold_history) == tensor_sha256(history_after_first_read) == tensor_sha256(history_after_second_read),
            "extra_get_rewards_does_not_advance_count": torch.equal(extra_reward_count_before, extra_reward_count_after),
            "extra_get_rewards_does_not_advance_history": torch.equal(extra_reward_history_before, extra_reward_history_after),
            "normal_control_step_unreset_count_exactly_plus_one": torch.equal(normal_count_after, normal_count_before + 1),
            "normal_control_step_did_not_reset": not bool(torch.any(normal_reset_mask)),
            "nonzero_episode_reset_matches_cold_start": torch.equal(reset_obs["policy"], cold_policy),
            "case_b_after_a_matches_isolated_b": tensor_sha256(after_a_b["policy"]) == isolated_b_hash,
            "forward_reverse_reset_hash_equal": forward_hashes == reverse_hashes,
            "a0_residual_exact_zero": max_abs(residual) == 0.0,
            "a0_final_equals_official_action": torch.equal(final_action, official_action),
            "ppo_auto_reset_triggered_target_env": bool(terminated[0]),
            "ppo_auto_reset_first_history_has_no_dying_action": max_abs(env.history[0, :, :29]) == 0.0,
            "ppo_auto_reset_first_observation_matches_cold": torch.equal(auto_obs["policy"][0], auto_cold[0]),
            "ppo_auto_reset_count_rebuilt_for_target": int(count_after_auto_reset_step[0]) == 0,
            "ppo_auto_reset_unreset_count_exactly_plus_one": torch.equal(count_after_auto_reset_step[1:], count_before_auto_reset_step[1:] + 1),
            "partial_reset_actions_only_target": max_abs(env.actions[0]) == 0.0 and max_abs(env.actions[1] - nonzero_action[1]) == 0.0,
            "partial_reset_previous_action_only_target": max_abs(env.previous_action[0]) == 0.0 and max_abs(env.previous_action[1] - nonzero_action[1]) == 0.0,
            "partial_reset_residual_only_target": max_abs(env.residual_action[0]) == 0.0 and max_abs(env.residual_action[1] - 0.5) == 0.0,
            "partial_reset_history_only_target": max_abs(env.history[0, :-1]) == 0.0 and max_abs(env.history[1, :-1]) > 0.0,
            "command_harness_four_way_equal": command_error <= 1.0e-6,
        }
        result = {
            "status": "PASS" if all(checks.values()) else "FAIL",
            "training_started": False,
            "checks": checks,
            "check_count": len(checks),
            "official_history_reset_contract": "zero_then_one_current_no_action_frame",
            "manual_reset_state_max_abs": manual_reset_state,
            "cold_history_nonzero_frames_per_env": torch.count_nonzero(
                torch.any(cold_history != 0.0, dim=-1), dim=-1
            ).tolist(),
            "forward_reset_hashes": forward_hashes,
            "reverse_reset_hashes": reverse_hashes,
            "command_harness_max_abs_error": command_error,
            "auto_reset_target_env": 0,
            "normal_close": False,
        }
        return_code = 0 if result["status"] == "PASS" else 1
    except BaseException as error:
        traceback.print_exc()
        result.update(error_type=type(error).__name__, error=str(error))
    finally:
        if env is not None:
            env.close()
            result["normal_close"] = True
        if result.get("status") == "PASS" and not result["normal_close"]:
            result["status"] = "FAIL"
            return_code = 1
        base.atomic_json(base.ARGS.run_root / "reset_contract_test.json", result)
        base.simulation_app.close()
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
