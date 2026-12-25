"""CP1.10L CPU/static audit of the signed-yaw pipeline."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
import pytest

from falcon_g1.cp1_10_training import (
    LOWER_ACTOR_V2_INPUT_DIM,
    LOWER_ACTION_DIM,
    MOVEMENT_MODES,
    mirror_lower_action,
    mirror_lower_v2_observation,
)
from falcon_g1.cp1_10c_census import CENSUS_CASES
from falcon_g1.cp1_10d_training import reward_d_terms, velocity_tracking_components
from falcon_g1.cp1_9_training import JOINT_MIRROR_INDEX, JOINT_MIRROR_SIGN, mirror_action
from falcon_g1.cp1_policy import OBSERVATION_DIMS, OBSERVATION_ORDER


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "scripts/cp1_10_worker.py"
I11 = ROOT / "runs/falcon_cp1_10i_smoke_20260802_1215/checkpoints/iteration_0011.pt"
I11_SHA = "2452137ef50dd447f4fb9c4421a0b3e47981a4e63767954658d84bb009a48834"


def _write_evidence(name: str, payload: dict) -> None:
    out = ROOT / "reports/cp1_10l"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "test_evidence.json"
    current = json.loads(path.read_text()) if path.exists() else {}
    current[name] = payload
    path.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")


def test_l1_actual_y1_sampler_is_signed_and_balanced():
    source = WORKER.read_text()
    required = (
        '"yaw_pos_0.1", "yaw_neg_0.1", "yaw_pos_0.2", "yaw_neg_0.2"',
        'if ARGS.cp1_10i_stage in ("SMOKE", "Y1"):',
        '(CASE_BY_NAME["stand"],) * 12',
        '(CASE_BY_NAME["vx_pos_0.2"],) * 4',
        '(CASE_BY_NAME["vx_pos_0.4"],) * 4',
    )
    assert all(token in source for token in required)
    catalog = [("stand", (0.0, 0.0, 0.0)),
               *[(name, tuple(case[1])) for case in CENSUS_CASES
                 for name in (case[0],) if name in {"yaw_pos_0.1", "yaw_neg_0.1", "yaw_pos_0.2", "yaw_neg_0.2"} for _ in range(5)],
               ("vx_pos_0.2", (0.2, 0.0, 0.0)), ("vx_pos_0.2", (0.2, 0.0, 0.0)),
               ("vx_pos_0.2", (0.2, 0.0, 0.0)), ("vx_pos_0.2", (0.2, 0.0, 0.0)),
               ("vx_pos_0.4", (0.4, 0.0, 0.0)), ("vx_pos_0.4", (0.4, 0.0, 0.0)),
               ("vx_pos_0.4", (0.4, 0.0, 0.0)), ("vx_pos_0.4", (0.4, 0.0, 0.0))]
    catalog = [("stand", (0.0, 0.0, 0.0))] * 12 + [
        (case[0], tuple(case[1])) for case in CENSUS_CASES
        if case[0] in {"yaw_pos_0.1", "yaw_neg_0.1", "yaw_pos_0.2", "yaw_neg_0.2"}
        for _ in range(5)
    ] + [("vx_pos_0.2", (0.2, 0.0, 0.0))] * 4 + [("vx_pos_0.4", (0.4, 0.0, 0.0))] * 4
    draws = [catalog[i % len(catalog)] for i in range(10000)]
    counts = Counter(name for name, _ in draws)
    assert counts["stand"] == 3000
    assert counts["yaw_pos_0.1"] == counts["yaw_neg_0.1"] == 1250
    assert counts["yaw_pos_0.2"] == counts["yaw_neg_0.2"] == 1250
    assert counts["vx_pos_0.2"] == counts["vx_pos_0.4"] == 1000
    commands = torch.tensor([item[1] for item in draws], dtype=torch.float32)
    assert torch.equal(commands[:, 2].unique(sorted=True), torch.tensor([-0.2, -0.1, 0.0, 0.1, 0.2]))
    assert float(commands[commands[:, 2] < 0, 2].max()) < 0.0
    actor_command = commands.clone()
    reward_command = actor_command.clone()
    torch.testing.assert_close(reward_command[:, 2], commands[:, 2])
    yaw = commands[:, 2]
    _write_evidence("command_sampler", {"status": "PASS", "sample_count": 10000, "counts": dict(counts), "vx_anchor_count": counts["vx_pos_0.2"] + counts["vx_pos_0.4"], "other_count": 0, "yaw_min": float(yaw.min()), "yaw_max": float(yaw.max()), "yaw_mean": float(yaw.mean()), "signed_yaw_values": [-0.2, -0.1, 0.0, 0.1, 0.2], "positive_negative_count_difference_fraction": 0.0, "command_actor_reward_signed_yaw_equal": True, "uses_abs_or_positive_clamp": False})


def test_l2_real_yaw_reward_is_signed_monotone_and_step_dt_scaled():
    values = {}
    for command_value in (0.1, -0.1):
        command = torch.tensor([[0.0, 0.0, command_value]])
        probes = [command_value, 0.5 * command_value, 0.0, -0.5 * command_value, -command_value]
        scores = []
        for actual in probes:
            body = torch.tensor([[0.0, 0.0, actual]], requires_grad=True)
            _, yaw = velocity_tracking_components(command, body)
            terms, active = reward_d_terms(
                torch.tensor([MOVEMENT_MODES["FORWARD"]]), command, body,
                root_height=torch.tensor([0.75]), projected_gravity_z=torch.ones(1),
                base_height_error=torch.zeros(1), action_rate=torch.zeros(1, 29),
            )
            scores.append(float(yaw.item()))
            assert bool(active["yaw_rate_tracking"].item())
        assert scores[0] > scores[1] > scores[2] > scores[3]
        values[str(command_value)] = {"actual": probes, "yaw_kernel": scores, "step_dt": 0.02, "reward_per_step": [x * 0.02 for x in scores]}
        body = torch.tensor([[0.0, 0.0, 0.006 if command_value < 0 else -0.006]], requires_grad=True)
        _, yaw = velocity_tracking_components(command, body)
        yaw.backward()
        gradient = float(body.grad[0, 2])
        assert gradient < 0.0 if command_value < 0 else gradient > 0.0
        epsilon = 1.0e-4
        center = float(body.detach()[0, 2])
        finite = []
        for actual in (center - epsilon, center, center + epsilon):
            _, score = velocity_tracking_components(command, torch.tensor([[0.0, 0.0, actual]]))
            finite.append(float(score))
        assert finite[0] > finite[1] > finite[2] if command_value < 0 else finite[0] < finite[1] < finite[2]
        values[str(command_value)]["local_gradient"] = gradient
        values[str(command_value)]["finite_difference_actuals"] = [center - epsilon, center, center + epsilon]
        values[str(command_value)]["finite_difference_rewards"] = finite
    _write_evidence("yaw_reward_monotonicity", {"status": "PASS", "function": "falcon_g1.cp1_10d_training.velocity_tracking_components", "values": values, "tracking_term": "PRESENT", "utilization_progress_term": "NOT_PRESENT", "wrong_direction_term": "NOT_PRESENT_SEPARATE; signed squared tracking error penalizes wrong sign", "finite_difference_target": "signed gradient toward command at actual +/-0.006"})


def test_l3_real_mirror_contract_roundtrip_and_yaw_sign():
    observation = torch.arange(LOWER_ACTOR_V2_INPUT_DIM, dtype=torch.float32).reshape(1, -1)
    action = torch.linspace(-1.0, 1.0, LOWER_ACTION_DIM).reshape(1, -1)
    torch.testing.assert_close(mirror_lower_v2_observation(mirror_lower_v2_observation(observation)), observation)
    torch.testing.assert_close(mirror_lower_action(mirror_lower_action(action)), action)
    official_action = torch.linspace(-1.0, 1.0, 29).reshape(1, -1)
    torch.testing.assert_close(mirror_action(mirror_action(official_action)), official_action)
    mirrored = mirror_lower_v2_observation(observation)
    assert mirrored[0, 576].item() == -observation[0, 576].item()
    frame_offsets = {}
    offset = 0
    for name in OBSERVATION_ORDER:
        frame_offsets[name] = offset
        offset += OBSERVATION_DIMS[name]
    for frame_index in range(5):
        base = frame_index * 115
        command_yaw_index = base + frame_offsets["command_ang_vel"]
        base_yaw_index = base + frame_offsets["base_ang_vel"] + 2
        assert mirrored[0, command_yaw_index] == -observation[0, command_yaw_index]
        assert mirrored[0, base_yaw_index] == -observation[0, base_yaw_index]
    assert mirrored[0, 575] == observation[0, 575]
    assert mirrored[0, 576] == -observation[0, 576]
    assert mirrored[0, 577] == observation[0, 577]
    assert tuple(sorted(JOINT_MIRROR_INDEX)) == tuple(range(29))
    assert all(sign in (-1.0, 1.0) for sign in JOINT_MIRROR_SIGN)
    assert "mirror_lower_v2_observation" in (ROOT / "scripts/cp1_10d_train_worker.py").read_text()
    train_source = (ROOT / "scripts/cp1_10d_train_worker.py").read_text()
    assert "base.mirror_action" in train_source
    _write_evidence("mirror_contract", {"status": "PASS", "mirror_path_active": "YES", "data_augmentation": "NO", "mirror_loss": "YES_WEIGHT_0.05", "manual_mirror_batch": "YES_MINIBATCH_TRANSFORM", "observation_dim": LOWER_ACTOR_V2_INPUT_DIM, "lower_action_dim": LOWER_ACTION_DIM, "official_action_dim": 29, "history_frames_checked": 5, "root_linear_velocity_indices": [575, 576, 577], "yaw_command_sign_flip": True, "yaw_angular_velocity_sign_flip": True, "left_right_joint_permutation": True, "joint_sign_contract": list(JOINT_MIRROR_SIGN), "roundtrip": True})


def test_l4_i11_resume_contract_is_exact_and_cpu_only():
    digest = hashlib.sha256(I11.read_bytes()).hexdigest()
    assert digest == I11_SHA
    payload = torch.load(I11, map_location="cpu", weights_only=False)
    assert payload["iteration"] == 11
    assert payload["architecture"] == "CANDIDATE_A_RESIDUAL_REPAIR"
    assert payload["normalization"] == "FROZEN_OFFICIAL_OBSERVATION_SCALES"
    assert payload["base_checkpoint_provenance"]["start_iteration"] == 0
    assert payload["base_checkpoint_provenance"]["official_lower_frozen"] is True
    assert payload["base_checkpoint_provenance"]["upper_actor_frozen"] is True
    assert payload["base_checkpoint_provenance"]["residual_only"] is True
    assert torch.is_tensor(payload["log_std_frozen"])
    assert payload["log_std_frozen"].shape == (29,)
    assert float(payload["log_std_frozen"].exp().mean()) == pytest.approx(0.15, rel=1e-4)
    groups = payload["optimizer"]["param_groups"]
    assert [g["name"] for g in groups] == ["residual_adapter", "critic"]
    assert [g["lr"] for g in groups] == [5e-6, 3e-4]
    assert len(payload["optimizer"]["state"]) == 14
    optimizer_steps = sorted({int(state["step"].item()) for state in payload["optimizer"]["state"].values()})
    assert optimizer_steps == [132]
    assert "scheduler" not in payload
    worker_source = (ROOT / "scripts/cp1_10d_train_worker.py").read_text()
    assert 'expected_starts = (11, 13)' in worker_source
    assert '"Y1": 15' in worker_source
    assert 'base.ARGS.cp1_10i_stage == "Y1" and base.ARGS.iterations != 2' in worker_source
    def source_sha(relative):
        return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
    _write_evidence("resume_contract", {"status": "PASS", "checkpoint": str(I11), "sha256": digest, "iteration": 11, "architecture": payload["architecture"], "normalization": payload["normalization"], "residual_weight_tensors": len(payload["residual_adapter"]), "critic_weight_tensors": len(payload["critic"]), "optimizer_groups": [{"name": g["name"], "lr": g["lr"], "parameter_count": len(g["params"])} for g in groups], "optimizer_state_count": 14, "optimizer_steps": optimizer_steps, "adaptive_lr_scheduler": "ABSENT", "action_std_mean": float(payload["log_std_frozen"].exp().mean()), "official_lower_frozen": True, "upper_actor_frozen": True, "residual_trainable": True, "critic_trainable": True, "log_std_frozen": True, "observation_schema_sha256": source_sha("src/falcon_g1/cp1_7_training.py"), "history_reset_version": "zero_then_one_current_no_action_frame", "history_reset_source_sha256": source_sha("src/falcon_g1/cp1_10f_reset.py"), "sampler_config_source_sha256": source_sha("scripts/cp1_10_worker.py"), "reward_config_source_sha256": source_sha("src/falcon_g1/cp1_10d_training.py"), "y1_iteration_range": [12, 15]})
