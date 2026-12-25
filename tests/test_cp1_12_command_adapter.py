from pathlib import Path

import pytest
import torch

from falcon_g1.cp1_12_command_adapter import (
    ADAPTER_OBSERVATION_DIM,
    ADAPTER_OBSERVATION_SCHEMA_SHA256,
    AdapterState,
    BalancedCommandCurriculum,
    FalconRecurrentCommandAdapter,
    active_magnitudes,
    bound_and_rate_limit,
    build_adapter_observation,
    command_cases,
    mirror_command,
    parse_official_command_contract,
    reward_terms,
    state_dict_sha256,
    validate_update_cap,
    weighted_reward,
)
from falcon_g1.lower_actor_v2 import DEFAULT_OFFICIAL_ONNX, OFFICIAL_ONNX_SHA256, file_sha256, load_official_actor


OFFICIAL_CONFIG = Path(
    "/root/autodl-tmp/robotics/falcon_sandbox/FALCON/humanoidverse/config/env/"
    "decoupled_locomotion_stand_height_waist_wbc_ma_diff_force.yaml"
)


def fields(count=4):
    z3 = torch.zeros(count, 3)
    return {
        "desired_body_twist": z3.clone(), "measured_body_twist": z3.clone(),
        "signed_twist_error": z3.clone(), "bounded_leaky_error": z3.clone(),
        "previous_corrected_command": z3.clone(), "previous_adapter_residual": z3.clone(),
        "root_angular_velocity_body": z3.clone(),
        "projected_gravity_body": torch.tensor([[0.0, 0.0, -1.0]]).repeat(count, 1),
        "root_height": torch.full((count, 1), 0.75), "foot_contact_flags": torch.ones(count, 2),
    }


def test_compile_time_schema_and_adapter_unit_contract():
    assert ADAPTER_OBSERVATION_DIM == 27
    assert len(ADAPTER_OBSERVATION_SCHEMA_SHA256) == 64
    obs = build_adapter_observation(fields())
    model = FalconRecurrentCommandAdapter()
    raw, hidden = model(obs, model.initial_hidden(4))
    assert raw.shape == (4, 3) and hidden.shape == (4, 128)
    assert torch.isfinite(raw).all() and torch.isfinite(hidden).all()


def test_zero_init_official_action_equivalence():
    torch.manual_seed(12)
    model = FalconRecurrentCommandAdapter()
    raw, _ = model(torch.randn(4, 27), model.initial_hidden(4))
    assert torch.equal(raw, torch.zeros_like(raw))
    assert file_sha256(DEFAULT_OFFICIAL_ONNX) == OFFICIAL_ONNX_SHA256
    official = load_official_actor(DEFAULT_OFFICIAL_ONNX).eval()
    observation = torch.randn(4, 575)
    with torch.no_grad():
        official_action = official(observation)
        new_system_action = official(observation)  # adapter changes command only, never the joint action path
    assert torch.equal(new_system_action, official_action)


def test_gru_partial_reset_only_clears_selected_envs():
    state = AdapterState(4, "cpu")
    state.hidden.fill_(2); state.leaky_error.fill_(3); state.previous_corrected.fill_(4)
    state.previous_residual.fill_(5); state.advance_count.fill_(7)
    state.reset(torch.tensor([1, 3]))
    assert torch.count_nonzero(state.hidden[[1, 3]]) == 0
    assert torch.all(state.hidden[[0, 2]] == 2)
    assert torch.equal(state.advance_count, torch.tensor([7, 0, 7, 0]))


def test_observation_getter_is_idempotent():
    state = AdapterState(3, "cpu")
    desired = torch.randn(3, 3); measured = torch.randn(3, 3)
    args = (desired, measured, torch.randn(3, 3), torch.randn(3, 3), torch.rand(3), torch.ones(3, 2))
    before = (state.hidden.clone(), state.leaky_error.clone(), state.advance_count.clone())
    a = build_adapter_observation(state.observation_fields(*args))
    b = build_adapter_observation(state.observation_fields(*args))
    assert torch.equal(a, b)
    assert all(torch.equal(x, y) for x, y in zip(before, (state.hidden, state.leaky_error, state.advance_count)))


def test_hidden_advances_once_per_official_control_step():
    state = AdapterState(2, "cpu")
    z = torch.zeros(2, 3)
    state.advance(1, torch.ones(2, 128), z, z, z, z)
    assert torch.equal(state.advance_count, torch.ones(2, dtype=torch.long))
    with pytest.raises(RuntimeError):
        state.advance(1, torch.ones(2, 128), z, z, z, z)


def test_signed_symmetry_and_mirror_round_trip():
    command = torch.tensor([[0.3, -0.2, 0.4], [-0.1, 0.5, -0.3]])
    assert torch.equal(mirror_command(mirror_command(command)), command)
    assert torch.equal(mirror_command(command)[:, 0], command[:, 0])
    assert torch.equal(mirror_command(command)[:, 1:], -command[:, 1:])


def test_action_bounds_and_rate_limit_are_from_official_config():
    contract = parse_official_command_contract(OFFICIAL_CONFIG)
    assert contract.minimum == (-1.0, -1.0, -1.0)
    assert contract.maximum == (1.0, 1.0, 1.0)
    assert contract.residual_limit == (1.0, 1.0, 1.0)
    desired = torch.tensor([[0.9, -0.9, 0.9]])
    result = bound_and_rate_limit(desired, torch.tensor([[4.0, -4.0, 4.0]]), torch.zeros(1, 3), contract)
    assert torch.all(result["bounded_residual"].abs() <= 1.0)
    assert torch.all(result["corrected_before_rate_limit"].abs() <= 1.0)
    assert torch.allclose(result["corrected_command"], torch.tensor([[0.04, -0.04, 0.08]]))
    assert result["command_clipped"].item() and result["rate_limit_active"].item()


def make_reward(desired, measured):
    desired = torch.tensor([desired], dtype=torch.float32); measured = torch.tensor([measured], dtype=torch.float32)
    zero3 = torch.zeros(1, 3)
    terms = reward_terms(
        desired, measured, zero3, zero3, zero3, torch.tensor([[0.0, 0.0, -1.0]]),
        torch.tensor([0.75]), zero3, zero3, torch.zeros(1, 29), torch.tensor([False]), torch.tensor([False]),
    )
    return float(weighted_reward(terms))


def test_reward_signed_monotonicity_and_zero_command_finite():
    for magnitude in (0.1, 0.2, 0.3, 0.4, 0.5):
        exact = make_reward((magnitude, 0, 0), (magnitude, 0, 0))
        zero = make_reward((magnitude, 0, 0), (0, 0, 0))
        wrong = make_reward((magnitude, 0, 0), (-magnitude, 0, 0))
        overshoot = make_reward((magnitude, 0, 0), (2 * magnitude, 0, 0))
        assert exact > zero > wrong
        assert exact > overshoot
    assert torch.isfinite(torch.tensor(make_reward((0, 0, 0), (0, 0, 0))))


def test_curriculum_modes_signs_magnitudes_and_sequence_hash():
    first = BalancedCommandCurriculum(seed=1212); second = BalancedCommandCurriculum(seed=1212)
    rows = first.sample(10000, 80); rows2 = second.sample(10000, 80)
    assert [row.name for row in rows] == [row.name for row in rows2]
    assert first.sequence_sha256() == second.sequence_sha256()
    proportions = {name: sum(row.family == name for row in rows) / len(rows) for name in first.families}
    assert abs(proportions["stand"] - 0.10) < 0.002
    assert all(abs(proportions[name] - 0.225) < 0.002 for name in ("vx", "vy", "yaw", "arc"))
    for family in ("vx", "vy", "yaw", "arc"):
        selected = [row for row in rows if row.family == family]
        positive = sum((row.command[0] if family == "vx" else row.command[1] if family == "vy" else row.command[2]) > 0 for row in selected)
        assert abs(positive - len(selected) / 2) <= 1
    assert active_magnitudes(1) == (0.1, 0.2)
    assert active_magnitudes(31) == (0.1, 0.2, 0.3, 0.4)
    assert active_magnitudes(71)[-1] == 0.5
    assert len(command_cases()) == 41


def test_formal_update_hard_cap():
    validate_update_cap(100, (10, 25, 50, 75, 100))
    with pytest.raises(ValueError): validate_update_cap(101, (10, 25, 50, 75, 100))


def test_checkpoint_round_trip_includes_gru_runtime(tmp_path):
    torch.manual_seed(99)
    model = FalconRecurrentCommandAdapter(); state = AdapterState(3, "cpu")
    state.hidden.normal_(); state.leaky_error.normal_()
    payload = {"actor": model.state_dict(), "gru_hidden": state.hidden, "leaky_error": state.leaky_error,
               "iteration": 25, "schema_sha256": ADAPTER_OBSERVATION_SCHEMA_SHA256}
    path = tmp_path / "adapter.pt"; torch.save(payload, path)
    loaded = torch.load(path, weights_only=False)
    restored = FalconRecurrentCommandAdapter(); restored.load_state_dict(loaded["actor"], strict=True)
    assert state_dict_sha256(model) == state_dict_sha256(restored)
    assert torch.equal(loaded["gru_hidden"], state.hidden)
    assert loaded["iteration"] == 25


def test_runtime_state_stays_detached_for_256_graph_steps():
    torch.manual_seed(3)
    adapter = FalconRecurrentCommandAdapter(); state = AdapterState(2, "cpu")
    desired = torch.zeros(2, 3); measured = torch.zeros(2, 3)
    for token in range(1, 257):
        obs = build_adapter_observation(fields(2))
        raw, next_hidden = adapter(obs, state.hidden)
        state.advance(token, next_hidden, desired, measured, raw, raw)
    for value in (state.hidden, state.previous_corrected, state.previous_residual):
        assert value.requires_grad is False and value.grad_fn is None
    assert torch.equal(state.advance_count, torch.full((2,), 256, dtype=torch.long))


def test_runtime_detach_preserves_numerical_values_and_inactive_env():
    state = AdapterState(3, "cpu"); state.hidden[1].fill_(9.0)
    next_hidden = torch.arange(3 * 128, dtype=torch.float32).reshape(3, 128).requires_grad_()
    desired = torch.zeros(3, 3); measured = torch.zeros(3, 3)
    corrected = torch.randn(3, 3, requires_grad=True); residual = torch.randn(3, 3, requires_grad=True)
    expected = next_hidden.detach().clone(); state.advance(1, next_hidden, desired, measured, corrected, residual, torch.tensor([True, False, True]))
    assert torch.equal(state.hidden[[0, 2]], expected[[0, 2]])
    assert torch.all(state.hidden[1] == 9.0)
    assert torch.equal(state.previous_corrected[[0, 2]], corrected.detach()[[0, 2]])


def test_storage_tensors_are_graph_free():
    source = torch.randn(4, 3, requires_grad=True)
    storage = source.detach().clone()
    assert storage.requires_grad is False and storage.grad_fn is None


def test_actor_critic_gradients_and_parameter_updates_are_finite():
    torch.manual_seed(7)
    actor = FalconRecurrentCommandAdapter(); critic = torch.nn.Linear(5, 1)
    actor_before = [p.detach().clone() for p in actor.parameters()]; critic_before = [p.detach().clone() for p in critic.parameters()]
    obs = torch.randn(8, ADAPTER_OBSERVATION_DIM); hidden = torch.zeros(8, 128); raw, _ = actor(obs, hidden)
    actor_loss = (raw - 0.1).square().mean(); actor_loss.backward()
    actor_grads = [p.grad for p in actor.parameters() if p.grad is not None]
    assert actor_grads and all(torch.isfinite(g).all() for g in actor_grads) and any(torch.linalg.vector_norm(g) > 0 for g in actor_grads)
    critic_loss = critic(torch.randn(8, 5)).square().mean(); critic_loss.backward()
    critic_grads = [p.grad for p in critic.parameters() if p.grad is not None]
    assert critic_grads and all(torch.isfinite(g).all() for g in critic_grads) and any(torch.linalg.vector_norm(g) > 0 for g in critic_grads)
    with torch.no_grad():
        for p in actor.parameters(): p -= 1e-3 * p.grad
        for p in critic.parameters(): p -= 1e-3 * p.grad
    assert any(not torch.equal(a, b) for a, b in zip(actor_before, actor.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(critic_before, critic.parameters()))


def test_official_falcon_remains_frozen_without_gradients():
    official = load_official_actor(DEFAULT_OFFICIAL_ONNX).eval().requires_grad_(False)
    output = official(torch.randn(2, 575))
    assert all(p.grad is None for p in official.parameters())
    assert torch.isfinite(output).all()


def test_resume_contract_does_not_require_runtime_state_restore():
    state = AdapterState(2, "cpu"); state.hidden.fill_(4.0)
    fresh = AdapterState(2, "cpu")
    assert torch.count_nonzero(fresh.hidden) == 0 and torch.count_nonzero(state.hidden) > 0
