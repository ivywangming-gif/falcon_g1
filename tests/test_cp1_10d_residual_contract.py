from pathlib import Path

import pytest
import torch

from falcon_g1.cp1_10d_residual import (
    ACTION_MAX,
    ACTION_MIN,
    RESIDUAL_SCALE,
    RESIDUAL_SCALE_FRACTION,
    CandidateAResidualRepair,
    build_candidate_a_residual_repair,
    make_residual_optimizer,
    residual_checkpoint_payload,
)


REPO = Path(__file__).resolve().parents[1]
A0 = REPO / (
    "runs/falcon_cp1_10b_lower_actor_v2_20260801_031205/"
    "candidate_A/checkpoints/iteration_0000.pt"
)


@pytest.fixture(scope="module")
def residual_model() -> tuple[CandidateAResidualRepair, dict]:
    torch.manual_seed(1710)
    return build_candidate_a_residual_repair(critic_dim=700, start_checkpoint=A0)


def test_residual_initialization_is_exact_zero(residual_model):
    model, _ = residual_model
    observation = torch.randn(64, 578)
    delta = model.actor.residual_adapter(observation)
    assert torch.count_nonzero(delta) == 0
    assert torch.count_nonzero(model.actor.residual_adapter.network[-1].weight) == 0
    assert torch.count_nonzero(model.actor.residual_adapter.network[-1].bias) == 0


def test_iteration_zero_final_action_is_exact_a0_action(residual_model):
    model, _ = residual_model
    observation = torch.randn(1000, 578)
    final, base, residual = model.actor.forward_with_components(observation)
    assert torch.equal(residual, torch.zeros_like(residual))
    assert torch.equal(final, base)


def test_optimizer_contains_only_residual_and_critic(residual_model):
    model, _ = residual_model
    optimizer = make_residual_optimizer(model)
    optimized = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    expected = {
        id(parameter)
        for module in (model.actor.residual_adapter, model.critic)
        for parameter in module.parameters()
    }
    frozen = {
        id(parameter)
        for module in (model.actor.official_lower, model.actor.official_upper)
        for parameter in module.parameters()
    }
    assert optimized == expected
    assert optimized.isdisjoint(frozen)
    assert id(model.log_std) not in optimized
    assert [group["name"] for group in optimizer.param_groups] == [
        "residual_adapter",
        "critic",
    ]


def test_frozen_gradients_none_and_residual_gradient_finite_nonzero(residual_model):
    model, _ = residual_model
    model.zero_grad(set_to_none=True)
    observation = torch.randn(32, 578)
    coefficients = torch.linspace(-1.0, 1.0, 15)
    loss = (model.actor(observation)[:, :15] * coefficients).mean()
    loss.backward()
    frozen = list(model.actor.official_lower.parameters()) + list(
        model.actor.official_upper.parameters()
    )
    residual_gradients = [
        parameter.grad for parameter in model.actor.residual_adapter.parameters()
    ]
    assert all(parameter.grad is None for parameter in frozen)
    assert all(gradient is not None for gradient in residual_gradients)
    assert all(torch.isfinite(gradient).all() for gradient in residual_gradients)
    assert sum(int(torch.count_nonzero(gradient)) for gradient in residual_gradients) > 0


def test_residual_final_action_never_exceeds_hard_limits(residual_model):
    model, _ = residual_model
    with torch.no_grad():
        model.actor.residual_adapter.network[-1].bias.fill_(100.0)
    final, _, residual = model.actor.forward_with_components(torch.randn(256, 578) * 100.0)
    assert torch.all(final >= ACTION_MIN)
    assert torch.all(final <= ACTION_MAX)
    assert torch.all(residual <= RESIDUAL_SCALE)
    assert torch.all(residual >= -RESIDUAL_SCALE)
    assert RESIDUAL_SCALE_FRACTION == 0.10
    assert RESIDUAL_SCALE == pytest.approx(1.0)
    with torch.no_grad():
        model.actor.residual_adapter.network[-1].bias.zero_()


def test_checkpoint_saves_residual_and_base_provenance(residual_model, tmp_path):
    model, provenance = residual_model
    optimizer = make_residual_optimizer(model)
    payload = residual_checkpoint_payload(model, optimizer, 0, provenance)
    path = tmp_path / "residual_iteration_0000.pt"
    torch.save(payload, path)
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    assert loaded["architecture"] == "CANDIDATE_A_RESIDUAL_REPAIR"
    assert loaded["iteration"] == 0
    assert loaded["base_checkpoint_provenance"] == provenance
    assert loaded["base_checkpoint_provenance"]["start_iteration"] == 0
    assert loaded["base_checkpoint_provenance"]["official_lower_frozen"] is True
    assert loaded["base_checkpoint_provenance"]["upper_actor_frozen"] is True
    assert set(loaded["residual_adapter"]) == set(
        model.actor.residual_adapter.state_dict()
    )
