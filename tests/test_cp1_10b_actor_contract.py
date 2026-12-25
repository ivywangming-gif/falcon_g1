import torch

from falcon_g1.lower_actor_v2 import (
    DEFAULT_OFFICIAL_ONNX,
    build_candidate,
    make_optimizer,
    numerical_equivalence,
    state_dict_equal,
)


def test_candidate_a_zero_column_equivalence_and_upper_identity():
    model, official = build_candidate("A", critic_dim=700)
    first = model.actor.lower_body.layers[0]
    assert torch.equal(first.weight[:, :575], official.lower_body.layers[0].weight)
    assert torch.count_nonzero(first.weight[:, 575:578]) == 0
    assert numerical_equivalence(model, official, sample_count=1000)["status"] == "PASS"


def test_candidates_differ_only_in_lower_initialization_before_training():
    model_a, official = build_candidate("A", critic_dim=700)
    model_b, _ = build_candidate("B", critic_dim=700)
    assert not state_dict_equal(model_b.actor.lower_body.state_dict(), official.lower_body.state_dict())
    assert state_dict_equal(model_a.actor.upper_body.state_dict(), model_b.actor.upper_body.state_dict())
    assert state_dict_equal(model_a.critic.state_dict(), model_b.critic.state_dict())
    assert torch.equal(model_a.log_std, model_b.log_std)


def test_optimizer_and_gradient_contracts():
    model, _ = build_candidate("A", critic_dim=700)
    optimizer = make_optimizer(model, actor_lr=5e-6, critic_lr=3e-4)
    optimized = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    assert optimized.isdisjoint({id(parameter) for parameter in model.actor.upper_body.parameters()})
    observation = torch.randn(8, 578)
    observation[:, 575:578] += torch.tensor([0.4, -0.2, 0.1])
    loss = model.actor(observation).square().mean()
    loss.backward()
    first_gradient = model.actor.lower_body.layers[0].weight.grad
    assert first_gradient is not None and torch.count_nonzero(first_gradient) > 0
    assert torch.count_nonzero(first_gradient[:, 575:578]) > 0
    assert all(parameter.grad is None for parameter in model.actor.upper_body.parameters())
    assert model.actor(observation).shape == (8, 29)
    assert model.actor.lower_body(observation).shape == (8, 15)
    assert model.actor.upper_body(observation[:, :575]).shape == (8, 14)


def test_pinned_onnx_exists():
    assert DEFAULT_OFFICIAL_ONNX.is_file()

