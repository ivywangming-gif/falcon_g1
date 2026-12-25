import torch
from torch import nn

from falcon_g1.cp1_10d_residual import AnchorPreservingResidualActor
from falcon_g1.cp1_10o_candidate_c import (
    CandidateCActorCritic,
    PureYawResidualHead,
    make_candidate_c_optimizer,
    pure_yaw_mask,
)
from falcon_g1.cp1_7_training import PrivilegedCritic


class _Official(nn.Module):
    def __init__(self):
        super().__init__()
        self.lower_body = nn.Sequential(nn.Linear(575, 15))
        self.upper_body = nn.Sequential(nn.Linear(575, 14))


def _model():
    torch.manual_seed(7)
    base = AnchorPreservingResidualActor(_Official())
    model = CandidateCActorCritic(base, PrivilegedCritic(700))
    return model


def test_pure_yaw_mask_contract():
    command = torch.tensor([
        [0.0, 0.0, 0.0],
        [0.2, 0.0, 0.1],
        [0.0, 0.0, 0.1],
        [0.0, 0.0, -0.1],
        [0.0, 0.0, 0.2],
        [0.0, 0.0, -0.2],
    ])
    assert pure_yaw_mask(command).tolist() == [False, False, True, True, True, True]


def test_zero_init_matches_frozen_base_for_stand_and_vx():
    model = _model()
    observation = torch.randn(4, 578)
    command = torch.tensor([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.0, 0.1], [0.0, 0.0, -0.2]])
    deterministic, official, shared, gated = model.actor.components(observation, command)
    expected = torch.cat((torch.clamp(official[:, :15] + shared, -5.0, 5.0), official[:, 15:]), dim=-1)
    assert torch.equal(gated[:2], torch.zeros_like(gated[:2]))
    assert torch.allclose(deterministic, expected, atol=0.0, rtol=0.0)
    assert torch.equal(model.actor.yaw_head(observation), torch.zeros(4, 15))


def test_only_yaw_head_std_and_critic_are_trainable():
    model = _model()
    trainable = set(model.trainable_parameter_names())
    assert trainable == {
        "actor.yaw_head.network.0.weight",
        "actor.yaw_head.network.0.bias",
        "actor.yaw_head.network.2.weight",
        "actor.yaw_head.network.2.bias",
        "actor.yaw_head.network.4.weight",
        "actor.yaw_head.network.4.bias",
        "yaw_log_std",
        *{f"critic.{name}" for name in model.critic.state_dict()},
    }
    assert all(not parameter.requires_grad for parameter in model.actor.official_lower.parameters())
    assert all(not parameter.requires_grad for parameter in model.actor.official_upper.parameters())
    assert all(not parameter.requires_grad for parameter in model.actor.shared_residual.parameters())


def test_optimizer_membership_and_std():
    model = _model()
    optimizer = make_candidate_c_optimizer(model)
    assert [group["name"] for group in optimizer.param_groups] == ["pure_yaw_head", "critic"]
    assert optimizer.param_groups[0]["lr"] == 1.0e-4
    assert optimizer.param_groups[1]["lr"] == 3.0e-4
    assert torch.allclose(model.yaw_log_std.exp(), torch.full((15,), 0.05))
    optimizer_ids = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    assert id(model.yaw_log_std) in optimizer_ids
    assert all(id(parameter) not in optimizer_ids for parameter in model.actor.official_lower.parameters())
    assert all(id(parameter) not in optimizer_ids for parameter in model.actor.shared_residual.parameters())

