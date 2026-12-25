import torch

from falcon_g1.cp1_10_training import MOVEMENT_MODES, reward_safety_terms


def test_stand_horizontal_and_yaw_penalties_match_squared_speed():
    terms, active = reward_safety_terms(
        torch.tensor([MOVEMENT_MODES["STAND"]]),
        torch.zeros(1, 3),
        torch.tensor([[0.3, 0.4, 0.2]]),
        projected_gravity_z=torch.ones(1),
        base_height_error=torch.zeros(1),
        action_rate=torch.zeros(1, 29),
    )
    torch.testing.assert_close(
        terms["stand_horizontal_speed_penalty"], torch.tensor([-0.25])
    )
    torch.testing.assert_close(terms["stand_yaw_rate_penalty"], torch.tensor([-0.04]))
    assert active["stand_horizontal_speed_penalty"].item()
    assert active["stand_yaw_rate_penalty"].item()


def test_moving_command_disables_both_stand_penalties():
    terms, active = reward_safety_terms(
        torch.tensor([MOVEMENT_MODES["FORWARD"]]),
        torch.tensor([[0.3, 0.0, 0.0]]),
        torch.tensor([[0.3, 0.2, 0.1]]),
        projected_gravity_z=torch.ones(1),
        base_height_error=torch.zeros(1),
        action_rate=torch.zeros(1, 29),
    )
    assert terms["stand_horizontal_speed_penalty"].item() == 0.0
    assert terms["stand_yaw_rate_penalty"].item() == 0.0
    assert not active["stand_horizontal_speed_penalty"].item()
    assert not active["stand_yaw_rate_penalty"].item()
