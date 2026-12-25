import torch

from falcon_g1.cp1_10_training import (
    MOVEMENT_MODES,
    RewardSafetyAccumulator,
    reward_safety_terms,
)


def _terms(mode, command, velocity):
    count = len(mode)
    return reward_safety_terms(
        torch.tensor(mode),
        torch.tensor(command, dtype=torch.float32),
        torch.tensor(velocity, dtype=torch.float32),
        projected_gravity_z=torch.ones(count),
        base_height_error=torch.zeros(count),
        action_rate=torch.zeros(count, 29),
    )


def test_moving_tracking_outscores_zero_response():
    modes = [MOVEMENT_MODES["FORWARD"], MOVEMENT_MODES["FORWARD"]]
    terms, _ = _terms(
        modes,
        [[0.3, 0, 0], [0.3, 0, 0]],
        [[0, 0, 0], [0.3, 0, 0]],
    )
    score = terms["linear_velocity_tracking"] + terms["yaw_rate_tracking"]
    assert float(score[1]) > float(score[0])


def test_stand_penalties_are_stand_only_and_moving_has_no_stand_bonus():
    terms, active = _terms(
        [MOVEMENT_MODES["STAND"], MOVEMENT_MODES["FORWARD"]],
        [[0, 0, 0], [0.3, 0, 0]],
        [[0.1, 0.2, 0.3], [0.3, 0, 0]],
    )
    assert active["stand_horizontal_speed_penalty"].tolist() == [True, False]
    assert active["stand_yaw_rate_penalty"].tolist() == [True, False]
    assert terms["linear_velocity_tracking"].tolist()[0] == 0.0
    assert terms["yaw_rate_tracking"].tolist()[0] == 0.0
    assert terms["stand_horizontal_speed_penalty"].tolist()[1] == 0.0
    assert terms["stand_yaw_rate_penalty"].tolist()[1] == 0.0


def test_reward_summary_has_fraction_and_gradient_active_fraction():
    terms, active = _terms(
        [MOVEMENT_MODES["FORWARD"], MOVEMENT_MODES["STAND"]],
        [[0.3, 0, 0], [0, 0, 0]],
        [[0.3, 0, 0], [0, 0, 0]],
    )
    accumulator = RewardSafetyAccumulator({name: 1.0 for name in terms})
    accumulator.update(terms, active)
    summary = accumulator.summary()
    assert all("fraction_of_total" in row for row in summary.values())
    assert summary["linear_velocity_tracking"]["gradient_active_fraction"] == 0.5
    assert abs(sum(row["fraction_of_total"] for row in summary.values()) - 1.0) < 1.0e-6
