import pytest
import torch

from falcon_g1.cp1_10_training import bounded_velocity_tracking
from falcon_g1.cp1_10c_training import (
    CONTROL_STEP_DT,
    EPISODE_DURATION_S,
    LINEAR_TRACKING_WEIGHT,
    MAX_MOVING_POSITIVE_REWARD_RATE,
    MAX_SAFE_FULL_EPISODE_RETURN,
    TERMINATION_WEIGHT,
    YAW_TRACKING_WEIGHT,
)


def _command(case: str, magnitude: float) -> torch.Tensor:
    values = {
        "vx": (magnitude, 0.0, 0.0),
        "vy": (0.0, magnitude, 0.0),
        "yaw": (0.0, 0.0, magnitude),
        "arc_pos": (magnitude, 0.0, magnitude),
        "arc_neg": (magnitude, 0.0, -magnitude),
    }
    return torch.tensor([values[case]], dtype=torch.float64)


def _post_step_tracking_reward(command: torch.Tensor, body_velocity: torch.Tensor) -> float:
    linear, yaw = bounded_velocity_tracking(command, body_velocity)
    reward = (
        LINEAR_TRACKING_WEIGHT * linear
        + YAW_TRACKING_WEIGHT * yaw
    ) * CONTROL_STEP_DT
    return float(reward.item())


@pytest.mark.parametrize("magnitude", (0.1, 0.2, 0.3, 0.4, 0.5))
@pytest.mark.parametrize("case", ("vx", "vy", "yaw", "arc_pos", "arc_neg"))
def test_exact_response_strictly_beats_all_unsafe_response_scales_after_step_dt(
    case: str, magnitude: float
):
    command = _command(case, magnitude)
    exact = _post_step_tracking_reward(command, command)
    comparisons = {
        "zero": torch.zeros_like(command),
        "half": 0.5 * command,
        "double": 2.0 * command,
        "five_x": 5.0 * command,
        "wrong_sign": -command,
    }
    for response in comparisons.values():
        assert exact > _post_step_tracking_reward(command, response)
    assert exact == pytest.approx(
        (LINEAR_TRACKING_WEIGHT + YAW_TRACKING_WEIGHT) * CONTROL_STEP_DT
    )


@pytest.mark.parametrize("magnitude", (0.1, 0.2, 0.3, 0.4, 0.5))
@pytest.mark.parametrize("case", ("vx", "vy", "yaw", "arc_pos", "arc_neg"))
def test_no_cross_drift_strictly_beats_cross_drift_after_step_dt(
    case: str, magnitude: float
):
    command = _command(case, magnitude)
    drift = command.clone()
    if case == "vy":
        drift[:, 0] += 0.2
    else:
        drift[:, 1] += 0.2
    assert _post_step_tracking_reward(command, command) > _post_step_tracking_reward(
        command, drift
    )


def test_termination_penalty_is_calibrated_against_full_episode_return_after_step_dt():
    steps = round(EPISODE_DURATION_S / CONTROL_STEP_DT)
    safe_full_return = MAX_MOVING_POSITIVE_REWARD_RATE * CONTROL_STEP_DT * steps
    latest_possible_early_fall_return = (
        MAX_MOVING_POSITIVE_REWARD_RATE * CONTROL_STEP_DT * steps
        - TERMINATION_WEIGHT * CONTROL_STEP_DT
    )
    assert safe_full_return == pytest.approx(MAX_SAFE_FULL_EPISODE_RETURN)
    assert safe_full_return > latest_possible_early_fall_return
    assert TERMINATION_WEIGHT * CONTROL_STEP_DT > safe_full_return


def test_neither_tracking_term_can_exceed_half_of_ideal_moving_positive_reward():
    assert LINEAR_TRACKING_WEIGHT / MAX_MOVING_POSITIVE_REWARD_RATE < 0.5
    assert YAW_TRACKING_WEIGHT / MAX_MOVING_POSITIVE_REWARD_RATE < 0.5
