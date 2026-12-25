import inspect

import pytest
import torch

from falcon_g1.cp1_10_training import MOVEMENT_MODES
from falcon_g1.cp1_10d_training import (
    HEIGHT_TERMINATION_THRESHOLD,
    LOW_HEIGHT_BARRIER_START,
    STAND_SIGMA_V,
    STAND_SIGMA_W,
    TRACKING_SIGMA_V,
    TRACKING_SIGMA_W,
    bounded_low_height_barrier,
    bounded_tracking_kernel,
    reward_d_terms,
    stand_episode_return,
    velocity_tracking_components,
)


@pytest.mark.parametrize("sigma", (0.08, 0.10))
def test_candidate_sigmas_meet_low_speed_component_margins(sigma: float):
    magnitude = 0.1
    exact = float(bounded_tracking_kernel(torch.tensor(0.0), sigma))
    zero = float(bounded_tracking_kernel(torch.tensor(magnitude), sigma))
    half = float(bounded_tracking_kernel(torch.tensor(0.5 * magnitude), sigma))
    double = float(bounded_tracking_kernel(torch.tensor(magnitude), sigma))
    wrong = float(bounded_tracking_kernel(torch.tensor(2.0 * magnitude), sigma))
    assert exact == 1.0
    assert zero <= 0.40
    assert half <= 0.80
    assert double <= 0.40
    assert wrong <= 0.05


def test_sigma_0_12_fails_required_low_speed_margin():
    sigma = 0.12
    assert float(bounded_tracking_kernel(torch.tensor(0.1), sigma)) > 0.40
    assert float(bounded_tracking_kernel(torch.tensor(0.05), sigma)) > 0.80


@pytest.mark.parametrize("magnitude", (0.2, 0.3, 0.4, 0.5))
def test_selected_sigma_meets_moderate_speed_component_margins(magnitude: float):
    zero = float(bounded_tracking_kernel(torch.tensor(magnitude), TRACKING_SIGMA_V))
    wrong = float(
        bounded_tracking_kernel(torch.tensor(2.0 * magnitude), TRACKING_SIGMA_V)
    )
    assert zero <= 0.10
    assert wrong <= 0.01


@pytest.mark.parametrize("axis", (0, 1))
def test_orthogonal_0_1_drift_reduces_linear_component_to_at_most_0_40(axis: int):
    command = torch.zeros(1, 3)
    command[:, axis] = 0.1
    exact = command.clone()
    drift = command.clone()
    drift[:, 1 - axis] = 0.1
    exact_reward, _ = velocity_tracking_components(command, exact)
    drift_reward, _ = velocity_tracking_components(command, drift)
    assert exact_reward.item() == 1.0
    assert drift_reward.item() <= 0.40


def test_linear_and_yaw_components_are_independent_and_bounded():
    command = torch.tensor([[0.2, 0.0, 0.3]])
    response = torch.tensor([[0.2, 0.0, 0.0]])
    linear, yaw = velocity_tracking_components(command, response)
    assert linear.item() == 1.0
    assert 0.0 <= yaw.item() <= 1.0
    assert TRACKING_SIGMA_V == TRACKING_SIGMA_W == 0.10


@pytest.mark.parametrize(
    ("value", "maximum"),
    ((0.0, 1.0), (0.05, 0.80), (0.10, 0.40), (0.20, 0.05)),
)
def test_stand_zero_velocity_tracking_margins(value: float, maximum: float):
    linear = float(bounded_tracking_kernel(torch.tensor(value), STAND_SIGMA_V))
    yaw = float(bounded_tracking_kernel(torch.tensor(value), STAND_SIGMA_W))
    if value == 0.0:
        assert linear == yaw == 1.0
    else:
        assert linear <= maximum
        assert yaw <= maximum


def test_stand_terms_are_positive_at_zero_and_inactive_while_moving():
    terms, active = reward_d_terms(
        torch.tensor([MOVEMENT_MODES["STAND"], MOVEMENT_MODES["FORWARD"]]),
        torch.tensor([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]]),
        torch.tensor([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0]]),
        root_height=torch.tensor([0.75, 0.75]),
        projected_gravity_z=torch.ones(2),
        base_height_error=torch.zeros(2),
        action_rate=torch.zeros(2, 29),
    )
    assert terms["stand_linear_tracking"].tolist() == [1.0, 0.0]
    assert terms["stand_yaw_tracking"].tolist() == [1.0, 0.0]
    assert active["stand_horizontal_speed_penalty"].tolist() == [True, False]
    assert active["stand_yaw_rate_penalty"].tolist() == [True, False]
    assert active["stand_linear_tracking"].tolist() == [True, False]
    assert active["stand_yaw_tracking"].tolist() == [True, False]


def test_stand_episode_return_has_required_strict_safety_ordering():
    exact = stand_episode_return()
    small_drift = min(
        stand_episode_return(horizontal_speed=0.05),
        stand_episode_return(yaw_rate=0.05),
    )
    large_drift = max(
        stand_episode_return(horizontal_speed=0.20),
        stand_episode_return(yaw_rate=0.20),
    )
    near_height_failure = stand_episode_return(
        root_height=HEIGHT_TERMINATION_THRESHOLD + 0.01
    )
    termination = stand_episode_return(
        root_height=HEIGHT_TERMINATION_THRESHOLD,
        terminated=True,
        duration_s=1.0,
    )
    assert exact > small_drift > large_drift > near_height_failure > termination


def test_safe_full_episode_return_exceeds_early_fall_return_after_step_dt():
    safe = stand_episode_return(duration_s=10.0)
    early_fall = stand_episode_return(
        root_height=HEIGHT_TERMINATION_THRESHOLD, terminated=True, duration_s=1.0
    )
    assert safe > early_fall
    assert safe == pytest.approx(20.0)
    assert early_fall == pytest.approx(-922.0 * 0.02)


def test_low_height_barrier_is_dense_monotonic_and_bounded():
    heights = torch.tensor(
        [0.75, LOW_HEIGHT_BARRIER_START, 0.65, 0.60, HEIGHT_TERMINATION_THRESHOLD]
    )
    values = bounded_low_height_barrier(heights)
    assert values[0].item() == values[1].item() == 0.0
    assert torch.all(values[:-1] >= values[1:])
    assert values[-1].item() == -1.0
    assert torch.all((-1.0 <= values) & (values <= 0.0))


def test_reward_source_has_no_inverse_command_or_unbounded_progress():
    source = inspect.getsource(velocity_tracking_components)
    for forbidden in (
        "actual/command",
        "signed_progress",
        "inverse_command",
        "displacement",
    ):
        assert forbidden not in source
