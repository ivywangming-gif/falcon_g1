import numpy as np
import torch

from falcon_g1.cp1_10_training import (
    ActorBranch,
    bounded_velocity_tracking,
    classify_command_response,
    movement_case_statistics,
    warmstart_extended_lower,
)


def test_bounded_tracking_and_diagnostic_classification_cover_responses():
    command = torch.tensor([[0.3, 0.0, 0.0]] * 3)
    velocity = torch.tensor(
        [[0.0, 0.0, 0.0], [-0.1, 0.0, 0.0], [0.3, 0.0, 0.0]]
    )
    linear, yaw = bounded_velocity_tracking(command, velocity)
    assert torch.all((0.0 <= linear) & (linear <= 1.0))
    assert torch.all((0.0 <= yaw) & (yaw <= 1.0))
    assert float(linear[2]) > float(linear[0]) > float(linear[1])
    assert classify_command_response(0.3, 0.0) == "STALL"
    assert classify_command_response(0.3, -0.1) == "WRONG_DIRECTION"
    assert classify_command_response(0.3, 0.3) == "RESPONSIVE"


def test_movement_statistics_report_signed_utilization_and_displacement():
    steps, envs, dt = 101, 3, 0.1
    body = np.zeros((steps, envs, 3))
    body[..., 0] = 0.3
    position = np.zeros((steps, envs, 3))
    position[..., 0] = np.arange(steps)[:, None] * dt * 0.3
    yaw = np.zeros((steps, envs))
    result = movement_case_statistics(body, (0.3, 0.0, 0.0), position, yaw, dt)
    assert result["linear_classification"] == "RESPONSIVE"
    assert abs(result["command_utilization_linear"] - 1.0) < 1.0e-12
    assert abs(result["along_track_displacement"] - 3.0) < 1.0e-12
    assert abs(result["desired_along_displacement"] - 3.0) < 1.0e-12


def test_warmstart_extended_lower_is_output_equivalent_with_arbitrary_new_inputs():
    torch.manual_seed(10)
    old = ActorBranch(15)
    new = warmstart_extended_lower(old)
    observation = torch.randn(17, 575)
    base_velocity = torch.randn(17, 3) * 100.0
    difference = (old(observation) - new(torch.cat((observation, base_velocity), dim=-1))).abs().max()
    assert float(difference) <= 1.0e-6
    first_weight = next(layer.weight for layer in new.layers if isinstance(layer, torch.nn.Linear))
    assert torch.count_nonzero(first_weight[:, 575:]).item() == 0
