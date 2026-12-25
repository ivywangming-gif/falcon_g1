import torch

from falcon_g1.cp1_10_training import (
    bounded_velocity_tracking,
    mirror_lower_action,
    mirror_lower_v2_observation,
)


def test_lower_v2_observation_and_action_mirrors_are_involutions():
    observation = torch.linspace(-2.0, 2.0, 578).reshape(1, 578)
    action = torch.linspace(-1.0, 1.0, 15).reshape(1, 15)
    torch.testing.assert_close(
        mirror_lower_v2_observation(mirror_lower_v2_observation(observation)), observation
    )
    torch.testing.assert_close(mirror_lower_action(mirror_lower_action(action)), action)


def test_bounded_tracking_is_invariant_under_left_right_mirror():
    velocity = torch.tensor([[0.2, 0.15, 0.1], [0.1, -0.25, -0.2]])
    command = torch.tensor([[0.3, 0.2, 0.1], [0.2, -0.3, -0.2]])
    original = bounded_velocity_tracking(command, velocity)
    velocity[:, 1] *= -1
    command[:, 1] *= -1
    mirrored = bounded_velocity_tracking(command, velocity)
    torch.testing.assert_close(original[0], mirrored[0])
    torch.testing.assert_close(original[1], mirrored[1])
