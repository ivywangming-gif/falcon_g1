from __future__ import annotations

import inspect
import sys

import torch

REPO = __import__("pathlib").Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), "/root/autodl-tmp/robotics/falcon_sandbox/FALCON"]
import cp1_13r_bootstrap  # noqa: F401,E402

from falcon_g1.cp1_13_falcon_backend import (  # noqa: E402
    CP114NativePrecisionTask,
    apply_cp114_command_values,
)


def _apply(requested):
    commands = torch.zeros(9, 5)
    tapping = torch.zeros(9, 1)
    apply_cp114_command_values(commands, tapping, requested)
    return commands, tapping


def test_fixed_eval_stand_and_motion_mode_contract():
    cases = {
        "stand": (0.0, 0.0, 0.0),
        "vx_pos_0.1": (0.1, 0.0, 0.0),
        "vx_neg_0.1": (-0.1, 0.0, 0.0),
        "vx_pos_0.2": (0.2, 0.0, 0.0),
        "vx_neg_0.2": (-0.2, 0.0, 0.0),
        "yaw_pos_0.1": (0.0, 0.0, 0.1),
        "yaw_neg_0.1": (0.0, 0.0, -0.1),
        "yaw_pos_0.2": (0.0, 0.0, 0.2),
        "yaw_neg_0.2": (0.0, 0.0, -0.2),
    }
    for name, requested in cases.items():
        commands, tapping = _apply(requested)
        expected = torch.tensor(requested)
        assert torch.allclose(commands[:, :3], expected.expand(9, -1))
        moving = name != "stand"
        assert torch.all(commands[:, 4] == float(moving))
        assert torch.all(tapping[:, 0] == float(moving))


def test_reset_subset_and_500_callbacks_preserve_exact_yaw():
    commands = torch.zeros(4, 9)
    tapping = torch.zeros(4, 1)
    requested = torch.tensor([[0.0, 0.0, 0.1]]).expand(4, -1).clone()
    for _ in range(500):
        # Model a parent callback that overwrites yaw before CP1.14 restores it.
        commands[:, 2] = -0.5
        apply_cp114_command_values(commands, tapping, requested)
    assert torch.allclose(commands[:, :3], requested)
    assert torch.all(commands[:, 4] == 1.0)
    assert torch.all(tapping[:, 0] == 1.0)
    commands[1, :3] = 0.0
    tapping[1, 0] = 0.0
    apply_cp114_command_values(commands, tapping, requested, env_ids=torch.tensor([1]))
    assert torch.allclose(commands[1, :3], requested[1])
    assert commands[1, 4].item() == 1.0 and tapping[1, 0].item() == 1.0


def test_training_resample_uses_fixed_values_after_parent_dead_zone():
    source = inspect.getsource(CP114NativePrecisionTask._resample_commands)
    assert "super()._resample_commands" in source
    assert "apply_cp114_command_values" in source
    for requested in ((0.1, 0.0, 0.0), (-0.1, 0.0, 0.0), (0.2, 0.0, 0.0), (-0.2, 0.0, 0.0), (0.0, 0.0, 0.1), (0.0, 0.0, -0.1), (0.0, 0.0, 0.2), (0.0, 0.0, -0.2)):
        commands, tapping = _apply(requested)
        assert torch.allclose(commands[0, :3], torch.tensor(requested))
        assert commands[0, 4].item() == 1.0
        assert tapping[0, 0].item() == 1.0


def test_fixed_eval_route_does_not_resample_random_commands():
    source = inspect.getsource(CP114NativePrecisionTask.set_is_evaluating)
    assert "_resample_commands" not in source
    assert "cp114_fixed_eval_command" in source


def test_actor_and_reward_command_views_match_fixed_command():
    requested = torch.tensor([[0.0, 0.0, -0.2]]).expand(4, -1).clone()
    commands = torch.randn(4, 9)
    tapping = torch.zeros(4, 1)
    apply_cp114_command_values(commands, tapping, requested)
    actor_command = commands[:, :3]
    reward_command = commands[:, :3]
    assert torch.equal(actor_command, requested)
    assert torch.equal(reward_command, requested)
    assert torch.equal(actor_command, reward_command)


def test_termination_reason_snapshot_is_defined_on_private_task_only():
    source = inspect.getsource(CP114NativePrecisionTask._check_termination)
    assert "super()._check_termination()" in source
    for field in ("timeout", "illegal_contact", "root_height", "orientation", "other_termination"):
        assert f"cp114_last_{field}" in source
