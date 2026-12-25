from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src")]

from falcon_g1.cp1_14_signal_trace import (  # noqa: E402
    SignalTraceRecorder,
    component_gradient_telemetry,
    command_case_ids,
)


def test_component_gradient_probe_does_not_pollute_param_grad():
    torch.manual_seed(4)
    model = torch.nn.Linear(3, 2)
    x = torch.randn(7, 3)
    y = model(x).square().mean()
    params = list(model.parameters())
    rows = component_gradient_telemetry(
        {"ppo_actor": y, "teacher_mse": 0.25 * y, "l2sp": 0.1 * y, "entropy": y * 0.0, "total_actor": 1.35 * y},
        params,
        params,
        [],
        y,
        params,
    )
    assert rows["param_grad_unchanged_by_instrumentation"] is True
    assert rows["total_actor_grad_norm"] > 0.0
    assert rows["critic_grad_finite"] is True


def test_instrumentation_on_off_parameter_update_is_identical():
    torch.manual_seed(12)
    left = torch.nn.Linear(3, 2)
    right = torch.nn.Linear(3, 2)
    right.load_state_dict(left.state_dict())
    x = torch.randn(11, 3)
    loss_left = left(x).square().mean()
    loss_right = right(x).square().mean()
    rows = component_gradient_telemetry(
        {"ppo_actor": loss_left, "teacher_mse": 0.0 * loss_left, "l2sp": 0.0 * loss_left, "entropy": 0.0 * loss_left, "total_actor": loss_left},
        list(left.parameters()),
        list(left.parameters()),
        [],
        loss_left,
        list(left.parameters()),
    )
    assert rows["param_grad_unchanged_by_instrumentation"] is True
    optimizer_left = torch.optim.SGD(left.parameters(), lr=0.01)
    optimizer_right = torch.optim.SGD(right.parameters(), lr=0.01)
    optimizer_left.zero_grad(); loss_left.backward(); optimizer_left.step()
    optimizer_right.zero_grad(); loss_right.backward(); optimizer_right.step()
    for left_value, right_value in zip(left.parameters(), right.parameters()):
        assert torch.allclose(left_value, right_value, atol=1e-7, rtol=1e-7)


def test_command_case_ids_and_extra_contract():
    recorder = SignalTraceRecorder(control_dt=0.02)
    commands = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]])
    assert command_case_ids(commands).tolist() == [0, 1, 2]
    recorder.observe_resample(commands)
    actual = torch.tensor([[0.0, 0.0, 0.0], [0.02, 0.0, 0.01], [-0.02, 0.0, -0.01]])
    extra = torch.cat((torch.zeros(3, 575), actual, commands - actual), dim=-1)
    recorder.observe_rollout(
        extra,
        commands,
        commands,
        commands,
        commands,
        torch.tensor([0.0, 1.0, 1.0]),
        torch.tensor([0.0, 1.0, 1.0]),
        torch.tensor([50.0, 50.0, 50.0]),
        torch.ones(3, dtype=torch.bool),
    )
    recorder.observe_rewards({"tracking": torch.ones(3)}, commands, actual)
    summary = recorder.summary()
    assert summary["student_reads_575_581"] is True
    assert summary["extra_not_all_zero"] is True
    assert summary["command_route_pass"] is True
    assert summary["reward_components"]


def test_trace_driver_does_not_auto_load_trace_checkpoint():
    source = (REPO / "scripts/cp1_14y_trace_driver.sh").read_text()
    assert "formal_training_started" in source
    assert "next_training_authorized" in source
    assert "model_102.pt" in source
    assert "overnight" not in source.lower()


def test_trace_worker_has_frozen_parent_and_no_box_force_contract():
    source = (REPO / "scripts/cp1_14y_trace_worker.py").read_text()
    assert "model_100.pt" in source
    assert "PARENT_SHA" in source
    assert "cp1_14y_native.CP114YSignalTraceTask" in source
    assert "cp1_14y_native.CP114YSignalTracePPO" in source
    assert '"box_used": False' in source
    assert '"force_enabled": False' in source
