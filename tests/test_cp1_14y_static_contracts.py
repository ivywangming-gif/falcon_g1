from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
import cp1_13r_bootstrap  # noqa: F401,E402

from falcon_g1.cp1_13_precision_reward import precision_reward_terms  # noqa: E402
from falcon_g1.cp1_14_native import build_precision_extra_observation  # noqa: E402
from falcon_g1.cp1_14_signal_trace import SignalTraceRecorder  # noqa: E402
from falcon_g1.cp1_14y_native import CP114YSignalTracePPO, CP114YSignalTraceTask  # noqa: E402


def test_frozen_learning_rates_and_ratio_are_explicit():
    config = (REPO / "configs/cp1_14/native_precision.yaml").read_text()
    assert "legacy_lr: 5.0e-6" in config
    assert "precision_projection_lr: 1.0e-4" in config
    assert "lr: 1.0e-4" in config
    assert 1.0e-4 / 5.0e-6 == 20.0


def test_extra_observation_order_and_signed_wz_are_exact():
    base_linear = torch.tensor([[0.02, -0.03, 0.04]])
    base_angular = torch.tensor([[0.7, -0.8, -0.05]])
    command = torch.tensor([[0.1, 0.0, 0.2]])
    extra = build_precision_extra_observation(base_linear, command, base_angular)
    assert torch.equal(extra, torch.tensor([[0.02, -0.03, 0.04, 0.08, 0.03, 0.25]]))


def test_reward_component_accounting_does_not_modify_reward():
    actual = torch.tensor([[0.02, 0.01, -0.03], [0.0, 0.0, 0.0]])
    command = torch.tensor([[0.1, 0.0, 0.0], [0.0, 0.0, 0.0]])
    integral = torch.zeros_like(actual)
    total, terms, _ = precision_reward_terms(actual, command, integral, dt=0.02, physical_scale=0.1)
    total_before = total.clone()
    terms_before = {name: values.clone() for name, values in terms.items()}
    recorder = SignalTraceRecorder(0.02)
    recorder.observe_rewards(terms, command, actual)
    assert torch.equal(total, total_before)
    assert all(torch.equal(terms[name], values) for name, values in terms_before.items())


def test_trace_classes_are_additive_subclasses():
    assert CP114YSignalTraceTask.__mro__[1].__name__ == "CP114NativePrecisionTask"
    assert CP114YSignalTracePPO.__mro__[1].__name__ == "CP114NativePPO"


def test_trace_artifact_and_lifecycle_contracts_are_present():
    worker = (REPO / "scripts/cp1_14y_trace_worker.py").read_text()
    driver = (REPO / "scripts/cp1_14y_trace_driver.sh").read_text()
    production_driver = (REPO / "scripts/cp1_14_campaign_driver.sh").read_text()
    for token in ("Path(args.run_root).resolve()", "atomic_json", "worker_result.json", "signal_summary.json"):
        assert token in worker
    for token in ("realpath -m", "status.json", "heartbeat.json", "worker.pid", "signal_summary.json"):
        assert token in driver
    assert "cp1_14y" not in production_driver
    assert "trace_only" in worker
    assert "promotion_authorized" in worker
    assert "box_used" in worker and "force_enabled" in worker
