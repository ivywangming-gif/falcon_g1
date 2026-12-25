from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), "/root/autodl-tmp/robotics/falcon_sandbox/FALCON"]

from cp1_14zg_case_eval import validate_evaluation_window
from cp1_14x_metrics import compute_per_env_metrics


def test_equal_duration_and_steady_start_fails_before_simulation_contract():
    with pytest.raises(ValueError, match="INVALID_EVALUATION_WINDOW"):
        validate_evaluation_window(1.0, 1.0, 0.02)


def test_two_second_lifecycle_window_has_fifty_steady_steps():
    assert validate_evaluation_window(2.0, 1.0, 0.02) == {
        "total_steps": 100,
        "steady_start_step": 50,
        "steady_steps": 50,
    }


def test_canonical_ten_second_window_has_four_hundred_fifty_steady_steps():
    assert validate_evaluation_window(10.0, 1.0, 0.02)["steady_steps"] == 450


def test_metrics_reject_empty_steady_array():
    actual = np.zeros((50, 1, 3), dtype=np.float64)
    command = np.zeros_like(actual)
    with pytest.raises(ValueError, match="steady interval is empty"):
        compute_per_env_metrics(
            actual,
            command,
            control_dt=0.02,
            steady_start_s=1.0,
            requested_command=(0.0, 0.0, 0.0),
        )
