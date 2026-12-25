import numpy as np

from falcon_g1.cp1_10e_audit import (
    per_env_metrics,
    root_height_equivalence,
    stand_equivalence_margin,
)


def test_root_height_equivalence_allows_five_mm_but_keeps_safety_floor():
    result = root_height_equivalence(0.70, 0.696, evaluator_repeat_noise=0.001)

    assert result["delta_h_practical"] == 0.005
    assert result["candidate_floor_from_safety_margin"] == 0.6625
    assert result["preservation_pass"]
    assert not root_height_equivalence(0.70, 0.694, 0.001)["preservation_pass"]


def test_root_height_gate_rejects_evaluator_noise_above_practical_margin():
    result = root_height_equivalence(0.56, 0.56, evaluator_repeat_noise=0.003)

    assert result["delta_h_practical"] == 0.0025000000000000022
    assert not result["evaluator_valid"]
    assert not result["preservation_pass"]


def test_stand_equivalence_margin_is_two_percent_and_detects_excess_noise():
    assert stand_equivalence_margin(0.0)["equivalence_margin"] == 0.02
    assert stand_equivalence_margin(0.02)["evaluator_valid"]
    assert not stand_equivalence_margin(0.021)["evaluator_valid"]


def test_per_env_metrics_are_axis_correct_and_use_control_terminations():
    telemetry = {
        "body_velocity": np.array(
            [
                [[0.2, 0.0, 0.1], [0.0, 0.1, -0.1]],
                [[0.2, 0.0, 0.1], [0.0, 0.1, -0.1]],
            ]
        ),
        "root_height": np.array([[0.7, 0.6], [0.8, 0.5]]),
        "torque_saturation": np.zeros((2, 2, 29), dtype=bool),
        "action_clip": np.zeros((2, 2, 29), dtype=bool),
    }
    audit = {
        "terminated": np.array([[False, True], [False, False]], dtype=bool)
    }

    result = per_env_metrics(
        telemetry,
        audit,
        (0.2, 0.0, 0.0),
        physics_dt=0.5,
        control_dt=0.02,
    )

    assert result["termination_event_count"] == [0, 1]
    assert result["unique_env_failure_count"] == [0, 1]
    assert result["time_to_first_termination_s"] == [None, 0.02]
    assert result["along_axis_rmse"] == [0.0, 0.2]
