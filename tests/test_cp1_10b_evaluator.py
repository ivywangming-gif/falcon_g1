from falcon_g1.cp1_10b_evaluator import TerminationMetrics


def test_termination_metrics_distinguish_events_unique_envs_and_episodes():
    metrics = TerminationMetrics(num_envs=3, dt=0.02)
    metrics.update([True, False, False], [False, True, False], {0: "height"}, step=5)
    metrics.update([True, False, True], [False, False, False], {0: "tilt", 2: "height"}, step=8)
    result = metrics.summary()
    assert result["termination_event_count"] == 3
    assert result["unique_env_failure_count"] == 2
    assert result["episodes_completed"] == 4
    assert result["time_to_first_termination"] == 0.1
    assert result["termination_reason_histogram"] == {"height": 2, "tilt": 1}

