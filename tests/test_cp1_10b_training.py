from falcon_g1.cp1_10b_training import EARLY_COMMANDS, EVALUATION_CASES, LATE_COMMANDS, PilotConfig, command_catalog


def test_resolved_ab_config_is_fixed_and_sequential():
    config = PilotConfig().resolved()
    assert config["candidate_order"] == ["A", "B"]
    assert config["num_envs"] == 512
    assert config["iterations_per_candidate"] == 1000
    assert config["checkpoint_interval"] == 250
    assert config["concurrent_training"] is False
    assert config["external_force_n"] == 0.0
    assert config["push_ready_probability"] == 0.0


def test_movement_first_curriculum_is_single_axis_and_keeps_low_speed():
    assert command_catalog(0) == EARLY_COMMANDS
    assert command_catalog(399) == EARLY_COMMANDS
    assert command_catalog(400) == LATE_COMMANDS
    assert command_catalog(1000) == LATE_COMMANDS
    assert len(EARLY_COMMANDS) == 6
    assert len(EVALUATION_CASES) == 12
    for catalog in (EARLY_COMMANDS, LATE_COMMANDS):
        for _name, command, _mode in catalog:
            assert sum(value != 0.0 for value in command) <= 1
    values = {abs(value) for _, command, _ in LATE_COMMANDS for value in command if value}
    assert 0.1 in values and 0.2 in values
