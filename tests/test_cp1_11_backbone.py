from falcon_g1.cp1_11_backbone import (
    STAGE_F_CASES, STAGE_S_CASES, build_joint_contract, canonical_case_seed,
    evaluate_stage, select_backbone,
)

def _metric(name, command):
    vx, vy, wz = command
    components = {}
    for key, value in zip(("vx", "vy", "wz"), command):
        components[key] = {"command": value, "mean": value if value else 0.0,
                           "rmse": 0.01, "utilization": 1.0 if value else None,
                           "wrong_sign_fraction": 0.0 if value else None}
    return {"case": name, "steady": {"termination_event_count": 0, "unique_failure_count": 0,
            "nonfinite_count": 0, "torque_saturation_count": 0, "root_height_hard_event_count": 0,
            "command_harness_max_error": 0.0, "horizontal_speed": {"mean": 0.0},
            "abs_yaw_rate": {"mean": 0.0}, "components": components,
            "cross_to_along_rms_ratio": 0.1, "lower_action_delta_max_abs": 0.0,
            "upper_override_clipping_count": 0, "upper_torque_ratio": {"max": 0.2}}}

def _report(mode, cases):
    return {"status": "PASS", "candidate_mode": mode, "architecture_mapping_leak": "NO",
            "sample_count": 0, "cases": [_metric(name, command) for name, command in cases]}

def test_canonical_seed_is_name_based():
    assert canonical_case_seed(11, "stand") == canonical_case_seed(11, "stand")
    assert canonical_case_seed(11, "stand") != canonical_case_seed(11, "yaw_pos_0.1")

def test_case_counts_are_preregistered():
    assert len(STAGE_S_CASES) == 11
    assert len(STAGE_F_CASES) == 23

def test_joint_contract_is_name_based_and_complete():
    names = ["leg", "arm"]
    contract = build_joint_contract(policy_observation_dimension=7, policy_action_dimension=2,
        robot_joint_names=names, action_joint_names=names, lower_joint_names=["leg"], upper_joint_names=["arm"],
        default_joint_positions={"leg": 0.0, "arm": 0.0}, neutral_upper_target={"arm": 0.0},
        push_ready_upper_target={"arm": 0.2}, joint_limits={"leg": [-1, 1], "arm": [-1, 1]},
        action_scale={"leg": 0.5, "arm": 0.5}, action_offset={"leg": 0, "arm": 0},
        push_ready_source={"path": "verified.json", "qualification": "PRECONTACT_REFERENCE_ONLY"})
    assert contract["status"] == "PASS"
    assert contract["lower_action_indices"] == [0]
    assert contract["upper_action_indices"] == [1]
    assert len(contract["mapping_sha256"]) == 64

def test_stage_gates_and_selection():
    reports = {mode: _report(mode, STAGE_S_CASES) for mode in ("native", "neutral_upper", "push_ready_upper")}
    s = {mode: evaluate_stage(report, "S") for mode, report in reports.items()}
    assert all(gate["status"] == "PASS" for gate in s.values())
    f_reports = {mode: _report(mode, STAGE_F_CASES) for mode in reports}
    f = {mode: evaluate_stage(report, "F") for mode, report in f_reports.items()}
    decision = select_backbone(s, f, f_reports, "UNAVAILABLE_NO_VERIFIED_CHECKPOINT")
    assert decision["selection"] == "SELECT_ISAACLAB_PUSH_READY_BACKBONE"
