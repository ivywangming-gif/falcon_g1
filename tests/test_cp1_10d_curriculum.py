from falcon_g1.cp1_10d_curriculum import (
    ANCHOR_CASES,
    ARC_CASES,
    STAGES,
    enabled_case_names,
    sampling_cases,
    stand_probability,
)


def test_r0_is_half_stand_and_only_audited_anchors_otherwise():
    names = [case[0] for case in sampling_cases("R0")]
    assert stand_probability("R0") == 0.50
    assert set(names) == {"stand", *ANCHOR_CASES}


def test_later_stages_keep_at_least_quarter_stand_and_grow_sequentially():
    for stage in STAGES[1:]:
        assert stand_probability(stage) >= 0.25
    for previous, current in zip(STAGES, STAGES[1:]):
        assert set(enabled_case_names(previous)) < set(enabled_case_names(current))


def test_r1_single_axis_r2_lateral_r3_only_paired_arcs():
    r1 = set(enabled_case_names("R1"))
    r2 = set(enabled_case_names("R2"))
    r3 = set(enabled_case_names("R3"))
    assert all(name.startswith(("vx_", "yaw_")) or name in ANCHOR_CASES or name == "stand" for name in r1)
    expected_vy = {
        f"vy_{sign}_{speed:.1f}"
        for speed in (0.1, 0.2, 0.3, 0.4, 0.5)
        for sign in ("pos", "neg")
    }
    assert r2 - r1 == expected_vy - set(ANCHOR_CASES)
    assert r3 - r2 == set(ARC_CASES) - set(ANCHOR_CASES)
    assert len(ARC_CASES) == 10
