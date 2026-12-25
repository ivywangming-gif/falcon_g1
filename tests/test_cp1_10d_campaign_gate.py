from scripts.run_cp1_10d_campaign import anchor_checks
from falcon_g1.cp1_10d_curriculum import ANCHOR_CASES


def _row(name: str, root_height_p01: float, terminations: int = 0):
    return {
        "case": name,
        "five_second": {
            "root_height_p01": root_height_p01,
            "termination_event_count": terminations,
            "unique_env_failure_count": terminations,
        },
        "ten_second": None,
    }


def test_short_gate_uses_explicit_paired_baseline_values_and_source():
    baseline = {name: _row(name, 0.70) for name in ANCHOR_CASES}
    census = {"rows": [_row(name, 0.70) for name in ANCHOR_CASES]}

    result = anchor_checks(
        census,
        baseline,
        full=False,
        baseline_source="paired-short-A0.json",
    )

    assert result["status"] == "PASS"
    assert all(
        detail["baseline_source"] == "paired-short-A0.json"
        for detail in result["details"].values()
    )


def test_short_gate_keeps_strict_root_height_regression_stop():
    baseline = {name: _row(name, 0.70) for name in ANCHOR_CASES}
    census_rows = [_row(name, 0.70) for name in ANCHOR_CASES]
    census_rows[0]["five_second"]["root_height_p01"] = 0.699

    result = anchor_checks(
        {"rows": census_rows},
        baseline,
        full=False,
        baseline_source="paired-short-A0.json",
    )

    assert result["status"] == "FAIL"
    assert not result["details"][ANCHOR_CASES[0]][
        "root_height_p01_not_below_A0"
    ]
