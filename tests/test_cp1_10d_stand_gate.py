from scripts.run_cp1_10d_campaign import stand_safety_gate


def _census(vx: float, vy: float, wz: float):
    return {
        "rows": [
            {
                "case": "stand",
                "five_second": {
                    "mean_body_vx": vx,
                    "mean_body_vy": vy,
                    "mean_body_wz": wz,
                },
                "ten_second": None,
            }
        ]
    }


def test_r0_short_gate_enforces_stand_speed_and_yaw_limits():
    passed = stand_safety_gate(_census(0.04, 0.03, 0.079), "R0")
    failed = stand_safety_gate(_census(0.04, 0.03, 0.081), "R0")

    assert passed["status"] == "PASS"
    assert passed["limit"] == 0.08
    assert failed["status"] == "FAIL"
    assert not failed["checks"]["stand_yaw_rate_within_limit"]


def test_later_short_gates_use_final_stand_limit():
    assert stand_safety_gate(_census(0.03, 0.04, 0.05), "R1")["status"] == "PASS"
    assert stand_safety_gate(_census(0.03, 0.041, 0.05), "R1")["status"] == "FAIL"
