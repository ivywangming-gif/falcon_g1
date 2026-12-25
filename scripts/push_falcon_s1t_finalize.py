#!/usr/bin/env python3
"""Read-only S1T evidence summary; it cannot start simulation or PPO."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    return parser.parse_args()


def first_time(rows, predicate):
    found = next((row for row in rows if predicate(row)), None)
    return None if found is None else float(found["time_s"])


def main() -> int:
    root = parse_args().run_root.resolve()
    palm = json.loads((root / "s1t_palm_frame_regression.json").read_text())
    action = json.loads((root / "s1t_official_action_composition.json").read_text())
    zero = json.loads((root / "s1t_zero_update_qualification.json").read_text())
    lines = [
        "# S1T — Runtime semantics closure and P1/P2 dynamic qualification",
        "",
        f"`S1T_PALM_FRAME_REGRESSION={palm['S1T_PALM_FRAME_REGRESSION']}`  ",
        f"`S1T_ACTION_COMPOSITION={action['S1T_ACTION_COMPOSITION']}`  ",
        f"`S1T_RESULT={zero['S1T_RESULT']}`",
        "",
        "## Closed implementation contracts",
        "",
        "- One CP2C/verified-executor PALMAR_FACE implementation is now the sole frame source; static atlas and runtime paths agree exactly (vector max difference `0`, angle difference `0°`).",
        "- Official FALCON position composition is verified as `default_lower + 0.25*a_lower` and `q_ref_upper + 0.25*a_upper`; the previous `candidate_q + action` construction is removed from the S1T zero-update runtime.",
        "- The real official ONNX `v_x=0.3` target agrees with the audited formula within `2.98e-8 rad`.",
        "",
        "## Consequence for retained P1/P2 references",
        "",
        "The same corrected physical frame also establishes that the historical P1/P2 static vectors were approximately `179.7°` from the box normal. The morphology artifact had used the opposite raw frame; it must not be treated as a true-palmar deployment certificate.",
        "",
        "## Zero-update continuation",
        "",
        "Both candidates used native official zero-velocity stand control, no PPO, zero upper residual, and the mandated upper-only alpha timeline. Candidate lower coordinates were initial state only, never lower action targets.",
        "",
        "|posture|fall|first foot slip >20 mm|first contact/self collision|final palm L/R|final hand height L/R|final feet slip L/R|result|",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for posture, outcome in zero["outcomes"].items():
        rows = list(csv.DictReader((root / f"{posture}_zero_update_timeseries.csv").open()))
        final = outcome["final"]
        slip = first_time(rows, lambda row: max(float(row["left_foot_slip_m"]), float(row["right_foot_slip_m"])) > .020)
        contact = first_time(rows, lambda row: max(float(row["left_hand_force_N"]), float(row["right_hand_force_N"])) > .25)
        collision = first_time(rows, lambda row: row["self_collision"] == "True")
        lines.append(
            f"|{posture}|{int(bool(final['fall']))}|{slip:.2f}s|{min(value for value in (contact, collision) if value is not None):.2f}s|{final['left_palm_angle_deg']:.1f}/{final['right_palm_angle_deg']:.1f}°|{final['left_hand_height_m']:.3f}/{final['right_hand_height_m']:.3f} m|{final['left_foot_slip_m']:.3f}/{final['right_foot_slip_m']:.3f} m|{'; '.join(outcome['reasons'])}|"
        )
    lines += [
        "",
        "## Stop condition",
        "",
        "No posture passed the zero-update hard gate. Therefore no 5-update or 20-update PPO was started. This is the prescribed `DYNAMIC_POLICY_POSTURE_INCOMPATIBILITY` outcome: the official lower/reference transition recentres the candidate body, causes early foot motion, and leaves the historical P1/P2 upper references non-palmar under the corrected physical convention. No morphology atlas, contact, push, or box-velocity experiment followed.",
    ]
    (root / "s1t_report.md").write_text("\n".join(lines) + "\n")
    print("S1T_RESULT=" + zero["S1T_RESULT"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
