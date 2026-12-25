#!/usr/bin/env python3
"""Create the bounded S1S posture-hold comparison and stop the campaign.

This script consumes only completed S1S evidence.  It never loads a simulator,
modifies a checkpoint, or starts a new experiment.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


POSTURES = {
    "P1": "S1S_STANCE_A_Z0p75_SEP0p31",
    "P2": "S1S_STANCE_A_Z0p72_SEP0p36",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    return parser.parse_args()


def read(path: Path):
    return json.loads(path.read_text())


def fmt(value, digits=4):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def main() -> int:
    args = parse_args()
    root = args.run_root.resolve()
    ranking = read(root / "s1s_posture_ranking.json")
    sanity = read(root / "s1s_physics_sanity.json")
    static = ranking["posture_candidates_full"]
    rows = []
    for posture, candidate_id in POSTURES.items():
        evaluation = read(root / "s1s_posture_training" / posture / "evaluation.json")
        candidate = static[candidate_id]
        train = read(root / "s1s_posture_training" / posture / "train_result.json")
        max_elbow = max(evaluation["elbow_angle_mean_deg"], 0.0)
        runtime_palm_mismatch = evaluation["palm_normal_error_mean_deg"] > 150.0
        hard = (
            evaluation["fall_rate"] == 0.0
            and evaluation["unexpected_contact_ratio"] == 0.0
            and max_elbow <= 155.0
            and not runtime_palm_mismatch
        )
        failure_reasons = []
        if evaluation["fall_rate"] != 0.0:
            failure_reasons.append("FALL_IN_3S_NO_CONTACT_EVALUATION")
        if evaluation["unexpected_contact_ratio"] != 0.0:
            failure_reasons.append("BOX_CONTACT_IN_NO_CONTACT_EVALUATION")
        if max_elbow > 155.0:
            failure_reasons.append("ELBOW_STRAIGHT_OVER_155DEG")
        # The atlas called the raw calibration x-axis palmar, whereas the
        # runtime (and CP2C contact convention) uses the x/y-flipped physical
        # frame.  A near-180 degree runtime result at reset is categorical,
        # independent evidence that this candidate is dorsal in deployment.
        if runtime_palm_mismatch:
            failure_reasons.append("RUNTIME_PALM_FRAME_SEMANTICS_MISMATCH")
        # The tie-break sequence is the prescribed one: human-reviewed static
        # naturalness proxy first, then dynamic stability, hands, clearance,
        # and only then the extent to which lower moved from official FALCON.
        score = (
            0 if hard else 1,
            candidate["ergonomic_push_score"],
            evaluation["feet_slip_mean"],
            abs(evaluation["root_pitch_abs_mean_rad"] - abs(candidate["root_pitch_rad"])),
            abs(evaluation["elbow_angle_mean_deg"] - 115.0),
            evaluation["palm_normal_error_mean_deg"],
            evaluation["palm_gap_mean_m"],
            -candidate["wrist_forearm_clearance_m"],
            evaluation["lower_action_official_delta_mean"],
        )
        rows.append({
            "posture": posture,
            "candidate_id": candidate_id,
            "hard_pass": hard,
            "hard_rejection_reasons": ";".join(failure_reasons),
            "rank_key": list(score),
            "static_ergonomic_score": candidate["ergonomic_push_score"],
            "static_elbow_left_deg": candidate["elbow_deg"]["left"],
            "static_elbow_right_deg": candidate["elbow_deg"]["right"],
            "static_wrist_forearm_clearance_m": candidate["wrist_forearm_clearance_m"],
            "static_knee_body_clearance_m": candidate["knee_body_clearance_m"],
            "static_com_margin_m": candidate["com_support_margin_m"],
            "evaluation_duration_s": evaluation["duration_s"],
            "fall_rate": evaluation["fall_rate"],
            "unexpected_contact_ratio": evaluation["unexpected_contact_ratio"],
            "palm_gap_mean_m": evaluation["palm_gap_mean_m"],
            "palm_normal_error_mean_deg": evaluation["palm_normal_error_mean_deg"],
            "elbow_angle_mean_deg": evaluation["elbow_angle_mean_deg"],
            "root_height_mean_m": evaluation["root_height_mean_m"],
            "root_pitch_abs_mean_rad": evaluation["root_pitch_abs_mean_rad"],
            "feet_slip_mean": evaluation["feet_slip_mean"],
            "lower_action_official_delta_mean": evaluation["lower_action_official_delta_mean"],
            "lower_torque_ratio_mean": evaluation["lower_torque_ratio_mean"],
            "upper_torque_ratio_mean": evaluation["upper_torque_ratio_mean"],
            "main_video": evaluation["main_video"],
            "side_video": evaluation["side_video"],
            "checkpoint": evaluation["checkpoint"],
            "train_updates": train["updates"],
            "train_nan": train["NaN"],
        })
    rows.sort(key=lambda row: tuple(row["rank_key"]))
    eligible = [row for row in rows if row["hard_pass"]]
    top1 = eligible[0] if len(eligible) >= 1 else None
    top2 = eligible[1] if len(eligible) >= 2 else None

    output = root / "s1s_posture_training_summary.csv"
    fieldnames = [key for key in rows[0] if key != "rank_key"]
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows([{key: value for key, value in row.items() if key != "rank_key"} for row in rows])

    rejected = []
    for identifier, value in sanity.get("outcomes", {}).items():
        if value.get("reasons", []) and identifier not in POSTURES.values():
            rejected.append((identifier, value.get("reasons", [])))
    for identifier, value in sanity.get("prior_hard_rejections", {}).items():
        rejected.append((identifier, value.get("reasons", [])))
    rejected = list(dict.fromkeys((identifier, tuple(reasons)) for identifier, reasons in rejected))

    lines = [
        "# S1S — Morphology-first ergonomic pre-push posture qualification",
        "",
        "## Scope closure",
        "",
        "This report covers only a no-contact, zero-box-speed 20-update posture-hold smoke. The box remained the real static 5 kg reference object. No pushing, contact curriculum, target-velocity reward, physics change, or subsequent stage was started.",
        "",
        "## Gate evidence",
        "",
        "- Atlas: 18 bounded whole-body targets were solved with fixed stable feet and real G1 joint/collision constraints.",
        "- Direct 1 s no-policy physics: P1 and P2 passed; the two P3-family candidates were hard rejected because they fell under gravity before any contact.",
        "- PPO contract smoke: PASS — independent lower/upper reward tensors, critics, GAE buffers, and gradient routing; terminal transitions do not bootstrap and timeout transitions do bootstrap from captured pre-reset critic state.",
        "- Training: both remaining candidates started independently from recovered official FALCON weights; upper residual head was exactly zero at iteration 0; lower LR was 0.02 × upper LR with a 0.50 official-behavior anchor.",
        "",
        "## 3 s deterministic no-contact evaluation",
        "",
        "|rank|posture|fall|unexpected contact|palm gap (m)|palm angle (deg)|elbow (deg)|feet slip|official-lower action drift|side video|",
        "|-:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for index, row in enumerate(rows, start=1):
        lines.append(
            f"|{index}|{row['posture']} ({row['candidate_id']})|{fmt(row['fall_rate'])}|{fmt(row['unexpected_contact_ratio'])}|{fmt(row['palm_gap_mean_m'])}|{fmt(row['palm_normal_error_mean_deg'], 2)}|{fmt(row['elbow_angle_mean_deg'], 1)}|{fmt(row['feet_slip_mean'])}|{fmt(row['lower_action_official_delta_mean'])}|{Path(row['side_video']).name}|"
        )
    lines += [
        "",
        "## Invalidating implementation evidence",
        "",
        "- The atlas stored the raw calibrated palm-frame x-axis, while the deployment/CP2C physical convention uses the x/y-flipped frame. At the first evaluated frame, both candidates therefore had approximately 179° runtime palm-normal error despite the atlas reporting approximately 0.3°. They are dorsal rather than true-palmar under the runtime contact semantics.",
        "- The direct constant-q gravity hold passed for P1/P2, but policy evaluation applies the recovered official lower output directly as `candidate_q + action`. Its lower action norm was about 4.4 at frame 0 and 6.6 on average, while its learned deviation from official was only about 0.01. That action-coordinate construction drove the robot away from the candidate before posture holding could be learned; it is not evidence that the constant-q morphology itself collapsed under gravity.",
        "- Consequently these 20-update runs are a negative implementation qualification, not a valid comparison from which a natural true-palmar posture can be selected.",
    ]
    lines += ["", "## Hard rejections", ""]
    if rejected:
        lines.extend(f"- `{identifier}`: {', '.join(reasons) or 'direct physics failure'}" for identifier, reasons in rejected)
    else:
        lines.append("- None beyond the retained P1/P2 candidates.")
    lines += [
        "",
        "## Selected postures",
        "",
        "POSTURE_TOP1 = " + (f"{top1['posture']} ({top1['candidate_id']})" if top1 else "NONE — no no-contact dynamic posture passed"),
        "POSTURE_TOP2 = " + (f"{top2['posture']} ({top2['candidate_id']})" if top2 else "NONE — no no-contact dynamic posture passed"),
        "",
        "S1S ends here by protocol. No contact or push experiment follows this report.",
    ]
    (root / "s1s_report.md").write_text("\n".join(lines) + "\n")
    print("POSTURE_TOP1=" + (top1["posture"] if top1 else "NONE"))
    print("POSTURE_TOP2=" + (top2["posture"] if top2 else "NONE"))
    return 0 if len(eligible) >= 2 else 2


if __name__ == "__main__":
    raise SystemExit(main())
