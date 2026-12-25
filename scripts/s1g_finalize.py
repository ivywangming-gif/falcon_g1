#!/usr/bin/env python3
"""Finalize the no-training S1G legal-hand-only baseline audit."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path


OUT = Path("/root/autodl-tmp/robotics/runs/s1g_legal_hand_only_20260813_1330")
STATIC = Path("/root/autodl-tmp/robotics/runs/s1g_legal_hand_only_candidates_20260813_1530")
Q1 = Path("/root/autodl-tmp/robotics/runs/cp2b_front_palm_orientation_forensic_20260807_062243/rank1_q_14d.json")
CASES = {
    0.03: (Path("/root/autodl-tmp/robotics/runs/s1g_candidate_dx_0p03_20260813_1600"), Path("/root/autodl-tmp/robotics/videos/s1g_legal_hand_only_20260813_1600")),
    0.06: (Path("/root/autodl-tmp/robotics/runs/s1g_candidate_dx_0p06_20260813_131000"), Path("/root/autodl-tmp/robotics/videos/s1g_legal_hand_only_0p06_131000")),
    0.09: (Path("/root/autodl-tmp/robotics/runs/s1g_candidate_dx_0p09_20260813_131000"), Path("/root/autodl-tmp/robotics/videos/s1g_legal_hand_only_0p09_131000")),
    0.12: (Path("/root/autodl-tmp/robotics/runs/s1g_candidate_dx_0p12_20260813_131000"), Path("/root/autodl-tmp/robotics/videos/s1g_legal_hand_only_0p12_131000")),
    0.15: (Path("/root/autodl-tmp/robotics/runs/s1g_candidate_dx_0p15_20260813_131000"), Path("/root/autodl-tmp/robotics/videos/s1g_legal_hand_only_0p15_131000")),
}
D10_RUN = Path("/root/autodl-tmp/robotics/runs/s1g_D_LEGAL_10S_20260813_1330")
D10_VIDEO = Path("/root/autodl-tmp/robotics/videos/s1g_D_LEGAL_10S_20260813_1330")


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def peak_forbidden(run):
    payload = read_json(run / "D4_exact_replay_link_force_events.json")
    peaks = {}
    first = {}
    for event in payload["events"]:
        for item in event["links"]:
            name = item["link_name"]
            force = float(item["force_norm_n"])
            peaks[name] = max(peaks.get(name, 0.0), force)
            if force > 5.0 and name not in first:
                first[name] = float(event["time_s"])
    return peaks, first


def dynamic_metrics(run, duration):
    csv_path = next(run.glob("*_telemetry.csv"))
    with csv_path.open() as stream:
        rows = list(csv.DictReader(stream))
    peaks, first = peak_forbidden(run)
    def vals(key):
        return [float(row[key]) for row in rows if row.get(key) not in ("", "None", "nan")]
    def mean(key, tail=None):
        value = vals(key)
        return sum(value[-tail:] if tail else value) / len(value[-tail:] if tail else value)
    illegal = vals("illegal_box_contact_force")
    left = vals("left_box_contact_force")
    right = vals("right_box_contact_force")
    box_x = vals("box_x")
    return {
        "telemetry_csv": str(csv_path),
        "duration_s": float(rows[-1]["time_s"]),
        "steps": len(rows),
        "box_dx_m": box_x[-1] - box_x[0],
        "box_vx_mean_mps": mean("box_vx_B"),
        "box_vx_tail_mean_mps": mean("box_vx_B", min(200, len(rows))),
        "base_vx_mean_mps": mean("base_vx_b"),
        "base_vx_tail_mean_mps": mean("base_vx_b", min(200, len(rows))),
        "box_vy_mean_mps": mean("box_vy_B"),
        "box_wz_mean_rps": mean("box_wz_B"),
        "left_hand_contact_duty_gt_0p25": sum(x > .25 for x in left) / len(left),
        "right_hand_contact_duty_gt_0p25": sum(x > .25 for x in right) / len(right),
        "left_hand_force_peak_N": max(left),
        "right_hand_force_peak_N": max(right),
        "forbidden_force_peak_N": max(illegal),
        "forbidden_rows_gt_5N": sum(x > 5.0 for x in illegal),
        "fall": any(row["fall"] == "True" for row in rows),
        "root_height_min_m": min(vals("root_height")),
        "roll_abs_max_rad": max(abs(x) for x in vals("roll")),
        "pitch_abs_max_rad": max(abs(x) for x in vals("pitch")),
        "forbidden_link_peaks_N": peaks,
        "first_forbidden_link_gt_5N_s": first,
        "four_second_hard_pass": bool(
            duration <= 4.01 and not any(row["fall"] == "True" for row in rows)
            and max(illegal) <= 5.0 and box_x[-1] > box_x[0]
            and max(left) > .25 and max(right) > .25
        ),
        "ten_second_hard_pass": bool(
            duration > 9.9 and not any(row["fall"] == "True" for row in rows)
            and max(illegal) <= 5.0 and box_x[-1] > box_x[0]
            and (mean("box_vx_B", min(200, len(rows))) > 0.0 or max(left[-200:] + right[-200:]) > .25)
        ),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ts = OUT / "s1g_timeseries"
    ts.mkdir(exist_ok=True)
    static = read_json(STATIC / "s1g_static_candidates.json")
    q1 = read_json(Q1)["q_14d"]
    rows = []
    candidate_payloads = {}
    for delta, (run, video) in CASES.items():
        tag = f"{delta:.2f}".replace(".", "p")
        candidate = read_json(STATIC / f"S1G_dx_{tag}m.json")
        metrics = dynamic_metrics(run, 4.0)
        candidate_payloads[str(delta)] = {"static": candidate, "dynamic": metrics}
        shutil.copy2(metrics["telemetry_csv"], ts / f"S1G_dx_{tag}m_telemetry.csv")
        shutil.copy2(run / "D4_exact_replay_link_force_events.json", ts / f"S1G_dx_{tag}m_link_force_events.json")
        rows.append({
            "delta_x_extra_m": delta,
            "candidate_id": candidate["candidate_id"],
            "static_pass": candidate["static_metrics"]["pass"],
            "static_self_collision_pass": candidate["static_metrics"]["self_collision_pass"],
            "static_min_forbidden_clearance_m": candidate["static_metrics"]["min_forbidden_clearance_m"],
            "q_delta_l2_from_q1": candidate["static_metrics"]["q_delta_l2_from_q1"],
            "four_second_hard_pass": metrics["four_second_hard_pass"],
            "forbidden_force_peak_N": metrics["forbidden_force_peak_N"],
            "forbidden_rows_gt_5N": metrics["forbidden_rows_gt_5N"],
            "forbidden_link_peaks_N": json.dumps(metrics["forbidden_link_peaks_N"], sort_keys=True),
            "box_dx_m": metrics["box_dx_m"],
            "box_vx_mean_mps": metrics["box_vx_mean_mps"],
            "left_hand_contact_duty": metrics["left_hand_contact_duty_gt_0p25"],
            "right_hand_contact_duty": metrics["right_hand_contact_duty_gt_0p25"],
            "fall": metrics["fall"],
            "main_video": str(video / f"S1G_dx_{tag}m.mp4"),
            "side_video": str(video / f"S1G_dx_{tag}m_side.mp4"),
        })
    with (OUT / "s1g_hybrid_agent_eval.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    d10 = dynamic_metrics(D10_RUN, 10.0)
    shutil.copy2(D10_RUN / "D_LEGAL_10S_telemetry.csv", ts / "D_LEGAL_10S_telemetry.csv")
    shutil.copy2(D10_RUN / "D4_exact_replay_link_force_events.json", ts / "D_LEGAL_10S_link_force_events.json")
    classification = {
        "S1G_CLASSIFICATION": "LEGAL_D4_BASELINE_FOUND_D10_FAIL",
        "PPO_STARTED": False,
        "physics_changed": False,
        "target_changed": False,
        "lower_changed": False,
        "box_geometry_changed": False,
        "historical_q_seed": str(Q1),
        "candidate_count": len(rows),
        "four_second_legal_candidate": "S1G_dx_0p15m",
        "ten_second_hard_pass": d10["ten_second_hard_pass"],
        "d10_failure_reasons": [
            "forbidden robot-box force exceeded 5 N after the initial legal interval",
            "left_knee/left_hip contacts appeared in 10 s rollout",
            "tail box vx was approximately zero and robot moved away from box",
        ],
        "candidate_eval_csv": str(OUT / "s1g_hybrid_agent_eval.csv"),
        "d10_metrics": d10,
    }
    write_json(OUT / "s1g_classification.json", classification)
    write_json(OUT / "s1g_candidate_payloads.json", candidate_payloads)
    write_json(OUT / "s1g_video_manifest.json", {
        "candidate_side_quicklooks": [row["side_video"] for row in rows],
        "candidate_main_videos": [row["main_video"] for row in rows],
        "selected_four_second_main": str(CASES[.15][1] / "S1G_dx_0p15m.mp4"),
        "selected_four_second_side": str(CASES[.15][1] / "S1G_dx_0p15m_side.mp4"),
        "d_legal_10s_main": str(D10_VIDEO / "D_LEGAL_10S.mp4"),
        "d_legal_10s_side": str(D10_VIDEO / "D_LEGAL_10S_side.mp4"),
    })
    report = f'''# S1G — Legal Hand-Only D Baseline Before Any PPO

## Classification

`S1G_CLASSIFICATION=LEGAL_D4_BASELINE_FOUND_D10_FAIL`

No PPO was started. Official recovered FALCON lower, command `(0.3, 0, 0)`, Q1 historical upper seed, root/feet/lower, action/PD mapping, timestep, and 5 kg box physics were held fixed. The only tested scene change was the protocol-bounded `delta_x_extra` plus upper-only local hand reach repair.

## Candidate result

The 4-second candidates at 0.03, 0.06, 0.09 and 0.12 m all retained forbidden knee/wrist contact. The one allowed extension at 0.15 m passed the 4-second physical gate: no fall, no forbidden force above 5 N, bilateral hand contact occurred, and box net displacement was positive.

The selected 0.15 m side quick-look shows both hands near the rear face, natural elbows, and visible knee/foot clearance. It is a valid 4-second legal D baseline, but it is not yet a 10-second baseline.

## D_LEGAL_10S gate

The 10-second rollout stayed upright, but failed the hard gate. Forbidden force peaked at `{d10['forbidden_force_peak_N']:.2f} N`; the largest links were `left_knee_link` and `left_hip_roll_link`. The first >5 N forbidden contacts occurred at approximately `{d10['first_forbidden_link_gt_5N_s']}`. Box net displacement was `{d10['box_dx_m']:.4f} m`, but the final 5-second box velocity was `{d10['box_vx_tail_mean_mps']:.5f} m/s` and the robot moved away from the box. Therefore no residual-policy contract is frozen.

## Artifacts

- Candidate table: `{OUT / 's1g_hybrid_agent_eval.csv'}`
- Classification: `{OUT / 's1g_classification.json'}`
- Full candidate payloads: `{OUT / 's1g_candidate_payloads.json'}`
- Time series and per-link force events: `{OUT / 's1g_timeseries'}`
- 4-second selected main: `{CASES[.15][1] / 'S1G_dx_0p15m.mp4'}`
- 4-second selected side: `{CASES[.15][1] / 'S1G_dx_0p15m_side.mp4'}`
- 10-second main: `{D10_VIDEO / 'D_LEGAL_10S.mp4'}`
- 10-second side: `{D10_VIDEO / 'D_LEGAL_10S_side.mp4'}`

`s1_upper_residual_policy_contract.json` was intentionally not generated because the D10 hard gate failed.
'''
    (OUT / "s1g_report.md").write_text(report)
    print(OUT)


if __name__ == "__main__":
    main()
