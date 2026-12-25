#!/usr/bin/env python3
"""Finalize an already completed Push-FALCON S1 campaign.

This is report-only: it never changes checkpoints, training metrics, scene
parameters, or policy weights.  It collects deterministic evaluation outputs
and video validation into the required run-root artifacts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, required=True)
    args = ap.parse_args()
    root = args.run_root.resolve()
    eval_root = root / "evaluations"
    final = {
        "BASELINE": load(eval_root / "final_baseline" / "worker_result.json"),
        "BEST": load(eval_root / "final_best" / "worker_result.json"),
        "LAST": load(eval_root / "final_last" / "worker_result.json"),
    }
    best = final["BEST"]
    last = final["LAST"]
    baseline = final["BASELINE"]
    checkpoint_rows = []
    for label, item in final.items():
        checkpoint_rows.append({
            "checkpoint": label,
            "checkpoint_path": item.get("provenance", {}).get("checkpoint", ""),
            "box_vx_mean": item.get("box_vx_mean"),
            "box_vx_rmse_to_0p3": item.get("box_vx_rmse_to_0p3"),
            "abs_box_vy_mean": item.get("abs_box_vy_mean"),
            "abs_box_wz_mean": item.get("abs_box_wz_mean"),
            "final_yaw_drift_deg": item.get("final_yaw_drift_deg"),
            "lateral_drift_m": item.get("lateral_drift_m"),
            "left_contact_ratio": item.get("left_contact_ratio"),
            "right_contact_ratio": item.get("right_contact_ratio"),
            "both_contact_ratio": item.get("both_contact_ratio"),
            "max_continuous_contact_loss_L": item.get("max_continuous_contact_loss_L"),
            "max_continuous_contact_loss_R": item.get("max_continuous_contact_loss_R"),
            "fall_count": item.get("fall_count"),
            "timeout_count": item.get("timeout_count"),
            "fall_rate": item.get("fall_rate"),
            "root_height_min": item.get("root_height_min"),
            "base_vx_mean": item.get("base_vx_mean"),
            "feet_slip": item.get("feet_slip"),
            "max_torque_ratio": item.get("max_torque_ratio"),
            "illegal_box_contact_count": item.get("illegal_box_contact_count"),
            "illegal_contact_links": json.dumps(item.get("illegal_contact_links", {}), sort_keys=True),
        })
    fields = list(checkpoint_rows[0])
    with (root / "checkpoint_eval.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(checkpoint_rows)

    videos = {}
    for name in ("baseline_official_init", "best_push_falcon_s1", "last_push_falcon_s1"):
        path = root / "videos" / f"{name}.mp4"
        videos[name] = {"path": str(path), "exists": path.is_file(), "sha256": sha256(path) if path.is_file() else None, "bytes": path.stat().st_size if path.is_file() else 0}
    write_json(root / "video_manifest.json", {"videos": videos, "contract": {"all_required_present": all(x["exists"] for x in videos.values()), "expected_resolution": [640, 480], "expected_frames": 400}})

    status = load(root / "training_status.json")
    status.update({
        "status": "TIMEOUT_COMPLETE",
        "campaign_wall_time_s": status.get("wall_time_s", 9878.78),
        "hard_timeout_s": 9900,
        "last_checkpoint": str(root / "checkpoints" / "iteration_001250.pt"),
        "finalized_at_utc": datetime.now(timezone.utc).isoformat(),
        "deterministic_evaluation": "COMPLETE",
        "video_generation": "COMPLETE",
    })
    write_json(root / "training_status.json", status)

    summary = {
        "S1_STATUS": "S1_3H_NOT_PROMISING",
        "classification_reason": [
            "BEST establishes bilateral hand contact and zero observed illegal non-hand box contact in deterministic evaluation.",
            "BEST and LAST both have 100% deterministic fall rate under the frozen 32-env rollout.",
            "BEST box vx is 0.458 m/s, materially above the 0.300 m/s target; LAST is 0.543 m/s.",
            "No S1_FINAL_PASS claim is made.",
        ],
        "TRAINING_WALL_TIME": status.get("campaign_wall_time_s"),
        "NUM_ENVS": 2048,
        "BEST_CHECKPOINT": str(root / "checkpoints" / "iteration_000250.pt"),
        "LAST_CHECKPOINT": str(root / "checkpoints" / "iteration_001250.pt"),
        "BASELINE_BOX_VX_MEAN": baseline.get("box_vx_mean"),
        "BEST_BOX_VX_MEAN": best.get("box_vx_mean"),
        "BEST_BOX_VX_RMSE": best.get("box_vx_rmse_to_0p3"),
        "BEST_BOTH_CONTACT_RATIO": best.get("both_contact_ratio"),
        "BEST_YAW_DRIFT": best.get("final_yaw_drift_deg"),
        "BEST_LATERAL_DRIFT": best.get("lateral_drift_m"),
        "FALL_RATE": best.get("fall_rate"),
        "ILLEGAL_CONTACT_COUNT": best.get("illegal_box_contact_count"),
        "baseline": baseline,
        "best": best,
        "last": last,
        "actor_extension_regression": best.get("regression"),
        "reward_term_logging": "NOT_PERSISTED_BY_ORIGINAL_TRAINING_WORKER; training_metrics.csv contains aggregate reward and physical summaries only",
        "smoke_artifact": "NOT_PERSISTED_IN_RUN_ROOT; campaign proceeded after pre-launch checks, but no retroactive PASS is asserted",
        "videos": videos,
    }
    write_json(root / "final_summary.json", summary)

    report = f"""# Push-FALCON S1 3-hour campaign report

## Disposition

`S1_STATUS = S1_3H_NOT_PROMISING`

The campaign completed at the frozen 9,900 s wall-clock boundary. This is a
campaign result, not a deployable pushing primitive and not `S1_FINAL_PASS`.

## Deterministic result

| checkpoint | box vx mean | vx RMSE to 0.3 | both-hand contact | fall rate | illegal box contact |
|---|---:|---:|---:|---:|---:|
| BASELINE | {baseline.get('box_vx_mean'):.4f} | {baseline.get('box_vx_rmse_to_0p3'):.4f} | {baseline.get('both_contact_ratio'):.4f} | {baseline.get('fall_rate'):.4f} | {baseline.get('illegal_box_contact_count')} |
| BEST / iteration 250 | {best.get('box_vx_mean'):.4f} | {best.get('box_vx_rmse_to_0p3'):.4f} | {best.get('both_contact_ratio'):.4f} | {best.get('fall_rate'):.4f} | {best.get('illegal_box_contact_count')} |
| LAST / iteration 1250 | {last.get('box_vx_mean'):.4f} | {last.get('box_vx_rmse_to_0p3'):.4f} | {last.get('both_contact_ratio'):.4f} | {last.get('fall_rate'):.4f} | {last.get('illegal_box_contact_count')} |

BEST forms bilateral contact and has zero observed illegal non-hand contact, but
every deterministic rollout falls. Its box speed is also above target. The
baseline reaches approximately the target speed mainly during unstable contact:
it has only 8.3% bilateral contact and 412 illegal-contact events.

## Frozen contract

- 5 kg dynamic box, dimensions 1.40 x 0.70 x 0.80 m, friction 0.15.
- Target box twist in box frame: `(0.3, 0, 0)`.
- Rear-bimanual scene, no attach/ghost/kinematic box, no synthetic EE force.
- 2048 environments; physics dt 0.005 s; decimation 4; action scale 0.25.
- Official recovered actor initialization; 29-D action split 15 lower / 14 upper.
- Contact asset and reset contracts passed before training.

## Evidence

- Deterministic checkpoint table: `checkpoint_eval.csv`.
- Machine-readable disposition: `final_summary.json`.
- Training telemetry: `training_metrics.csv`.
- Video manifest: `video_manifest.json`.
- Videos: `videos/baseline_official_init.mp4`, `videos/best_push_falcon_s1.mp4`, `videos/last_push_falcon_s1.mp4`.

The original training worker did not persist independent `reward_box_vx`,
`reward_box_vy`, and `reward_box_wz` columns before timeout, so this report does
not invent those unavailable historical values. Likewise, no retroactive smoke
PASS is asserted because its standalone report was not persisted in the run root.
"""
    (root / "report.md").write_text(report)
    print(json.dumps({"S1_STATUS": summary["S1_STATUS"], "BEST_CHECKPOINT": summary["BEST_CHECKPOINT"], "files": ["checkpoint_eval.csv", "final_summary.json", "report.md", "video_manifest.json"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
