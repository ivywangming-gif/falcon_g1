#!/usr/bin/env python3
"""Generate the completed CP1.10O disposition without starting follow-on work."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


I11_SHA = "2452137ef50dd447f4fb9c4421a0b3e47981a4e63767954658d84bb009a48834"


def load(path: Path | None) -> dict | None:
    return None if path is None or not path.exists() else json.loads(path.read_text())


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--i11", type=Path, required=True)
    parser.add_argument("--c4", type=Path, required=True)
    parser.add_argument("--c8", type=Path)
    parser.add_argument("--c4-gate", type=Path, required=True)
    parser.add_argument("--c8-gate", type=Path)
    args = parser.parse_args()
    c4_status = load(args.run_root / "train_o1" / "worker_status.json")
    c8_status = load(args.run_root / "train_o2" / "worker_status.json")
    c4_eval = load(args.c4)
    c8_eval = load(args.c8)
    c4_gate = load(args.c4_gate)
    c8_gate = load(args.c8_gate)
    final_eval = c8_eval or c4_eval or {}
    final_gate = c8_gate or c4_gate or {}
    safety = all(
        metric.get("physical_hard_stop") is False
        for status in (c4_status, c8_status)
        if status and status.get("latest_metric")
        for metric in [status["latest_metric"]]
    )
    anchor = bool(final_gate.get("anchor_pass")) and final_eval.get("architecture_gate_leak") == "NO"
    rows = {row["case"]: row for row in final_eval.get("cases", [])}
    yaw_rows = [rows[name] for name in ("yaw_pos_0.1", "yaw_neg_0.1", "yaw_pos_0.2", "yaw_neg_0.2") if name in rows]
    direction_correct = sum(float(row["signed_yaw_mean"]) * float(row["requested_command"][2]) > 0.0 for row in yaw_rows)
    improvements = []
    if c8_gate:
        improvements = [
            1.0 - float(row["candidate_command_error"]) / max(float(row["baseline_command_error"]), 1.0e-9)
            for row in c8_gate.get("rows", []) if row["case"].startswith("yaw_")
        ]
    elif c4_gate:
        improvements = [
            1.0 - float(row["candidate_command_error"]) / max(float(row["baseline_command_error"]), 1.0e-9)
            for row in c4_gate.get("rows", []) if row["case"].startswith("yaw_")
        ]
    median_improvement = float(sorted(improvements)[len(improvements) // 2]) if improvements else None
    negative_improved = bool(
        all(float(rows[name]["signed_yaw_mean"]) <= float(load(args.c4_gate).get("rows", [])[0].get("baseline_signed_yaw_mean", 0.0)) for name in [])
    ) if False else bool(
        any(
            row["case"].startswith("yaw_neg")
            and float(row["candidate_signed_yaw_mean"]) < float(row["baseline_signed_yaw_mean"])
            for row in (c8_gate or c4_gate or {}).get("rows", [])
        )
    )
    c4_pass = bool(c4_gate and c4_gate.get("status") == "PASS")
    c8_pass = bool(c8_gate and c8_gate.get("status") == "PASS")
    c4_eval_pass = bool(c4_eval and c4_eval.get("status") == "PASS")
    if not (c4_status and c4_status.get("status") == "COMPLETE"):
        classification = "CANDIDATE_C_RUNTIME_FAILURE"
    elif not c4_pass:
        # A completed C4 rollout with a passing evaluator is a scientific
        # result, even when the quality gate rejects it. Reserve runtime
        # failure for an incomplete worker or failed evaluator; preserve the
        # safety/anchor evidence when the candidate simply did not learn.
        if not c4_eval_pass:
            classification = "CANDIDATE_C_RUNTIME_FAILURE"
        elif c4_eval.get("architecture_gate_leak") == "YES":
            classification = "CANDIDATE_C_REGRESSION"
        elif safety and anchor and (median_improvement is None or median_improvement <= 0.0) and direction_correct <= 2:
            classification = "CANDIDATE_C_NO_LEARNING"
        elif safety and anchor:
            classification = "CANDIDATE_C_PARTIAL"
        else:
            classification = "CANDIDATE_C_REGRESSION"
    elif c8_status and c8_status.get("status") == "COMPLETE" and not c8_pass:
        classification = "CANDIDATE_C_REGRESSION"
    elif not c8_status or c8_status.get("status") != "COMPLETE":
        classification = "CANDIDATE_C_RUNTIME_FAILURE"
    elif safety and anchor and direction_correct == 4 and median_improvement is not None and median_improvement >= 0.10 and negative_improved:
        classification = "CANDIDATE_C_BIDIRECTIONAL_SUCCESS"
    elif safety and anchor and direction_correct >= 3 and median_improvement is not None and median_improvement >= 0.05 and negative_improved:
        classification = "CANDIDATE_C_PROMISING"
    elif safety and anchor and direction_correct > 0:
        classification = "CANDIDATE_C_PARTIAL"
    elif safety and anchor:
        classification = "CANDIDATE_C_NO_LEARNING"
    else:
        classification = "CANDIDATE_C_REGRESSION"
    checkpoints = []
    for status in (c4_status, c8_status):
        if status and status.get("latest_checkpoint"):
            checkpoints.append(Path(status["latest_checkpoint"]))
    if not checkpoints:
        checkpoints = [args.c4] + ([args.c8] if args.c8 else [])
    payload = {
        "status": "PASS",
        "classification": classification,
        "FALCON_LOWER_MODIFICATION_STOP": "YES" if classification in {"CANDIDATE_C_NO_LEARNING", "CANDIDATE_C_REGRESSION"} else "NO",
        "NEXT_STAGE": "ALTERNATIVE_LOCOMOTION_BACKBONE_CENSUS" if classification in {"CANDIDATE_C_NO_LEARNING", "CANDIDATE_C_REGRESSION"} else "FALCON_C_CONTINUATION_REVIEW",
        "automatic_next_stage_started": "NO",
        "c4_stopped": "YES" if not c4_pass else "NO",
        "c4_gate": c4_gate,
        "c8_gate": c8_gate,
        "c4_evaluation": c4_eval,
        "c8_evaluation": c8_eval,
        "c4_worker_status": c4_status,
        "c8_worker_status": c8_status,
        "direction_correct_count": direction_correct,
        "median_command_error_improvement": median_improvement,
        "negative_yaw_improved": negative_improved,
        "I11_CHECKPOINT": str(args.i11.resolve()),
        "I11_SHA256": sha256(args.i11),
        "I11_SHA256_EXPECTED": I11_SHA,
        "checkpoint_sha256": {str(path): sha256(path) for path in checkpoints},
        "NUM_ENVS": 512,
        "SETTLE_STEPS": 30,
        "ROLLOUT_STEPS": 64,
        "MAX_UPDATES": 8,
        "YAW_HEAD_ACTOR_LR": 1.0e-4,
        "CRITIC_LR": 3.0e-4,
        "YAW_HEAD_ACTION_STD": 0.05,
        "REWARD_FORMULA_CHANGED": "NO",
        "REWARD_WEIGHTS_CHANGED": "NO",
        "PHYSICS_CHANGED": "NO",
        "OFFICIAL_ACTOR_CHANGED": "NO",
        "CURRICULUM_CHANGED": "YES",
        "POLICY_ARCHITECTURE_CHANGED": "YES",
        "ACTION_STD_CHANGED": "YES",
        "TRAINING_PROTOCOL_CHANGED": "YES",
        "I12_RESUME_AUTHORIZED": "NO",
        "I12_PROMOTION_AUTHORIZED": "NO",
        "AGILE_IMPORTED": "NO",
        "AGILE_ENV_USED": "NO",
        "AGILE_CHECKPOINT_LOADED": "NO",
        "BOX_USED": "NO",
        "CP3_STARTED": "NO",
    }
    (args.run_root / "final_status.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    (args.run_root / "final_status.md").write_text(
        f"# CP1.10O Final Status\n\nclassification={classification}\n\n"
        f"direction_correct_count={direction_correct}/4\n\n"
        f"median_command_error_improvement={median_improvement}\n\n"
        "I12_RESUME_AUTHORIZED=NO; I12_PROMOTION_AUTHORIZED=NO; automatic_next_stage_started=NO.\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
