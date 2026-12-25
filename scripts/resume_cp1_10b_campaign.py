#!/usr/bin/env python3
"""Resume CP1.10B after a recoverable evaluator failure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from cp1_10b_lower_actor_v2 import REPORTS, atomic_json, execute_worker
from falcon_g1.cp1_10b_evaluator import movement_gate

CHECKPOINTS = (0, 250, 500, 750, 1000)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def eval_candidate(run_root: Path, campaign_log: Path, candidate: str) -> list[dict]:
    candidate_root = run_root / f"candidate_{candidate}"
    results = []
    for iteration in CHECKPOINTS:
        checkpoint = candidate_root / "checkpoints" / f"iteration_{iteration:04d}.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        eval_root = candidate_root / "evaluation" / f"iteration_{iteration:04d}"
        report = eval_root / "eval_16.json"
        if report.is_file() and load_json(report).get("status") == "PASS_STATIC_EVAL_COMPLETED":
            results.append(load_json(report))
            continue
        results.append(execute_worker(
            f"eval_{candidate}_{iteration}", eval_root,
            ["--mode", "eval", "--num-envs", "16", "--eval-steps", "500", "--cp1-10b",
             "--candidate", candidate, "--checkpoint", str(checkpoint)], campaign_log,
        ))
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    campaign_log = run_root / "campaign.log"
    status_path = run_root / "status.json"
    heartbeat_path = run_root / "heartbeat.json"
    state = {"status": "RUNNING", "stage": "resume", "AGILE_IMPORTED": "NO", "BOX_USED": "NO", "CP3_STARTED": "NO", "run_root": str(run_root)}
    atomic_json(status_path, state)
    atomic_json(heartbeat_path, {"stage": "resume", "status": "RUNNING"})
    try:
        legacy = load_json(run_root / "legacy_official/eval_16.json")
        if legacy.get("status") != "PASS_STATIC_EVAL_COMPLETED":
            raise RuntimeError("legacy baseline is not a valid completed evaluation")
        results = {"legacy_official": legacy}
        results["candidate_A"] = {
            "training": load_json(run_root / "candidate_A/train_512.json"),
            "evaluations": eval_candidate(run_root, campaign_log, "A"),
        }
        state["stage"] = "train_B"
        atomic_json(status_path, state)
        b_root = run_root / "candidate_B"
        b_report = b_root / "train_512.json"
        if b_report.is_file() and load_json(b_report).get("status") == "COMPLETE":
            b_training = load_json(b_report)
        else:
            b_training = execute_worker(
                "train_B", b_root,
                ["--mode", "train", "--num-envs", "512", "--iterations", "1000", "--checkpoint-interval", "250", "--cp1-10b", "--candidate", "B", "--contact-contract", str(run_root / "contact_contract/contact_16.json"), "--actor-lr", "5e-6", "--critic-lr", "3e-4", "--desired-kl", "0.01", "--push-probability", "0", "--force-probability", "0", "--force-n", "0"], campaign_log,
            )
        state["stage"] = "eval_B"
        atomic_json(status_path, state)
        results["candidate_B"] = {"training": b_training, "evaluations": eval_candidate(run_root, campaign_log, "B")}

        gates = {}
        for candidate in ("A", "B"):
            final_eval = results[f"candidate_{candidate}"]["evaluations"][-1]
            gates[candidate] = movement_gate(final_eval["rows"])
        passes = [candidate for candidate, gate in gates.items() if gate["status"] == "MOVEMENT_RESTORED_PILOT_PASS"]
        if len(passes) == 1:
            selected = f"{passes[0]}_SELECTED"
            restored = "MOVEMENT_RESTORED_PILOT_PASS"
        elif len(passes) == 2:
            selected = "BOTH_PASS_A_BETTER" if gates["A"]["movement_gate_case_count"] >= gates["B"]["movement_gate_case_count"] else "BOTH_PASS_B_BETTER"
            restored = "MOVEMENT_RESTORED_PILOT_PASS"
        else:
            selected = "BOTH_FAIL"
            restored = "PILOT_FAIL"
        atomic_json(REPORTS / "candidate_comparison.json", {"status": "COMPLETE", "candidate_order": "A_THEN_B", "results": results, "movement_gates": gates})
        atomic_json(REPORTS / "final_status.json", {
            "CP1_10B_STATUS": "PILOT_COMPLETE",
            "CANDIDATE_A_STATUS": gates["A"]["status"],
            "CANDIDATE_B_STATUS": gates["B"]["status"],
            "SELECTED_CANDIDATE": selected,
            "MOVEMENT_RESTORED": restored,
            "LOW_SPEED_SIGNAL": {candidate: gate["checks"]["low_speed_signal"] for candidate, gate in gates.items()},
            "SIM2REAL_PROMOTION_STATUS": "BLOCKED_PENDING_BASE_VELOCITY_ESTIMATOR_NOISE_DELAY_VALIDATION",
            "PHYSICS_OR_ASSET_STACK_STATUS": "PASS",
            "BOX_USED": False,
            "CP3_STARTED": False,
            "AGILE_IMPORTED": False,
            "NEXT_GATE": "LOWER_ACTOR_V2_WINNER_MATURATION" if passes else "LOWER_ACTOR_V2_DIAGNOSTIC_REVIEW",
            "movement_gates": gates,
        })
        state.update(status="COMPLETE", stage="complete")
        atomic_json(status_path, state)
        return 0
    except Exception as error:
        state.update(status="FAILED", error=str(error))
        atomic_json(status_path, state)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
