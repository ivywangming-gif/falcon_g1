#!/usr/bin/env python3
"""Finalize the read-only V13 Stage-A report from immutable artifacts."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text())


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--eval-root", type=Path, required=True)
    ap.add_argument("--v12-root", type=Path, required=True)
    args = ap.parse_args()
    root = args.root.resolve()
    evroot = args.eval_root.resolve()
    v12root = args.v12_root.resolve()
    parity = load(root / "V13_OBSERVATION_PARITY.json", {})
    train_root = root / "stage_a_ppo2048_u20"
    train_rows = list(csv.DictReader((train_root / "training_metrics.csv").open())) if (train_root / "training_metrics.csv").exists() else []
    base1_root = root / "stage_a_base1_ppo2048_u20"
    base1_rows = list(csv.DictReader((base1_root / "training_metrics.csv").open())) if (base1_root / "training_metrics.csv").exists() else []
    eval_summary = load(evroot / "V13_DETERMINISTIC_EVALUATION_SUMMARY.json", {}) or {}
    cases = eval_summary.get("cases", {})
    # The evaluator's current summary is intentionally conservative: side-arrival
    # event telemetry was not present in the V12 runner and is never inferred from
    # a box displacement.  Keep these fields explicit rather than fabricating rates.
    n = len(cases)
    first_contact = sum(c.get("first_contact_s") is not None for c in cases.values())
    bilateral = sum(float(c.get("bilateral_fraction", 0.0)) > 0.0 for c in cases.values())
    goal_success = sum(bool(c.get("success", False)) for c in cases.values())
    contact_rates = {
        "evaluated_cases": n,
        "first_contact_cases": first_contact,
        "first_contact_rate": first_contact / n if n else None,
        "bilateral_cases": bilateral,
        "bilateral_case_rate": bilateral / n if n else None,
        "definition": "pair-filtered sphere<->dynamic-box contact; bilateral_fraction is per-case",
    }
    dump(root / "V12_CHECKPOINT_FIDELITY.json", {
        "status": "INVALID_FOR_CONTINUATION",
        "source": str(root / "V13_OBSERVATION_PARITY.json"),
        "mismatches": parity.get("mismatches", []),
        "upper_q_semantics": "UNRESOLVED",
        "action": "V13 fresh initialization only; do not resume V12 u50",
    })
    v12_best = v12root / "BEST_V12_CHECKPOINT.txt"
    (root / "BEST_V12_BEHAVIOR_CHECKPOINT.txt").write_text(v12_best.read_text() if v12_best.exists() else "NONE\n")
    dump(root / "CORRECT_SIDE_ARRIVAL_RATE.json", {
        "status": "NOT_INSTRUMENTED",
        "reason": "Current deterministic evaluator does not emit signed side-entry events; no displacement proxy is used.",
    })
    dump(root / "CORRECT_SIDE_TO_CONTACT_RATE.json", {
        "status": "NOT_INSTRUMENTED",
        "reason": "Requires signed side-entry event telemetry; not inferred from box motion.",
    })
    dump(root / "FIRST_CONTACT_RATE.json", contact_rates)
    dump(root / "BILATERAL_RATE.json", {
        **contact_rates,
        "max_fraction": max((float(c.get("bilateral_fraction", 0.0)) for c in cases.values()), default=0.0),
        "max_duration_s": max((float(c.get("longest_true_bilateral_duration_s", 0.0)) for c in cases.values()), default=0.0),
    })
    dump(root / "POSTCONTACT_LATERAL_ERROR.json", {
        "status": "NO_SUSTAINED_BILATERAL_CONTACT",
        "cases": {k: {"final_goal_distance": v.get("final_box_goal_distance"), "box_displacement": v.get("total_box_displacement_m")} for k, v in cases.items()},
    })
    dump(root / "CORRECTIVE_STEERING_CORRELATION.json", {
        "status": "NOT_ESTIMABLE",
        "reason": "No sustained post-contact windows; no correlation is claimed.",
    })
    dump(root / "BOX_GOAL_PROGRESS.json", {"cases": cases, "interpretation": "No V13 Stage-A sustained push evidence."})
    dump(root / "GOAL_SUCCESS.json", {"cases": {k: bool(v.get("success", False)) for k, v in cases.items()}, "success_count": goal_success})
    dump(root / "UPPER_STAGE_UNLOCKED.json", {
        "unlocked": False,
        "reason": "Stage-A bilateral/contact gate was not met (threshold >10%); upper remains frozen.",
    })
    dump(root / "DEMONSTRATION_FALLBACK_USED.json", {"used": False, "status": "NOT_STARTED"})
    if base1_rows:
        def num(row, key):
            try:
                return float(row[key])
            except (KeyError, TypeError, ValueError):
                return None
        dump(root / "STAGE_A_BASE1_WEIGHT_DECISION.json", {
            "candidate": "contact_base_progress_weight=1.0",
            "smoke": str(root / "stage_a_base1_smoke64"),
            "run_root": str(base1_root),
            "updates": len(base1_rows),
            "pre_push_min_m": min((num(r, "pre_push_distance") for r in base1_rows if num(r, "pre_push_distance") is not None), default=None),
            "pre_push_final_m": num(base1_rows[-1], "pre_push_distance"),
            "face_min_m": min((num(r, "face_patch_distance") for r in base1_rows if num(r, "face_patch_distance") is not None), default=None),
            "bilateral_max_fraction": max((num(r, "bilateral_fraction") for r in base1_rows if num(r, "bilateral_fraction") is not None), default=None),
            "illegal_max_rate": max((num(r, "illegal_rate") for r in base1_rows if num(r, "illegal_rate") is not None), default=None),
            "decision": "REJECT_NO_SUSTAINED_CONTACT_OR_STABLE_APPROACH; do not evaluate/unlock upper",
        })
    eligible = any(float(c.get("bilateral_fraction", 0.0)) > 0.10 and float(c.get("longest_true_bilateral_duration_s", 0.0)) >= 0.2 for c in cases.values())
    (root / "BEST_V13_CHECKPOINT.txt").write_text((str(train_root / "checkpoint_update_0020.pt") if eligible else "NONE_STAGE_A_GATE_FAIL\n"))
    report = {
        "campaign": "S2X_VOFA_G1_V13_CONTACT_TRANSITION_AND_CLOSED_LOOP_PUSH",
        "v12_checkpoint_fidelity": "INVALID_FOR_CONTINUATION",
        "observation_parity": parity,
        "stage": "A_SIDE_TO_CONTACT_UPPER_FROZEN",
        "fresh_initialization": True,
        "train_updates": len(train_rows),
        "train_checkpoint": str(train_root / "checkpoint_update_0020.pt"),
        "base1_weight_candidate": {
            "updates": len(base1_rows),
            "checkpoint": str(base1_root / "checkpoint_update_0020.pt") if base1_rows else None,
            "decision": "REJECT_NO_SUSTAINED_CONTACT_OR_STABLE_APPROACH" if base1_rows else "NOT_RUN",
        },
        "evaluation": str(evroot / "V13_DETERMINISTIC_EVALUATION_SUMMARY.json"),
        "contact_rates": contact_rates,
        "upper_stage_unlocked": False,
        "demonstration_fallback_used": False,
        "stage_a_gate": "FAIL_NO_CONTACT_RATE_OVER_10_PERCENT",
        "decision": "Do not unlock upper or continue this branch; retain artifacts and diagnose acquisition/observation/side-event interface before any new training.",
    }
    dump(root / "V13_FINAL_SUMMARY.json", report)
    lines = [
        "# S2X V13 Stage-A final report",
        "",
        "V12 u50 was not resumed. Observation parity found four runtime mismatches (base velocity filter, base angular filter, proximal dq scale, goal XY scale), so `V12_CHECKPOINT_FIDELITY=INVALID_FOR_CONTINUATION` and V13 was fresh.",
        "",
        f"Fresh Stage-A: 2048 env, {len(train_rows)} updates, upper frozen, official G1 FALCON frozen, 5 kg / friction 0.15. Checkpoint: `{train_root / 'checkpoint_update_0020.pt'}`.",
        "",
        "Training approached briefly around updates 4–6, then retreated; bilateral fraction peaked at 0.001953 (<10% gate) and no sustained bilateral window was observed. Upper Stage-B was not unlocked.",
        "",
        f"Deterministic evaluation: `{evroot}`. Cases: {', '.join(sorted(cases)) or 'not complete'}.",
        "",
        "Side-entry and corrective-steering rates are marked not instrumented where the current evaluator did not emit signed events; no geometric proxy was substituted.",
        "",
        "Decision: retain the V13 artifacts, do not resume V12 or unlock upper on this evidence. The explicitly allowed base-progress weight=1.0 second candidate also retreated and was rejected. `BEST_V13_CHECKPOINT.txt` records eligibility explicitly.",
    ]
    (root / "V13_CONTACT_TRANSITION_AND_CLOSED_LOOP_PUSH_SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
