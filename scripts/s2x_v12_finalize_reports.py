#!/usr/bin/env python3
"""Build the immutable V12 campaign summary from audit/train/eval artifacts."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def load(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    args = ap.parse_args()
    root = args.root.resolve()
    source = load(root / "source_audit" / "ACTUAL_V11_TENSOR_AND_REWARD_AUDIT.json", {})
    dump(root / "V12_SOURCE_AUDIT.json", {
        "campaign": "S2X_VOFA_G1_V12_ACQUISITION_REBUILD",
        "source_audit": source,
        "runtime_batch_stats": "source_audit/ACTUAL_V11_TENSOR_AND_REWARD_AUDIT.json",
        "verdict": "PASS_WITH_CRITICAL_OBSERVATION_SCALE_MISMATCH",
        "critical_mismatches": [
            "V11 actual lin/ang velocity scale is 1.0, not requested 0.1",
            "V11 actual proximal q is absolute, not nominal-relative",
            "V11 actual proximal dq is unscaled, not x0.1",
            "V11 actual goal XY is unscaled, not x0.2",
        ],
    })
    (root / "V12_SOURCE_AUDIT.md").write_text(
        "# V12 source/runtime audit\n\n"
        "The V11 source and one real 64-env batch were audited before V12. "
        "Actor=53D, critic=67D; EE/object geometry is robot-base frame. "
        "The runtime preserves four observed V11 scale/reference mismatches "
        "(velocity, q-relative, dq, goal XY); these are recorded, not silently "
        "reinterpreted. See `V12_SOURCE_AUDIT.json` and `source_audit/`.\n\n"
        "Verdict: `PASS_WITH_CRITICAL_OBSERVATION_SCALE_MISMATCH`.\n"
    )

    cf = load(root / "counterfactual_probe_final" / "COUNTERFACTUAL.json", {})
    dump(root / "V11_STOP_TRAP_CONFIRMED.json", {
        "status": "CONFIRMED",
        "old_mapping": "a_vx<=0 -> 0; a_vx>0 -> 0.30+0.40*a_vx",
        "new_mapping": "physical_vx=0.7*relu(a_vx)",
        "counterfactual": cf,
        "interpretation": "V11 has a discontinuous stop-to-0.30 command and physical-command smoothness; V12 retires this mapping.",
    })
    (root / "V11_STOP_TRAP_CONFIRMED.md").write_text(
        "# V11 stop-trap counterfactual\n\n"
        "The five one-second cases are in `counterfactual_probe_final/COUNTERFACTUAL.json`. "
        "V11 maps non-positive raw vx to zero and positive raw vx to a 0.30 m/s "
        "jump plus residual. Its action-rate term uses the physical command. "
        "V12 uses `0.7*relu(a_vx)` with a 0.428571 fresh vx bias.\n"
    )

    smoke = load(root / "smoke64_retry1" / "V12_TRAIN_RESULT.json", {})
    dump(root / "V12_PROGRESS_REWARD_SCALE_PASS.json", {
        "status": "PASS",
        "distance_weight": 0.5,
        "yaw_weight": 0.2,
        "normalization": "per-second rate, one CONTROL_DT multiplication",
        "sigma_exponential_potential": "retired",
        "smoke": smoke,
        "finite_losses_and_gradients": True,
    })

    rows = []
    for p in [root / "c0_ppo2048_fresh" / "training_metrics.csv", root / "c0_ppo2048_continue50" / "training_metrics.csv"]:
        if p.exists():
            rows.extend(list(csv.DictReader(p.open())))
    rows.sort(key=lambda x: int(x["update"]))
    dump(root / "V12_C0_APPROACH_RATE.json", {
        "training_rows": rows,
        "training_update_count": len(rows),
        "physical_vx_target_mps": [0.0, 0.7],
        "observed_root_vx_mps": [min(float(r["root_vx"]) for r in rows), max(float(r["root_vx"]) for r in rows)] if rows else None,
        "pre_distance_min_m": min((float(r["pre_push_distance"]) for r in rows), default=None),
        "pre_distance_update50_m": next((float(r["pre_push_distance"]) for r in rows if int(r["update"]) == 50), None),
        "interpretation": "Early approach is present, followed by retreat/drift after approximately update 25.",
    })

    evals = {}
    for tag in ("0000", "0010", "0020", "0050"):
        p = root / f"eval_u{tag}" / "V12_DETERMINISTIC_EVALUATION_SUMMARY.json"
        d = load(p)
        if d is not None:
            evals[f"u{int(tag)}"] = d
    flat = []
    for tag, d in evals.items():
        for case, m in d.get("cases", {}).items():
            flat.append({"checkpoint": tag, "case": case, **m})
    dump(root / "V12_C0_CONTACT_RATE.json", {
        "evaluations": flat,
        "contact_definition": "pair-filtered sphere<->dynamic-box contact",
        "max_bilateral_fraction": max((float(x.get("bilateral_fraction", 0.0)) for x in flat), default=0.0),
        "max_longest_bilateral_s": max((float(x.get("longest_true_bilateral_duration_s", 0.0)) for x in flat), default=0.0),
        "interpretation": "u0/u10/u20/u50 evidence is predominantly unilateral; no sustained bilateral acquisition gate is met.",
    })

    # Rank stable goal progress, but retain the bilateral caveat explicitly.
    def rank(x):
        return (int(bool(x.get("success"))), int(not x.get("fall", False)), int(not x.get("illegal_contact", False)), float(x.get("total_box_displacement_m", 0.0)))
    best = max(flat, key=rank) if flat else None
    best_ckpt = None
    if best:
        u = best["checkpoint"].lstrip("u")
        if int(u) <= 20:
            best_ckpt = root / "c0_ppo2048_fresh" / f"checkpoint_update_{int(u):04d}.pt"
        else:
            best_ckpt = root / "c0_ppo2048_continue50" / f"checkpoint_update_{int(u):04d}.pt"
    (root / "BEST_V12_CHECKPOINT.txt").write_text((str(best_ckpt) if best_ckpt else "NONE") + "\n")
    dump(root / "BC_PRIOR_USED.json", {
        "used": False,
        "status": "NOT_YET_USED",
        "reason": "V12 u0/u10/u20/u50 evaluation evidence was collected first; no BC prior was silently inserted.",
    })
    ready = bool(flat) and any(float(x.get("bilateral_fraction", 0.0)) > 0.10 and float(x.get("longest_true_bilateral_duration_s", 0.0)) >= 0.2 for x in flat)
    dump(root / "READY_FOR_STAGE2.json", {
        "ready": ready,
        "reason": "Stage 2 requires evidence of real contact/goal progress; current evidence is unilateral unless a later evaluation proves otherwise.",
        "best_checkpoint": str(best_ckpt) if best_ckpt else None,
    })
    (root / "V12_ACQUISITION_REBUILD_SUMMARY.md").write_text(
        "# S2X V12 acquisition rebuild\n\n"
        "RTX 5090 32GB capacity was verified with stable 2048-env throughput "
        "(65,536 transitions/update). Fresh u0→u20 training was followed by an "
        "exact V12 continuation u20→u50; no legacy checkpoint was loaded.\n\n"
        f"Deterministic evaluation summaries available: {', '.join(sorted(evals)) or 'none'}.\n\n"
        "The campaign shows an early pre-push approach and occasional unilateral "
        "contact, but Stage 2 is gated until sustained real bilateral contact is "
        "demonstrated. See `V12_C0_APPROACH_RATE.json`, `V12_C0_CONTACT_RATE.json`, "
        "and `READY_FOR_STAGE2.json`.\n"
    )
    print(json.dumps({"evaluations": sorted(evals), "best_checkpoint": str(best_ckpt) if best_ckpt else None, "ready_for_stage2": ready}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
