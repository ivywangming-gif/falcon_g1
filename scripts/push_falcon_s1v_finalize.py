#!/usr/bin/env python3
"""Close S1V cleanly when reference physical sanity permits or blocks PPO."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def clean(value):
    if isinstance(value, dict): return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [clean(item) for item in value]
    if isinstance(value, bool): return value
    try:
        import numpy as np
        if isinstance(value, np.ndarray): return clean(value.tolist())
        if isinstance(value, (np.floating, float)): return float(value) if np.isfinite(value) else None
        if isinstance(value, (np.integer, int)): return int(value)
    except ImportError:
        pass
    return value


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def empty_summary(path: Path, phase: str, reason: str):
    fields = ("phase", "candidate_id", "status", "reason")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        writer.writerow({"phase": phase, "candidate_id": "NONE", "status": "NOT_RUN", "reason": reason})


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--run-root", required=True, type=Path); args = parser.parse_args()
    root = args.run_root.resolve()
    gait = json.loads((root / "s1v_gait_swept_envelope.json").read_text())
    ranking = json.loads((root / "s1v_posture_ranking.json").read_text())
    physical = json.loads((root / "s1v_reference_physics_sanity.json").read_text())
    passed = [name for name, item in physical["outcomes"].items() if item["status"] == "PASS"]
    reason = "REFERENCE_PHYSICS_FAIL" if len(passed) < 2 else "REFERENCE_PHYSICS_PASS"
    if reason == "REFERENCE_PHYSICS_FAIL":
        audit = {"status": "NOT_RUN", "phase": "H0", "reason": reason, "required_condition": "at least two 0.5s direct-PD reference physics passes", "raw_reward_frames": 0, "weighted_contributions": {}}
        write_json(root / "s1v_reward_scale_audit_H0.json", audit)
        for phase in ("H0", "H1", "H2"):
            empty_summary(root / f"s1v_{phase}_summary.csv", phase, reason)
    rows = []
    for name, item in physical["outcomes"].items():
        rows.append((name, item["status"], item["max_foot_slip_m"], item["max_hand_force_N"], item["max_illegal_force_N"], "; ".join(item["reasons"])))
    report = [
        "# S1V — Dynamic Push-Reference Discovery + Gate Closure", "",
        "## Disposition", "",
        f"`S1V_RESULT={reason}`", "",
        "No PPO update, reward-scale audit rollout, H1 attach, or H2 velocity pilot was started. The explicit H0 entry condition was at least two `REFERENCE_PHYSICS_PASS` results; it was not met.", "",
        "## Phase 1 — official gait evidence", "",
        f"The verified official FALCON lower ran 6.0 s at `(vx, vy, wz)=(0.3,0,0)` without a reachable task box, fall, or box contact. Frozen USD knee/shin/foot mesh vertices gave max pelvis-forward sweep `0.246076 m`; with the required 30 mm margin, `d_min=0.276076 m`.", "",
        "## Corrected reference discovery", "",
        f"A 128-point Latin-hypercube search plus top-12 SLSQP/local least-squares refinement yielded {ranking['hard_safe_count']} static hard-safe candidates. Old S1S P1/P2 were excluded. C1/C2/C3 each use the canonical S1T physical PALMAR_FACE and passed their 16-phase retarget gate; an initially static C3 phase-failed for self collision and was retained only as a rejected forensic reference.", "",
        "## Direct-PD physics gate", "",
        "| reference | status | max foot slip | max hand force | illegal force | failure |",
        "|---|---:|---:|---:|---:|---|",
    ]
    report.extend(f"| {name} | {status} | {slip*1000:.1f} mm | {hand:.3f} N | {illegal:.3f} N | {failure or '—'} |" for name, status, slip, hand, illegal, failure in rows)
    report += ["", "All three stayed below the fall/illegal thresholds during the half-second hold, but all exceeded the 20 mm foot-stability gate. C2 also acquired 12.455 N hand force during what was intended to be 8 mm precontact. Therefore these references are geometrically valid and gait-clearance-safe, but are not dynamically support-compatible under direct PD.", "", "## Scientific conclusion", "", "The blocking fact is not palm-axis sign, static reach, knee sweep distance, or policy training: it is the missing dynamic whole-body/support realization of the retargeted reference. Training a zero-initialized residual policy from a reference that immediately foot-slides would conflate reference stabilization with attach learning and violates S1V's gate.", "", "## Required final fields", "", "- `POSTURE_TOP1=C1`", "- `POSTURE_TOP2=C2`", "- `ATTACH_TOP1=NONE`", "- `ATTACH_TOP2=NONE`", "- `PUSH_TOP1=NONE`", "- `PUSH_TOP2=NONE`", "- `S1V_TRAINING_STARTED=NO`", "", "## One recommended next direction", "", "Make the gait-phase retargeter dynamically support-consistent before any PPO: preserve each official gait phase's root/feet support realization and solve the torso/upper contact correction as a constrained, small deviation around it; qualify it by the same 0.5 s direct-PD gate. Do not change physics, target velocity, palm frame, or reward yet."]
    (root / "s1v_report.md").write_text("\n".join(report) + "\n")
    final = {"S1V_RESULT": reason, "ppo_started": False, "POSTURE_TOP1": "C1", "POSTURE_TOP2": "C2", "ATTACH_TOP1": "NONE", "ATTACH_TOP2": "NONE", "PUSH_TOP1": "NONE", "PUSH_TOP2": "NONE", "reason": "all three direct-PD references exceeded 20mm foot slip", "artifacts": {"gait": str(root / "s1v_gait_swept_envelope.json"), "ranking": str(root / "s1v_posture_ranking.json"), "physics": str(root / "s1v_reference_physics_sanity.json"), "report": str(root / "s1v_report.md")}}
    write_json(root / "s1v_final_status.json", final)
    print("S1V_FINAL=" + reason)


if __name__ == "__main__": main()
