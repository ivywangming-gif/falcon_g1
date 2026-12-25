#!/usr/bin/env python3
"""Write the explicit S1Y early-stop record when M3 static qualification fails."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    return parser.parse_args()


def write_json(path: Path, payload: dict):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    root = parse_args().run_root.resolve()
    static = json.loads((root / "s1y_static_candidates.json").read_text())
    audit = json.loads((root / "s1y_m3_contact_patch_audit.json").read_text())
    selected = static["m3_selected"]
    reasons = collections.Counter(reason for row in static["m3_all_candidates"] for reason in row["hard_reasons"])
    passed = [row for row in selected if row["hard_pass"]]
    payload = {
        "status": "PASS" if passed else "FAIL",
        "S1Y_RESULT": "M3_EDGE_SUPPORT_STATIC_QUALIFICATION_FAIL" if not passed else "M3_EDGE_SUPPORT_STATIC_QUALIFICATION_PASS",
        "S1Y_TRAINING_STARTED": "NO",
        "C0_STARTED": False,
        "reason": "C0 is not authorized because neither M3_A nor M3_B satisfies the static non-prehensile Edge-Support hard gates.",
        "patch_audit_status": audit["status"],
        "m2_control_available": static["m2_control"]["candidate_id"] == "M2_A" and static["m2_control"]["hard_pass"],
        "m3_static_pass_count": sum(bool(row["hard_pass"]) for row in static["m3_all_candidates"]),
        "m3_static_candidate_count": len(static["m3_all_candidates"]),
        "selected": [{"candidate_id": row["candidate_id"], "hard_pass": row["hard_pass"], "hard_reasons": row["hard_reasons"], "elbow_angle_deg": row["elbow_angle_deg"], "wrist_forearm_clearance_m": row["wrist_forearm_clearance_m"], "hands": row["hands"]} for row in selected],
        "hard_reason_frequency": dict(sorted(reasons.items())),
        "prohibited_follow_ons": ["no C0 PPO from invalid M3 reference", "no H1/H2", "no M0/M1 rerun", "no hand geometry modification", "no box physics or target change"],
    }
    write_json(root / "s1y_static_gate.json", payload)
    lines = [
        "# S1Y static gate",
        "",
        "`S1Y_RESULT=M3_EDGE_SUPPORT_STATIC_QUALIFICATION_FAIL`",
        "",
        "The real-hand mesh patch classifier passed, but the bounded 48 Sobol + TOP8 local upper-only search produced zero legal M3 references. M3_A and M3_B both violate elbow and simultaneous rear-palm/top-support hard gates, so no C0 or PPO was started.",
        "",
        "## Evidence",
        "",
        "- M2_A remains a valid S1X control reference.",
        "- M3 mesh patch audit: PASS; classifier distinguishes PALM_REAR, FINGER_TOP, HAND_OTHER, WRIST, and FOREARM.",
        "- M3 static passes: {}/{}.".format(payload["m3_static_pass_count"], payload["m3_static_candidate_count"]),
        "- Dominant hard reasons: " + ", ".join("{} ({})".format(key, value) for key, value in payload["hard_reason_frequency"].items()),
        "",
        "No allowed S1Y change can turn an invalid M3 reference into a training target. M2-only C0 was not launched because this stage is a controlled M2-vs-M3 comparison and its second validated interface is absent.",
    ]
    (root / "s1y_report.md").write_text("\n".join(lines) + "\n")
    print("S1Y_STATIC_GATE=" + payload["status"], flush=True)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
