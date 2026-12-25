#!/usr/bin/env python3
"""Select S1X H1 interfaces from static and paired lower-coupling evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    root = parse_args().run_root.resolve()
    static = json.loads((root / "s1x_static_candidates.json").read_text())
    static_by_id = {row["candidate_id"]: row for row in static["selected"]}
    modes = {}
    for mode in ("M0", "M1", "M2"):
        coupling = json.loads((root / f"s1x_coupling_{mode}.json").read_text())
        if coupling["status"] != "PASS":
            modes[mode] = {
                "status": coupling["status"],
                "reason": coupling.get("reason"),
                "winner": None,
                "ranked": [],
            }
            continue
        ranked = []
        for identifier, row in coupling["results"].items():
            candidate = static_by_id[identifier]
            # This ordering is deliberately evidence-only: a catastrophic
            # precontact failure dominates, followed by lower coupling,
            # measured orientation drift, then static objective.
            score = (
                bool(row["catastrophic_hard_reject"]),
                float(row["LOWER_COUPLING_L2"]),
                float(row["reference_upper"]["max_normal_drift_deg"]),
                float(candidate["objective"]),
            )
            ranked.append({
                "candidate_id": identifier,
                "candidate": candidate,
                "coupling": row,
                "selection_score": score,
            })
        ranked.sort(key=lambda row: row["selection_score"])
        modes[mode] = {
            "status": "RUNTIME_PASS" if ranked and not ranked[0]["coupling"]["catastrophic_hard_reject"] else "RUNTIME_HARD_REJECT",
            "winner": ranked[0] if ranked else None,
            "ranked": ranked,
        }

    eligible = [row["winner"] | {"mode": mode} for mode, row in modes.items() if row["winner"] and not row["winner"]["coupling"]["catastrophic_hard_reject"]]
    eligible.sort(key=lambda row: row["selection_score"])
    # One winner per mode is already enforced above.  The H1 requirement is
    # therefore two *distinct* interfaces, never two poses from one mode.
    selected = eligible[:2]
    payload = {
        "status": "PASS" if len(selected) >= 2 else "BLOCKED",
        "HARDWARE_STATUS": static["m2_adapter"]["HARDWARE_STATUS"],
        "selection_rule": [
            "reject only immediate fall, initial penetration, or catastrophic self collision",
            "then lower coupling L2",
            "then measured normal drift",
            "then static objective",
            "select at most one candidate from each contact mode",
        ],
        "modes": modes,
        "H1_MODES": selected,
        "training_permitted": len(selected) >= 2,
    }
    (root / "s1x_mode_selection.json").write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
    print("S1X_MODE_SELECTION=" + payload["status"], flush=True)
    return 0 if payload["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
