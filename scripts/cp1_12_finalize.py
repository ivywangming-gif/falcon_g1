#!/usr/bin/env python3
"""Pair CP1.12 update-100 census with its immutable official baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def atomic(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def direction_ok(row: dict) -> bool:
    desired = row["desired"]
    actual = row["steady"]["actual_body_twist"]
    means = [actual[name]["mean"] for name in ("vx", "vy", "wz")]
    return all(value == 0 or means[index] * value > 0 for index, value in enumerate(desired))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root
    baseline_path = root / "official_baseline_41case.json"
    final_path = root / "evaluations/update100.json"
    baseline, final = load(baseline_path), load(final_path)
    base_rows = {row["case"]: row for row in baseline["rows"]}; final_rows = {row["case"]: row for row in final["rows"]}
    if base_rows.keys() != final_rows.keys() or len(base_rows) != 41:
        raise ValueError("paired 41-case census mismatch")
    paired = []
    for name in base_rows:
        base_error = base_rows[name]["steady"]["command_error"]
        new_error = final_rows[name]["steady"]["command_error"]
        improvement = (base_error - new_error) / max(base_error, 1e-9)
        paired.append({"case": name, "baseline_command_error": base_error, "update100_command_error": new_error, "improvement_fraction": improvement, "direction_correct": direction_ok(final_rows[name])})
    nonzero = [row for row in paired if row["case"] != "stand"]
    median = statistics.median(row["improvement_fraction"] for row in nonzero)
    improved_10 = sum(row["improvement_fraction"] >= .10 for row in nonzero) / len(nonzero)
    direction_fraction = sum(row["direction_correct"] for row in nonzero) / len(nonzero)
    sentinel_names = ("yaw_pos_0.2", "yaw_neg_0.2", "vy_pos_0.2", "vy_neg_0.2", "arc_pos_0.2", "arc_neg_0.2")
    sentinel_direction = all(next(row for row in nonzero if row["case"] == name)["direction_correct"] for name in sentinel_names)
    stand_base = base_rows["stand"]["steady"]["command_error"]; stand_final = final_rows["stand"]["steady"]["command_error"]
    stand_ok = stand_final <= stand_base * 1.20 + .03
    safety_ok = final.get("status") == "PASS" and all(row["steady"]["termination_count"] == 0 and row["steady"]["all_finite"] for row in final_rows.values())
    frozen_ok = final["official_actor_hash_before"] == final["official_actor_hash_after"]
    formal = load(root / "formal/worker_status.json")
    adapter_updated = bool(formal.get("adapter_parameter_hash"))
    if not safety_ok or not frozen_ok or not stand_ok:
        classification, extension, next_action = "COMMAND_ADAPTER_100_REGRESSION", "NO", "REPAIR_SAFETY_OR_ANCHOR"
    elif direction_fraction >= .90 and sentinel_direction and median >= .20 and improved_10 >= .70:
        classification, extension, next_action = "COMMAND_ADAPTER_100_PROMISING", "YES", "WAIT_FOR_USER_EXTENSION_DECISION"
    elif median >= .05 or improved_10 >= .25:
        classification, extension, next_action = "COMMAND_ADAPTER_100_PARTIAL", "NO", "MODIFY_CURRICULUM_OR_REWARD_ONE_VARIABLE"
    else:
        classification, extension, next_action = "COMMAND_ADAPTER_100_NO_LEARNING", "NO", "MODIFY_POLICY_OR_REWARD"
    payload = {
        "status": "COMPLETE", "classification": classification, "EXTENSION_ELIGIBLE": extension,
        "NEXT_ACTION": next_action, "automatic_update_101": False, "box_used": False, "force_curriculum_used": False,
        "paired_metrics": {"median_primary_command_error_improvement": median, "nonzero_cases_improved_at_least_10pct_fraction": improved_10, "nonzero_direction_correct_fraction": direction_fraction, "sentinel_direction_pass": sentinel_direction, "stand_anchor_pass": stand_ok, "safety_pass": safety_ok, "frozen_hash_pass": frozen_ok, "adapter_parameters_updated": adapter_updated},
        "paired_cases": paired,
        "artifacts": {"official_baseline": {"path": str(baseline_path), "sha256": sha256(baseline_path)}, "update25": str(root / "evaluations/update25.json"), "update50": str(root / "evaluations/update50.json"), "update100": {"path": str(final_path), "sha256": sha256(final_path)}, "final_checkpoint": formal.get("latest_checkpoint"), "final_checkpoint_sha256": formal.get("latest_checkpoint_sha256")},
    }
    atomic(root / "final_report.json", payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
