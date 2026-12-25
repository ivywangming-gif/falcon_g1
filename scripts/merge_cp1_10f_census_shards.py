#!/usr/bin/env python3
"""Validate and merge two bounded CP1.10F census shards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-one", type=Path, required=True)
    parser.add_argument("--shard-two", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    args = parse_args()
    shards = [json.loads(args.shard_one.read_text()), json.loads(args.shard_two.read_text())]
    checks = {
        "shards_pass": all(item.get("status") == "PASS" for item in shards),
        "no_training": all(not item.get("training_started") for item in shards),
        "normal_close": all(item.get("normal_close") for item in shards),
        "shard_ids": [item.get("shard") for item in shards] == [1, 2],
        "source_equal": shards[0].get("source") == shards[1].get("source"),
        "run_kind_equal": shards[0].get("run_kind") == shards[1].get("run_kind"),
        "seed_equal": shards[0].get("seed") == shards[1].get("seed"),
        "canonical_seed_map_equal": shards[0].get("canonical_case_seed_map") == shards[1].get("canonical_case_seed_map"),
        "full_order_equal": shards[0].get("full_case_order") == shards[1].get("full_case_order"),
    }
    rows = shards[0].get("rows", []) + shards[1].get("rows", [])
    actual_order = [row["case"] for row in rows]
    full_order = shards[0].get("full_case_order", [])
    seed_map = shards[0].get("canonical_case_seed_map", {})
    checks.update(
        case_count_10=len(rows) == 10,
        unique_case_count_10=len(set(actual_order)) == 10,
        order_reconstructed=actual_order == full_order,
        every_row_uses_canonical_seed=all(
            row["reset_seed"] == seed_map[row["case"]] for row in rows
        ),
    )
    status = "PASS" if all(checks.values()) else "FAIL"
    result = {
        "status": status,
        "training_started": False,
        "normal_close": checks["normal_close"],
        "run_kind": shards[0].get("run_kind"),
        "source": shards[0].get("source"),
        "num_envs": shards[0].get("num_envs"),
        "seed": shards[0].get("seed"),
        "case_order": actual_order,
        "canonical_case_seed_map": seed_map,
        "case_count": len(rows),
        "control_steps_per_case": shards[0].get("control_steps_per_case"),
        "duration_per_case_s": shards[0].get("duration_per_case_s"),
        "physics_telemetry_hz": shards[0].get("physics_telemetry_hz"),
        "checks": checks,
        "rows": rows,
        "shard_reports": [str(args.shard_one.resolve()), str(args.shard_two.resolve())],
        "hard_timeout_s_per_shard": 180,
    }
    write_json(args.output_root / "census.json", result)
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
