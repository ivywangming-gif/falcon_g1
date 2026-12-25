#!/usr/bin/env python3
"""Small atomic status/heartbeat writer for the detached CP1.10O driver."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def heartbeat(status_path: Path, heartbeat_path: Path, peak_path: Path) -> None:
    status = load(status_path)
    query = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    )
    processes = []
    total = 0.0
    for line in query.stdout.splitlines():
        fields = [item.strip() for item in line.split(",")]
        if len(fields) != 2:
            continue
        try:
            row = {"pid": int(fields[0]), "used_memory_mib": float(fields[1])}
        except ValueError:
            continue
        processes.append(row)
        total += row["used_memory_mib"]
    previous = load(peak_path).get("gpu_peak_memory_mib", 0.0)
    peak = max(float(previous), total)
    atomic(peak_path, {"gpu_peak_memory_mib": peak})
    atomic(heartbeat_path, {
        "heartbeat_unix": time.time(),
        "stage": status.get("stage"),
        "current_update": status.get("current_update"),
        "latest_checkpoint": status.get("latest_checkpoint"),
        "gpu_processes": processes,
        "gpu_memory_mib": total,
        "gpu_peak_memory_mib": peak,
    })


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    update = sub.add_parser("update")
    update.add_argument("--path", type=Path, required=True)
    update.add_argument("--status", required=True)
    update.add_argument("--stage", required=True)
    update.add_argument("--current-update", type=int, default=0)
    update.add_argument("--latest-checkpoint", default="")
    update.add_argument("--reason", default="")
    beat = sub.add_parser("heartbeat")
    beat.add_argument("--status-path", type=Path, required=True)
    beat.add_argument("--heartbeat-path", type=Path, required=True)
    beat.add_argument("--peak-path", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "update":
        payload = load(args.path)
        payload.update({
            "updated_unix": time.time(),
            "status": args.status,
            "stage": args.stage,
            "current_update": args.current_update,
            "latest_checkpoint": args.latest_checkpoint or None,
            "reason": args.reason or None,
        })
        atomic(args.path, payload)
        return 0
    heartbeat(args.status_path, args.heartbeat_path, args.peak_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
