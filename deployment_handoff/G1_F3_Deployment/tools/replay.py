#!/usr/bin/env python3
"""Replay a recorded MuJoCo trace through the frozen C4 deployment path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from offline_validation import run_c4_replay  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=ROOT / "data/mock_f3_trace.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/replay_report.json")
    args = parser.parse_args()
    report = run_c4_replay(args.trace)
    report["hardware_connection"] = False
    report["lowcmd_published"] = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
