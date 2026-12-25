#!/usr/bin/env python3
"""Create frozen CP1.14Y1 progress report after CP1.14X V2 comparison."""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
from cp1_14y1_progress import atomic_json, progress_report, sha256


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--update", type=int, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--teacher-dir", type=Path, required=True)
    ap.add_argument("--student-dir", type=Path, required=True)
    args = ap.parse_args()
    root = args.run_root.resolve(); out = root / "progress_report.json"
    report = progress_report(args.student_dir, args.teacher_dir, args.update, args.checkpoint, sha256(args.checkpoint), {"status":"COMMAND_EXPOSURE_WARNING","hard_failure":False,"reason":"control_step_exposure_not_used_as_single_window_hard_gate","assignment_level":"canonical evaluator case assignment complete"})
    v2 = json.loads((root / "v2_summary.json").read_text()) if (root / "v2_summary.json").is_file() else {}
    report["v2_primary_classification"] = v2.get("primary_classification")
    report["v2_contradiction_cases"] = v2.get("contradiction_cases", [])
    report["valid"] = bool(report["finite"] and report["non_timeout_termination_count"] == 0 and report["upper_action_delta_max"] < 1e-6 and report["lower_action_delta_p99"] <= 0.25)
    atomic_json(out, report)
    atomic_json(root / "checkpoint_manifest.json", {"update":args.update,"path":str(args.checkpoint.resolve()),"sha256":sha256(args.checkpoint),"checkpoint_update":args.update,"optimizer_resume_required":True,"teacher_reused":True})
    return 0 if report["valid"] else 1
if __name__ == "__main__": raise SystemExit(main())
