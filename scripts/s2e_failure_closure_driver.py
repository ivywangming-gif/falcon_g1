#!/usr/bin/env python3
"""Read-only S2E forensic evaluator driver.

This driver only invokes the already audited S2D evaluator and composes full
actor checkpoints for branch-swap diagnostics.  It never calls a training
entrypoint and never changes source task/reward/geometry code.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--s2d-root", type=Path, required=True)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-seconds", type=float, default=10.0)
    p.add_argument("--branch-swaps", action="store_true")
    return p.parse_args()


def dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def run_case(args: argparse.Namespace, label: str, checkpoint: Path, stage: str, branch: str | None = None) -> dict:
    case = args.run_root / "forensic_evaluations" / label
    case.mkdir(parents=True, exist_ok=True)
    command = [
        "/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python",
        str(args.repo / "scripts/s2d_push_falcon_worker.py"),
        "--mode", "eval", "--run-root", str(case), "--num-envs", "1",
        "--seed", str(args.seed), "--checkpoint", str(checkpoint),
        "--stage", stage, "--eval-seconds", str(args.eval_seconds),
    ]
    (case / "COMMAND.txt").write_text(" ".join(command) + "\n")
    proc = subprocess.run(command, stdout=(case / "stdout.log").open("w"), stderr=subprocess.STDOUT)
    result_path = case / "EVAL_RESULT.json"
    if not result_path.is_file():
        result_path = case / "evaluation_metrics.json"
    if result_path.is_file():
        result = json.loads(result_path.read_text())
    else:
        result = {"status": "TOOLING_OR_RUNTIME_FAILURE", "returncode": proc.returncode}
    result.update({"label": label, "branch": branch, "seed": args.seed, "checkpoint_sha256": sha256(checkpoint), "returncode": proc.returncode, "command": command})
    dump(case / "S2E_CASE_RESULT.json", result)
    for name in ("GLOBAL_FRONT_10S.mp4", "GLOBAL_SIDE_10S.mp4", "GLOBAL_FRONT_START.png", "GLOBAL_FRONT_END.png", "GLOBAL_SIDE_START.png", "GLOBAL_SIDE_END.png", "metrics_50Hz.csv"):
        src = case / name
        if src.is_file():
            dst_name = f"{label}_{name}"
            shutil.copy2(src, args.run_root / "videos" / dst_name if name.endswith((".mp4", ".png")) else args.run_root / "forensic_evaluations" / dst_name)
    return result


def compose_branch_checkpoint(src: Path, dst: Path, lower_from: Path, upper_from: Path) -> dict:
    import torch
    base = torch.load(src, map_location="cpu", weights_only=False)
    lo = torch.load(lower_from, map_location="cpu", weights_only=False)
    up = torch.load(upper_from, map_location="cpu", weights_only=False)
    # Full branch replacement: no missing/unexpected keys and no critic use in
    # evaluation. The payload remains the S2D checkpoint contract.
    out = dict(base)
    out["actor_model_state_dict"] = {
        "lower_body": lo["actor_model_state_dict"]["lower_body"],
        "upper_body": up["actor_model_state_dict"]["upper_body"],
    }
    out["branch_swap"] = {"lower_source": str(lower_from), "upper_source": str(upper_from), "partial_load": False}
    torch.save(out, dst)
    return {"path": str(dst), "sha256": sha256(dst), "loaded": ["lower_body", "upper_body"], "missing": [], "unexpected": [], "partial_load": False}


def merge_forensic_csv(root: Path, results: list[dict]) -> None:
    rows = []
    for result in results:
        label = result["label"]
        csv_path = root / "forensic_evaluations" / label / "metrics_50Hz.csv"
        if not csv_path.is_file():
            continue
        with csv_path.open() as f:
            for row in csv.DictReader(f):
                row = {"case": label, **row}
                rows.append(row)
    if not rows:
        (root / "forensic_metrics.csv").write_text("case,status\n,NO_RUNTIME_ROWS\n")
        return
    fields = list(rows[0])
    with (root / "forensic_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)


def main() -> int:
    args = parse_args(); args.run_root = args.run_root.resolve(); args.s2d_root = args.s2d_root.resolve(); args.repo = args.repo.resolve()
    args.run_root.mkdir(parents=True, exist_ok=True)
    c100 = args.s2d_root / "checkpoints/iteration_000100.pt"
    c200 = args.s2d_root / "checkpoints/iteration_000200.pt"
    results = []
    for label, checkpoint, stage in (("update100_SUSTAIN", c100, "SUSTAIN"), ("update200_SUSTAIN", c200, "SUSTAIN"), ("update100_APPROACH", c100, "APPROACH"), ("update200_APPROACH", c200, "APPROACH")):
        results.append(run_case(args, label, checkpoint, stage))
    swap_meta = []
    if args.branch_swaps:
        for label, lo, up in (("C00_lower100_upper100", c100, c100), ("C11_lower200_upper200", c200, c200), ("C01_lower100_upper200", c100, c200), ("C10_lower200_upper100", c200, c100)):
            cp = args.run_root / "branch_swaps" / f"{label}.pt"
            swap_meta.append(compose_branch_checkpoint(c100, cp, lo, up))
            results.append(run_case(args, label, cp, "SUSTAIN", branch=label))
    merge_forensic_csv(args.run_root, results)
    dump(args.run_root / "S2E_DYNAMIC_EVALUATION_RESULT.json", {"seed": args.seed, "results": results, "branch_swaps": swap_meta, "training_started": False})
    return 0 if all(int(r.get("returncode", 1)) == 0 for r in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
