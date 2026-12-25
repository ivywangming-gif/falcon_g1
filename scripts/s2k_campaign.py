#!/usr/bin/env python3
"""S2K bounded pilot supervisor with 5-update continuous canaries."""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
WORKER = REPO / "scripts/s2k_train_worker.py"


def write(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def child(root: Path, label: str, mode: str, envs: int, iterations: int, beta: float,
          resume: Path | None = None, timeout: int = 1800):
    log = root / "commands" / f"{label}.log"
    argv = [str(PYTHON), str(WORKER), "--run-root", str(root), "--label", label,
            "--mode", mode, "--num-envs", str(envs), "--iterations", str(iterations),
            "--beta", str(beta), "--seed", "42"]
    if resume is not None:
        argv += ["--resume", str(resume)]
    rec = {"argv": argv, "started_unix_s": time.time(), "log": str(log)}
    write(root / "commands" / f"{label}.json", rec)
    with log.open("w") as stream:
        rc = subprocess.run(argv, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout).returncode
    rec.update({"returncode": rc, "finished_unix_s": time.time()})
    write(root / "commands" / f"{label}.json", rec)
    result_path = root / "training" / label / "worker_result.json"
    result = json.loads(result_path.read_text()) if result_path.is_file() else {}
    if result.get("status") != "PASS":
        raise RuntimeError(f"S2K_CHILD_FAILED:{label}:rc={rc}:{result.get('error','')}")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--beta", type=float, default=0.02)
    ap.add_argument("--smoke-checkpoint", type=Path, required=True)
    ap.add_argument("--start-updates", type=int, default=2)
    ap.add_argument("--max-updates", type=int, default=20)
    ap.add_argument("--num-envs", type=int, default=512)
    args = ap.parse_args()
    root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    current = args.smoke_checkpoint.resolve(); current_updates = int(args.start_updates)
    spec = {
        "campaign": "S2K_RESIDUAL_LOWER_PUSH_POSTURE_ADAPTATION",
        "official_initialization": True, "s2j_checkpoint_loaded": False,
        "box": False, "contact": False, "force": False,
        "command": [0.3, 0.0, 0.0], "walking_flag": 1, "num_envs": args.num_envs,
        "beta": args.beta, "canary_every_updates": 5, "max_updates": args.max_updates,
        "lower_action": "clip(a_FALCON + beta*tanh(delta_aL),[-1,1])",
        "upper_action": "frozen recovered FALCON actor", "q_ref": "fixed symmetric task-space DLS, smooth/rate-limited",
        "smoke_checkpoint": str(current),
    }
    write(root / "S2K_CAMPAIGN_SPEC.json", spec)
    rows = []
    # update 0 is the deterministic beta=0-style canary from the smoke model
    # (the residual is still at its zero initialization at this point).
    can0 = child(root, "canary_u000", "canary", 1, 1, args.beta, current)
    rows.append({"update": 0, "checkpoint": str(current), "canary": can0["canary"]})
    write(root / "s2k_progress.json", {"status": "RUNNING", "rows": rows})
    if can0["canary"].get("fall", False):
        write(root / "campaign_status.json", {"status": "STOPPED_CANARY_FAIL", "reason": "update0_fall", "rows": rows})
        return
    for target in range(5, int(args.max_updates) + 1, 5):
        n = target - current_updates
        trained = child(root, f"train_to_u{target:03d}", "train", args.num_envs, n, args.beta, current)
        current = Path(trained["checkpoint"]["checkpoint"]).resolve(); current_updates = target
        can = child(root, f"canary_u{target:03d}", "canary", 1, 1, args.beta, current)
        row = {"update": target, "checkpoint": str(current), "canary": can["canary"],
               "train": trained.get("smoke_or_train", {})}
        rows.append(row)
        write(root / "s2k_progress.json", {"status": "RUNNING", "rows": rows, "last_update": target})
        # The requested hard stop is based on actual canary deterioration, not
        # on a reward threshold or an early training success gate.
        if can["canary"].get("fall", False) or can["canary"].get("root_vx_last2s_mps", 0.0) > 0.6:
            write(root / "campaign_status.json", {"status": "STOPPED_CANARY_FAIL", "rows": rows,
                                                     "reason": "fall_or_root_overspeed", "last_update": target})
            return
    write(root / "campaign_status.json", {"status": "COMPLETE_20_UPDATES", "rows": rows,
                                             "checkpoint": str(current), "last_update": current_updates})


if __name__ == "__main__":
    main()
