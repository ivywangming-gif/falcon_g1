#!/usr/bin/env python3
"""S2J rho curriculum supervisor: 512-env chunks with continuous canaries."""
from __future__ import annotations
import argparse, json, subprocess, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
WORKER = REPO / "scripts/s2j_train_worker.py"

def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

def child(root, label, mode, envs, iterations, rho, resume=None, timeout=3600):
    log = root / "commands" / f"{label}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    argv = [str(PYTHON), str(WORKER), "--run-root", str(root), "--label", label,
            "--mode", mode, "--num-envs", str(envs), "--iterations", str(iterations),
            "--rho-max", str(rho), "--seed", "42", "--lower-lr", "1e-5",
            "--upper-lr", "5e-5", "--critic-lr", "1e-4"]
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
    if rc != 0 and result.get("status") != "PASS":
        raise RuntimeError(f"S2J_CHILD_FAILED:{label}:{rc}")
    if result.get("status") != "PASS":
        raise RuntimeError(f"S2J_WORKER_FAIL:{label}")
    return result

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--max-updates", type=int, default=40)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--start-updates", type=int, default=0)
    args = ap.parse_args()
    root = args.run_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    current = args.resume.resolve() if args.resume is not None else None
    current_updates = int(args.start_updates)
    write(root / "S2J_CAMPAIGN_SPEC.json", {
        "campaign": "S2J_DUAL_AGENT_PUSH_POSE_PRETRAIN_V1",
        "official_initialization": True, "box": False, "contact": False, "force": False,
        "command": [0.3, 0.0, 0.0], "walking_flag": 1, "num_envs": args.num_envs,
        "rho_start": 0.1, "rho_increment": 0.1, "canary_every_updates": 10,
        "max_updates": args.max_updates, "start_updates": current_updates, "resume": str(current) if current else None,
        "lower_lr": 1e-5, "upper_lr": 5e-5,
        "critic_lr": 1e-4, "reference": "partial-pose task-space DLS, rate-limited",
    })
    rows = []
    for target in range(10, args.max_updates + 1, 10):
        rho = round(target / 100.0, 3)
        label = f"rho{int(rho*100):03d}_to{target:03d}"
        train = child(root, label, "train", args.num_envs, target-current_updates, rho, current, timeout=3600)
        current = Path(train["checkpoint"]["checkpoint"]).resolve()
        current_updates = target
        can_label = f"canary_rho{int(rho*100):03d}_u{target:03d}"
        can = child(root, can_label, "canary", 1, 1, rho, current, timeout=600)
        metrics = can["canary"]
        row = {"update": target, "rho_max": rho, "checkpoint": str(current), "canary": metrics}
        rows.append(row)
        write(root / "s2j_progress.json", {"status": "RUNNING", "rows": rows, "rho_max": rho, "checkpoint": str(current)})
        if not metrics.get("continuous", False):
            write(root / "campaign_status.json", {"status": "STOPPED_CANARY_FAIL", "rows": rows, "rho_max": rho, "checkpoint": str(current)})
            return
    write(root / "campaign_status.json", {"status": "COMPLETE_40_UPDATES", "rows": rows, "rho_max": round(args.max_updates/100.0,3), "checkpoint": str(current)})

if __name__ == "__main__":
    main()
