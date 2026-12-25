#!/usr/bin/env python3
"""S2L 512-env lower-robustness pilot with three canaries every 10 updates."""
from __future__ import annotations
import argparse, json, subprocess, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
WORKER = REPO / "scripts/s2l_train_worker.py"

def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

def child(root, label, mode, envs, iterations, rho, kind="train", resume=None, timeout=1800):
    log = root / "commands" / f"{label}.log"
    argv = [str(PYTHON), str(WORKER), "--run-root", str(root), "--label", label,
            "--mode", mode, "--num-envs", str(envs), "--iterations", str(iterations),
            "--rho", str(rho), "--canary-kind", kind, "--seed", "42"]
    if resume is not None: argv += ["--resume", str(resume)]
    rec = {"argv": argv, "started_unix_s": time.time(), "log": str(log)}; write(root / "commands" / f"{label}.json", rec)
    with log.open("w") as stream: rc = subprocess.run(argv, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout).returncode
    rec.update({"returncode": rc, "finished_unix_s": time.time()}); write(root / "commands" / f"{label}.json", rec)
    path = root / "training" / label / "worker_result.json"; result = json.loads(path.read_text()) if path.is_file() else {}
    if result.get("status") != "PASS": raise RuntimeError(f"S2L_CHILD_FAILED:{label}:rc={rc}:{result.get('error','')}")
    return result

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--smoke-checkpoint", type=Path, required=True); ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--start-updates", type=int, default=2); ap.add_argument("--max-updates", type=int, default=100)
    ap.add_argument("--rho", type=float, default=.1); args = ap.parse_args()
    root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    current = args.smoke_checkpoint.resolve(); current_updates = args.start_updates; rho = args.rho
    write(root / "S2L_CAMPAIGN_SPEC.json", {"campaign": "S2L_UPPER_INTERVENTION_ROBUST_LOWER_V1",
        "official_initialization": True, "s2j_checkpoint_loaded": False, "s2k_checkpoint_loaded": False,
        "upper_actor": "not used; deterministic zero residual", "lower_trainable": True,
        "command": [0.3, 0.0, 0.0], "walking_flag": 1, "box": False, "contact": False, "force": False,
        "num_envs": args.num_envs, "canary_every_updates": 10, "initial_rho": rho,
        "transition_s": 1.5, "nominal_kl_anchor": "only near-nominal references, lambda=.10"})
    rows=[]; first_push=None
    # Evaluate the post-smoke policy before expanding the curriculum.
    for kind in ("nominal", "random", "push"):
        c=child(root, f"canary_u000_{kind}", "canary", 1, 1, rho, kind, current, timeout=600)
        rows.append({"update":0,"rho":rho,"kind":kind,"metrics":c["canary"],"checkpoint":str(current)})
        if kind == "push" and c["canary"].get("pass"): first_push=0
    if not all(r["metrics"].get("pass",False) for r in rows if r["kind"] in ("nominal","random")):
        write(root / "campaign_status.json", {"status":"STOPPED_CANARY_FAIL","reason":"initial_nominal_or_random_fail","rows":rows}); return
    write(root / "s2l_progress.json", {"status":"RUNNING","rows":rows,"rho":rho})
    for target in range(10, args.max_updates+1, 10):
        trained=child(root,f"train_to_u{target:03d}","train",args.num_envs,target-current_updates,rho,"train",current,timeout=2400)
        current=Path(trained["checkpoint"]["checkpoint"]).resolve(); current_updates=target
        case=[]
        for kind in ("nominal","random","push"):
            c=child(root,f"canary_u{target:03d}_{kind}","canary",1,1,rho,kind,current,timeout=600)
            row={"update":target,"rho":rho,"kind":kind,"metrics":c["canary"],"checkpoint":str(current)}; rows.append(row); case.append(row)
            if kind=="push" and first_push is None and c["canary"].get("pass"): first_push=target
        nominal_random_ok=all(x["metrics"].get("pass",False) for x in case if x["kind"] in ("nominal","random"))
        write(root / "s2l_progress.json", {"status":"RUNNING","rows":rows,"last_update":target,"rho":rho,"first_push_stable_update":first_push})
        if not nominal_random_ok:
            write(root / "campaign_status.json", {"status":"STOPPED_CANARY_FAIL","reason":"nominal_or_random_fail","rows":rows,"last_update":target,"first_push_stable_update":first_push}); return
        # Push is held-out: it does not enter training or gate rho expansion.
        rho=min(1.0, round(rho+0.1,3))
    write(root / "campaign_status.json", {"status":"COMPLETE_100_UPDATES","rows":rows,"last_update":current_updates,"rho":rho,"first_push_stable_update":first_push})

if __name__ == "__main__": main()
