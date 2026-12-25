#!/usr/bin/env python3
"""Atomic status and 30-second heartbeat writer for CP1.12."""

from __future__ import annotations
import argparse, json, subprocess, time
from pathlib import Path


def load(path):
    try: return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError): return {}


def atomic(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n"); temporary.replace(path)


def gpu():
    query = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=False)
    rows=[]
    for line in query.stdout.splitlines():
        try:
            pid, memory = (item.strip() for item in line.split(",", 1)); rows.append({"pid": int(pid), "used_memory_mib": float(memory)})
        except ValueError: pass
    return rows


def main():
    parser=argparse.ArgumentParser(); sub=parser.add_subparsers(dest="command", required=True)
    update=sub.add_parser("update"); update.add_argument("--path",type=Path,required=True); update.add_argument("--status",required=True); update.add_argument("--stage",required=True); update.add_argument("--current-update",type=int,default=0); update.add_argument("--latest-checkpoint",default=""); update.add_argument("--reason",default="")
    beat=sub.add_parser("heartbeat"); beat.add_argument("--status-path",type=Path,required=True); beat.add_argument("--heartbeat-path",type=Path,required=True); beat.add_argument("--peak-path",type=Path,required=True); beat.add_argument("--worker-status",type=Path)
    args=parser.parse_args(); now=time.time()
    if args.command == "update":
        payload=load(args.path); payload.update(updated_unix=now,status=args.status,stage=args.stage,current_update=args.current_update,latest_checkpoint=args.latest_checkpoint or None,reason=args.reason or None); atomic(args.path,payload); return 0
    status=load(args.status_path); worker=load(args.worker_status) if args.worker_status else {}
    if worker:
        status["current_update"] = worker.get("updates_completed", status.get("current_update",0)); status["latest_checkpoint"] = worker.get("latest_checkpoint",status.get("latest_checkpoint")); status["worker_status"] = worker.get("status"); status["updated_unix"] = now; atomic(args.status_path,status)
    processes=gpu(); memory=sum(row["used_memory_mib"] for row in processes); peak=max(float(load(args.peak_path).get("gpu_peak_memory_mib",0)),memory); atomic(args.peak_path,{"gpu_peak_memory_mib":peak})
    atomic(args.heartbeat_path,{"heartbeat_unix":now,"stage":status.get("stage"),"current_update":status.get("current_update"),"latest_checkpoint":status.get("latest_checkpoint"),"worker_status":status.get("worker_status"),"gpu_processes":processes,"gpu_memory_mib":memory,"gpu_peak_memory_mib":peak})
    return 0


if __name__ == "__main__": raise SystemExit(main())
