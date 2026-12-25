#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
from falcon_g1.cp1_12_baseline_gate import evaluate_baseline

def atomic(path, payload):
    temporary=path.with_suffix(path.suffix+".tmp"); temporary.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n"); temporary.replace(path)
def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--baseline",type=Path,required=True); parser.add_argument("--worker-status",type=Path,required=True); parser.add_argument("--expected-cases",required=True); parser.add_argument("--output",type=Path,required=True); args=parser.parse_args()
    result=evaluate_baseline(json.loads(args.baseline.read_text()),json.loads(args.worker_status.read_text()),[name for name in args.expected_cases.split(",") if name]); args.output.parent.mkdir(parents=True,exist_ok=True); atomic(args.output,result)
    return 0 if result["TRAINING_RESTART_ELIGIBLE"]=="YES" else 1
if __name__=="__main__": raise SystemExit(main())
