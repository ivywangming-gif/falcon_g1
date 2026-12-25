#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,os,signal,subprocess
from datetime import datetime,timezone
from pathlib import Path

PYTHON=Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
REPO=Path(__file__).resolve().parents[1]
def put(path,payload):
    tmp=path.with_suffix(path.suffix+".tmp"); tmp.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n"); tmp.replace(path)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--run-root",type=Path,required=True); ap.add_argument("--video-root",type=Path,required=True); ap.add_argument("--status-path",type=Path,required=True); ap.add_argument("--heartbeat-path",type=Path,required=True); ap.add_argument("--upper-target-values",type=Path,required=True); args=ap.parse_args()
    run=args.run_root.resolve(); run.mkdir(parents=True,exist_ok=True); log_path=run/"canary.log"
    cmd=[str(PYTHON),str(REPO/"scripts/cp1_25case_video_sweep.py"),"--run-root",str(run),"--video-root",str(args.video_root.resolve()),"--status-path",str(args.status_path.resolve()),"--heartbeat-path",str(args.heartbeat_path.resolve()),"--upper-target-values",str(args.upper_target_values.resolve())]
    env=dict(os.environ,PYTHONPATH=str(REPO/"src"),XDG_CACHE_HOME=str(REPO/".cache/xdg"),PIP_CACHE_DIR=str(REPO/".cache/pip"),TMPDIR=str(REPO/".cache/tmp"))
    (run/"launch_command.txt").write_text(json.dumps(cmd)+"\n")
    state={"STATUS":"LAUNCHED","BASELINE":"CP1_STANDALONE_GROUNDED_FALCON_PORT","POLICY":"OFFICIAL_ONNX","CURRENT_STAGE":"WORKER_STARTING","DRIVER_PID":os.getpid(),"LOG":str(log_path),"RUN_ROOT":str(run),"VIDEO_ROOT":str(args.video_root.resolve())}
    put(args.status_path,state)
    with log_path.open("w",buffering=1) as log:
        worker=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        put(args.status_path,{**state,"GPU_WORKER_PID":worker.pid,"CURRENT_STAGE":"WORKER_RUNNING"})
        put(args.heartbeat_path,{"timestamp_utc":datetime.now(timezone.utc).isoformat(),"pid":os.getpid(),"phase":"WORKER_RUNNING","worker_pid":worker.pid})
        try:
            rc=worker.wait(timeout=3600)
        except subprocess.TimeoutExpired:
            put(args.status_path,{**state,"GPU_WORKER_PID":worker.pid,"STATUS":"INVALID","CURRENT_STAGE":"TIMEOUT_15_MIN"})
            try: os.kill(worker.pid,signal.SIGUSR1)
            except ProcessLookupError: pass
            try: os.killpg(os.getpgid(worker.pid),signal.SIGTERM)
            except ProcessLookupError: pass
            rc=worker.wait(timeout=30)
        final={**state,"GPU_WORKER_PID":worker.pid,"RETURN_CODE":rc,
               "STATUS":"CANARY_COMPLETE" if rc==0 else "CANARY_FAILED",
               "CURRENT_STAGE":"STOPPED_AFTER_25_CASE_SWEEP" if rc==0 else "STOPPED_WITH_ERROR"}
        put(args.status_path,final)
        put(args.heartbeat_path,{"timestamp_utc":datetime.now(timezone.utc).isoformat(),"pid":os.getpid(),"phase":final["CURRENT_STAGE"],"worker_pid":worker.pid,"return_code":rc})
    return rc
if __name__=="__main__": raise SystemExit(main())
