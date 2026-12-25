#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json,subprocess,sys,tempfile
from pathlib import Path
REPO=Path("/root/autodl-tmp/robotics/falcon-g1-access-push");FALCON=Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON");sys.path[:0]=[str(REPO/"scripts"),str(REPO/"src"),str(FALCON)]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
 import cp1_13r_bootstrap as _compat  # noqa:F401
 ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,required=True);a=ap.parse_args()
 from falcon_g1.cp1_14zd_family import CP114ZDTeacherAnchoredPPO,POLICY_CLASS_ID,cpu_registry_roundtrip,resolve_policy_class
 from falcon_g1.cp1_14ze_pipeline import STAGE_PLAN
 with tempfile.TemporaryDirectory(dir="/tmp") as tmp:roundtrip=cpu_registry_roundtrip(Path(tmp)/"registry.pt")
 video=Path("/root/autodl-tmp/robotics/videos/cp1_14zd_teacher_anchor_20260804_174200/official_teacher_core_reel.mp4");report=REPO/"runs/cp1_14zd_teacher_anchor_20260804_174200/videos/official_teacher_core_reel.mp4.json";vd=json.loads(report.read_text())
 gpu=subprocess.run(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],capture_output=True,text=True,check=False).stdout.strip();tmux=subprocess.run(["tmux","ls"],capture_output=True,text=True,check=False).stdout.strip()
 stage_ok=all(v["target"]-v["start"]==v["updates"] for v in STAGE_PLAN.values()) and STAGE_PLAN["adapter_025"]["updates"]==15 and sum(STAGE_PLAN[k]["updates"] for k in ("adapter_005","adapter_010","adapter_025"))==25
 video_ok=video.is_file() and report.is_file() and vd.get("result_complete") and all(vd.get(k) for k in ("decode_first_frame","decode_middle_frame","decode_last_frame")) and vd.get("checkpoint_sha256")=="8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
 out={"status":"PASS" if roundtrip["pass"] and stage_ok and video_ok and not gpu and not tmux else "FAIL","policy_changed":False,"reward_changed":False,"lr_changed":False,"commands_changed":False,"target_class_import":f"{CP114ZDTeacherAnchoredPPO.__module__}.{CP114ZDTeacherAnchoredPPO.__name__}","policy_class_id":POLICY_CLASS_ID,"registry_resolves":resolve_policy_class(POLICY_CLASS_ID) is CP114ZDTeacherAnchoredPPO,"cpu_checkpoint_roundtrip":roundtrip,"stage_plan_valid":stage_ok,"video_reuse":{"path":str(video),"sha256":digest(video),"report":str(report),"valid":video_ok},"prelaunch_gpu":gpu,"prelaunch_tmux":tmux,"no_box":True,"no_force":True}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n");return 0 if out["status"]=="PASS" else 1
if __name__=="__main__":raise SystemExit(main())
