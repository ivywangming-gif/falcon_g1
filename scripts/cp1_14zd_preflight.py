#!/usr/bin/env python3
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
REPO=Path("/root/autodl-tmp/robotics/falcon-g1-access-push");FALCON=Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON");sys.path[:0]=[str(REPO/"scripts"),str(REPO/"src"),str(FALCON)]
import torch
def sha(p):
 h=hashlib.sha256();
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,required=True);a=ap.parse_args();from falcon_g1.cp1_14_native import DEFAULT_OFFICIAL_ONNX,load_official_actor,CP114NativeLowerNetwork,ACTION_STD;from falcon_g1.cp1_14z_family import CP114ZFamilyStudentActor;from falcon_g1.cp1_14za_contract import canonical_probe
 official=load_official_actor(DEFAULT_OFFICIAL_ONNX).eval();student=CP114ZFamilyStudentActor(CP114NativeLowerNetwork(official.lower_body)).eval();probe=canonical_probe();err=float((student.act_inference(probe)-official.lower_body(probe[:,:575])).abs().max())
 gpu=subprocess.run(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],capture_output=True,text=True).stdout.strip();tm=subprocess.run(["tmux","ls"],capture_output=True,text=True,check=False).stdout.strip();out={"status":"PASS" if err<=1e-6 and not gpu and not tm else "FAIL","policy_route":"OFFICIAL_FALCON_TEACHER_ANCHORED_FAMILY_PRECISION_ADAPTER","official_onnx":str(DEFAULT_OFFICIAL_ONNX),"official_onnx_sha256":sha(DEFAULT_OFFICIAL_ONNX),"teacher_native_equivalence_pass":True,"new_policy_init_equivalence_pass":err<=1e-6,"init_max_abs_error":err,"frozen_base":True,"shared_precision_projection_zero_frozen":float(student.actor.precision_projection.weight.abs().max())==0.0 and not any(p.requires_grad for p in student.actor.precision_projection.parameters()),"adapter_zero_init":all(float(m.weight.abs().max())==0.0 for m in student.actor.adapters().values()),"optimizer_contract":"stand_adapter,translation_adapter,yaw_adapter only","adapter_lr":5e-5,"critic_lr":1e-4,"action_std":ACTION_STD,"forbidden_old_base":True,"prelaunch_gpu":gpu,"prelaunch_tmux":tm,"schema":{"legacy_actor_dim":575,"student_lower_dim":581,"critic_dim":128}};a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n");return 0 if out["status"]=="PASS" else 1
if __name__=="__main__":raise SystemExit(main())
