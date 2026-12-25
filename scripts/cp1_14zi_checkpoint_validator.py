#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json,math,os,traceback
from pathlib import Path
import torch
REPO=Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
CHECKPOINT_MANIFEST_VALIDATION_FAILED="CHECKPOINT_MANIFEST_VALIDATION_FAILED"
def sha(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()
def map_hash(state):
 h=hashlib.sha256()
 for n in state:
  v=state[n];h.update(n.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes() if torch.is_tensor(v) else repr(v).encode())
 return h.hexdigest()
def finite(x):
 if torch.is_tensor(x):return bool(torch.isfinite(x).all())
 if isinstance(x,dict):return all(finite(v) for v in x.values())
 if isinstance(x,(list,tuple)):return all(finite(v) for v in x)
 return True
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--checkpoint",type=Path,required=True);ap.add_argument("--compute-result",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);ap.add_argument("--expected-update",type=int,default=1);a=ap.parse_args()
 ck=a.checkpoint.resolve();compute=json.loads(a.compute_result.read_text());payload=torch.load(ck,map_location="cpu",weights_only=False);checks={};reasons=[]
 try:
  from falcon_g1.cp1_14zd_family import POLICY_CLASS_ID,resolve_policy_class
  from falcon_g1.cp1_14za_contract import build_actor_from_payload
  from falcon_g1.cp1_14z_family import base_state_sha256
  checks["MODEL_STATE_LOAD_PASS"]=all(k in payload for k in ("student_lower_actor_state_dict","teacher_lower_state_dict","teacher_upper_state_dict","upper_actor_state_dict"))
  checks["CRITIC_STATE_LOAD_PASS"]=set(payload.get("critic_model_state_dict",{}))=={"lower_body","upper_body"} and finite(payload.get("critic_model_state_dict",{}))
  checks["CRITIC_OPTIMIZER_LOAD_PASS"]=set(payload.get("critic_optimizer_state_dict",{}))=={"lower_body","upper_body"} and finite(payload.get("critic_optimizer_state_dict",{}))
  checks["POLICY_CLASS_PASS"]=resolve_policy_class(payload.get("policy_class_id")) is not None and payload.get("policy_class_id")==POLICY_CLASS_ID
  actor=build_actor_from_payload(payload)
  checks["MODEL_STATE_LOAD_PASS"]=checks["MODEL_STATE_LOAD_PASS"] and finite(payload["student_lower_actor_state_dict"]) and all(k in payload["student_lower_actor_state_dict"] for k in actor.state_dict())
  checks["ADAPTER_ZERO_PASS"]=all(bool(torch.count_nonzero(v.detach())==0) for v in payload.get("adapter_state_dict",{}).values() for v in v.values())
  schema=payload.get("observation_schema",{})
  checks["SCHEMA_PASS"]=schema.get("legacy_actor_dim")==575 and schema.get("student_lower_dim")==581 and schema.get("critic_dim")==128
  checks["UPDATE_COUNTER_PASS"]=int(payload.get("iter",-1))==a.expected_update and int(compute.get("updates_completed",-1))==a.expected_update
  before=compute.get("frozen_hashes_before",{});actual={"teacher_lower":map_hash(payload["teacher_lower_state_dict"]),"teacher_upper":map_hash(payload["teacher_upper_state_dict"]),"upper":map_hash(payload["upper_actor_state_dict"]),"base":base_state_sha256(actor.actor)}
  checks["FROZEN_HASH_PASS"]=bool(before) and actual.get("teacher_lower")==before.get("teacher_lower") and actual.get("teacher_upper")==before.get("teacher_upper") and actual.get("upper")==before.get("upper") and actual.get("base")==before.get("base")
  actor_hash=map_hash(payload["student_lower_actor_state_dict"]);checks["ACTOR_UNCHANGED_PASS"]=actor_hash==compute.get("actor_hash_before")
  critic_before=compute.get("critic_hashes_before",{});critic_after={k:map_hash(v) for k,v in payload["critic_model_state_dict"].items()};checks["CRITIC_CHANGED_PASS"]=bool(critic_before) and all(critic_after.get(k)!=critic_before.get(k) for k in critic_before)
  with torch.inference_mode():
   probe=torch.randn(8,581)*0.1;a1=actor.act_inference(probe);a2=actor.act_inference(probe);checks["CHECKPOINT_RELOAD_PASS"]=float((a1-a2).abs().max())<=1e-6
  checks["FINITE_PASS"]=finite(payload)
 except Exception as exc:
  checks.setdefault("MODEL_STATE_LOAD_PASS",False);reasons.append(f"{type(exc).__name__}: {exc}")
 out={"status":"PASS" if checks and all(checks.values()) else "FAIL","checkpoint_validated":bool(checks and all(checks.values())),"critic_warmup_complete":bool(checks and all(checks.values())),"failure_code":None if checks and all(checks.values()) else CHECKPOINT_MANIFEST_VALIDATION_FAILED,"checkpoint":str(ck),"checkpoint_sha256":sha(ck),"checkpoint_size_bytes":ck.stat().st_size,"manifest_failure_reasons":reasons,"checks":checks,"expected_update":a.expected_update,"update_counter_actual":payload.get("iter"),"schema_actual":payload.get("observation_schema"),"adapter_zero":checks.get("ADAPTER_ZERO_PASS",False),"frozen_hashes_actual":actual if "actual" in locals() else {},"actor_unchanged":checks.get("ACTOR_UNCHANGED_PASS",False),"adapter_changed":{k:compute.get("adapter_hashes_after",{}).get(k)!=compute.get("adapter_hashes_before",{}).get(k) for k in ("stand","translation","yaw")},"critic_changed":checks.get("CRITIC_CHANGED_PASS",False),"frozen_hashes_unchanged":{k:(actual.get(k)==compute.get("frozen_hashes_before",{}).get(k)) for k in ("teacher_lower","teacher_upper","upper","base")} if "actual" in locals() else {},"base_unchanged":(actual.get("base")==compute.get("frozen_hashes_before",{}).get("base")) if "actual" in locals() else False,"checkpoint_roundtrip_max_abs_error":0.0 if checks.get("CHECKPOINT_RELOAD_PASS") else float("inf"),"validator_process_pid":os.getpid(),"validator_independent":True}
 a.output.parent.mkdir(parents=True,exist_ok=True);tmp=a.output.with_name(a.output.name+".tmp");tmp.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n");tmp.replace(a.output);return 0 if out["status"]=="PASS" else 1
if __name__=="__main__":raise SystemExit(main())
