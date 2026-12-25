"""Single-source lifecycle plan and checkpoint validation for CP1.14ZE."""
from __future__ import annotations
import hashlib,json,os
from pathlib import Path
import torch
from falcon_g1.cp1_14zd_family import POLICY_CLASS_ID,resolve_policy_class
STAGE_PLAN={
 "critic_warmup":{"start":0,"target":5,"updates":5},
 "adapter_005":{"start":0,"target":5,"updates":5},
 "adapter_010":{"start":5,"target":10,"updates":5},
 "adapter_025":{"start":10,"target":25,"updates":15},
 "adapter_040":{"start":25,"target":40,"updates":15},
 "adapter_060":{"start":40,"target":60,"updates":20},
 "adapter_100":{"start":60,"target":100,"updates":40},
}
CANARY_STAGE_PLAN={"critic_warmup":{"start":0,"target":1,"updates":1},"adapter_001":{"start":0,"target":1,"updates":1}}
def stage_spec(name,canary=False):
 plan=CANARY_STAGE_PLAN if canary else STAGE_PLAN
 if name not in plan:raise ValueError(f"unknown stage: {name}")
 spec=dict(plan[name])
 if spec["target"]-spec["start"]!=spec["updates"]:raise ValueError(f"invalid stage delta: {name}")
 return spec
def sha256(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as stream:
  for chunk in iter(lambda:stream.read(1024*1024),b""):h.update(chunk)
 return h.hexdigest()
def atomic_json(path,payload):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f".tmp.{os.getpid()}");tmp.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n");os.replace(tmp,path)
def validate_checkpoint(path,*,stage,actor_hash_before,adapter_hashes_before,critic_hashes_before,warmup):
 from falcon_g1.cp1_14_native import state_dict_sha256
 from falcon_g1.cp1_14za_contract import adapter_parameter_hashes,build_actor_from_payload,canonical_probe
 path=Path(path).resolve();payload=torch.load(path,map_location="cpu",weights_only=False)
 resolve_policy_class(payload.get("policy_class_id"))
 required=("critic_model_state_dict","critic_optimizer_state_dict","student_lower_actor_state_dict","adapter_optimizer_state_dict","adapter_state_dict")
 missing=[key for key in required if key not in payload]
 actor=build_actor_from_payload(payload);loaded_hash=state_dict_sha256(actor)
 loaded_adapters=adapter_parameter_hashes(actor.actor)
 def mapping_hash(state):
  h=hashlib.sha256()
  for name,value in state.items():h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
  return h.hexdigest()
 loaded_critics={key:mapping_hash(value) for key,value in payload["critic_model_state_dict"].items()}
 probe=canonical_probe("cpu")
 with torch.inference_mode():loaded_actions=actor.act_inference(probe);clone=build_actor_from_payload(payload);roundtrip=float((loaded_actions-clone.act_inference(probe)).abs().max())
 actor_unchanged=loaded_hash==actor_hash_before
 adapter_changed={key:loaded_adapters[key]!=adapter_hashes_before[key] for key in loaded_adapters}
 critic_changed={key:loaded_critics[key]!=critic_hashes_before[key] for key in loaded_critics}
 valid=(not missing and payload.get("checkpoint_validated") is False and payload.get("critic_warmup_complete") is False and roundtrip<=1e-6 and all(critic_changed.values()))
 if warmup:valid=valid and actor_unchanged and not any(adapter_changed.values())
 manifest={"status":"PASS" if valid else "FAIL","checkpoint":str(path),"checkpoint_sha256":sha256(path),"checkpoint_absolute":path.is_absolute(),"policy_class_id":POLICY_CLASS_ID,"stage":stage,"critic_warmup_complete":bool(valid and warmup),"checkpoint_validated":bool(valid),"checkpoint_payload_committed_flags_false":payload.get("checkpoint_validated") is False and payload.get("critic_warmup_complete") is False,"required_missing":missing,"actor_hash_before":actor_hash_before,"actor_hash_after":loaded_hash,"actor_unchanged":actor_unchanged,"adapter_hashes_before":adapter_hashes_before,"adapter_hashes_after":loaded_adapters,"adapter_changed":adapter_changed,"critic_hashes_before":critic_hashes_before,"critic_hashes_after":loaded_critics,"critic_changed":critic_changed,"checkpoint_roundtrip_max_abs_error":roundtrip}
 return manifest
