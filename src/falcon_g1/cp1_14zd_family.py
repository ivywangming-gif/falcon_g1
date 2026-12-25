"""Teacher-anchored family PPO and CP1.14ZE checkpoint registry."""
from __future__ import annotations
from pathlib import Path
from typing import Type
import torch
from falcon_g1.cp1_14_native import CP114NativePPO, optimizer_group_metadata
from falcon_g1.cp1_14z_family import CP114ZFamilyPPO
TEACHER_ANCHORED_VERSION = "CP1_14ZD_TEACHER_ANCHORED_V1"
POLICY_CLASS_ID = "OFFICIAL_TEACHER_ANCHORED_FAMILY_ADAPTER_V1"
ADAPTER_LR = 5e-5
class CP114ZDTeacherAnchoredPPO(CP114ZFamilyPPO):
    def _setup_models_and_optimizer(self):
        super()._setup_models_and_optimizer()
        optimizer=self.actor_optimizers["lower_body"]
        for group in optimizer.param_groups: group["lr"]=ADAPTER_LR
        self.actor_learning_rates["lower_body"]=ADAPTER_LR
        self._module_metadata["family_contract_version"]=TEACHER_ANCHORED_VERSION
        self._module_metadata["lower_body"].update({"adapter_lr":ADAPTER_LR,"role":"OFFICIAL_TEACHER_FROZEN_BASE_WITH_FAMILY_ADAPTERS","param_groups":optimizer_group_metadata(optimizer)})
        self._teacher_anchor_initialized=True
    def save(self,path,infos=None):
        """Save uncommitted data; validation is committed in an atomic sidecar manifest."""
        super().save(path,infos)
        payload=torch.load(path,map_location="cpu",weights_only=False)
        payload.update({"family_contract_version":TEACHER_ANCHORED_VERSION,"checkpoint_role":"TEACHER_ANCHORED_FAMILY_ADAPTER","policy_class_id":POLICY_CLASS_ID,"critic_warmup_complete":False,"checkpoint_validated":False})
        payload.setdefault("adapter_metadata",{}).update({"lr":ADAPTER_LR,"parent_route":"OFFICIAL_FALCON_TEACHER","parent_update":0,"parent_sha256":self.official_onnx_sha256,"teacher_anchored":True,"critic_warmup_complete":False,"checkpoint_validated":False})
        payload["module_metadata"]=self.module_metadata()
        phase=getattr(self,"resume_metadata",{})
        payload["adapter_update"]=int(phase.get("adapter_update",payload.get("adapter_update",payload.get("iter",0))))
        payload["critic_warmup_updates"]=int(phase.get("critic_warmup_updates",0))
        payload["training_phase"]=phase.get("training_phase","adapter")
        torch.save(payload,path)
    def load(self,path):
        payload=torch.load(path,map_location="cpu",weights_only=False)
        if resolve_policy_class(payload.get("policy_class_id")) is not type(self): raise ValueError("ZD_POLICY_CLASS_ID_REJECTED")
        if payload.get("family_contract_version")!=TEACHER_ANCHORED_VERSION or payload.get("checkpoint_role")!="TEACHER_ANCHORED_FAMILY_ADAPTER": raise ValueError("ZD_CHECKPOINT_ROUTE_REJECTED")
        result=CP114NativePPO.load(self,path)
        self.parent_update=int(payload.get("adapter_metadata",{}).get("parent_update",0));self._parent_initialized=True;self._reset_contract_hashes();return result
POLICY_CLASS_REGISTRY: dict[str,Type[CP114NativePPO]]={POLICY_CLASS_ID:CP114ZDTeacherAnchoredPPO}
def resolve_policy_class(class_id:str|None)->Type[CP114NativePPO]:
    try:return POLICY_CLASS_REGISTRY[str(class_id)]
    except KeyError as exc:raise ValueError(f"unknown policy class id: {class_id}") from exc
def cpu_registry_roundtrip(path:Path)->dict:
    path=Path(path).resolve();payload={"policy_class_id":POLICY_CLASS_ID,"fixture_tensor":torch.arange(8,dtype=torch.float32)};torch.save(payload,path);loaded=torch.load(path,map_location="cpu",weights_only=False);resolved=resolve_policy_class(loaded["policy_class_id"]);error=float((loaded["fixture_tensor"]-payload["fixture_tensor"]).abs().max());return {"policy_class_id":loaded["policy_class_id"],"resolved_class":f"{resolved.__module__}.{resolved.__name__}","roundtrip_error":error,"pass":resolved is CP114ZDTeacherAnchoredPPO and error==0.0}
