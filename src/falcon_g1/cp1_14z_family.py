"""CP1.14Z model100-frozen lower actor with command-family isolated adapters."""
from __future__ import annotations
import copy, hashlib, json
from pathlib import Path
import torch
from torch import nn

from falcon_g1.cp1_14_native import (
    ACTION_STD, EXTRA_OBSERVATION_DIM, LEGACY_OBSERVATION_DIM, LOWER_ACTION_DIM,
    CP114FrozenUpperActor, CP114NativeLowerNetwork, CP114NativePPO, _GaussianActorBase,
    DEFAULT_OFFICIAL_ONNX, LOGGER_CONTRACT_VERSION, PPOCritic, file_sha256,
    load_official_actor, optimizer_group_metadata, state_dict_sha256,
)

FAMILY_CONTRACT_VERSION = "CP1_14Z_FAMILY_ISOLATED_ADAPTER_V1"
MODEL100 = Path("/root/autodl-tmp/robotics/falcon-g1-access-push/runs/cp1_14s_native_precision_logger_repaired_20260803_053843/formal/model_100.pt")
MODEL100_SHA = "c7eb3c581bf750f1d23a6c55fb664c3f45af1518fa8b717a363a345435d687e5"
FORBIDDEN_PARENT_NAMES = {"model_102.pt", "model_150.pt", "model_200.pt"}


def sha256(path: Path) -> str:
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()


def effective_command_from_observation(observation: torch.Tensor) -> torch.Tensor:
    if observation.shape[-1] != 581: raise ValueError("CP1.14Z requires 581-D student observation")
    frame=observation[..., :LEGACY_OBSERVATION_DIM][..., -115:]
    return torch.cat((frame[...,34:36],frame[...,32:33]),dim=-1)


def family_masks(command: torch.Tensor, eps: float=1e-6) -> dict[str,torch.Tensor]:
    translation=(command[...,:2].abs().amax(dim=-1,keepdim=True)>eps)
    yaw=(command[...,2:3].abs()>eps)
    stand=~(translation|yaw)
    return {"stand":stand.to(command.dtype),"translation":translation.to(command.dtype),"yaw":yaw.to(command.dtype)}


def isolated_extra(extra: torch.Tensor) -> dict[str,torch.Tensor]:
    if extra.shape[-1] != EXTRA_OBSERVATION_DIM: raise ValueError("CP1.14Z requires 6-D extra observation")
    translation=extra.clone(); translation[...,5]=0.0
    yaw=torch.zeros_like(extra); yaw[...,5]=extra[...,5]
    return {"stand":extra,"translation":translation,"yaw":yaw}


def base_state_sha256(module: nn.Module) -> str:
    h=hashlib.sha256()
    for prefix,child in (("legacy_projection",module.legacy_projection),("precision_projection",module.precision_projection)):
        for name,value in child.state_dict().items(): h.update(f"{prefix}.{name}".encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class CP114ZFamilyLowerNetwork(nn.Module):
    def __init__(self, base: CP114NativeLowerNetwork):
        super().__init__(); self.legacy_projection=copy.deepcopy(base.legacy_projection); self.precision_projection=copy.deepcopy(base.precision_projection)
        self.stand_adapter=nn.Linear(EXTRA_OBSERVATION_DIM,512,bias=False); self.translation_adapter=nn.Linear(EXTRA_OBSERVATION_DIM,512,bias=False); self.yaw_adapter=nn.Linear(EXTRA_OBSERVATION_DIM,512,bias=False)
        for adapter in self.adapters().values(): nn.init.zeros_(adapter.weight)
        for parameter in self.base_parameters(): parameter.requires_grad_(False)
    def family_adapter_modules(self): return {"stand":self.stand_adapter,"translation":self.translation_adapter,"yaw":self.yaw_adapter}
    def adapters(self): return self.family_adapter_modules()
    def base_parameters(self): return list(self.legacy_projection.parameters())+list(self.precision_projection.parameters())
    def adapter_parameters(self): return [p for adapter in self.adapters().values() for p in adapter.parameters()]
    def legacy_parameters(self): return self.legacy_projection.parameters()
    def precision_projection_norm(self): return torch.linalg.vector_norm(self.precision_projection.weight)
    def forward(self,observation:torch.Tensor)->torch.Tensor:
        legacy=observation[...,:LEGACY_OBSERVATION_DIM]; extra=observation[...,LEGACY_OBSERVATION_DIM:]; command=effective_command_from_observation(observation); masks=family_masks(command); inputs=isolated_extra(extra)
        first=self.legacy_projection[0](legacy)+self.precision_projection(extra)
        first=first+masks["stand"]*self.stand_adapter(inputs["stand"])+masks["translation"]*self.translation_adapter(inputs["translation"])+masks["yaw"]*self.yaw_adapter(inputs["yaw"])
        value=self.legacy_projection[1](first)
        for layer in self.legacy_projection[2:]: value=layer(value)
        return value


class CP114ZFamilyStudentActor(_GaussianActorBase):
    def __init__(self,base):
        super().__init__(LOWER_ACTION_DIM,ACTION_STD); self.actor=CP114ZFamilyLowerNetwork(base); self.std.requires_grad_(False)
    def family_adapter_modules(self): return self.actor.family_adapter_modules()


class CP114ZFamilyPPO(CP114NativePPO):
    def _setup_models_and_optimizer(self):
        official=load_official_actor(DEFAULT_OFFICIAL_ONNX).to(self.device).eval().requires_grad_(False)
        self.teacher_lower=copy.deepcopy(official.lower_body).to(self.device).eval().requires_grad_(False); self.teacher_upper=copy.deepcopy(official.upper_body).to(self.device).eval().requires_grad_(False)
        self.teacher_lower_sha256=state_dict_sha256(self.teacher_lower); self.teacher_upper_sha256=state_dict_sha256(self.teacher_upper); self.official_onnx_sha256=file_sha256(DEFAULT_OFFICIAL_ONNX)
        base=CP114NativeLowerNetwork(self.teacher_lower).to(self.device)
        self.actors={"lower_body":CP114ZFamilyStudentActor(base).to(self.device),"upper_body":CP114FrozenUpperActor(self.teacher_upper).to(self.device)}
        for actor in self.actors.values(): actor.eval()
        self.critics={key:PPOCritic(self.algo_obs_dim_dict,self.config.module_dict.critic).to(self.device) for key in self.keys}
        adapter=self.actors["lower_body"].actor; self.actor_learning_rates={"lower_body":1e-4}; self.critic_learning_rates={key:1e-4 for key in self.keys}
        self.actor_optimizers={"lower_body":torch.optim.AdamW([{"params":adapter.stand_adapter.parameters(),"lr":1e-4,"name":"stand_adapter"},{"params":adapter.translation_adapter.parameters(),"lr":1e-4,"name":"translation_adapter"},{"params":adapter.yaw_adapter.parameters(),"lr":1e-4,"name":"yaw_adapter"}],weight_decay=0.0)}
        self.critic_optimizers={key:torch.optim.AdamW(self.critics[key].parameters(),lr=1e-4,weight_decay=0.0) for key in self.keys}
        self._module_metadata={"logger_contract_version":LOGGER_CONTRACT_VERSION,"family_contract_version":FAMILY_CONTRACT_VERSION,"lower_body":{"role":"MODEL100_FROZEN_BASE_WITH_FAMILY_ADAPTERS","trainable":True,"optimizer_present":True,"frozen":False,"legacy_lr":0.0,"precision_projection_lr":0.0,"adapter_lr":1e-4,"param_groups":optimizer_group_metadata(self.actor_optimizers["lower_body"])},"upper_body":{"role":"FROZEN_UPPER","trainable":False,"optimizer_present":False,"frozen":True,"learning_rate_applicable":False},"teacher_lower":{"role":"FROZEN_TEACHER","trainable":False,"optimizer_present":False,"frozen":True,"learning_rate_applicable":False},"critic":{"role":"CRITIC","trainable":True,"optimizer_present":True,"frozen":False,"learning_rates":self.critic_learning_rates},"optimizer_registry":{"actor":["stand_adapter","translation_adapter","yaw_adapter"],"critic":list(self.keys)},"upper_optimizer_state_present":False,"teacher_optimizer_state_present":False,"upper_actor_requires_grad":False,"teacher_lower_requires_grad":False}
        self._metric_accumulator=[]; self._family_signal={name:{"assignment_count":0,"steady_sample_count":0,"advantage_values":[],"return_values":[],"value_loss":[],"explained_variance":[],"ppo_surrogate":[],"clip_fraction":[],"signed_approx_kl":[],"adapter_gradient_norm":[],"adapter_parameter_delta":[],"critic_gradient_norm":[],"action_residual_mean":[],"action_residual_p95":[],"action_residual_p99":[],"action_residual_max":[]} for name in ("stand","translation","yaw")}; self.parent_update=100; self._parent_initialized=False; self._reset_contract_hashes()
    def _reset_contract_hashes(self):
        self._initial_teacher_lower_sha256=state_dict_sha256(self.teacher_lower); self._initial_teacher_upper_sha256=state_dict_sha256(self.teacher_upper); self._initial_upper_actor_sha256=state_dict_sha256(self.actors["upper_body"]); self._initial_student_lower_sha256=state_dict_sha256(self.actors["lower_body"]); self._initial_legacy_lower_sha256=state_dict_sha256(self.actors["lower_body"].actor.legacy_projection); self._initial_critic_sha256={k:state_dict_sha256(v) for k,v in self.critics.items()}; self._base_hash=base_state_sha256(self.actors["lower_body"].actor)
    def initialize_from_model100(self,path:Path=MODEL100):
        path=Path(path).resolve()
        if path.name in FORBIDDEN_PARENT_NAMES or path!=MODEL100.resolve(): raise ValueError("CP1.14Z parent must be authorized formal model100")
        if sha256(path)!=MODEL100_SHA: raise ValueError("CP1.14Z model100 SHA mismatch")
        payload=torch.load(path,map_location=self.device,weights_only=False)
        if int(payload.get("iter",-1))!=100: raise ValueError("CP1.14Z parent update is not 100")
        missing,unexpected=self.actors["lower_body"].load_state_dict(payload["student_lower_actor_state_dict"],strict=False)
        expected={f"actor.{name}_adapter.weight" for name in ("stand","translation","yaw")}
        if set(missing)!=expected or unexpected: raise ValueError(f"CP1.14Z parent state mismatch missing={missing} unexpected={unexpected}")
        self.actors["lower_body"].std.requires_grad_(False); self.actors["upper_body"].load_state_dict(payload["upper_actor_state_dict"]); self.teacher_lower.load_state_dict(payload["teacher_lower_state_dict"]); self.teacher_upper.load_state_dict(payload["teacher_upper_state_dict"])
        for key in self.keys: self.critics[key].load_state_dict(payload["critic_model_state_dict"][key]); self.critic_optimizers[key].load_state_dict(payload["critic_optimizer_state_dict"][key])
        for p in self.actors["lower_body"].actor.base_parameters(): p.requires_grad_(False)
        self.current_learning_iteration=0; self.parent_update=100; self._parent_initialized=True; self._reset_contract_hashes(); return payload
    def _teacher_weight(self): return 0.25
    def _record_family_batch(self, policy_state_dict, value_loss, surrogate_loss, kl_mean):
        from falcon_g1.cp1_14z_family import effective_command_from_observation, family_masks
        obs=policy_state_dict["actor_obs_lower"].detach(); masks=family_masks(effective_command_from_observation(obs)); adv=policy_state_dict["advantages_lower_body"].detach().flatten(); ret=policy_state_dict["returns_lower_body"].detach().flatten(); residual=(self.actors["lower_body"].action_mean.detach()-self.teacher_lower(obs[...,:self.observation_schema.legacy_actor_dim]).detach()).abs();
        with torch.inference_mode():
            ratio=torch.exp(self.actors["lower_body"].get_actions_log_prob(policy_state_dict["actions_lower_body"]) - torch.squeeze(policy_state_dict["actions_log_prob_lower_body"])); clip=((ratio < 1.0-self.clip_param) | (ratio > 1.0+self.clip_param)).float().mean().item();
        for name,mask in masks.items():
            selected=mask.detach().flatten()>0.5; bucket=self._family_signal[name]; count=int(selected.sum().item()); bucket["assignment_count"]+=count; bucket["steady_sample_count"]+=count;
            if count:
                selected_residual=residual[selected]; bucket["advantage_values"].extend(adv[selected].float().cpu().tolist()); bucket["return_values"].extend(ret[selected].float().cpu().tolist()); bucket["value_loss"].append(float(value_loss.detach())); bucket["ppo_surrogate"].append(float(surrogate_loss.detach())); bucket["clip_fraction"].append(float(clip)); bucket["signed_approx_kl"].append(float(kl_mean.detach())); bucket["action_residual_mean"].append(float(selected_residual.mean())); bucket["action_residual_p95"].append(float(torch.quantile(selected_residual,0.95))); bucket["action_residual_p99"].append(float(torch.quantile(selected_residual,0.99))); bucket["action_residual_max"].append(float(selected_residual.max())); bucket["explained_variance"].append(float(1.0-(ret[selected]-policy_state_dict["values_lower_body"].detach().flatten()[selected]).var(unbiased=False)/(ret[selected].var(unbiased=False)+1e-8)))

    def _compute_ppo_loss(self,policy_state_dict,key):
        actor_loss,critic_loss,value_loss,surrogate_loss,entropy_loss,kl_mean,teacher_mse,old_l2sp=super()._compute_ppo_loss(policy_state_dict,key)
        if key=="lower_body":
            self._record_family_batch(policy_state_dict,value_loss,surrogate_loss,kl_mean); adapter=self.actors[key].actor; adapter_l2=sum(p.square().sum() for p in adapter.adapter_parameters()); actor_loss=actor_loss-self.l2sp_weight*old_l2sp+self.l2sp_weight*adapter_l2; self._contract_evidence["adapter_l2sp"]=float(adapter_l2.detach()); return actor_loss,critic_loss,value_loss,surrogate_loss,entropy_loss,kl_mean,teacher_mse,adapter_l2
        return actor_loss,critic_loss,value_loss,surrogate_loss,entropy_loss,kl_mean,teacher_mse,old_l2sp
    def _update_algo_step(self,policy_state_dict,loss_dict):
        for key in self.keys:
            actor_loss,critic_loss,value_loss,surrogate_loss,entropy_loss,kl_mean,teacher_mse,l2sp=self._compute_ppo_loss(policy_state_dict,key); self.critic_optimizers[key].zero_grad()
            if key=="lower_body":
                self.actor_optimizers[key].zero_grad(); actor_loss.backward(); adapter=self.actors[key].actor
                for name,module in adapter.adapters().items(): self._record_gradient_evidence(name,module.parameters())
                self._contract_evidence["teacher_grad_all_none"]=all(p.grad is None for p in self.teacher_lower.parameters()); self._contract_evidence["upper_grad_all_none"]=all(p.grad is None for p in self.actors["upper_body"].parameters()); self._contract_evidence["base_grad_all_none"]=all(p.grad is None for p in adapter.base_parameters())
                grad_norm=float(torch.sqrt(sum((p.grad.detach().square().sum() for p in adapter.adapter_parameters() if p.grad is not None))).detach());
                for name,module in adapter.adapters().items(): self._family_signal[name]["adapter_gradient_norm"].append(float(torch.sqrt(sum((p.grad.detach().square().sum() for p in module.parameters() if p.grad is not None))).detach()))
                before={name:module.weight.detach().clone() for name,module in adapter.adapters().items()}; nn.utils.clip_grad_norm_(adapter.adapter_parameters(),1.0); self.actor_optimizers[key].step();
                for name,module in adapter.adapters().items(): self._family_signal[name]["adapter_parameter_delta"].append(float(torch.linalg.vector_norm(module.weight.detach()-before[name])))
            critic_loss.backward(); self._record_gradient_evidence(f"critic_{key}",self.critics[key].parameters()); critic_grad_norm=float(torch.sqrt(sum((p.grad.detach().square().sum() for p in self.critics[key].parameters() if p.grad is not None))).detach()); [self._family_signal[name]["critic_gradient_norm"].append(critic_grad_norm) for name in self._family_signal] if key=="lower_body" else None; nn.utils.clip_grad_norm_(self.critics[key].parameters(),1.0); self.critic_optimizers[key].step(); loss_dict["Value_"+key]+=value_loss.item(); loss_dict["Surrogate_"+key]+=surrogate_loss.item(); loss_dict["Entropy_"+key]+=entropy_loss.item(); loss_dict["KL_"+key]+=kl_mean.item()
        return loss_dict
    def family_signal_summary(self):
        import statistics
        summary={}
        for name,bucket in self._family_signal.items():
            def mean(key): return float(statistics.fmean(bucket[key])) if bucket[key] else 0.0
            def std(key): return float(statistics.pstdev(bucket[key])) if len(bucket[key])>1 else 0.0
            summary[name]={"assignment_count":bucket["assignment_count"],"steady_sample_count":bucket["steady_sample_count"],"advantage_mean":mean("advantage_values"),"advantage_std":std("advantage_values"),"return_mean":mean("return_values"),"return_std":std("return_values"),"value_loss":mean("value_loss"),"explained_variance":mean("explained_variance"),"ppo_surrogate":mean("ppo_surrogate"),"clip_fraction":mean("clip_fraction"),"signed_approx_kl":mean("signed_approx_kl"),"adapter_gradient_norm":mean("adapter_gradient_norm"),"adapter_parameter_delta":mean("adapter_parameter_delta"),"critic_gradient_norm":mean("critic_gradient_norm"),"action_residual_mean":mean("action_residual_mean"),"action_residual_p95":mean("action_residual_p95"),"action_residual_p99":mean("action_residual_p99"),"action_residual_max":mean("action_residual_max")}
        t=summary["translation"]; y=summary["yaw"]; summary["ratios"]={"translation_yaw_advantage_std":t["advantage_std"]/max(y["advantage_std"],1e-12),"translation_yaw_value_loss":t["value_loss"]/max(y["value_loss"],1e-12),"translation_yaw_gradient_norm":t["adapter_gradient_norm"]/max(y["adapter_gradient_norm"],1e-12)}; return summary

    def contract_evidence(self):
        evidence=super().contract_evidence(); actor=self.actors["lower_body"].actor; evidence.update({"family_contract_version":FAMILY_CONTRACT_VERSION,"model100_base_hash_unchanged":base_state_sha256(actor)==self._base_hash,"base_requires_grad_all_false":all(not p.requires_grad for p in actor.base_parameters()),"base_optimizer_member":any(id(p)==id(q) for p in actor.base_parameters() for g in self.actor_optimizers["lower_body"].param_groups for q in g["params"]),"action_std_frozen":not self.actors["lower_body"].std.requires_grad,"adapter_norms":{name:float(torch.linalg.vector_norm(module.weight).detach()) for name,module in actor.adapters().items()},"parent_initialized":self._parent_initialized,"parent_update":self.parent_update}); return evidence
    def save(self,path,infos=None):
        super().save(path,infos); payload=torch.load(path,map_location="cpu",weights_only=False); from falcon_g1.cp1_14za_contract import action_fingerprint, adapter_parameter_hashes, canonical_probe, optimizer_step_state, tensor_sha256; probe=canonical_probe(self.device); action_sha,_=action_fingerprint(self.actors["lower_body"], probe); payload.update({"checkpoint_role":"FAMILY_ADAPTER","family_contract_version":FAMILY_CONTRACT_VERSION,"adapter_metadata":{"architecture":"three Linear(6,512,bias=False) additive first-layer family adapters","names":["stand_adapter","translation_adapter","yaw_adapter"],"lr":1e-4,"base_frozen":True,"action_std_frozen":True,"parent_update":100,"parent_sha256":MODEL100_SHA},"adapter_state_dict":{name:module.state_dict() for name,module in self.actors["lower_body"].actor.adapters().items()},"adapter_optimizer_state_dict":self.actor_optimizers["lower_body"].state_dict(),"base_state_sha256":base_state_sha256(self.actors["lower_body"].actor),"adapter_update":int(payload["iter"]),"adapter_parameter_hashes":adapter_parameter_hashes(self.actors["lower_body"].actor),"adapter_optimizer_step":optimizer_step_state(self.actor_optimizers["lower_body"].state_dict()),"resume_probe_sha256":tensor_sha256(probe),"resume_action_fingerprint":action_sha}); torch.save(payload,path)
    def load(self,ckpt_path):
        payload=torch.load(ckpt_path,map_location="cpu",weights_only=False)
        if payload.get("family_contract_version")!=FAMILY_CONTRACT_VERSION or payload.get("checkpoint_role", "FAMILY_ADAPTER") != "FAMILY_ADAPTER" or "adapter_metadata" not in payload or "adapter_optimizer_state_dict" not in payload: raise ValueError("CP1.14Z adapter checkpoint metadata missing; old checkpoint is parent-only")
        result=super().load(ckpt_path); self.parent_update=int(payload["adapter_metadata"]["parent_update"]); self._parent_initialized=True; self._reset_contract_hashes(); return result
