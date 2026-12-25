#!/usr/bin/env python3
"""Bounded deterministic and noise-matched CP1.10J policy evaluator."""
from __future__ import annotations
import json, math, traceback
from pathlib import Path
import numpy as np
import torch
import cp1_10_worker as base
import cp1_10e_audit_worker as e_base
from falcon_g1.cp1_10d_residual import build_candidate_a_residual_repair
from falcon_g1.cp1_10f_reset import tensor_sha256

CASES=("stand","yaw_pos_0.1","yaw_neg_0.1","yaw_pos_0.2","yaw_neg_0.2","vx_pos_0.2")
STOCHASTIC_CASES=CASES[:3]
CANONICAL_INDEX={"stand":0,"vx_pos_0.2":1,"vx_pos_0.4":2,"yaw_pos_0.1":3,"yaw_neg_0.1":4,"yaw_pos_0.2":5,"yaw_neg_0.2":6}
STEPS=150

def quantiles(x):
 x=np.asarray(x,dtype=np.float64).reshape(-1)
 return {"mean":float(np.mean(x)),"p50":float(np.quantile(x,.50)),"p95":float(np.quantile(x,.95)),"p99":float(np.quantile(x,.99)),"max":float(np.max(x)),"min":float(np.min(x)),"max_abs":float(np.max(np.abs(x)))}

def load_policy(env,path:Path,label:str):
 command=torch.zeros(env.num_envs,3,device=env.device); mode=torch.full((env.num_envs,),base.MOVEMENT_MODES["STAND"],dtype=torch.long,device=env.device)
 env.set_fixed_commands(command,mode); obs,_=env.reset(seed=base.ARGS.seed)
 model,provenance=build_candidate_a_residual_repair(obs["critic"].shape[-1],base.ARGS.checkpoint,base.ARGS.onnx or base.DEFAULT_OFFICIAL_ONNX)
 payload=torch.load(path,map_location="cpu",weights_only=False)
 if payload.get("architecture")!=model.architecture_name or payload.get("base_checkpoint_provenance")!=provenance: raise ValueError("policy provenance mismatch")
 model.actor.residual_adapter.load_state_dict(payload["residual_adapter"],strict=True); model.critic.load_state_dict(payload["critic"],strict=True)
 if not torch.equal(payload["log_std_frozen"],model.log_std.detach().cpu()): raise ValueError("log_std mismatch")
 return model.to(env.device).eval(),{"label":label,"path":str(path.resolve()),"sha256":base.sha256(path),"iteration":int(payload["iteration"]),"provenance":provenance}

def window_metrics(data,residual,action_delta,terminated,command,start_physics,start_control):
 yaw=data["body_yaw_rate"][start_physics:]; horizontal=np.linalg.norm(data["body_linear_velocity"][start_physics:,:,:2],axis=-1); height=data["root_height"][start_physics:]
 cmd_yaw=float(command[2]); util=None; wrong=None
 if abs(cmd_yaw)>0:
  utilization=yaw*np.sign(cmd_yaw)/abs(cmd_yaw); util=quantiles(utilization); wrong=float(np.mean(yaw*np.sign(cmd_yaw)<0))
 residual_abs=np.abs(residual[start_control:]); delta_abs=np.abs(action_delta[start_control:])
 return {"physics_sample_count":int(yaw.size),"yaw_rate_rad_s":quantiles(yaw),"yaw_rate_abs_rad_s":quantiles(np.abs(yaw)),"yaw_rmse_rad_s":float(np.sqrt(np.mean((yaw-cmd_yaw)**2))),"yaw_utilization":util,"wrong_sign_fraction":wrong,"horizontal_speed_m_s":quantiles(horizontal),"root_height_p01_m":float(np.quantile(height,.01)),"root_height_min_m":float(np.min(height)),"termination_events":int(terminated[start_control:].sum()),"unique_failed_envs":int(terminated[start_control:].any(axis=0).sum()),"residual_action_abs":quantiles(residual_abs),"per_joint_residual_p99":np.quantile(residual_abs,.99,axis=(0,1)).tolist(),"sampled_minus_mean_action_abs":quantiles(delta_abs),"action_clip_fraction":float(np.mean(data["action_clip"][start_physics:])),"torque_saturation_fraction":float(np.mean(data["torque_saturation"][start_physics:]))}

def run_case(env,model,case,policy_label,noise):
 name,desired,mode=case; stable=CANONICAL_INDEX[name]; seed=base.ARGS.seed+stable
 env.sim.reset(soft=False); command=torch.tensor(desired,device=env.device).expand(env.num_envs,-1).clone(); modes=torch.full((env.num_envs,),mode,dtype=torch.long,device=env.device); env.set_fixed_commands(command,modes); obs,_=env.reset(seed=seed)
 snap=e_base.reset_snapshot(env,obs); snap.update(seed=seed,history_sha256=tensor_sha256(env.history),policy_observation_sha256=tensor_sha256(obs["policy"]))
 path=base.ARGS.run_root/"telemetry"/f"{policy_label}_{name}_{'noise' if noise is not None else 'mean'}_200hz.npz"; env.start_telemetry(command)
 residuals=[]; action_deltas=[]; means=[]; sampled=[]; terms=[]
 with torch.no_grad():
  for step in range(STEPS):
   mean,_,residual=model.actor.forward_with_components(obs["policy_v2"])
   action=mean if noise is None else mean+model.log_std.exp().clamp(max=.30)*noise[step].to(env.device)
   env.residual_action.copy_(residual); obs,_,term,_,_=env.step(action)
   residuals.append(residual.cpu().numpy()); means.append(mean.cpu().numpy()); sampled.append(action.cpu().numpy()); action_deltas.append((action-mean).cpu().numpy()); terms.append(term.cpu().numpy())
 env.finish_telemetry(path); data=env.last_telemetry_data; residual=np.stack(residuals); action_delta=np.stack(action_deltas); terminated=np.stack(terms)
 errors={k:float(np.max(np.abs(data[k]-data["requested_command"]))) for k in ("command_manager_actual_command","actor_command_observation","reward_command")}
 return {"case":name,"command":list(desired),"canonical_seed":seed,"reset_snapshot":snap,"noise_matched":noise is not None,"noise_sha256":None if noise is None else tensor_sha256(noise),"command_equality_errors":errors,"full_3s":window_metrics(data,residual,action_delta,terminated,desired,0,0),"steady_state_2_5s":window_metrics(data,residual,action_delta,terminated,desired,100,25),"deterministic_mean_action_abs":quantiles(np.abs(np.stack(means))),"sampled_action_abs":quantiles(np.abs(np.stack(sampled))),"telemetry_path":str(path.resolve())}

def main():
 if base.ARGS.num_envs!=8 or base.ARGS.eval_steps!=STEPS: raise ValueError("CP1.10J evaluator requires num_envs=8, eval_steps=150")
 env=None; result={"status":"FAIL","training_started":False,"normal_close":False}
 try:
  torch.manual_seed(base.ARGS.seed); env=base.create_env()
  if base.ARGS.residual_checkpoint is None: raise ValueError("I10 path required")
  i10,src10=load_policy(env,base.ARGS.residual_checkpoint,"I10")
  i11_path=Path(str(base.ARGS.run_root.parent/"falcon_cp1_10i_smoke_20260802_1215/checkpoints/iteration_0011.pt"))
  if not i11_path.exists(): i11_path=base.REPO/"runs/falcon_cp1_10i_smoke_20260802_1215/checkpoints/iteration_0011.pt"
  i11,src11=load_policy(env,i11_path,"I11")
  catalog={c[0]:c for c in base.CENSUS_CASES}; det={}
  for label,model in (("I10",i10),("I11",i11)): det[label]=[run_case(env,model,catalog[name],label,None) for name in CASES]
  stochastic={}
  for name in STOCHASTIC_CASES:
   gen=torch.Generator(device="cpu"); gen.manual_seed(2710+CANONICAL_INDEX[name]); noise=torch.randn((STEPS,env.num_envs,29),generator=gen)
   stochastic[name]={"I10":run_case(env,i10,catalog[name],"I10",noise),"I11":run_case(env,i11,catalog[name],"I11",noise)}
  result={"status":"PASS","training_started":False,"normal_close":False,"num_envs":8,"duration_s":3.0,"physics_hz":200,"policy_action":"deterministic_mean_or_explicit_matched_noise","sources":{"I10":src10,"I11":src11},"deterministic":det,"stochastic_noise_matched":stochastic}
  rc=0
 except BaseException as e:
  traceback.print_exc(); result.update(error_type=type(e).__name__,error=str(e)); rc=1
 finally:
  if env is not None: env.close(); result["normal_close"]=True
  base.atomic_json(base.ARGS.run_root/"forensic_eval.json",result); base.simulation_app.close()
 return rc
if __name__=="__main__": raise SystemExit(main())
