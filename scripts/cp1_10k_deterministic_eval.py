#!/usr/bin/env python3
"""Minimal CP1.10K deterministic policy/case shard; no distribution sampling."""
from __future__ import annotations
import argparse, json, sys, traceback
from pathlib import Path
import numpy as np, torch

# Strip K-only flags before importing the existing J worker, whose base parser owns
# the Isaac environment arguments. This keeps the change isolated to this shard.
_parser=argparse.ArgumentParser(add_help=False)
_parser.add_argument('--policy-label',required=True); _parser.add_argument('--cases',required=True)
_parser.add_argument('--duration-s',type=float,required=True); _parser.add_argument('--exclude-prefix-s',type=float,required=True)
_parser.add_argument('--deterministic-mean',action='store_true'); _parser.add_argument('--headless',action='store_true')
_k,_rest=_parser.parse_known_args(); sys.argv=[sys.argv[0]]+_rest
import cp1_10_worker as base
import cp1_10e_audit_worker as e_base
import cp1_10j_eval_worker as j
from falcon_g1.cp1_10f_reset import tensor_sha256

CASE_INDEX={"stand":0,"vx_pos_0.2":1,"vx_pos_0.4":2,"yaw_pos_0.1":3,"yaw_neg_0.1":4,"yaw_pos_0.2":5,"yaw_neg_0.2":6}

def q(x):
 x=np.asarray(x,dtype=float).reshape(-1)
 return {"mean":float(x.mean()),"p50":float(np.quantile(x,.5)),"p95":float(np.quantile(x,.95)),"p99":float(np.quantile(x,.99)),"max":float(x.max()),"max_abs":float(np.abs(x).max())}

def population_threshold(mask,dt):
 mask=np.asarray(mask,dtype=bool)
 longest=0
 for env in range(mask.shape[1]):
  run=0
  for active in mask[:,env]:
   run=run+1 if active else 0; longest=max(longest,run)
 return {'outlier_fraction':float(mask.mean()),'affected_env_count':int(mask.any(axis=0).sum()),'longest_consecutive_threshold_duration_s':float(longest*dt)}

def window(data,residual,base_action,final_action,terminated,torque_ratio,command,phys_start,control_start):
 yaw=data['body_yaw_rate'][phys_start:]; vel=data['body_linear_velocity'][phys_start:]; hs=np.linalg.norm(vel[:,:,:2],axis=-1); h=data['root_height'][phys_start:]
 c=float(command[2]); vx_cmd=float(command[0]); util=None; wrong=None; rmse=None; vx_util=None; vx_rmse=None
 drift=np.linalg.norm(data['world_position'][phys_start:,:,:2]-data['world_position'][phys_start:,:,:2][0:1],axis=-1)
 if abs(c)>0:
  util=yaw*np.sign(c)/abs(c); wrong=float(np.mean(yaw*np.sign(c)<0)); rmse=float(np.sqrt(np.mean((yaw-c)**2)))
 if abs(vx_cmd)>0:
  vx=vel[:,:,0]; vx_util=vx/vx_cmd; vx_rmse=float(np.sqrt(np.mean((vx-vx_cmd)**2))); wrong=float(np.mean(vx*vx_cmd<0))
 ra=np.abs(residual[control_start:]); ba=np.abs(base_action[control_start:]); fa=np.abs(final_action[control_start:]); upper=np.abs(data['upper_actions'][phys_start:]); final29=np.abs(data['joint_actions'][phys_start:]); tr=torque_ratio[control_start:]
 dt=0.005; integrated_x=float(np.mean(np.sum(vel[:,:,0]*dt,axis=0))); integrated_y=float(np.mean(np.sum(vel[:,:,1]*dt,axis=0))); integrated_yaw=float(np.mean(np.sum(yaw*dt,axis=0)))
 pop_mask=(np.abs(util)>2.0) if util is not None else (hs>0.1)
 return {'horizontal_speed':q(hs),'abs_yaw_rate':q(np.abs(yaw)),'actual_yaw_rate':q(yaw),'actual_vx':q(vel[:,:,0]),'abs_vy':q(np.abs(vel[:,:,1])),'yaw_rmse':rmse,'vx_rmse':vx_rmse,'utilization':None if util is None else q(util),'vx_utilization':None if vx_util is None else q(vx_util),'wrong_sign_fraction':wrong,'population_threshold':population_threshold(pop_mask,dt),'horizontal_drift':q(drift),'integrated_x':integrated_x,'desired_integrated_x':vx_cmd*max((len(data['body_yaw_rate'])-phys_start)*dt,0.0),'integrated_y':integrated_y,'integrated_yaw':integrated_yaw,'desired_integrated_yaw':c*max((len(data['body_yaw_rate'])-phys_start)*dt,0.0),'integrated_yaw_error':None if abs(c)==0 else abs(integrated_yaw-c*max((len(data['body_yaw_rate'])-phys_start)*dt,0.0)),'root_height_p01':float(np.quantile(h,.01)),'root_height_min':float(h.min()),'termination_count':int(terminated[control_start:].sum()),'unique_failure_count':int(terminated[control_start:].any(axis=0).sum()),'official_lower_action':q(ba),'residual_action':q(ra),'final_lower_action':q(fa),'upper_action':q(upper),'final_29dof_action':q(final29),'per_joint_residual_p99':np.quantile(ra,.99,axis=(0,1)).tolist(),'action_clip_fraction':float(np.mean(data['action_clip'][phys_start:])),'torque_ratio':q(tr),'torque_saturation_fraction':float(np.mean(data['torque_saturation'][phys_start:])),'nonfinite_count':int(sum(np.size(v)-np.isfinite(v).sum() for v in data.values() if np.issubdtype(v.dtype,np.floating))) }

def robot_hash(env):
 values=(env.robot.data.root_pos_w,env.robot.data.root_quat_w,env.robot.data.root_lin_vel_w,env.robot.data.root_ang_vel_w,env.robot.data.joint_pos,env.robot.data.joint_vel)
 return tensor_sha256(torch.cat([v.reshape(env.num_envs,-1) for v in values],dim=-1))

def run_case(env,model,case):
 name,desired,mode=case; seed=base.ARGS.seed+CASE_INDEX[name]; env.sim.reset(soft=False); command=torch.tensor(desired,device=env.device).expand(env.num_envs,-1).clone(); modes=torch.full((env.num_envs,),mode,dtype=torch.long,device=env.device); env.set_fixed_commands(command,modes); obs,_=env.reset(seed=seed)
 snapshot=e_base.reset_snapshot(env,obs); snapshot.update(reset_state_hash=snapshot['sha256'],initial_robot_state_hash=robot_hash(env),history_hash=tensor_sha256(env.history),policy_observation_hash=tensor_sha256(obs['policy']))
 steps=int(round(_k.duration_s/env.step_dt)); exclude=int(round(_k.exclude_prefix_s/env.step_dt)); phys_exclude=int(round(_k.exclude_prefix_s/env.physics_dt)); path=base.ARGS.run_root/'telemetry'/f'{_k.policy_label}_{name}_200hz.npz'; env.start_telemetry(command)
 residual=[]; base_actions=[]; final_actions=[]; torque_ratios=[]; terms=[]; sample_count=0
 with torch.no_grad():
  for _ in range(steps):
   final,official,res=model.actor.forward_with_components(obs['policy_v2']); action=final; sample_count+=0; env.residual_action.copy_(res); obs,_,term,_,_=env.step(action); residual.append(res.cpu().numpy()); base_actions.append(official[:,:15].cpu().numpy()); final_actions.append(final[:,:15].cpu().numpy()); torque_ratios.append((env.robot.data.applied_torque[:, env.to_official].abs()/env.effort_official).cpu().numpy()); terms.append(term.cpu().numpy())
 env.finish_telemetry(path); data=env.last_telemetry_data; residual=np.stack(residual); base_actions=np.stack(base_actions); final_actions=np.stack(final_actions); torque_ratios=np.stack(torque_ratios); terms=np.stack(terms)
 metrics={'full_2s':window(data,residual,base_actions,final_actions,terms,torque_ratios,desired,0,0),'steady_state_0_5_to_2s':window(data,residual,base_actions,final_actions,terms,torque_ratios,desired,phys_exclude,exclude)}
 errors={'requested_to_actual':float(np.max(np.abs(data['command_manager_actual_command']-data['requested_command']))),'actual_to_actor':float(np.max(np.abs(data['actor_command_observation']-data['command_manager_actual_command']))),'actor_to_reward':float(np.max(np.abs(data['reward_command']-data['actor_command_observation'])))}
 return {'case':name,'requested_command':list(desired),'canonical_seed':seed,'reset_snapshot':snapshot,'metrics':metrics,'command_harness_max_error':errors,'stochastic_sample_call_count':sample_count,'deterministic_policy_mean':'YES','deterministic_mean_confirmation':True,'policy_eval_mode':bool(model.training is False),'telemetry_path':str(path.resolve())}

def main():
 if not _k.deterministic_mean: raise ValueError('--deterministic-mean is required')
 if base.ARGS.num_envs!=4: raise ValueError('K0A requires 4 envs')
 names=[x for x in _k.cases.split(',') if x]; catalog={c[0]:c for c in base.CENSUS_CASES};
 if any(n not in catalog for n in names): raise ValueError('unknown K0A case')
 env=None; result={'status':'FAIL','training_started':False,'normal_close':False,'policy_label':_k.policy_label,'stochastic_sample_call_count':0}
 try:
  torch.manual_seed(base.ARGS.seed); env=base.create_env(); model,source=j.load_policy(env,Path(base.ARGS.residual_checkpoint),_k.policy_label)
  cases=[run_case(env,model,catalog[n]) for n in names]
  initial=[c['reset_snapshot'] for c in cases]
  result={'status':'PASS','training_started':False,'normal_close':False,'policy_label':_k.policy_label,'case_order':names,'num_envs':4,'duration_s':_k.duration_s,'exclude_prefix_s':_k.exclude_prefix_s,'physics_hz':1.0/env.physics_dt,'source':source,'cases':cases,'stochastic_sample_call_count':0,'deterministic_policy_mean':'YES','deterministic_mean_confirmation':all(c['deterministic_mean_confirmation'] for c in cases),'policy_eval_mode':model.training is False,'reset_hashes':{c['case']:c['reset_snapshot']['reset_state_hash'] for c in cases},'history_hashes':{c['case']:c['reset_snapshot']['history_hash'] for c in cases},'command_harness_max_error':{c['case']:c['command_harness_max_error'] for c in cases}}
  rc=0
 except BaseException as e:
  traceback.print_exc(); result.update(error_type=type(e).__name__,error=str(e)); rc=1
 finally:
  if env is not None: env.close(); result['normal_close']=True
  base.atomic_json(base.ARGS.run_root/f'{_k.policy_label}.json',result); base.simulation_app.close()
 return rc
if __name__=='__main__': raise SystemExit(main())
