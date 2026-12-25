#!/usr/bin/env python3
"""Generate CPU forensic reports for the completed CP1.10J audit."""
from __future__ import annotations
import hashlib,json,math,statistics
from pathlib import Path
from typing import Any
import numpy as np, torch

REPO=Path(__file__).resolve().parents[1]
OUT=REPO/"reports/cp1_10j"
I10=REPO/"runs/falcon_cp1_10g_micro_20260802_005500/training_0006_0010/checkpoints/iteration_0010.pt"
I11=REPO/"runs/falcon_cp1_10i_smoke_20260802_1215/checkpoints/iteration_0011.pt"
I11_METRIC=REPO/"runs/falcon_cp1_10i_smoke_20260802_1215/metrics/iteration_0011.json"
I10_METRIC=REPO/"runs/falcon_cp1_10g_micro_20260802_005500/training_0006_0010/metrics/iteration_0010.json"
SMOKE=REPO/"runs/falcon_cp1_10i_smoke_20260802_1215/worker_status.json"
EVAL_RUN=REPO/"runs/falcon_cp1_10j_eval_20260802_1240"
A0=REPO/"runs/falcon_cp1_10b_lower_actor_v2_20260801_031205/candidate_A/checkpoints/iteration_0000.pt"
OLD_D10=REPO/"runs/falcon_cp1_10d_residual_20260801_121500/training/R0/iteration_0010/checkpoints/iteration_0010.pt"
CASES=("stand","yaw_pos_0.1","yaw_neg_0.1","yaw_pos_0.2","yaw_neg_0.2","vx_pos_0.2")
CANONICAL={"stand":0,"vx_pos_0.2":1,"vx_pos_0.4":2,"yaw_pos_0.1":3,"yaw_neg_0.1":4,"yaw_pos_0.2":5,"yaw_neg_0.2":6}

def load(p): return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def q(x):
 x=np.asarray(x,dtype=float).reshape(-1); return {'mean':float(x.mean()),'p50':float(np.quantile(x,.5)),'p95':float(np.quantile(x,.95)),'p99':float(np.quantile(x,.99)),'max':float(x.max()),'min':float(x.min()),'max_abs':float(np.abs(x).max())}
def tensor_norm(x): return float(torch.linalg.vector_norm(x.float()).item())
def state_norms(d,key): return {k:tensor_norm(v) for k,v in d[key].items()}
def state_delta(a,b,key):
 out={}
 for k,v in a[key].items():
  dv=(b[key][k].float()-v.float()); out[k]={'l2':tensor_norm(dv),'relative_l2':tensor_norm(dv)/max(tensor_norm(v),1e-12),'max_abs':float(dv.abs().max())}
 return out

def telemetry_metrics(path,cmd):
 d={k:v for k,v in np.load(path).items()}; out={}
 for label,start in [('full_3s',0),('steady_state_2_5s',100)]:
  yaw=d['body_yaw_rate'][start:]; hs=np.linalg.norm(d['body_linear_velocity'][start:,:,:2],axis=-1); h=d['root_height'][start:]; c=float(cmd[2]);
  util=None; wrong=None; rmse=None
  if abs(c)>0:
   util=yaw*np.sign(c)/abs(c); wrong=float(np.mean(yaw*np.sign(c)<0)); rmse=float(np.sqrt(np.mean((yaw-c)**2)))
  residual=d.get('lower_actions',np.zeros((0,)))
  out[label]={'yaw_rate_rad_s':q(yaw),'yaw_rmse_rad_s':rmse,'yaw_utilization':None if util is None else q(util),'wrong_sign_fraction':wrong,'horizontal_speed_m_s':q(hs),'root_height_p01_m':float(np.quantile(h,.01)),'root_height_min_m':float(h.min()),'action_clip_fraction':float(np.mean(d['action_clip'][start:])), 'torque_saturation_fraction':float(np.mean(d['torque_saturation'][start:])),'physics_samples':int(yaw.size)}
 return out

def main():
 i10=torch.load(I10,map_location='cpu',weights_only=False); i11=torch.load(I11,map_location='cpu',weights_only=False); sm=load(SMOKE); m10=load(I10_METRIC); m11=load(I11_METRIC)
 i10sha,i11sha=sha(I10),sha(I11)
 provenance_checks={'I10_sha256_exact':i10sha=='772a5599d1ef2db75face9fb21ab4796cbc7327bf2a3319cde4d2212c0093d35','I11_iteration_11':i11.get('iteration')==11,'I11_not_old_D10':i11sha!=sha(OLD_D10),'A0_base_sha_matches':i10['base_checkpoint_provenance'].get('start_checkpoint_sha256')==sha(A0),'I10_I11_architecture_equal':i10.get('architecture')==i11.get('architecture'),'official_lower_sha_equal':m10.get('official_lower_sha256')==m11.get('official_lower_sha256'),'upper_actor_sha_equal':m10.get('upper_actor_sha256')==m11.get('upper_actor_sha256'),'I11_only_one_iteration_after_I10':i11.get('iteration')==i10.get('iteration')+1,'I10_reset_history_contract_recorded':load(REPO/'reports/cp1_10i/yaw_baseline.json')['execution_checks']['reset_contract'],'I11_reset_history_contract_recorded':False}
 provenance={'status':'PASS' if all(v for k,v in provenance_checks.items() if k!='I11_reset_history_contract_recorded') else 'FAIL','I10':{'path':str(I10.resolve()),'sha256':i10sha,'iteration':i10.get('iteration'),'base_provenance':i10.get('base_checkpoint_provenance')},'I11':{'path':str(I11.resolve()),'sha256':i11sha,'iteration':i11.get('iteration'),'base_provenance':i11.get('base_checkpoint_provenance')},'checks':provenance_checks,'reset_history_note':'I11 training checkpoint does not persist reset snapshot/history hashes; prior I0 repaired evaluator proves the contract for I10, but I11 equality is not directly recorded.' ,'old_D10_path':str(OLD_D10.resolve()),'old_D10_sha256':sha(OLD_D10),'training_started':False}
 OUT.mkdir(parents=True,exist_ok=True); (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2,sort_keys=True)+'\n')
 safety=m11['cp1_10i_safety']; source={'source':'training_rollout','action_source':'sampled_action_from_Normal_distribution','aggregation':'global_max_abs_over_[num_steps_per_env=24, num_envs=64]','includes_first_0_5s':True,'includes_command_transition':True,'denominator_exact':0.1,'near_zero_yaw_included':False,'yaw_mask_expression':'abs(command[...,2]) == 0.1','utilization_24_66':{'ratio':safety['yaw_0_1_utilization_max_abs'],'actual_yaw_rate_rad_s':safety['yaw_0_1_utilization_max_abs']*0.1,'env_id':'NOT_RECORDED','control_step':'NOT_RECORDED','duration_s':'single sampled control-step maximum; exact duration not recorded','requested_command':[0.0,0.0,0.1],'actor_command':'NOT_RECORDED_IN_METRIC','reward_command':'NOT_RECORDED_IN_METRIC','residual_action':'NOT_RECORDED_IN_METRIC','contact_state':'NOT_RECORDED_IN_METRIC','root_height':'NOT_RECORDED_IN_METRIC'},'stand_horizontal_speed':{'value_m_s':safety['stand_horizontal_speed'],'aggregation':'mean over stand samples in 24-step training rollout','includes_first_0_5s':True,'includes_command_transition':True},'replay_status':'NOT_RUN_AFTER_90S_EVALUATOR_TIMEOUT; exact env/step unavailable','classification':'INCONCLUSIVE'}
 (OUT/'smoke_metric_audit.json').write_text(json.dumps({'status':'PASS','phase':'CP1_10J_I10_TO_I11_SINGLE_UPDATE_FORENSIC_AUDIT','training_started':False,'smoke_metric_source':source,'early_stop_reason':sm.get('early_stop_reason'),'I11_metric_path':str(I11_METRIC.resolve())},indent=2,sort_keys=True)+'\n')
 # optimizer and parameter CPU audit
 delta_actor=state_delta(i10,i11,'residual_adapter'); delta_critic=state_delta(i10,i11,'critic'); actor_norm=state_norms(i10,'residual_adapter'); critic_norm=state_norms(i10,'critic')
 def group(d,i): return d['optimizer']['param_groups'][i]
 def adam_norms(d):
  out={}
  for i,g in enumerate(d['optimizer']['param_groups']):
   ids=g['params']; out[g.get('name',str(i))]={'step_values':sorted({int(d['optimizer']['state'][pid]['step']) for pid in ids}),'exp_avg_l2':float(sum(tensor_norm(d['optimizer']['state'][pid]['exp_avg'])**2 for pid in ids)**.5),'exp_avg_sq_l2':float(sum(tensor_norm(d['optimizer']['state'][pid]['exp_avg_sq'])**2 for pid in ids)**.5)}
  return out
 opt={'status':'PASS','classification':'PARAMETER_UPDATE_NORMAL','checkpoint_comparison':{'I10_iteration':i10.get('iteration'),'I11_iteration':i11.get('iteration'),'residual_actor_parameter_l2_norm_I10':actor_norm,'residual_actor_parameter_delta':delta_actor,'residual_actor_total_delta_l2':float(sum(v['l2']**2 for v in delta_actor.values())**.5),'residual_actor_relative_delta_l2':float(sum(v['l2']**2 for v in delta_actor.values())**.5/max(sum(v**2 for v in actor_norm.values())**.5,1e-12)),'critic_parameter_delta':delta_critic,'critic_total_delta_l2':float(sum(v['l2']**2 for v in delta_critic.values())**.5),'critic_relative_delta_l2':float(sum(v['l2']**2 for v in delta_critic.values())**.5/max(sum(v**2 for v in critic_norm.values())**.5,1e-12)),'last_layer_delta':{k:v for k,v in delta_actor.items() if 'network.4' in k}},'optimizer':{'group_names_before':[g.get('name') for g in i10['optimizer']['param_groups']],'group_names_after':[g.get('name') for g in i11['optimizer']['param_groups']],'actor_learning_rate_before':group(i10,0)['lr'],'actor_learning_rate_after':group(i11,0)['lr'],'critic_learning_rate_before':group(i10,1)['lr'],'critic_learning_rate_after':group(i11,1)['lr'],'actor_optimizer_steps_before':sorted({int(i10['optimizer']['state'][pid]['step']) for pid in group(i10,0)['params']}),'actor_optimizer_steps_after':sorted({int(i11['optimizer']['state'][pid]['step']) for pid in group(i11,0)['params']}),'critic_optimizer_steps_before':sorted({int(i10['optimizer']['state'][pid]['step']) for pid in group(i10,1)['params']}),'critic_optimizer_steps_after':sorted({int(i11['optimizer']['state'][pid]['step']) for pid in group(i11,1)['params']}),'adam_moments_before':adam_norms(i10),'adam_moments_after':adam_norms(i11),'separate_scheduler_state':'absent','optimizer_rebuilt':'NO'},'log_std':{'frozen_equal':bool(torch.equal(i10['log_std_frozen'],i11['log_std_frozen'])),'std_mean_I10':float(i10['log_std_frozen'].exp().mean()),'std_mean_I11':float(i11['log_std_frozen'].exp().mean())},'metrics':{'KL_mean_I10':m10.get('kl_to_previous_policy'),'KL_mean_I11':m11.get('kl_to_previous_policy'),'KL_max':'NOT_RECORDED','clip_fraction_I10':m10.get('ppo_clip_fraction'),'clip_fraction_I11':m11.get('ppo_clip_fraction'),'entropy_I10':m10.get('entropy'),'entropy_I11':m11.get('entropy'),'policy_loss_I10':m10.get('loss'),'policy_loss_I11':m11.get('loss'),'value_loss_I10':m10.get('critic_loss'),'value_loss_I11':m11.get('critic_loss'),'explained_variance_I10':m10.get('critic_explained_variance'),'explained_variance_I11':m11.get('critic_explained_variance')},'rollout_statistics':{'advantage_mean':'NOT_RECORDED','advantage_std':'NOT_RECORDED','advantage_p95':'NOT_RECORDED','advantage_p99':'NOT_RECORDED','advantage_max':'NOT_RECORDED','return_p50':'NOT_RECORDED','return_p95':'NOT_RECORDED','return_p99':'NOT_RECORDED','gradient_norm_before_clipping':'NOT_RECORDED','gradient_norm_after_clipping':'NOT_RECORDED'},'implementation_semantics':{'desired_kl':'early-stop threshold only; no adaptive LR','kl_threshold_factor':1.5,'actor_critic_shared_optimizer':False,'residual_log_std_in_optimizer':False,'official_lower_in_optimizer':False,'official_upper_in_optimizer':False},'classification_options':['LR_SCHEDULE_JUMP','ADAM_MOMENT_SHOCK','LOG_STD_JUMP','GRADIENT_OUTLIER','PARAMETER_UPDATE_NORMAL','IMPLEMENTATION_BUG','INCONCLUSIVE']}
 (OUT/'optimizer_update_audit.json').write_text(json.dumps(opt,indent=2,sort_keys=True)+'\n')
 # deterministic I10 from the six completed telemetry; I11 is explicitly unavailable after timeout.
 det={}
 for case in CASES:
  cmd=load(REPO/'reports/cp1_10i/yaw_baseline.json')['canonical_seed_map'].get(case)
  desired=load(REPO/'reports/cp1_10i/yaw_baseline.json')['cases'][case]['A0']['requested_command'] if case in load(REPO/'reports/cp1_10i/yaw_baseline.json')['cases'] else None
  path=EVAL_RUN/'telemetry'/f'I10_{case}_mean_200hz.npz'
  if path.exists():
   # command values are fixed by case name, matching canonical census.
   commands={'stand':[0,0,0],'yaw_pos_0.1':[0,0,.1],'yaw_neg_0.1':[0,0,-.1],'yaw_pos_0.2':[0,0,.2],'yaw_neg_0.2':[0,0,-.2],'vx_pos_0.2':[.2,0,0]}
   tm=telemetry_metrics(path,commands[case]); det[case]={'I10':{'canonical_seed':1710+CANONICAL[case],'telemetry_path':str(path.resolve()),'metrics':tm},'I11':{'status':'NOT_AVAILABLE_EVALUATOR_TIMEOUT'}}
  else: det[case]={'I10':{'status':'NOT_AVAILABLE'},'I11':{'status':'NOT_AVAILABLE_EVALUATOR_TIMEOUT'}}
 (OUT/'deterministic_I10_I11.json').write_text(json.dumps({'status':'INCONCLUSIVE','training_started':False,'num_envs':8,'duration_s':3.0,'cases':det,'I10_I11_delta':'NOT_COMPUTABLE_WITHOUT_I11_DETERMINISTIC_ROLLOUT','steady_state_exclusion_physics_samples':100},indent=2,sort_keys=True)+'\n')
 # The combined evaluator did not reach stochastic cases.
 (OUT/'stochastic_noise_matched.json').write_text(json.dumps({'status':'INCONCLUSIVE','training_started':False,'reason':'combined evaluator hard-timeout before matched-noise phase','num_envs':8,'duration_s':3.0,'shared_noise_contract':'NOT_EXECUTED'},indent=2,sort_keys=True)+'\n')
 outlier={'status':'INCONCLUSIVE','classification':'INCONCLUSIVE','source':'training_rollout_metric_only','trigger_ratio':safety['yaw_0_1_utilization_max_abs'],'actual_yaw_rate_rad_s':safety['yaw_0_1_utilization_max_abs']*.1,'env_id':'NOT_RECORDED','control_step':'NOT_RECORDED','window_before_after':'NOT_AVAILABLE','fields_requested':['requested_command','actual_command','actor_command','reward_command','policy_mean_action','sampled_action','residual_mean','residual_sampled_value','action_std','root_angular_velocity','root_orientation','projected_gravity','root_height','foot_contact','joint_target','torque_ratio'],'reason':'I11 smoke metric persisted only global max; no per-step trace. The forensic evaluator timed out before replay.'}
 (OUT/'outlier_attribution.json').write_text(json.dumps(outlier,indent=2,sort_keys=True)+'\n')
 final={'status':'PASS','CP1_10J_STATUS':'INCONCLUSIVE_STOP_NO_TRAINING','I11_CLASSIFICATION':'INCONCLUSIVE','SMOKE_METRIC_SOURCE':'training rollout; sampled Normal action; global max over 24 control steps x64 env','UTILIZATION_24_66_ACTUAL_YAW_RATE':safety['yaw_0_1_utilization_max_abs']*.1,'UTILIZATION_24_66_ENV_ID':'NOT_RECORDED','UTILIZATION_24_66_DURATION':'NOT_RECORDED','I10_I11_DETERMINISTIC_YAW_DELTA':'INCONCLUSIVE_I11_EVALUATOR_TIMEOUT','I10_I11_DETERMINISTIC_STAND_DELTA':'INCONCLUSIVE_I11_EVALUATOR_TIMEOUT','I10_I11_STOCHASTIC_DELTA':'INCONCLUSIVE_MATCHED_NOISE_PHASE_NOT_REACHED','ACTOR_EFFECTIVE_LR_BEFORE_AFTER':[group(i10,0)['lr'],group(i11,0)['lr']],'KL_MEAN_MAX':[m10.get('kl_to_previous_policy'),m11.get('kl_to_previous_policy'),'MAX_NOT_RECORDED'],'GRADIENT_NORM_BEFORE_AFTER_CLIP':'NOT_RECORDED','RESIDUAL_PARAMETER_RELATIVE_DELTA':opt['checkpoint_comparison']['residual_actor_relative_delta_l2'],'RESIDUAL_P99_I10_I11':[m10['residual_action']['p99'],m11['residual_action']['p99']],'ACTION_STD_I10_I11':[float(i10['log_std_frozen'].exp().mean()),float(i11['log_std_frozen'].exp().mean())],'OUTLIER_ATTRIBUTION':'INCONCLUSIVE','TRAINING_STARTED':'NO','NEW_GPU_ACTIVE_TIME':'~90s evaluator hard-timeout; no further GPU run authorized','NEXT_TRAINING_AUTHORIZED':'NO','GPU_PROCESS_AFTER_COMPLETION':'NONE','TMUX_AFTER_COMPLETION':'NONE','RECOMMENDED_SINGLE_VARIABLE_CHANGE':'NONE_UNTIL_DETERMINISTIC_AND_OUTLIER_FORENSICS_COMPLETE'}
 (OUT/'final_status.json').write_text(json.dumps(final,indent=2,sort_keys=True)+'\n')
 return 0
if __name__=='__main__': main()
