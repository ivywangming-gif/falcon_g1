#!/usr/bin/env python3
"""Build a strict CP1.14X teacher or student manifest from actual JSON files."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from cp1_14v_artifact_contract import atomic_write_json
from cp1_14x_metrics import METRIC_SEMANTICS_VERSION

CASES=["stand","vx_pos_0.1","vx_neg_0.1","yaw_pos_0.1","yaw_neg_0.1","vx_pos_0.2","vx_neg_0.2","yaw_pos_0.2","yaw_neg_0.2"]
COMMANDS={"stand":(0.,0.,0.),"vx_pos_0.1":(.1,0.,0.),"vx_neg_0.1":(-.1,0.,0.),"yaw_pos_0.1":(0.,0.,.1),"yaw_neg_0.1":(0.,0.,-.1),"vx_pos_0.2":(.2,0.,0.),"vx_neg_0.2":(-.2,0.,0.),"yaw_pos_0.2":(0.,0.,.2),"yaw_neg_0.2":(0.,0.,-.2)}
ONNX="8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
REQUIRED=("status","result_complete","policy","policy_role","case","pair_id","seed","process_return_code","launch_cwd","runtime_cwd","resolved_output_path","output_sha256","evaluator_source_sha256","config_sha256","metric_semantics_version","onnx_sha256","training_started","box_used","force_enabled","requested_command","effective_command_min","effective_command_max","post_callback_command_min","post_callback_command_max","actor_obs_command_min","actor_obs_command_max","reward_command_min","reward_command_max","simulation_dt","decimation","control_dt","duration_s","steady_start_s","steps","steady_steps","actual_mean_per_env","command_error_rmse_per_env","integrated_actual_per_env","integrated_error_per_env","translation_drift_per_env","yaw_drift_abs_per_env","command_axis_mean_per_env","command_axis_bias_abs_per_env","wrong_sign_fraction_per_env","root_height_min_per_env","torque_ratio_max_per_env","torque_saturation_fraction_per_env","timeout_terminations","root_height_terminations","orientation_terminations","illegal_contact_terminations","other_terminations","finite","lower_action_delta_p99","upper_action_delta_max")

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def close3(a,b): return len(a or [])==3 and all(abs(float(x)-float(y))<1e-6 for x,y in zip(a,b))
def main():
 p=argparse.ArgumentParser(); p.add_argument('--policy',required=True,choices=['teacher','student']); p.add_argument('--input-dir',type=Path,required=True); p.add_argument('--process-results',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--checkpoint-sha',default=''); p.add_argument('--config-sha',required=True); a=p.parse_args()
 proc={json.loads(x)['case']:json.loads(x) for x in a.process_results.read_text().splitlines() if x.strip()}; rows=[]; failures=[]
 for case in CASES:
  path=(a.input_dir/f'{case}.json').resolve(); d=None; reasons=[]; parse=False
  try: d=json.loads(path.read_text()); parse=isinstance(d,dict)
  except Exception as exc: reasons.append(f'json_parse:{type(exc).__name__}')
  if d is None: reasons.append('missing_json')
  else:
   reasons += [f'missing:{k}' for k in REQUIRED if k not in d]
   for key,val in [('status','PASS'),('result_complete',True),('policy',a.policy),('policy_role','STUDENT_LOWER' if a.policy=='student' else 'OFFICIAL_TEACHER'),('case',case),('config_sha256',a.config_sha),('metric_semantics_version',METRIC_SEMANTICS_VERSION),('onnx_sha256',ONNX),('training_started',False),('box_used',False),('force_enabled',False),('finite',True)]:
    if d.get(key)!=val: reasons.append(f'{key}_mismatch')
   if not close3(d.get('requested_command'),COMMANDS[case]): reasons.append('command_mismatch')
   if d.get('num_envs') not in (None,4): reasons.append('num_envs_mismatch')
  r=proc.get(case,{}); rc=r.get('return_code');
  if rc!=0: reasons.append(f'return_code:{rc}')
  if a.policy=='student' and d and d.get('evaluated_checkpoint_sha256')!=a.checkpoint_sha: reasons.append('checkpoint_sha_mismatch')
  valid=not reasons and parse and path.is_file();
  if not valid: failures.append(f'{case}:'+','.join(reasons))
  rows.append({'case':case,'path':str(path),'sha256':sha(path) if path.is_file() else None,'return_code':rc,'status':d.get('status') if d else None,'result_complete':d.get('result_complete',False) if d else False,'valid':valid,'invalid_reason':reasons})
 n=sum(int(r['valid']) for r in rows); report={'policy':a.policy,'metric_semantics_version':METRIC_SEMANTICS_VERSION,'cases_planned':9,'cases_attempted':sum(c in proc for c in CASES),'processes_rc0':sum(proc.get(c,{}).get('return_code')==0 for c in CASES),'outputs_present':sum(Path(r['path']).is_file() for r in rows),'JSON_parseable':sum(bool(r['status'] is not None) for r in rows),'result_complete':n,'valid_cases':n,'invalid_cases':9-n,'cases':rows,'failures':failures,'status':'COMPLETED' if n==9 and not failures else 'FAILED','result_complete_all':n==9 and not failures}
 atomic_write_json(a.output,report); return 0 if report['result_complete_all'] else 1
if __name__=='__main__': raise SystemExit(main())
