#!/usr/bin/env python3
"""CP1.14Z family-separated V2 gate report."""
from __future__ import annotations
import argparse, hashlib, json, statistics
from pathlib import Path
CASES=('stand','vx_pos_0.1','vx_neg_0.1','yaw_pos_0.1','yaw_neg_0.1','vx_pos_0.2','vx_neg_0.2','yaw_pos_0.2','yaw_neg_0.2')
CORE=('vx_pos_0.1','vx_neg_0.1','yaw_pos_0.1','yaw_neg_0.1')
COMMANDS={'stand':(0.,0.,0.),'vx_pos_0.1':(.1,0.,0.),'vx_neg_0.1':(-.1,0.,0.),'yaw_pos_0.1':(0.,0.,.1),'yaw_neg_0.1':(0.,0.,-.1),'vx_pos_0.2':(.2,0.,0.),'vx_neg_0.2':(-.2,0.,0.),'yaw_pos_0.2':(0.,0.,.2),'yaw_neg_0.2':(0.,0.,-.2)}
def sha(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
 return h.hexdigest()
def atomic(p,d):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_name(p.name+f'.tmp.{__import__("os").getpid()}'); t.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n'); t.replace(p)
def axis(c): return 0 if c.startswith('vx') else 2 if c.startswith('yaw') else None
def score(c,d):
 a=axis(c)
 if a is None:return None
 q=abs(COMMANDS[c][a]); values=sorted(abs(float(x[a])-COMMANDS[c][a])/max(q,.1) for x in d['actual_mean_per_env']); return values[len(values)//2]
def direction(c,d):
 a=axis(c); q=COMMANDS[c][a]; return sum(float(x)*q>0 for x in d['command_axis_mean_per_env'])>=3
def non_timeout(d): return sum(int(d.get(k,0)) for k in ('root_height_terminations','orientation_terminations','illegal_contact_terminations','other_terminations'))
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--student-dir',type=Path,required=True); ap.add_argument('--teacher-dir',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--update',type=int,required=True); ap.add_argument('--checkpoint',type=Path,required=True); ap.add_argument('--parent-baseline',type=Path,required=True); ap.add_argument('--quick',action='store_true'); a=ap.parse_args()
 rows={}; names=('stand','vx_pos_0.1','vx_neg_0.1','yaw_pos_0.1','yaw_neg_0.1') if a.quick else CASES
 for c in names:
  s=json.loads((a.student_dir/f'{c}.json').read_text()); t=json.loads((a.teacher_dir/f'{c}.json').read_text()); rows[c]={'student':s,'teacher':t,'student_score':score(c,s),'teacher_score':score(c,t),'direction_pass':direction(c,s) if axis(c) is not None else None,'majority_env_improved':sum(abs(float(x[axis(c)])-COMMANDS[c][axis(c)])<abs(float(y[axis(c)])-COMMANDS[c][axis(c)]) for x,y in zip(s['actual_mean_per_env'],t['actual_mean_per_env']))>=3 if axis(c) is not None else None,'non_timeout':non_timeout(s),'lower_action_delta_p99':float(s.get('lower_action_delta_p99',0.)), 'lower_action_delta_max':float(s.get('lower_action_delta_max',0.)), 'upper_action_delta_max':float(s.get('upper_action_delta_max',0.)), 'finite':bool(s.get('finite',False))}
 motion=[c for c in names if axis(c) is not None]; parent=json.loads(a.parent_baseline.read_text())
 p_rows=parent["cases"]; ps={c:p_rows[c]["primary_score"] for c in CORE}
 trans_score=statistics.median(rows[c]["student_score"] for c in ("vx_pos_0.1","vx_neg_0.1")); yaw_score=statistics.median(rows[c]["student_score"] for c in ("yaw_pos_0.1","yaw_neg_0.1")); combined=sorted(rows[c]["student_score"] for c in CORE)[len(CORE)//2]
 parent_trans=statistics.median(ps[c] for c in ("vx_pos_0.1","vx_neg_0.1")); parent_yaw=statistics.median(ps[c] for c in ("yaw_pos_0.1","yaw_neg_0.1")); parent_combined=sorted(ps.values())[len(CORE)//2]
 stand=rows["stand"]["student"]; vx=rows["vx_pos_0.1"]["student"]; checkpoint_sha=sha(a.checkpoint)
 command_route_pass=all(r["student"].get("result_complete") and r["student"].get("metric_semantics_version")=="CP1.14X_PER_ENV_METRICS_V2" and r["student"].get("evaluated_checkpoint_sha256")==checkpoint_sha for r in rows.values())
 contradictions=[c for c in motion if rows[c]["student_score"] < rows[c]["teacher_score"] and not rows[c]["majority_env_improved"]]
 result={"metric_name":"CP1_14Z_FAMILY_PROGRESS_V1","update":a.update,"checkpoint":str(a.checkpoint.resolve()),"checkpoint_sha256":checkpoint_sha,"quick":a.quick,"translation_core_score":trans_score,"yaw_core_score":yaw_score,"combined_core_score":combined,"parent_translation_core_score":parent_trans,"parent_yaw_core_score":parent_yaw,"parent_combined_core_score":parent_combined,"translation_score_ratio":trans_score/parent_trans,"yaw_score_ratio":yaw_score/parent_yaw,"combined_score_ratio":combined/parent_combined,"core_direction_pass_count":sum(rows[c]["direction_pass"] for c in CORE if c in rows),"core_majority_env_improved_count":sum(rows[c]["majority_env_improved"] for c in CORE if c in rows),"motion_majority_env_improved_count":sum(rows[c]["majority_env_improved"] for c in motion),"aggregate_majority_contradictions":contradictions,"stand_translation_drift":statistics.median(stand["translation_drift_per_env"]),"stand_yaw_drift":statistics.median(stand["yaw_drift_abs_per_env"]),"parent_stand_translation_drift":statistics.median(p_rows["stand"].get("stand_translation_drift",p_rows["stand"].get("translation_drift_per_env",[]))),"parent_stand_yaw_drift":statistics.median(p_rows["stand"].get("stand_yaw_drift",p_rows["stand"].get("yaw_drift_abs_per_env",[]))),"vx_pos_01_yaw_drift":statistics.median(vx["yaw_drift_abs_per_env"]),"parent_vx_pos_01_yaw_drift":statistics.median(p_rows["vx_pos_0.1"].get("vx_pos_0.1_yaw_drift",p_rows["vx_pos_0.1"].get("yaw_drift_abs_per_env",[]))),"torque_saturation_fraction_max":max(float(r["student"].get("torque_saturation_fraction",0.)) for r in rows.values()),"parent_torque_saturation_fraction_max":max(float(p_rows[c].get("torque_saturation_fraction",0.)) for c in p_rows),"lower_action_delta_p99":max(r["lower_action_delta_p99"] for r in rows.values()),"lower_action_delta_max":max(r["lower_action_delta_max"] for r in rows.values()),"upper_action_delta_max":max(r["upper_action_delta_max"] for r in rows.values()),"non_timeout_termination_count":sum(r["non_timeout"] for r in rows.values()),"finite":all(r["finite"] for r in rows.values()),"command_route_and_artifact_pass":command_route_pass,"cases":{c:{k:v for k,v in r.items() if k not in ("student","teacher")} for c,r in rows.items()}}
 result["valid"]=bool(result["finite"] and result["non_timeout_termination_count"]==0 and result["core_direction_pass_count"]>=3 and result["lower_action_delta_p99"]<=.25 and result["upper_action_delta_max"]<1e-6 and command_route_pass)
 atomic(a.output,result); return 0 if result['valid'] else 1
if __name__=='__main__': raise SystemExit(main())
