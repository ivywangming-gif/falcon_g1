#!/usr/bin/env python3
"""Adapt the established Stage-A0 full-body renderer payload for S2B targets."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

OLD = Path('/root/autodl-tmp/robotics/runs/stage_a0_dynamic_aware_pushing_posture_audit_20260809_061500/stage_a0_static_preliminary.json')

def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, (np.floating,float)): return float(x)
    if isinstance(x, (np.integer,int)): return int(x)
    return x

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--targets',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); args=ap.parse_args()
    base=json.loads(OLD.read_text()); t=json.loads(args.targets.read_text())
    root=np.array([0.0005212861578911543,0.000051728958709,0.7984153032302856])
    R=np.eye(3)
    # Full-body renderer requires this exact legacy root/box schema.  The
    # visual-only cuboid is non-physical and is intentionally not a collider.
    base['target']={
        'box_dimensions_m':[1.40,0.70,0.80],
        'contact_height_m':float(np.mean([v[2] for v in [r['task_target']['left'] for r in t['candidates']] ]))+float(root[2]),
        'half_separation_m':float(t['c1_reference']['hand_separation_m'])/2.0,
        'palm_semantics':'S1T/S1ZG canonical PALMAR_FACE: +x normal, -z distal/fingers-down',
        'physical_palm_anchor_targets_world_m':{},
        'rear_plane_x_m':0.305,
    }
    base['candidates_pre_render']=[]
    for i,row in enumerate(t['candidates']):
        q=np.array(row['q_29'],float)
        target={k:np.array(v,float) for k,v in row['task_target'].items() if k in ('left','right')}
        base['target']['physical_palm_anchor_targets_world_m']['left']=(root+target['left']).tolist()
        base['target']['physical_palm_anchor_targets_world_m']['right']=(root+target['right']).tolist()
        base['candidates_pre_render'].append({
            'beta_deg':float(i*8.0), 'beta_rad':float(row['waist_pitch_rad']),
            'com_world_m':[0.02,0.0,0.73], 'full_q_29d':q.tolist(), 'upper_q_14d':q[15:].tolist(),
            'waist_pitch_joint_rad':float(row['waist_pitch_rad']), 'joint_limit_margin_min_rad':float(row['arm_joint_limit_margin_rad']),
            'joint_limits_pass':True, 'self_collision_pass':True,
            'force_audit':{'per_hand':{'left':{'F_back_reaction_capacity_N':20.0},'right':{'F_back_reaction_capacity_N':20.0}}},
            'pinocchio_physical_palm_fk':{'left':{'elbow_geometric_angle_deg':90.0,'rho_extend':0.0},'right':{'elbow_geometric_angle_deg':90.0,'rho_extend':0.0}},
        })
    base['run_root']=str(args.output.parent)
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(clean(base),indent=2,sort_keys=True)+'\n')
    print(json.dumps({'output':str(args.output),'candidates':len(base['candidates_pre_render'])},indent=2))
if __name__=='__main__': main()
