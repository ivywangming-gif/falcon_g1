#!/usr/bin/env python3
"""Materialize rho-dependent palm task-space targets for S2B V2."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

FRAME=Path('/root/autodl-tmp/robotics/runs/cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json')
URDF=Path('/root/autodl-tmp/robotics/falcon_sandbox/FALCON/humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf')
GRID=np.array([0.,.10,.25,.50,.75,1.],float)

def unit(x): return np.asarray(x,float)/max(float(np.linalg.norm(x)),1e-12)
def clean(x):
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,(np.floating,float)): return float(x)
    if isinstance(x,(np.integer,int)): return int(x)
    return x

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--targets',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); args=ap.parse_args()
    import pinocchio as pin
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS
    model=pin.buildModelFromUrdf(str(URDF)); data=model.createData(); f=json.loads(FRAME.read_text())
    offs={}; fr={}
    for s in ('left','right'):
        offs[s]=np.asarray(f[s]['p_palm_local'],float); R=np.asarray(f[s]['frame_from_link'],float).copy(); R[:,0]*=-1; R[:,1]*=-1; fr[s]=R
    def fk(q):
        pin.forwardKinematics(model,data,np.asarray(q,float)); pin.updateFramePlacements(model,data); o={}
        for s in ('left','right'):
            h=data.oMf[model.getFrameId(f'{s}_rubber_hand')]; o[s]={'p':h.translation+h.rotation@offs[s], 'n':unit(h.rotation@fr[s][:,0]), 'd':unit(h.rotation@fr[s][:,2])}
        return o
    nominal=fk(DEFAULT_JOINT_POS)
    t=json.loads(args.targets.read_text()); endpoint=next(x for x in t['candidates'] if x['candidate_id']=='ERG_B')
    # Task targets are pelvis-frame x/y and world z, matching the existing
    # Stage-A palm telemetry contract.  Root height is 0.75 m in training.
    ep={s:np.asarray(endpoint['task_target'][s],float) for s in ('left','right')}; root_z=.75
    xyz=[]; normal=[]; distal=[]
    for a in GRID:
        xyz.append(np.stack([nominal[s]['p']*(1-a)+ep[s]*a for s in ('left','right')]))
        normal.append(np.stack([unit(nominal[s]['n']*(1-a)+np.array([1.,0.,0.])*a) for s in ('left','right')]))
        distal.append(np.stack([unit(nominal[s]['d']*(1-a)+np.array([0.,0.,-1.])*a) for s in ('left','right')]))
    xyz=np.asarray(xyz); xyz[:,:,2]+=root_z
    payload={'schema':'S2B_RHO_TASK_SPACE_TARGETS_V1','alpha_grid':GRID,'target_xyz_world':xyz,'target_normal_world':np.asarray(normal),'target_distal_world':np.asarray(distal),'target_normal_world_at_zero_heading':np.asarray(normal),'target_distal_world_at_zero_heading':np.asarray(distal),'endpoint_candidate':'ERG_B','endpoint_task_space_pelvis_frame_m':ep,'endpoint_world_z_m':float(root_z+np.mean([ep[s][2] for s in ('left','right')])),'normal_contract':[1.,0.,0.],'distal_contract':[0.,0.,-1.],'provenance':{'method':'official-default FK to ERG_B full-SE3 task-space interpolation; no OmniContact q copy','frame':str(FRAME),'targets':str(args.targets)}}
    args.output.parent.mkdir(parents=True,exist_ok=True); args.output.write_text(json.dumps(clean(payload),indent=2,sort_keys=True)+'\n'); print(json.dumps({'output':str(args.output),'endpoint':'ERG_B'},indent=2))
if __name__=='__main__': main()
