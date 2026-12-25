#!/usr/bin/env python3
"""S2X V22 no-training orbiting/command-causality audit."""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
import numpy as np
import torch
import s2x_vofa_g1_v22_straight_se2_push as v22

REPO=Path(__file__).resolve().parents[1]
TEMPLATES=v22.TEMPLATES

def configure_rear(env, distance=1.0):
    env.reset(seed=42)
    env.v22_template[:] = 0; env.v22_goal_yaw[:] = 0.
    box_pose=env.box.data.root_pose_w.clone(); box_pose[:, :3]=box_pose.new_tensor([1.8,0.,.4]); box_pose[:,3:7]=box_pose.new_tensor([1.,0.,0.,0.])
    root=env.robot.data.root_pose_w.clone(); root[:,2]=.80; root[:,7:]=0.; root[0,:2]=root.new_tensor([1.8-v22.BOX_DIMS[0]/2-.30,0.]); root[0,3:7]=root.new_tensor([1.,0.,0.,0.])
    env.robot.write_root_pose_to_sim(root[:,:7]); env.robot.write_root_velocity_to_sim(torch.zeros((1,6),device=env.device)); env.box.write_root_pose_to_sim(box_pose[:,:7]); env.box.write_root_velocity_to_sim(torch.zeros((1,6),device=env.device)); env.robot.write_data_to_sim(); env.box.write_data_to_sim()
    env.v22_goal_world[:]=box_pose.new_tensor([1.8+distance,0.,.4]); env.v22_goal_prev[:]=distance; env.v22_bilateral_time.zero_(); env.v22_success_time.zero_(); env.v22_success.zero_(); env.v22_episode_steps.zero_()
    try: env.robot.update(0.0); env.box.update(0.0)
    except Exception: pass

def corr(a,b):
    a=np.asarray(a); b=np.asarray(b)
    if np.std(a)<1e-8 or np.std(b)<1e-8: return None
    return float(np.corrcoef(a,b)[0,1])

def stats(rows, prefix=''):
    out={}
    for k in ('cmd_vx','cmd_vy','cmd_wz','root_vx','root_vy','root_wz','actor_vx','actor_vy','actor_wz'):
        a=np.abs(np.asarray([r[k] for r in rows],float)) if k.startswith('cmd_') else np.asarray([r[k] for r in rows],float)
        out[k+'_mean']=float(np.mean(a)); out[k+'_median']=float(np.median(a)); out[k+'_p90']=float(np.quantile(a,.9))
    for c,m in (('vx','root_vx'),('vy','root_vy'),('wz','root_wz')):
        out[c+'_corr']=corr([r['cmd_'+c] for r in rows],[r[m] for r in rows]); out[c+'_mae']=float(np.mean(np.abs(np.asarray([r['cmd_'+c] for r in rows])-np.asarray([r[m] for r in rows]))))
    out['d_se2_start']=float(rows[0]['d_se2']); out['d_se2_end']=float(rows[-1]['d_se2']); out['d_se2_reduction']=float(rows[0]['d_se2']-rows[-1]['d_se2']); return out

def run_policy(env, actor, label, out):
    configure_rear(env,1.0); obs=env._get_observations(); rows=[]
    with torch.no_grad():
        for k in range(250):
            raw=actor.net(obs['policy']); a=torch.tanh(raw); nxt,rew,term,trunc,_=env.step(a); obs=nxt; m=env.latest_metrics
            rows.append({'step':k,'time_s':k*v22.CONTROL_DT,'actor_vx':float(a[0,0]),'actor_vy':float(a[0,1]),'actor_wz':float(a[0,2]),'cmd_vx':float(env.command[0,0]),'cmd_vy':float(env.command[0,1]),'cmd_wz':float(env.command[0,2]),'root_vx':float(env.robot.data.root_lin_vel_b[0,0]),'root_vy':float(env.robot.data.root_lin_vel_b[0,1]),'root_wz':float(env.robot.data.root_ang_vel_b[0,2]),'robot_yaw':float(torch.atan2(2*(env.robot.data.root_quat_w[0,0]*env.robot.data.root_quat_w[0,3]),1-2*(env.robot.data.root_quat_w[0,2]**2+env.robot.data.root_quat_w[0,3]**2))),'box_x':float(env.box.data.root_pos_w[0,0]),'box_y':float(env.box.data.root_pos_w[0,1]),'box_yaw':float(torch.atan2(2*(env.box.data.root_quat_w[0,0]*env.box.data.root_quat_w[0,3]),1-2*(env.box.data.root_quat_w[0,2]**2+env.box.data.root_quat_w[0,3]**2))),'d_se2':float(m['se2_error'][0]),'left_distance':float(m['face_distance_L'][0]),'right_distance':float(m['face_distance_R'][0]),'left_contact':bool(m['left_contact'][0]),'right_contact':bool(m['right_contact'][0]),'left_force':float(m['left_force'][0]),'right_force':float(m['right_force'][0])})
            if bool(term[0]) or bool(trunc[0]): break
    out.mkdir(parents=True,exist_ok=True); p=out/f'{label}_trace.csv';
    with p.open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result={'label':label,'checkpoint':label,'deterministic_mean':True,'frames':len(rows),**stats(rows)}; (out/f'{label}_summary.json').write_text(json.dumps(result,indent=2)+'\n'); return result

def run_bypass(env,label,cmd,out):
    configure_rear(env,1.0); rows=[]
    # inverse of V22 operational affine mapping: vx half-range=.5, wz half-range=1.
    action=torch.zeros((1,17),device=env.device); action[0,0]=cmd[0]/.5; action[0,1]=cmd[1]/.25; action[0,2]=cmd[2]/1.0; obs=env._get_observations()
    with torch.no_grad():
        for k in range(250):
            nxt,rew,term,trunc,_=env.step(action); obs=nxt; rows.append({'step':k,'time_s':k*v22.CONTROL_DT,'actor_vx':float(action[0,0]),'actor_vy':float(action[0,1]),'actor_wz':float(action[0,2]),'cmd_vx':float(env.command[0,0]),'cmd_vy':float(env.command[0,1]),'cmd_wz':float(env.command[0,2]),'root_vx':float(env.robot.data.root_lin_vel_b[0,0]),'root_vy':float(env.robot.data.root_lin_vel_b[0,1]),'root_wz':float(env.robot.data.root_ang_vel_b[0,2]),'robot_yaw':float(torch.atan2(2*(env.robot.data.root_quat_w[0,0]*env.robot.data.root_quat_w[0,3]),1-2*(env.robot.data.root_quat_w[0,2]**2+env.robot.data.root_quat_w[0,3]**2))),'box_x':float(env.box.data.root_pos_w[0,0]),'box_y':float(env.box.data.root_pos_w[0,1]),'box_yaw':0.,'d_se2':float(env.latest_metrics['se2_error'][0]),'left_distance':float(env.latest_metrics['face_distance_L'][0]),'right_distance':float(env.latest_metrics['face_distance_R'][0]),'left_contact':bool(env.latest_metrics['left_contact'][0]),'right_contact':bool(env.latest_metrics['right_contact'][0]),'left_force':float(env.latest_metrics['left_force'][0]),'right_force':float(env.latest_metrics['right_force'][0])})
            if bool(term[0]) or bool(trunc[0]): break
    p=out/f'{label}_trace.csv'; p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return {'label':label,'requested_command':cmd,'frames':len(rows),**stats(rows)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);p.add_argument('--out-root',type=Path,required=True);p.add_argument('--seed',type=int,default=42);a=p.parse_args();a.out_root.mkdir(parents=True,exist_ok=True)
    mod,env=v22._load_scene(a.seed,1,a.out_root,'throughput'); env=v22.bind_v22(env,mod,a.seed); results={}
    for label,ck in (('u0',a.run_root/'checkpoint_update_0000.pt'),('u100',a.run_root/'checkpoint_update_0100.pt')):
        actor=v22.V22Actor().to(env.device); actor.load_state_dict(torch.load(ck,map_location=env.device,weights_only=False)['actor']); actor.eval(); results[label]=run_policy(env,actor,label,a.out_root)
    results['bypass_vx020']=run_bypass(env,'bypass_vx020',(.20,0.,0.),a.out_root); results['bypass_wz030']=run_bypass(env,'bypass_wz030',(0.,0.,.30),a.out_root)
    sign={'rear':[1,0,0],'front':[-1,0,0],'right':[0,1,0],'left':[0,-1,0]}
    (a.out_root/'V22_ORBITING_AUDIT.json').write_text(json.dumps({'video_checkpoint':'u0','video_deterministic':'MEAN','this_video_is_untrained_baseline':True,'goal_signs_box_frame':sign,'results':results},indent=2)+'\n'); env.close();mod.simulation_app.close()

if __name__=='__main__': raise SystemExit(main())
