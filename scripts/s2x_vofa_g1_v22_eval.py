#!/usr/bin/env python3
"""Deterministic evaluation for the completed S2X V22 straight-push run."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
import s2x_vofa_g1_v22_straight_se2_push as v22  # noqa: E402

TEMPLATES = v22.TEMPLATES
BOX_DIMS = v22.BOX_DIMS
BOX_CENTER = np.asarray(v22.BOX_CENTER, dtype=np.float32)
CONTROL_DT = v22.CONTROL_DT


def clean(x):
    import torch
    if isinstance(x, torch.Tensor): return clean(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, dict): return {str(k): clean(y) for k,y in x.items()}
    if isinstance(x, (list,tuple)): return [clean(y) for y in x]
    if isinstance(x, (np.floating,float)): return float(x) if math.isfinite(float(x)) else None
    if isinstance(x,(np.integer,int,bool)) or x is None or isinstance(x,str): return x
    return str(x)


def quat_for_yaw(yaw):
    return [math.cos(yaw/2), 0., 0., math.sin(yaw/2)]


def configure_case(env, template: int, distance: float):
    import torch
    env.reset(seed=42 + int(template) * 100 + int(round(distance*100)))
    env.v22_template[:] = int(template)
    env.v22_goal_yaw[:] = 0.
    box_pose = env.box.data.root_pose_w.clone(); box_pose[:, :3] = box_pose.new_tensor([1.8,0.,.4]); box_pose[:,3:7] = box_pose.new_tensor([1.,0.,0.,0.])
    root = env.robot.data.root_pose_w.clone(); root[:,2] = .80; root[:,7:] = 0.
    hx,hy=BOX_DIMS[0]/2,BOX_DIMS[1]/2
    c=np.array([1.8,0.],dtype=np.float32)
    if template == 0: root[0,:2]=root.new_tensor([c[0]-hx-.30,c[1]]); yaw=0.; inward=(1.,0.)
    elif template == 1: root[0,:2]=root.new_tensor([c[0]+hx+.30,c[1]]); yaw=math.pi; inward=(-1.,0.)
    elif template == 2: root[0,:2]=root.new_tensor([c[0],c[1]-hy-.30]); yaw=math.pi/2; inward=(0.,1.)
    else: root[0,:2]=root.new_tensor([c[0],c[1]+hy+.30]); yaw=-math.pi/2; inward=(0.,-1.)
    root[0,3:7] = root.new_tensor(quat_for_yaw(yaw))
    env.robot.write_root_pose_to_sim(root[:,:7]); env.robot.write_root_velocity_to_sim(torch.zeros((1,6),device=env.device))
    env.box.write_root_pose_to_sim(box_pose[:,:7]); env.box.write_root_velocity_to_sim(torch.zeros((1,6),device=env.device)); env.robot.write_data_to_sim(); env.box.write_data_to_sim()
    env.v22_goal_world[:] = box_pose.new_tensor([1.8+inward[0]*distance, inward[1]*distance, .4])
    env.v22_goal_prev[:] = distance; env.v22_bilateral_time.zero_(); env.v22_success_time.zero_(); env.v22_success.zero_(); env.v22_episode_steps.zero_()
    try: env.robot.update(0.0); env.box.update(0.0)
    except Exception: pass
    return yaw


def set_cameras(env):
    import torch
    center=(env.robot.data.root_pos_w[0,:3]+env.box.data.root_pos_w[0,:3])*.5; d=env.device
    target=center+torch.tensor([0.,0.,.58],device=d)
    env.front_camera.set_world_poses_from_view((center+torch.tensor([2.9,2.9,1.65],device=d))[None],target[None])
    env.side_camera.set_world_poses_from_view((center+torch.tensor([0.,3.4,1.45],device=d))[None],target[None])
    env.front_camera.update(CONTROL_DT); env.side_camera.update(CONTROL_DT)


def camera_frame(env, which, text):
    import cv2
    set_cameras(env); cam=env.front_camera if which=="front" else env.side_camera
    im=cam.data.output["rgb"][0].detach().cpu().numpy()[...,:3].astype(np.uint8); im=cv2.cvtColor(im,cv2.COLOR_RGB2BGR)
    cv2.putText(im,text,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),2)
    return im


def top_frame(root_path, box_path, goal, text):
    import cv2
    im=np.full((480,640,3),235,np.uint8); scale=120.; origin=np.array([320.,300.])
    def pt(p): return (int(origin[0]+p[1]*scale),int(origin[1]-p[0]*scale))
    cv2.line(im,pt([goal[0]-0.15,goal[1]]),pt([goal[0]+0.15,goal[1]]),(0,0,220),2)
    cv2.line(im,pt([goal[0],goal[1]-0.15]),pt([goal[0],goal[1]+0.15]),(0,0,220),2)
    if len(box_path)>1: cv2.polylines(im,[np.asarray([pt(x) for x in box_path],np.int32)],False,(120,70,20),2)
    if len(root_path)>1: cv2.polylines(im,[np.asarray([pt(x) for x in root_path],np.int32)],False,(30,150,30),2)
    cv2.putText(im,text,(10,24),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),2); return im


def run_case(env, actor, checkpoint, template, distance, out_dir, record=False):
    import torch, cv2
    configure_case(env,template,distance); obs,_=env._get_observations(),None
    out_dir.mkdir(parents=True,exist_ok=True); videos=out_dir/"videos"; videos.mkdir(exist_ok=True)
    writers={}
    if record:
        for view in ("front","side"):
            writers[view]=cv2.VideoWriter(str(videos/f"GLOBAL_{view.upper()}.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50.,(640,480))
        top_writer=cv2.VideoWriter(str(videos/"GLOBAL_TOPDOWN.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50.,(640,480))
    root_path=[]; box_path=[]; rows=[]; first_contact=None; first_bilateral=None; illegal_time=None; bilateral_frames=0; longest=0.; run=0.; min_d=1e9; success=False; term=None
    if record:
        cv2.imwrite(str(out_dir/"reset_front.png"),camera_frame(env,"front",f"{checkpoint} {TEMPLATES[template]} d={distance:.2f} RESET")); cv2.imwrite(str(out_dir/"reset_side.png"),camera_frame(env,"side",f"{checkpoint} RESET")); cv2.imwrite(str(out_dir/"reset_topdown.png"),top_frame([],[],[float(env.v22_goal_world[0,0]),float(env.v22_goal_world[0,1])],f"{checkpoint} RESET"))
    max_steps=int(30./CONTROL_DT)
    with torch.no_grad():
        for k in range(max_steps):
            a=torch.tanh(actor.net(obs["policy"])); nxt,reward,terminated,truncated,_=env.step(a); obs=nxt
            rp=env.robot.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); bp=env.box.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); root_path.append(rp); box_path.append(bp)
            m=env.latest_metrics; bil=bool(m["bilateral_contact"][0]); lf=bool(m["left_contact"][0]); rf=bool(m["right_contact"][0]); ill=float(m["illegal_force"][0]); d=float(m["se2_error"][0]); min_d=min(min_d,d)
            if lf and first_contact is None: first_contact=k*CONTROL_DT
            if bil and first_bilateral is None: first_bilateral=k*CONTROL_DT
            if ill>v22.ILLEGAL_TERMINATION_FORCE_N and illegal_time is None: illegal_time=k*CONTROL_DT
            bilateral_frames += int(bil); run=run+1 if bil else 0; longest=max(longest,run*CONTROL_DT)
            rows.append({"step":k,"time_s":k*CONTROL_DT,"template":TEMPLATES[template],"goal_distance_m":float(m["goal_dp"][0]),"goal_yaw_error_rad":float(m["goal_yaw"][0]),"se2_error_m":d,"root_vx":float(m["root_vx"][0]),"box_vx":float(m["box_vx"][0]),"left_contact":lf,"right_contact":rf,"bilateral":bil,"illegal_force":ill})
            if record:
                writers["front"].write(camera_frame(env,"front",f"{checkpoint} {TEMPLATES[template]} t={k*CONTROL_DT:.2f}")); writers["side"].write(camera_frame(env,"side",f"{checkpoint} {TEMPLATES[template]} t={k*CONTROL_DT:.2f}")); top_writer.write(top_frame(root_path,box_path,[float(env.v22_goal_world[0,0]),float(env.v22_goal_world[0,1])],f"{checkpoint} {TEMPLATES[template]} t={k*CONTROL_DT:.2f}"))
            if bool(terminated[0]) or bool(truncated[0]): term=k*CONTROL_DT; success=bool(env.v22_success[0]); break
    if record:
        for w in writers.values(): w.release()
        top_writer.release();
        cv2.imwrite(str(out_dir/"end_front.png"),camera_frame(env,"front",f"{checkpoint} END")); cv2.imwrite(str(out_dir/"end_side.png"),camera_frame(env,"side",f"{checkpoint} END")); cv2.imwrite(str(out_dir/"end_topdown.png"),top_frame(root_path,box_path,[float(env.v22_goal_world[0,0]),float(env.v22_goal_world[0,1])],f"{checkpoint} END"))
    with (out_dir/"metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ["step"]); w.writeheader(); w.writerows(rows)
    final=rows[-1] if rows else {}
    result={"checkpoint":checkpoint,"template":TEMPLATES[template],"goal_distance_m":distance,"final_dp_m":float(final.get("goal_distance_m",99)),"final_yaw_error_rad":float(final.get("goal_yaw_error_rad",99)),"final_se2_error_m":float(final.get("se2_error_m",99)),"min_se2_error_m":min_d,"box_displacement_m":float(np.linalg.norm(np.asarray(box_path[-1])-BOX_CENTER[:2])) if box_path else 0.,"bilateral_fraction":bilateral_frames/max(1,len(rows)),"longest_bilateral_s":longest,"first_contact_s":first_contact,"first_bilateral_s":first_bilateral,"illegal_time_s":illegal_time,"success":success,"termination_or_timeout_s":term,"recorded":record}
    (out_dir/"summary.json").write_text(json.dumps(result,indent=2)+"\n"); return result


def main():
    p=argparse.ArgumentParser(); p.add_argument("--run-root",type=Path,required=True); p.add_argument("--out-root",type=Path,required=True); p.add_argument("--seed",type=int,default=42); a=p.parse_args(); a.out_root.mkdir(parents=True,exist_ok=True)
    import torch
    mod,env=v22._load_scene(a.seed,1,a.out_root,"eval"); env=v22.bind_v22(env,mod,a.seed)
    rows=[]
    for label,ckpt in (("u0",a.run_root/"checkpoint_update_0000.pt"),("u100",a.run_root/"checkpoint_update_0100.pt")):
        actor=v22.V22Actor().to(env.device); state=torch.load(ckpt,map_location=env.device,weights_only=False); actor.load_state_dict(state["actor"]); actor.eval()
        for ti in range(4):
            for d in (.25,.5,1.0,1.5,2.0):
                rec=(d==1.0 and ti==0)
                rows.append(run_case(env,actor,label,ti,d,a.out_root/label/TEMPLATES[ti]/f"goal_{d:.2f}",rec))
    with (a.out_root/"evaluation_summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (a.out_root/"EVAL_RESULT.json").write_text(json.dumps({"checkpoints":["u0","u100"],"goals":[.25,.5,1.,1.5,2.],"templates":list(TEMPLATES),"rows":rows},indent=2)+"\n"); env.close(); mod.simulation_app.close()


if __name__=="__main__": raise SystemExit(main())
