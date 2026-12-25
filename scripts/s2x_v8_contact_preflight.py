#!/usr/bin/env python3
"""V8 short official-FALCON real-contact preflight with full-body evidence.

No teacher, checkpoint, optimizer, or controller/asset modification is used.
The only action is the fixed approved official command ``vx=+0.30``.  Contact
is taken exclusively from the Box ContactSensor force_matrix_w rows for the
two terminal pusher links.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
V6 = REPO / "scripts/s2x_vofa_g1_clean_teacher_v6.py"


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20260824)
    p.add_argument("--seconds", type=float, default=3.0)
    return p.parse_args()


A = parse(); A.run_root = A.run_root.resolve(); A.run_root.mkdir(parents=True, exist_ok=True)
os.environ["S2X_V6_RESET_UPPER_OLD"] = "1"
os.environ["S2X_V6_BOX_CENTER_X"] = "1.8"
sys.argv = ["s2x_vofa_g1_clean_teacher_v6.py", "--mode", "gate", "--run-root", str(A.run_root / "v6_import"), "--num-envs", "1", "--seed", str(A.seed)]


def load():
    spec = importlib.util.spec_from_file_location("v8_preflight_v6", str(V6))
    m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m
    assert spec.loader is not None; spec.loader.exec_module(m); return m


def clean(x):
    if hasattr(x, "detach"): return clean(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)): return float(x)
    if isinstance(x, (np.integer, int, bool)) or x is None or isinstance(x, str): return x
    return str(x)


def goal_marker(m):
    from isaaclab import sim as sim_utils
    red = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.92, 0.02, 0.02), opacity=0.38)
    pinmat = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.03, 0.03), opacity=0.95)
    disc = sim_utils.CylinderCfg(radius=0.30, height=0.008, axis="Z", visual_material=red, collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False))
    pin = sim_utils.CylinderCfg(radius=0.035, height=0.16, axis="Z", visual_material=pinmat, collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False))
    disc.func("/World/S2X_V8_PreflightGoal", disc, translation=(3.0, 0.0, 0.004))
    pin.func("/World/S2X_V8_PreflightGoalPin", pin, translation=(3.0, 0.0, 0.08))


def camera_frames(m, env, label):
    import cv2
    # Include robot, temporary contact box, and the formal goal in every frame.
    device = env.device
    center = m.torch.tensor([1.45, 0.0, 0.58], device=device)
    fe = center + m.torch.tensor([3.5, 3.7, 2.0], device=device)
    se = center + m.torch.tensor([0.0, 4.6, 1.6], device=device)
    target = center
    env.front_camera.set_world_poses_from_view(fe[None], target[None]); env.side_camera.set_world_poses_from_view(se[None], target[None])
    env.front_camera.update(m.CONTROL_DT); env.side_camera.update(m.CONTROL_DT); env.sim.render()
    out=[]
    for cam in (env.front_camera, env.side_camera):
        im=cam.data.output["rgb"][0].detach().cpu().numpy()[...,:3].astype(np.uint8); im=cv2.cvtColor(im,cv2.COLOR_RGB2BGR)
        cv2.putText(im, f"S2X V8 CONTACT PREFLIGHT | {label} | GOAL=(3,0) r=.30", (8,24), cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),2,cv2.LINE_AA)
        out.append(im)
    return out


def main():
    m=load(); import cv2; import torch
    env=m.build_env(1,"gate")
    try:
        goal_marker(m); env.box_center_x=1.8
        env.reset(seed=A.seed)
        # Measure the actual sphere endpoint and place the temporary box at a
        # positive 0.30m surface gap, preserving all box physics properties.
        sph=env._sphere_centers()[0].detach(); bx=float(sph[:,0].mean()+.032+.30+m.BOX_DIMS[0]/2)
        env.box_center_x=bx; env.reset(seed=A.seed)
        sph=env._sphere_centers()[0].detach(); box=env.box.data.root_pos_w[0].detach()
        initial_gap=(box[0]-m.BOX_DIMS[0]/2-sph[:,0]-.032).cpu().numpy()
        out=A.run_root/"CONTACT_PREFLIGHT"; out.mkdir(parents=True,exist_ok=True)
        fw=cv2.VideoWriter(str(out/"CONTACT_PREFLIGHT_FRONT.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50,(640,480)); sw=cv2.VideoWriter(str(out/"CONTACT_PREFLIGHT_SIDE.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50,(640,480))
        rows=[]; first_left=first_right=first_bilat=first_illegal=first_contact=None; bilat_run=longest=0; prev=(False,False); box0=float(env.box.data.root_pos_w[0,0]); closest=1e9
        im=camera_frames(m,env,"RESET"); cv2.imwrite(str(out/"RESET_FRONT.png"),im[0]); cv2.imwrite(str(out/"RESET_SIDE.png"),im[1]); fw.write(im[0]); sw.write(im[1])
        action=torch.zeros((1,m.ACTION_DIM),device=env.device); action[0,0]=.30
        with torch.no_grad():
            for k in range(int(round(A.seconds/m.CONTROL_DT))):
                obs,reward,term,trunc,_=env.step(action); t=(k+1)*m.CONTROL_DT
                sph=env._sphere_centers()[0].detach().cpu().numpy(); bp=env.box.data.root_pos_w[0].detach().cpu().numpy(); bv=env.box.data.root_lin_vel_w[0].detach().cpu().numpy(); rv=env.robot.data.root_lin_vel_b[0].detach().cpu().numpy()
                mat=env._box_contact_matrix()[0].detach().cpu().numpy(); lv=mat[env.left_contact_id]; rr=mat[env.right_contact_id]; ln=float(np.linalg.norm(lv)); rn=float(np.linalg.norm(rr)); left=ln>m.CONTACT_THRESHOLD_N; right=rn>m.CONTACT_THRESHOLD_N; bilat=left and right
                illegal=float(np.linalg.norm(mat[env.illegal_ids.detach().cpu().numpy()],axis=-1).max()) if env.illegal_ids.numel() else 0.; gap=bp[0]-m.BOX_DIMS[0]/2-sph[:,0]-.032
                if first_left is None and left: first_left=t
                if first_right is None and right: first_right=t
                if first_contact is None and (left or right): first_contact=t; ev=camera_frames(m,env,"FIRST_CONTACT"); cv2.imwrite(str(out/"FIRST_CONTACT_FRONT.png"),ev[0]); cv2.imwrite(str(out/"FIRST_CONTACT_SIDE.png"),ev[1])
                if first_bilat is None and bilat: first_bilat=t; ev=camera_frames(m,env,"FIRST_BILATERAL"); cv2.imwrite(str(out/"FIRST_BILATERAL_FRONT.png"),ev[0]); cv2.imwrite(str(out/"FIRST_BILATERAL_SIDE.png"),ev[1])
                if first_illegal is None and illegal>m.ILLEGAL_TERMINATION_FORCE_N: first_illegal=t; ev=camera_frames(m,env,"FIRST_ILLEGAL"); cv2.imwrite(str(out/"FIRST_ILLEGAL_FRONT.png"),ev[0]); cv2.imwrite(str(out/"FIRST_ILLEGAL_SIDE.png"),ev[1])
                if bilat: bilat_run+=1; longest=max(longest,bilat_run)
                else: bilat_run=0
                if not (left or right) and float(gap.mean())<closest: closest=float(gap.mean()); ev=camera_frames(m,env,"CLOSEST_PRECONTACT"); cv2.imwrite(str(out/"CLOSEST_PRECONTACT_FRONT.png"),ev[0]); cv2.imwrite(str(out/"CLOSEST_PRECONTACT_SIDE.png"),ev[1])
                done=bool((term|trunc)[0]); im=camera_frames(m,env,f"t={t:.2f}s L/R={int(left)}/{int(right)} gap={gap.mean():+.3f}m"); fw.write(im[0]); sw.write(im[1])
                rows.append({"step":k,"time_s":t,"gap_left_m":float(gap[0]),"gap_right_m":float(gap[1]),"root_vx":float(rv[0]),"box_x":float(bp[0]),"box_vx":float(bv[0]),"box_displacement_m":float(bp[0]-box0),"left_force_x_N":float(lv[0]),"left_force_y_N":float(lv[1]),"left_force_z_N":float(lv[2]),"left_force_N":ln,"right_force_x_N":float(rr[0]),"right_force_y_N":float(rr[1]),"right_force_z_N":float(rr[2]),"right_force_N":rn,"left_box_contact":int(left),"right_box_contact":int(right),"bilateral_box_contact":int(bilat),"illegal_force_N":illegal,"physical_vx":float(env.command[0,0]),"terminated":int(done)})
                if done:
                    ev=camera_frames(m,env,"TERMINATION"); cv2.imwrite(str(out/"TERMINATION_FRONT.png"),ev[0]); cv2.imwrite(str(out/"TERMINATION_SIDE.png"),ev[1]); break
        fw.release(); sw.release()
        with (out/"contact_preflight.csv").open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        result={"initial_gap_m":initial_gap.tolist(),"box_center_x":bx,"first_left_contact_s":first_left,"first_right_contact_s":first_right,"first_contact_s":first_contact,"first_bilateral_s":first_bilat,"first_illegal_s":first_illegal,"bilateral_fraction":float(np.mean([r["bilateral_box_contact"] for r in rows])) if rows else 0.,"longest_bilateral_s":float(longest*m.CONTROL_DT),"max_left_force_N":max((r["left_force_N"] for r in rows),default=0.),"max_right_force_N":max((r["right_force_N"] for r in rows),default=0.),"box_displacement_m":rows[-1]["box_displacement_m"] if rows else 0.,"max_box_vx":max((abs(r["box_vx"]) for r in rows),default=0.),"contact_source":"Box ContactSensor.force_matrix_w rows left_rubber_hand/right_rubber_hand","video_front":str(out/"CONTACT_PREFLIGHT_FRONT.mp4"),"video_side":str(out/"CONTACT_PREFLIGHT_SIDE.mp4"),"pass":bool(first_contact is not None and max((r["left_force_N"] for r in rows),default=0.)>0 and abs(rows[-1]["box_displacement_m"])>1e-4)}
        (out/"CONTACT_PREFLIGHT_SUMMARY.json").write_text(json.dumps(result,indent=2)+"\n")
    finally:
        env.close(); m.simulation_app.close()
    print(json.dumps(clean(result),indent=2))


if __name__=="__main__":
    try: main()
    except Exception as e:
        (A.run_root/"CONTACT_PREFLIGHT_FAILURE.json").write_text(json.dumps({"type":type(e).__name__,"error":str(e)},indent=2)); raise
