#!/usr/bin/env python3
"""S2X_VOFA_G1_REWARD_RESET_LOCK_V4.

Phase 1 is deliberately no-training: canonical reward finite-difference,
fixed 1.8 m free-space reset, and three 1 s no-contact command ramps with
front/side video.  The module also exposes V4Env/canonical_reward for the
fresh PPO runner which is only allowed after this gate passes.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
TEACHER_PATH = REPO / "scripts/s2x_vofa_g1_teacher_smoke_v3.py"
OLD_REF = REPO.parent / "runs/s2x_vofa_g1_baseline_contract_reset_v3_20260824/OLD_SPHERE_REFERENCE.json"
CONFIG = REPO.parent / "runs/s2x_vofa_official_teacher_fidelity_lock_20260823/teacher_policy/config.yaml"
BOX_CENTER_DISTANCE_M = 1.8
BOX_DIMS = (1.4, 0.7, 0.8)
BOX_MASS = 5.0
BOX_FRICTION = 0.15
SPHERE_RADIUS = 0.032
HZ = 50
DT = 0.02


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20260824)
    p.add_argument("--phase", choices=("gate", "dynamic"), default="gate")
    return p.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)

# The worker imported by the locked teacher module creates the one official
# SimulationApp.  Selecting video mode makes its existing ReviewCamera part of
# the scene; no second SimulationApp is ever created.
old_argv = list(sys.argv)
os.environ["S2X_SCENE_MODE"] = "video"
# V4 is being rerun under the locked VOFA G1 command contract: all three
# direct command cases, including zero velocity, carry walking=1.
os.environ["S2X_FIXED_WALKING_FLAG"] = "1"
os.environ["S2X_OFFICIAL_ACTION_CLIP"] = "1"
sys.argv = [str(TEACHER_PATH), "--run-root", str(ARGS.run_root / "_scene"), "--num-envs", "1", "--updates", "1", "--seed", str(ARGS.seed)]
try:
    import s2x_vofa_g1_teacher_smoke_v3 as teacher
finally:
    sys.argv = old_argv
teacher.s1.ARGS.mode = "video"

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


def jread(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)) + "\n")


def csv_row(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            w.writeheader()
        w.writerow({k: (float(v) if isinstance(v, (np.floating, torch.Tensor)) and np.ndim(v) == 0 else v) for k, v in row.items()})


def quat_tilt(q):
    # Small-angle world tilt proxy, matching the object-balance norm semantics.
    return torch.stack((2.0 * q[:, 1], 2.0 * q[:, 2]), -1)


def canonical_reward(env, previous_high, current_high):
    sphere = env.sphere_centers()
    box = env.box.data.root_pos_w
    d = torch.linalg.vector_norm(sphere - box.unsqueeze(1), dim=-1)
    left = torch.exp(-d[:, 0].square() / (2.0 ** 2))
    right = torch.exp(-d[:, 1].square() / (2.0 ** 2))
    reach = 2.0 * left * right / (left + right + 1e-8)
    goal_d = torch.linalg.vector_norm(env.goal_world - box, dim=-1)
    push = torch.exp(-goal_d.square() / (10.0 ** 2))
    robot_obj = box - env.robot.data.root_pos_w
    obj_goal = env.goal_world - box
    cosine = torch.nn.functional.cosine_similarity(robot_obj, obj_goal, dim=-1).clamp(-1.0, 1.0)
    alignment = torch.exp(-(torch.acos(cosine).square() / (.25 ** 2)))
    action_rate = -(current_high - previous_high).square().sum(-1)
    balance = -.5 * quat_tilt(env.box.data.root_quat_w).square().sum(-1)
    upper_action = -.5 * current_high[:, 3:].square().sum(-1)
    terms = {
        "reach_raw": reach, "reach_weighted": 1.25 * reach,
        "push_raw": push, "push_weighted": 2.5 * push,
        "alignment_raw": alignment, "alignment_weighted": 2.0 * alignment,
        "action_rate_penalty": action_rate,
        "object_balance_penalty": balance,
        "upper_action_penalty": upper_action,
        "left_ee_distance": d[:, 0], "right_ee_distance": d[:, 1],
        "goal_distance": goal_d, "root_vx": env.robot.data.root_lin_vel_b[:, 0],
        "box_vx": env.box.data.root_lin_vel_w[:, 0],
    }
    total = terms["reach_weighted"] + terms["push_weighted"] + terms["alignment_weighted"] + terms["action_rate_penalty"] + terms["object_balance_penalty"] + terms["upper_action_penalty"]
    return total, terms


class V4Env(teacher.TeacherEnv):
    """TeacherEnv with the permanent horizontal 1.8 m free-space reset."""
    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if not hasattr(self, "upper_ref"):
            return
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        ids = env_ids.to(device=self.device, dtype=torch.long)
        root = self.robot.data.root_pos_w[ids]
        pose = torch.zeros(len(ids), 7, device=self.device)
        pose[:, 0] = root[:, 0] + BOX_CENTER_DISTANCE_M
        pose[:, 1] = root[:, 1]
        pose[:, 2] = self.scene.env_origins[ids, 2] + 0.4
        pose[:, 3] = 1.0
        self.box.write_root_pose_to_sim(pose, ids)
        self.box.write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=self.device), ids)
        self.goal_world[ids] = pose[:, :3] + torch.tensor((1.2, 0.0, 0.0), device=self.device)
        self.box.write_data_to_sim()


@teacher.s1.configclass
class V4EnvCfg(teacher.TeacherEnvCfg):
    episode_length_s = 30.0


def make_env():
    cfg = V4EnvCfg()
    cfg.scene.num_envs = 1
    cfg.terrain.num_envs = 1
    cfg.robot.spawn.usd_path = str(teacher.SPHERE_USD)
    cfg.seed = ARGS.seed
    env = V4Env(cfg)
    env.reset(seed=ARGS.seed)
    return env


def camera_frame(env, view, label):
    root = env.robot.data.root_pos_w[0]
    box = env.box.data.root_pos_w[0]
    target = torch.tensor([[float((root[0] + box[0]) * .5), float(root[1]), .70]], device=env.device)
    if view == "front":
        eye = target + torch.tensor([[2.7, -4.0, 1.65]], device=env.device)
    else:
        eye = target + torch.tensor([[.8, 4.0, 1.35]], device=env.device)
    env.camera.set_world_poses_from_view(eye, target)
    env.camera.update(DT)
    env.sim.render()
    rgb = env.camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.putText(image, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .48, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def reset_geometry(env):
    sphere = env.sphere_centers()[0]
    box = env.box.data.root_pos_w[0]
    face_x = float(box[0] - .70)
    gaps = [face_x - (float(sphere[i, 0]) + SPHERE_RADIUS) for i in range(2)]
    return {"robot_base_m": env.robot.data.root_pos_w[0].detach().cpu().tolist(), "sphere_centers_m": sphere.detach().cpu().tolist(), "box_center_m": box.detach().cpu().tolist(), "box_rear_face_x_m": face_x, "sphere_to_face_gap_m": gaps, "goal_m": env.goal_world[0].detach().cpu().tolist(), "robot_base_to_object_center_horizontal_m": float(torch.linalg.vector_norm(box[:2] - env.robot.data.root_pos_w[0, :2]))}


def write_reset_png(env, out, geom):
    image = camera_frame(env, "front", "V4 RESET | base-to-object=1.8m | free-space")
    cv2.putText(image, f"base=({geom['robot_base_m'][0]:+.2f},{geom['robot_base_m'][1]:+.2f}) box=({geom['box_center_m'][0]:+.2f},{geom['box_center_m'][1]:+.2f})", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(image, f"sphere->face L/R={geom['sphere_to_face_gap_m'][0]:.3f}/{geom['sphere_to_face_gap_m'][1]:.3f}m goal=+1.2m", (10, 68), cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "RESET_FRONT.png"), image)
    image = camera_frame(env, "side", "V4 RESET SIDE | base-to-object=1.8m")
    cv2.putText(image, f"box face x={geom['box_rear_face_x_m']:.3f}m sphere r={SPHERE_RADIUS:.3f}m", (10, 48), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "RESET_SIDE.png"), image)


def finite_difference(env, out):
    base = env.robot.data.root_pos_w.clone()
    box = env.box.data.root_pos_w.clone()
    sphere = env.sphere_centers().clone()
    dxs = np.asarray((-.05, -.01, 0., .01, .05), dtype=np.float64)
    rows = []
    for dx in dxs:
        shifted = sphere + torch.tensor((dx, 0., 0.), device=env.device)
        d = torch.linalg.vector_norm(shifted - box.unsqueeze(1), dim=-1)
        l = torch.exp(-d[:, 0].square() / 4.0); r = torch.exp(-d[:, 1].square() / 4.0)
        reach = 2*l*r/(l+r+1e-8)
        goal_d = torch.linalg.vector_norm(env.goal_world - box, dim=-1)
        push = torch.exp(-goal_d.square()/100.)
        robot_obj = box - (base + torch.tensor((dx, 0., 0.), device=env.device))
        obj_goal = env.goal_world - box
        align = torch.exp(-(torch.acos(torch.nn.functional.cosine_similarity(robot_obj, obj_goal, dim=-1).clamp(-1,1)).square()/.25**2))
        rows.append({"dx_robot_toward_object_m": float(dx), "distance_L_m": float(d[0,0]), "distance_R_m": float(d[0,1]), "harmonic_reach": float(reach[0]), "push": float(push[0]), "alignment": float(align[0])})
    with (out / "reward_landscape.csv").open("w", newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    plt.figure(figsize=(6,4)); plt.plot([r["dx_robot_toward_object_m"] for r in rows],[r["harmonic_reach"] for r in rows],"o-",label="reach"); plt.xlabel("robot virtual shift +x toward object (m)"); plt.ylabel("harmonic reach"); plt.grid(True); plt.legend(); plt.tight_layout(); plt.savefig(out/"reward_landscape.png",dpi=140); plt.close()
    return rows


def dynamic_case(env, onnx, out, name, sign):
    env.reset(seed=ARGS.seed)
    geom = reset_geometry(env)
    video_dir = out / name.lower(); video_dir.mkdir(parents=True, exist_ok=True)
    front_writer = cv2.VideoWriter(str(video_dir / "GLOBAL_FRONT.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 50., (640,480))
    side_writer = cv2.VideoWriter(str(video_dir / "GLOBAL_SIDE.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 50., (640,480))
    initial_box = env.box.data.root_pos_w.clone(); initial_root = env.robot.data.root_pos_w.clone(); prev = torch.zeros(1,17,device=env.device)
    rows=[]; max_contact=0.; max_illegal=0.; first_contact=None; termination_s=None; last_front=None; last_side=None
    for step in range(50):
        ramp=(step+1)/50.; command=torch.tensor([[sign*.30*ramp,0.,0.]],device=env.device)
        env.vofa_command.copy_(command); env.upper_ref.copy_(env.upper_ref.new_tensor(jread(OLD_REF)["upper_q_14d"]).expand(1,-1))
        # Update the newest history frame with the command that is about to be
        # inferred.  Replacing (rather than appending) avoids the one-tick
        # stale-command lag while preserving the official five-frame lifecycle.
        current_frame = env._actor_frame()
        if step == 0:
            # Registered FALCON lifecycle: four zero history frames plus the
            # current frame, not five replicated reset frames.
            env.history.zero_()
            env.history[:, -1] = current_frame
        else:
            env.history[:, -1] = current_frame
        native=onnx(env.history.reshape(1,-1)); _,_,term,trunc,_=env.step(native)
        terminated=bool(term[0] | trunc[0])
        # DirectRLEnv resets a terminated slot internally.  Do not encode that
        # reset state as if it were a later time in the same video.
        if terminated:
            termination_s=(step+1)*DT
            if last_front is not None:
                cv2.imwrite(str(video_dir/"TERMINATION_PREVIOUS_FRONT.png"),last_front)
                cv2.imwrite(str(video_dir/"TERMINATION_PREVIOUS_SIDE.png"),last_side)
            break
        current=torch.cat((command,torch.zeros(1,14,device=env.device)), -1); reward,terms=canonical_reward(env,prev,current); prev=current
        force=env._contact_forces()[:,[env.box_left_contact_id,env.box_right_contact_id]]; cn=torch.linalg.vector_norm(force,dim=-1); contact=bool((cn>0.25).any()); max_contact=max(max_contact,float(cn.max())); illegal_force=torch.linalg.vector_norm(env._contact_forces()[:,env.illegal_ids],dim=-1); max_illegal=max(max_illegal,float(illegal_force.max()))
        if contact and first_contact is None: first_contact=(step+1)*DT
        row={"time_s":(step+1)*DT,"cmd_vx":float(command[0,0]),"root_x_m":float((env.robot.data.root_pos_w[0,0]-initial_root[0,0]).item()),"root_vx_mps":float(terms["root_vx"][0]),"box_x_m":float((env.box.data.root_pos_w[0,0]-initial_box[0,0]).item()),"box_vx_mps":float(terms["box_vx"][0]),"left_ee_distance_m":float(terms["left_ee_distance"][0]),"right_ee_distance_m":float(terms["right_ee_distance"][0]),"reach":float(terms["reach_raw"][0]),"action_rate_penalty":float(terms["action_rate_penalty"][0]),"object_balance_penalty":float(terms["object_balance_penalty"][0]),"upper_action_penalty":float(terms["upper_action_penalty"][0]),"total_reward":float(reward[0]),"contact":contact,"illegal":float(illegal_force.max()),"termination":bool(term[0]|trunc[0])}; rows.append(row)
        for view, writer in (("front",front_writer),("side",side_writer)):
            im=camera_frame(env,view,f"V4 {name} t={(step+1)*DT:.2f}s cmd={float(command[0,0]):+.2f} reach={float(terms['reach_raw'][0]):.3f}"); writer.write(im)
            if view=="front": last_front=im
            else: last_side=im
            if step in (24,49): cv2.imwrite(str(video_dir/f"t_{'0p5' if step==24 else '1p0'}s_{view}.png"),im)
        if step==0:
            cv2.imwrite(str(video_dir/"RESET.png"),camera_frame(env,"front",f"V4 {name} RESET"))
    front_writer.release(); side_writer.release()
    with (video_dir/"metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    front_writer.release(); side_writer.release()
    summary={"case":name,"first_contact_s":first_contact,"termination_s":termination_s,"max_contact_force_N":max_contact,"max_illegal_force_N":max_illegal,"fall":termination_s is not None,"root_displacement_m":rows[-1]["root_x_m"] if rows else 0.0,"box_displacement_m":rows[-1]["box_x_m"] if rows else 0.0,"ee_distance_delta_m":((rows[-1]["left_ee_distance_m"]+rows[-1]["right_ee_distance_m"])-(rows[0]["left_ee_distance_m"]+rows[0]["right_ee_distance_m"])) if rows else 0.0,"reach_delta":rows[-1]["reach"]-rows[0]["reach"] if rows else 0.0,"video_front":str(video_dir/"GLOBAL_FRONT.mp4"),"video_side":str(video_dir/"GLOBAL_SIDE.mp4"),"frames":len(rows)};write_json(video_dir/"summary.json",summary); return summary


def main():
    out=ARGS.run_root; env=make_env(); geom=reset_geometry(env); write_json(out/"RESET_GEOMETRY.json",geom); write_reset_png(env,out,geom)
    gap0=geom["sphere_to_face_gap_m"]; finite=finite_difference(env,out)
    # Validate reset without advancing the command case: 10 zero-command steps.
    initial_box=env.box.data.root_pos_w.clone(); env.vofa_command.zero_(); env.upper_ref.copy_(env.upper_ref.new_tensor(jread(OLD_REF)["upper_q_14d"]).expand(1,-1)); onnx=teacher.OfficialOnnx(teacher.ONNX); reset_contact=False; reset_illegal=False
    for _ in range(10):
        env.step(onnx(env.history.reshape(1,-1))); force=env._contact_forces(); reset_contact |= bool(torch.linalg.vector_norm(force[:,[env.box_left_contact_id,env.box_right_contact_id]],dim=-1).max()>0.25); reset_illegal |= bool(torch.linalg.vector_norm(force[:,env.illegal_ids],dim=-1).max()>0.25)
    reset_disp=float(torch.linalg.vector_norm(env.box.data.root_pos_w-initial_box,dim=-1).max())
    reset_pass=(min(gap0)>0.4 and not reset_contact and not reset_illegal and reset_disp<0.005)
    env.reset(seed=ARGS.seed); cases={n:dynamic_case(env,onnx,out,n,s) for n,s in (("BACKWARD",-1),("ZERO",0),("FORWARD",1))}
    forward=cases["FORWARD"]; backward=cases["BACKWARD"]; dynamic_pass=(forward["ee_distance_delta_m"]<0 and forward["reach_delta"]>0 and backward["ee_distance_delta_m"]>0 and backward["reach_delta"]<0 and all(not x["fall"] and x["first_contact_s"] is None and x["max_illegal_force_N"]<0.25 for x in cases.values()))
    result={"RESET_FREE_SPACE": "PASS" if reset_pass else "FAIL", "reset_geometry":geom,"reset_first_0p2s_box_displacement_m":reset_disp,"RESET_REWARD_CANONICAL":True,"PENALTY_SCHEDULE_SEMANTICS":"UNRESOLVED","FINITE_DIFFERENCE_REACH_PASS":bool(all(finite[i]["harmonic_reach"]<finite[i+1]["harmonic_reach"] for i in range(4))),"NO_CONTACT_DYNAMIC_DIRECTION_PASS":"PASS" if dynamic_pass else "FAIL","cases":cases,"throughput_authorized":bool(reset_pass and dynamic_pass),"MAX_STABLE_NUM_ENVS":"PENDING_THROUGHPUT" if reset_pass and dynamic_pass else "NOT_RUN_GATE_FAILED","S2X_READY_FOR_FRESH_PPO":"PENDING_THROUGHPUT" if reset_pass and dynamic_pass else "NO"}
    write_json(out/"S2X_VOFA_G1_REWARD_RESET_LOCK_V4.json",result); print(json.dumps(result,indent=2),flush=True); env.close(); teacher.s1.simulation_app.close()


if __name__ == "__main__": main()
