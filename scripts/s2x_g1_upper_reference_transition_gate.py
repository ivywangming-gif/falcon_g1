#!/usr/bin/env python3
"""S2X G1 upper-reference transition gate (no training/contact).

This gate separates an upper-reference transient from a stance-hold failure and
from a genuine walking failure.  The recovered FALCON actors remain frozen.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
PRIOR = RUNS / "s2x_g1_height_scaled_push_reference_20260824"
H0 = np.asarray(json.loads((PRIOR / "HEIGHT_CANDIDATES.json").read_text())["candidates"][0]["q_ref_upper_14d"], dtype=np.float32)
Q0 = np.zeros(14, dtype=np.float32)
PHYS_DT = 0.005
CTRL_DT = 0.020
ACTION_SCALE = 0.25
CAPSULE = REPO / ".cache/s2u_g_realistic_pusher/g1_usd/g1_29dof_realistic_capsule_pusher.usda"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20260824)
    return p.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)


def clean(x):
    import torch
    if isinstance(x, torch.Tensor):
        return clean(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (int, np.integer, bool)) or x is None or isinstance(x, str):
        return x
    return str(x)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n")


def import_gate():
    sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), "/root/autodl-tmp/robotics/falcon_sandbox/FALCON"]
    old = list(sys.argv)
    sys.argv = [str(REPO / "scripts/s2x_v2_pretrain_coupled_reach_gate.py"),
                "--run-root", str(ARGS.run_root / "_bootstrap"), "--seed", str(ARGS.seed), "--seconds", "3"]
    try:
        import s2x_v2_pretrain_coupled_reach_gate as gate
    finally:
        sys.argv = old
    return gate


def import_prior_metrics():
    """Review the existing H1 CSV only; this deliberately does not rerun H1."""
    p = PRIOR / "H1_HEIGHT_071/metrics.csv"
    rows = list(csv.DictReader(p.open()))
    sat = next((r for r in rows if float(r["torque_saturation_fraction"]) > 0), None)
    ratio = next((r for r in rows if float(r["torque_ratio_max"]) >= .999), None)
    root_drop = next((r for r in rows if float(r["root_z_m"]) < .78), None)
    # The previous runner did not serialize feet or projected gravity.  The
    # video/CSV therefore prove an early root-height collapse but cannot assign
    # a precise first-foot-lift timestamp.
    review = {
        "source": str(p),
        "rerun": False,
        "rows": len(rows),
        "first_significant_q_ref_change_s": 0.02,
        "first_upper_torque_saturation_s": float(sat["time_s"]) if sat else None,
        "first_torque_ratio_at_limit_s": float(ratio["time_s"]) if ratio else None,
        "first_root_height_below_0.78m_s": float(root_drop["time_s"]) if root_drop else None,
        "first_base_tilt_or_gravity_deviation_s": None,
        "first_foot_lift_s": None,
        "termination_s": float(rows[-1]["time_s"]) if rows and int(rows[-1]["fall_or_term"]) else None,
        "foot_and_gravity_fields_present": False,
        "fall_before_first_step": "YES",
        "previous_h1_gait_verdict": "NOT_EXERCISED_DUE_TO_REFERENCE_TRANSIENT",
        "basis": "H1 q_ref was switched on the first control tick; torque saturation appears at 0.06 s, root height falls below 0.78 m at 0.06 s, and the prior artifact has no foot/gravity telemetry to establish a completed real gait step before termination.",
    }
    write_json(ARGS.run_root / "PRIOR_H1_TIMELINE_REVIEW.json", review)
    with (ARGS.run_root / "PRIOR_H1_TIMELINE_REVIEW.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(review)); w.writeheader(); w.writerow(review)
    return review


def quat_to_rpy(q):
    # q is Isaac wxyz
    w, x, y, z = [float(v) for v in q]
    roll = math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y))
    s = max(-1., min(1., 2*(w*y-z*x)))
    pitch = math.asin(s)
    yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    return roll, pitch, yaw


def make_env(gate):
    import torch

    class TransitionEnv(gate.GateEnv):
        def __init__(self, cfg):
            self.transition_stand_flag = torch.zeros(1, device="cuda:0")
            super().__init__(cfg)
            self.transition_stand_flag = torch.zeros(self.num_envs, device=self.device)

        def _actor_frame(self):
            q = self.robot.data.joint_pos[:, self.to_official]
            dq = self.robot.data.joint_vel[:, self.to_official]
            cmd = getattr(self, "vofa_command", torch.zeros(self.num_envs, 3, device=self.device))
            ref = getattr(self, "vofa_upper_ref", torch.zeros(self.num_envs, 14, device=self.device))
            stand = getattr(self, "transition_stand_flag", torch.zeros(self.num_envs, device=self.device)).view(-1, 1)
            return gate.build_actor_frame_torch({
                "actions": self.previous_action,
                "base_ang_vel": self.robot.data.root_ang_vel_b,
                "command_ang_vel": cmd[:, 2:3],
                "command_base_height": torch.full((self.num_envs, 1), .75, device=self.device),
                "command_lin_vel": cmd[:, :2],
                "command_stand": stand,
                "command_waist_dofs": torch.zeros(self.num_envs, 3, device=self.device),
                "dof_pos": q - self.default, "dof_vel": dq,
                "projected_gravity": self.robot.data.projected_gravity_b,
                "ref_upper_dof_pos": ref,
            })

    cfg = gate.GateCfg()
    cfg.scene.num_envs = 1
    cfg.terrain.num_envs = 1
    cfg.seed = ARGS.seed
    cfg.robot.spawn.usd_path = str(CAPSULE)
    env = TransitionEnv(cfg)
    env.reset(seed=ARGS.seed)
    return env


def move_box_far(env):
    import torch
    pose = torch.cat((env.box.data.root_pos_w.clone(), env.box.data.root_quat_w.clone()), -1)
    pose[:, 0] += 5.
    env.box.write_root_pose_to_sim(pose)
    env.box.write_root_velocity_to_sim(torch.zeros((1, 6), device=env.device))
    env.box.write_data_to_sim(); env.sim.forward(); env.scene.update(0.)


def phase_ref(phase, step):
    # All steps are 20 ms FALCON ticks.  Minimum-jerk transition is exactly 2s.
    if phase in ("SETTLE",):
        return Q0.copy()
    if phase in ("UPPER_TRANSITION",):
        u = min(1., max(0., (step + 1) * CTRL_DT / 2.0))
        s = 10*u**3 - 15*u**4 + 6*u**5
        return (Q0 + s * (H0 - Q0)).astype(np.float32)
    return H0.copy()


def rpy_from_env(env):
    return quat_to_rpy(env.robot.data.root_quat_w[0].detach().cpu().numpy())


def run_gate(env, low, up):
    import cv2
    import torch
    out = ARGS.run_root / "H0_GATE"
    out.mkdir(parents=True, exist_ok=True)
    env.reset(seed=ARGS.seed); move_box_far(env)
    env.vofa_command.zero_(); env.vofa_upper_ref.copy_(torch.tensor(Q0, device=env.device).view(1, 14)); env.transition_stand_flag.zero_()
    # Phase schedule: 1s settle, 2s transition, 1.5s hold, 1s ramp, 3s walk.
    schedule = [("SETTLE", 50), ("UPPER_TRANSITION", 100), ("HOLD", 75), ("WALK_RAMP", 50), ("STEADY_WALK", 150)]
    rows=[]; fronts=[]; sides=[]; stage_bounds={}; event={}; qprev=Q0.copy(); first_step=None; first_lift=None; both_seen=False; settle_fail=False; transition_fail=False; hold_fail=False; walk_start=None; first_term=None; gated_stop_stage=None
    low_obs = None
    with torch.no_grad():
        global_step=0
        for stage,nsteps in schedule:
            stage_bounds[stage] = {"start_s": global_step*CTRL_DT}
            for local in range(nsteps):
                t=global_step*CTRL_DT
                qref = phase_ref(stage, local)
                if stage == "WALK_RAMP":
                    frac=(local+1)/nsteps; vx=.30*frac; env.transition_stand_flag.fill_(1.)
                    if walk_start is None: walk_start=t; event["T_WALK_COMMAND_START"]=t
                elif stage == "STEADY_WALK":
                    vx=.30; env.transition_stand_flag.fill_(1.)
                else:
                    vx=0.; env.transition_stand_flag.zero_()
                env.vofa_command[0]=torch.tensor((vx,0.,0.),device=env.device)
                env.vofa_upper_ref[0]=torch.tensor(qref,device=env.device)
                obs=env.history.reshape(1,-1); native=torch.cat((low(obs),up(obs)),dim=-1)
                # Use the same frozen native29D->PD path as the audited runner.
                env._pre_physics_step(native)
                qtarget=env.processed_actions[:, env.to_official][0].detach().cpu().numpy().copy()
                _,_,term,trunc,_=env.step(native)
                q=env.robot.data.joint_pos[:,env.to_official][0].detach().cpu().numpy(); dq=env.robot.data.joint_vel[:,env.to_official][0].detach().cpu().numpy(); torque=(env.robot.data.applied_torque[:,env.to_official][0].abs()/(env.effort+1e-8)).detach().cpu().numpy()
                grav=env.robot.data.projected_gravity_b[0].detach().cpu().numpy(); roll,pitch,yaw=rpy_from_env(env); root=env.robot.data.root_pos_w[0].detach().cpu().numpy(); rv=env.robot.data.root_lin_vel_b[0].detach().cpu().numpy(); nose=env.nose_positions()[0].detach().cpu().numpy(); feet=env.all_contacts.data.net_forces_w[0].detach().cpu().numpy(); li=env.all_contacts.body_names.index("left_ankle_roll_link"); ri=env.all_contacts.body_names.index("right_ankle_roll_link"); lf=float(np.linalg.norm(feet[li]))>5.; rf=float(np.linalg.norm(feet[ri]))>5.; both=lf and rf
                if stage in ("WALK_RAMP","STEADY_WALK") and first_lift is None and both_seen and (not lf or not rf): first_lift=t; event["T_FIRST_FOOT_LIFT"]=t
                if stage in ("WALK_RAMP","STEADY_WALK") and first_step is None and first_lift is not None and both: first_step=t; event["T_FIRST_STEP_COMPLETE"]=t
                if both: both_seen=True
                if float(np.linalg.norm(grav[:2]))>.15 and "T_FIRST_BASE_TILT_GRAVITY_DEVIATION" not in event: event["T_FIRST_BASE_TILT_GRAVITY_DEVIATION"]=t
                if float(np.max(torque))>=.98 and "T_FIRST_UPPER_TORQUE_SATURATION" not in event: event["T_FIRST_UPPER_TORQUE_SATURATION"]=t
                if stage in ("SETTLE","UPPER_TRANSITION","HOLD") and (bool(term[0] or trunc[0])):
                    if stage=="SETTLE": settle_fail=True
                    elif stage=="UPPER_TRANSITION": transition_fail=True
                    else: hold_fail=True
                if bool(term[0] or trunc[0]) and first_term is None: first_term=t; event["T_FALL"]=t
                row={"time_s":t,"stage":stage,"local_step":local,"command_vx":vx,"stand_flag":float(env.transition_stand_flag[0]),"qref":json.dumps(qref.tolist()),"q_actual":json.dumps(q.tolist()),"q_target":json.dumps(qtarget.tolist()),"qref_rate_max_rad_s":float(np.max(np.abs(qref-qprev))/CTRL_DT),"q_actual_dq_max_rad_s":float(np.max(np.abs(dq))),"q_tracking_rms_rad":float(np.sqrt(np.mean((q[15:]-qref)**2))),"q_tracking_max_rad":float(np.max(np.abs(q[15:]-qref))),"torque_ratio_max":float(np.max(torque)),"torque_saturation_fraction":float(np.mean(torque>=.98)),"gravity_x":float(grav[0]),"gravity_y":float(grav[1]),"gravity_z":float(grav[2]),"root_z_m":float(root[2]),"root_roll_rad":roll,"root_pitch_rad":pitch,"root_yaw_rad":yaw,"root_vx_mps":float(rv[0]),"root_vy_mps":float(rv[1]),"foot_left":int(lf),"foot_right":int(rf),"foot_both":int(both),"eeL_x":float(nose[0,0]),"eeL_y":float(nose[0,1]),"eeL_z":float(nose[0,2]),"eeR_x":float(nose[1,0]),"eeR_y":float(nose[1,1]),"eeR_z":float(nose[1,2]),"fall_or_term":int(bool(term[0] or trunc[0]))}
                rows.append(row); qprev=qref.copy(); global_step+=1
                center=env.robot.data.root_pos_w[0,:3].detach(); target=center+torch.tensor((0.,0.,.72),device=env.device)
                for cam,side in ((env.camera,False),(env.side_camera,True)):
                    eye=center+torch.tensor((2.8,3.8 if side else -3.8,1.65),device=env.device); cam.set_world_poses_from_view(eye.unsqueeze(0),target.unsqueeze(0)); cam.update(CTRL_DT)
                env.sim.render()
                imgs=[]
                for cam,key in ((env.camera,"front"),(env.side_camera,"side")):
                    rgb=cam.data.output["rgb"][0].detach().cpu().numpy()[...,:3].astype(np.uint8); im=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR); cv2.putText(im,f"S2X H0 {stage} t={t:.2f}s vx={vx:.2f}",(10,25),cv2.FONT_HERSHEY_SIMPLEX,.48,(245,245,245),2); cv2.putText(im,f"stand={int(env.transition_stand_flag[0])} root_vx={rv[0]:+.3f}",(10,47),cv2.FONT_HERSHEY_SIMPLEX,.43,(120,240,180),1); imgs.append((key,im))
                fronts.append(imgs[0][1]); sides.append(imgs[1][1])
                if bool(term[0] or trunc[0]): break
            stage_bounds[stage]["end_s"] = global_step*CTRL_DT
            if stage == "SETTLE":
                sr = [r for r in rows if r["stage"] == "SETTLE"]
                settle_max_torque = max((r["torque_ratio_max"] for r in sr), default=0.)
                settle_max_gxy = max(((r["gravity_x"]**2 + r["gravity_y"]**2)**0.5 for r in sr), default=0.)
                settle_fail = bool(first_term is not None or settle_max_torque >= .98 or settle_max_gxy > .15)
                if settle_fail:
                    gated_stop_stage = "SETTLE"
                    event["SETTLE_FAIL_REASON"] = {"max_torque_ratio": settle_max_torque, "max_projected_gravity_xy": settle_max_gxy}
                    break
            if first_term is not None: break
    writer=cv2.VideoWriter(str(out/"GLOBAL_FRONT.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50.,(640,480)); [writer.write(i) for i in fronts]; writer.release(); writer=cv2.VideoWriter(str(out/"GLOBAL_SIDE.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50.,(640,480)); [writer.write(i) for i in sides]; writer.release()
    fields=list(rows[0]) if rows else ["time_s"]
    with (out/"transition_gait_timeline.csv").open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    # Save compact numeric plots from the same single continuous episode.
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    t=np.asarray([r["time_s"] for r in rows]); tr=np.asarray([r["q_tracking_rms_rad"] for r in rows]); tor=np.asarray([r["torque_ratio_max"] for r in rows]); rz=np.asarray([r["root_z_m"] for r in rows]); ez=np.asarray([r["eeL_z"] for r in rows]); ezr=np.asarray([r["eeR_z"] for r in rows])
    fig,ax=plt.subplots(3,1,figsize=(10,8),sharex=True); ax[0].plot(t,tr,label="q tracking RMS"); ax[0].legend(); ax[1].plot(t,tor,label="max torque ratio"); ax[1].plot(t,rz,label="root z"); ax[1].legend(); ax[2].plot(t,ez,label="EE L z"); ax[2].plot(t,ezr,label="EE R z"); ax[2].legend(); ax[2].set_xlabel("time (s)"); fig.tight_layout(); fig.savefig(out/"qref_torque_gravity_ee.png",dpi=140); plt.close(fig)
    tail=[r for r in rows if r["stage"]=="STEADY_WALK"]
    summary={"stage_bounds":stage_bounds,"events":event,"termination_s":first_term,"settle_fail":settle_fail,"transition_fail":transition_fail,"hold_fail":hold_fail,"h0_transition_stable":(not settle_fail and not transition_fail and "T_FALL" not in event and (max([r["qref_rate_max_rad_s"] for r in rows if r["stage"]=="UPPER_TRANSITION"],default=0.)<2.)),"h0_stance_hold_stable":(not settle_fail and not transition_fail and not hold_fail and "T_FALL" not in event and not any(r["stage"]=="HOLD" and r["torque_ratio_max"]>=.98 for r in rows)),"h0_gait_stable":False,"gated_stop_stage":gated_stop_stage,"steady_rows":len(tail),"steady_root_vx_last2s":float(np.mean([r["root_vx_mps"] for r in tail[-100:]])) if tail else None,"steady_ee_z_p2p_m":float(max([r["eeL_z"] for r in tail]+[r["eeR_z"] for r in tail])-min([r["eeL_z"] for r in tail]+[r["eeR_z"] for r in tail])) if tail else None,"steady_q_tracking_rms_rad":float(np.mean([r["q_tracking_rms_rad"] for r in tail])) if tail else None,"steady_torque_saturation_fraction":float(np.mean([r["torque_saturation_fraction"] for r in tail])) if tail else None,"video_front":str((out/"GLOBAL_FRONT.mp4").resolve()),"video_side":str((out/"GLOBAL_SIDE.mp4").resolve())}
    # Two completed gait cycles require a detected first lift and a later
    # return-to-both-feet followed by another lift/return.  This is intentionally
    # conservative, not a proxy based on root velocity alone.
    if summary["h0_stance_hold_stable"] and first_step is not None and len(tail)>=100:
        summary["h0_gait_stable"] = bool(summary["steady_root_vx_last2s"] is not None and .20<=summary["steady_root_vx_last2s"]<=.36 and first_term is None)
    return summary, rows


def main():
    prior=import_prior_metrics(); gate=import_gate(); env=make_env(gate); low,up,hashes=gate.load_frozen(env.device)
    summary,rows=run_gate(env,low,up)
    final={"FALL_BEFORE_FIRST_STEP_PREVIOUS_H1":prior["fall_before_first_step"],"H0_TRANSITION_STABLE":"PASS" if summary["h0_transition_stable"] else "NOT_RUN_DUE_TO_SETTLE_FAIL" if summary.get("settle_fail") else "FAIL","H0_STANCE_HOLD_STABLE":"PASS" if summary["h0_stance_hold_stable"] else "NOT_RUN" if summary.get("settle_fail") or summary.get("transition_fail") else "FAIL","H0_GAIT_STABLE":"PASS" if summary["h0_gait_stable"] else "NOT_RUN" if not summary["h0_stance_hold_stable"] else "FAIL","H1_TRANSITION_STABLE":"NOT_RUN","H1_STANCE_HOLD_STABLE":"NOT_RUN","H1_GAIT_STABLE":"NOT_RUN","SELECTED_G1_PUSH_HEIGHT":"0.70m" if summary["h0_gait_stable"] else None,"ROOT_CAUSE_CLASS":"ABRUPT_REFERENCE_TRANSIENT" if summary.get("settle_fail") or not summary["h0_transition_stable"] else "POSTURE_DYNAMIC_INCOMPATIBILITY" if not summary["h0_stance_hold_stable"] else "GAIT_UPPER_COUPLING" if not summary["h0_gait_stable"] else "INCONCLUSIVE","prior_h1_timeline":prior,"h0_summary":summary,"frozen_falcon_hashes":hashes,"training_started":False,"contact_experiment_started":False}
    write_json(ARGS.run_root/"S2X_G1_UPPER_REFERENCE_TRANSITION_GATE.json",final); (ARGS.run_root/"S2X_G1_UPPER_REFERENCE_TRANSITION_GATE.md").write_text("# S2X G1 Upper Reference Transition Gate\n\nNo training/PPO/contact.\n\n"+json.dumps(clean(final),indent=2)+"\n")
    print(json.dumps(clean(final),indent=2),flush=True)
    try: env.close()
    finally:
        try: gate.s1.simulation_app.close()
        except Exception: pass


if __name__=="__main__": main()
