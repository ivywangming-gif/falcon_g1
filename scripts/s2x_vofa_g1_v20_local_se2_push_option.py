#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, importlib.util, json, math, sys, types
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
V13_PATH = HERE / "s2x_vofa_g1_v13_contact_transition.py"
DT = 0.02

def load(path, name):
    sp = importlib.util.spec_from_file_location(name, path)
    if not sp or not sp.loader:
        raise RuntimeError(f"IMPORT_FAIL:{path}")
    mod = importlib.util.module_from_spec(sp); sys.modules[name] = mod
    sp.loader.exec_module(mod); return mod

def wrap(x): return (x + math.pi) % (2*math.pi) - math.pi

def quat_yaw(q):
    w,x,y,z = [float(v) for v in q]
    return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))

def build(root, seed):
    v13 = load(V13_PATH, f"v20_v13_{seed}")
    v12 = v13.load_v12(); v11 = v12.load_v11(); v10 = v11.load_v10()
    ns = types.SimpleNamespace(num_envs=1, seed=seed, candidate="v11a")
    v9, v6, env = v11.build_env(ns, "eval", root / f"lowlevel_seed{seed}", v10)
    env._v12_v9 = v9; env._v12_simulation_app = v6.simulation_app
    env = v13.install_v13(env, v12, face_capture=True,
        face_margin_tangent_m=.05, face_margin_vertical_m=.05,
        base_to_pusher_reach_m=.3273992624769213, face_pre_offset_m=.15)
    env.v9_rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    v9._set_fixed_eval_task(env, (1.8,0.0), (3.0,0.0), mass=5.0, friction=.15)
    env.v13_lin_filter[:] = env.robot.data.root_lin_vel_b
    env.v13_ang_filter[:] = env.robot.data.root_ang_vel_b
    v13.face_contact_geometry(env,.05,.05,.3273992624769213,.15)
    env.v13_prev_contact_d[:] = torch_norm(env.robot.data.root_pos_w[:,:2]-env.v13_face_p_contact[:,:2])
    env.v13_prev_face_phi[:] = env.v13_face_phi
    env.v13_prev_no_contact[:] = True; env.v13_prev_bilateral[:] = False
    return v13,v9,v6,env

def torch_norm(x):
    import torch
    return torch.linalg.vector_norm(x, dim=-1)

def make_action(env, hold):
    import torch
    root = env.robot.data.root_pos_w[0,:2].detach().cpu().numpy()
    box = env.box.data.root_pos_w[0,:2].detach().cpu().numpy()
    goal = env.v9_goal[0,:2].detach().cpu().numpy()
    g = goal-box; g = g/(np.linalg.norm(g)+1e-9)
    ry = quat_yaw(env.robot.data.root_quat_w[0].detach().cpu().numpy())
    if hold:
        # V11's inherited adapter maps non-positive raw vx to a true zero
        # command.  This is a contact hold, not another forward push.
        vx, wz = 0.0, 0.0
    else:
        ppre = env.v13_face_p_pre[0,:2].detach().cpu().numpy()
        dpre = float(np.linalg.norm(root-ppre))
        target = ppre if dpre > .38 else box + .10*g
        err = wrap(math.atan2(float(target[1]-root[1]),float(target[0]-root[0]))-ry)
        wz = float(np.clip(2.2*err,-1.,1.)); vx = .34 if abs(err)<.65 else .22
        if dpre < .25 and abs(err)>.45: vx=.12
    a=torch.zeros((1,11),device=env.device)
    # This environment is built through V11: physical_vx=.30+.40*raw for
    # positive raw and physical_vx=0 for non-positive raw.  Encode the
    # desired physical pre-contact speed through that actual contract.
    a[0,0] = -0.1 if hold else float(np.clip((vx - .30) / .40, -1., 1.))
    a[0,2]=wz/1.60
    return a,vx,wz

def take_snapshot(env):
    import torch
    return {k:v[0].detach().cpu() for k,v in {
        "robot_joint_pos":env.robot.data.joint_pos,
        "robot_joint_vel":env.robot.data.joint_vel,
        "robot_root_pose":env.robot.data.root_pose_w,
        "robot_root_vel":env.robot.data.root_vel_w,
        "box_root_pose":env.box.data.root_pose_w,
        "box_root_vel":env.box.data.root_vel_w,
        "native_history":env.native_history,
        "raw_high_action":env.raw_high_action,
        "physical_high_action":env.physical_high_action,
        "q_ref_upper":env.q_ref_upper}.items()}

def run_one(root, seed, max_seconds):
    import torch
    v13,v9,v6,env=build(root,seed)
    out=root/f"seed{seed}"; out.mkdir(parents=True,exist_ok=True)
    rows=[]; first_l=first_r=first_b=None; run=longest=0.; hold=False; handoff=None; ill_any=False; fall_any=False; peak=0.
    try:
        for k in range(int(max_seconds/DT)):
            a,vx,wz=make_action(env,hold)
            with torch.no_grad(): nxt,rew,term,trunc,_=env.step(a)
            t=(k+1)*DT; m=env.latest_metrics
            l=bool(m["left_contact"][0]); r=bool(m["right_contact"][0]); b=l and r
            lf=float(m["left_force"][0]); rf=float(m["right_force"][0]); peak=max(peak,lf,rf)
            ill=float(m["illegal_force"][0])>v6.ILLEGAL_TERMINATION_FORCE_N
            if l and first_l is None: first_l=t
            if r and first_r is None: first_r=t
            # Freeze as soon as either filtered pusher-box pair first
            # touches; this avoids one extra high-speed unilateral impact
            # step while the other hand catches up.
            if (l or r) and not hold:
                hold = True
            if b and first_b is None: first_b=t
            if b: run+=DT; longest=max(longest,run)
            else: run=0.
            ill_any|=ill; fall_any|=bool(term[0])
            rows.append({"time_s":t,"hold":hold,"vx_cmd":vx,"wz_cmd":wz,"left_contact":l,"right_contact":r,"bilateral":b,"left_force_N":lf,"right_force_N":rf,"illegal":ill,"fall":bool(term[0]),"root_vx":float(m["root_vx"][0]),"box_vx":float(m["box_vx"][0])})
            if hold and longest>=.30 and handoff is None:
                handoff=take_snapshot(env); break
            if bool((term|trunc)[0]): break
        with (out/"initializer_metrics.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        if handoff is not None: torch.save(handoff,out/"PUSH_INIT_READY_STATE.pt")
        result={"seed":seed,"status":"PASS" if handoff is not None and not ill_any and not fall_any else "FAIL","first_left_contact_s":first_l,"first_right_contact_s":first_r,"first_bilateral_s":first_b,"longest_bilateral_s":longest,"bilateral_fraction":sum(x["bilateral"] for x in rows)/max(1,len(rows)),"peak_single_hand_force_N":peak,"illegal":ill_any,"fall":fall_any,"handoff_state":str(out/"PUSH_INIT_READY_STATE.pt") if handoff is not None else None,"metrics":str(out/"initializer_metrics.csv")}
        (out/"summary.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
        return result
    finally:
        env.close(); v6.simulation_app.close()

def main():
    p=argparse.ArgumentParser(); p.add_argument("--run-root",type=Path,required=True); p.add_argument("--max-seconds",type=float,default=8.0); p.add_argument("--seeds",default="42,43,44"); a=p.parse_args()
    root=a.run_root.resolve(); root.mkdir(parents=True,exist_ok=True)
    results=[run_one(root,int(s),a.max_seconds) for s in a.seeds.split(",")]
    payload={"campaign":"S2X_VOFA_G1_V20_LOCAL_SE2_PUSH_OPTION","initializer":"FRONT_analytic_then_low_speed_hold","checkpoint_loaded":False,"ppo_started":False,"seeds":results,"all_pass":all(r["status"]=="PASS" for r in results)}
    (root/"PUSH_INIT_READY.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
    print(json.dumps(payload,indent=2),flush=True)

if __name__=="__main__":
    main()
