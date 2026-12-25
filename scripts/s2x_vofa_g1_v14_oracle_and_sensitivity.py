#!/usr/bin/env python3
"""V14 no-training analytic oracle and goal-action sensitivity audit."""
from __future__ import annotations
import argparse, csv, importlib.util, json, math, sys, types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V13_PATH = Path(__file__).resolve().parent / "s2x_vofa_g1_v13_contact_transition.py"
V13_EVAL_PATH = Path(__file__).resolve().parent / "s2x_vofa_g1_v13_eval.py"

def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None: raise RuntimeError(f"IMPORT_FAIL:{path}")
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod); return mod

def wrap(a): return (a + math.pi) % (2*math.pi) - math.pi

def yaw_from_quat(q):
    q = q.detach().cpu().numpy().reshape(-1,4)[0]; w,x,y,z = q
    return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))

def make_oracle_actor(env, v13, goal_xy, reach=.3273992624769213, pre=.15):
    import torch
    class Oracle:
        def eval(self): return self
        def to(self, *_a, **_k): return self
        def deterministic(self, _obs):
            root = env.robot.data.root_pos_w[0,:2].detach().cpu().numpy()
            box = env.box.data.root_pos_w[0,:2].detach().cpu().numpy()
            g = np.asarray(goal_xy, dtype=float) - box; gn = g/(np.linalg.norm(g)+1e-9)
            # Fixed face geometry gives the contact/pre-push centers.  Before
            # contact, route to the pre-push point; after contact, align to the
            # current box->goal direction and keep forward motion.
            geom = v13.face_contact_geometry(env, .05, .05, reach, pre)
            ppre = env.v13_face_p_pre[0,:2].detach().cpu().numpy()
            dpre = float(np.linalg.norm(root-ppre))
            ryaw = yaw_from_quat(env.robot.data.root_quat_w[0])
            face_heading = math.atan2(float(gn[1]), float(gn[0]))
            if dpre > .38:
                target = ppre; heading = math.atan2(float(target[1]-root[1]), float(target[0]-root[0]))
            else:
                target = box + gn*.1; heading = face_heading
            err = wrap(heading-ryaw)
            wz = float(np.clip(2.2*err, -1.0, 1.0))
            # The official adapter maps raw vx through .7*relu(.); request
            # .30--.35m/s while preserving its frozen action semantics.
            vx = .34 if abs(err) < .65 else .22
            if dpre < .25 and abs(err) > .45: vx = .12
            if float(np.linalg.norm(g)) <= .30: vx = 0.; wz = 0.
            a = torch.zeros((1,11), device=env.device, dtype=torch.float32)
            a[0,0] = vx/.70; a[0,2] = wz/1.60
            return a
        __call__ = deterministic
    return Oracle()

def main():
    import torch
    ap=argparse.ArgumentParser(); ap.add_argument('--run-root',type=Path,required=True); ap.add_argument('--checkpoint',type=Path,required=True); ap.add_argument('--seconds',type=float,default=30.); ap.add_argument('--seed',type=int,default=42)
    args=ap.parse_args(); root=args.run_root.resolve(); root.mkdir(parents=True,exist_ok=True)
    v13=load_mod(V13_PATH,'v14_v13'); v12=v13.load_v12(); v11=v12.load_v11(); v10=v11.load_v10()
    ns=types.SimpleNamespace(num_envs=1,seed=args.seed,candidate='v11a')
    v9,v6,env=v11.build_env(ns,'eval',root,v10); env._v12_v9=v9; env._v12_simulation_app=v6.simulation_app
    env=v13.install_v13(env,v12,face_capture=True,face_margin_tangent_m=.05,face_margin_vertical_m=.05,base_to_pusher_reach_m=.3273992624769213,face_pre_offset_m=.15)
    payload=torch.load(args.checkpoint.resolve(),map_location=env.device,weights_only=False)
    if not str(payload.get('contract',{}).get('campaign','')).startswith('S2X_VOFA_G1_V13'): raise RuntimeError('V13_CHECKPOINT_REQUIRED')
    actor=v13.make_stage_b_actor(v9) if str(payload.get('contract',{}).get('stage','')).startswith('B_') else v12.make_v12_actor(v9)
    actor.load_state_dict(payload['actor'],strict=True); actor.eval()
    orig_set=v9._set_fixed_eval_task
    def set_task(e,obj,goal,mass=5.,friction=.15):
        out=orig_set(e,obj,goal,mass,friction); e.v13_lin_filter[:]=e.robot.data.root_lin_vel_b; e.v13_ang_filter[:]=e.robot.data.root_ang_vel_b
        cd,face,_,_,_=v13.face_contact_geometry(e,.05,.05,.3273992624769213,.15); e.v13_prev_contact_d[:]=cd; e.v13_prev_face[:]=face; e.v13_prev_face_phi[:]=e.v13_face_phi; e.v13_prev_no_contact[:]=True; e.v13_prev_bilateral[:]=False; return out
    v9._set_fixed_eval_task=set_task
    orig_img=v9._eval_images
    def images(e,sim,label,goal,robot,box,tr, tb):
        return orig_img(e,sim,label,goal,robot,box,tr,tb)
    v9._eval_images=images
    cases={'FRONT':((1.8,0.),(3.,0.)),'LEFT30':((1.8,0.),(3*math.cos(math.radians(30)),3*math.sin(math.radians(30)))),'RIGHT30':((1.8,0.),(3*math.cos(math.radians(-30)),3*math.sin(math.radians(-30))))}
    outsum={'cases':{},'checkpoint':str(args.checkpoint.resolve()),'oracle':True}
    try:
        for i,(label,(obj,goal)) in enumerate(cases.items()):
            od=root/'oracle'/label; od.mkdir(parents=True,exist_ok=True)
            print(f"ORACLE_CASE_START {label}", flush=True)
            oracle=make_oracle_actor(env,v13,goal)
            trace=[]; _orig_step=env.step
            def _trace_step(action, _orig=_orig_step, _trace=trace):
                out=_orig(action)
                q=env.robot.data.root_quat_w[0]; w,x,y,z=[float(t) for t in q.detach().cpu()]
                met=env.latest_metrics; _trace.append({'root_x':float(env.robot.data.root_pos_w[0,0]),'root_y':float(env.robot.data.root_pos_w[0,1]),'box_x':float(env.box.data.root_pos_w[0,0]),'box_y':float(env.box.data.root_pos_w[0,1]),'yaw':math.atan2(2*(w*z+x*y),1-2*(y*y+z*z)),'left':bool(met['left_contact'][0]),'right':bool(met['right_contact'][0])})
                return out
            env.step=_trace_step
            s=v9._eval_case(env,v6,oracle,'V14_ORACLE_'+label,obj,goal,od,args.seed+i,args.seconds,True)
            env.step=_orig_step
            with (od/'oracle_trace.csv').open('w',newline='') as f:
                if trace:
                    w=csv.DictWriter(f,fieldnames=list(trace[0])); w.writeheader(); w.writerows(trace)
            print(f"ORACLE_CASE_DONE {label}", flush=True)
            # Reclassify contact using the face-state and recent approach state.
            rows=[]; mp=od/'metrics.csv'
            if mp.exists():
                with mp.open() as f: rows=list(csv.DictReader(f))
            contact=[r for r in rows if str(r.get('left_contact','False'))=='True' or str(r.get('right_contact','False'))=='True']
            purposeful=False
            if contact:
                j=int(contact[0]['step']); pre_rows=rows[max(0,j-25):j]
                if pre_rows:
                    d=min(float(r.get('ee_distance','99')) for r in pre_rows); yaw=min(abs(float(r.get('yaw','99'))) for r in pre_rows)
                    purposeful=(d<.4 and yaw<math.radians(20))
            # Use the full root-base trace for the registered purposeful
            # criterion; V9's compact metrics omit root-y.
            if trace:
                j=next((k for k,t in enumerate(trace) if t['left'] or t['right']),None)
                if j is not None:
                    ok=0
                    for t in trace[max(0,j-25):j]:
                        bx,by=t['box_x'],t['box_y']; gx,gy=goal[0]-bx,goal[1]-by; nn=math.hypot(gx,gy)+1e-9; gx/=nn; gy/=nn
                        rrch=.3273992624769213
                        if label=='FRONT': px,py=bx-.7-rrch,by
                        elif label=='LEFT30': px,py=bx,by-.35-rrch
                        else: px,py=bx,by+.35+rrch
                        d=math.hypot(t['root_x']-(px-gx*pre),t['root_y']-(py-gy*pre)); ye=abs(wrap(t['yaw']-math.atan2(gy,gx)))
                        ok += int(d<.4 and ye<math.radians(20))
                    purposeful=ok>0
            s['purposeful_contact']=purposeful; s['incidental_contact']=bool(contact) and not purposeful; outsum['cases'][label]=s
        (root/'V14_ORACLE_SUMMARY.json').write_text(json.dumps(outsum,indent=2,sort_keys=True,default=str)+'\n')
        # Sensitivity: same reset and state, mutate only goal observation.
        sens=root/'goal_sensitivity'; sens.mkdir(parents=True,exist_ok=True)
        obj=(1.8,0.); goals={'FRONT':(3.,0.),'LEFT30':(3*math.cos(math.pi/6),3*math.sin(math.pi/6)),'RIGHT30':(3*math.cos(-math.pi/6),3*math.sin(-math.pi/6)),'LEFT90':(0.,3.),'RIGHT90':(0.,-3.),'REAR':(.6,0.)}
        v9._set_fixed_eval_task(env,obj,goals['FRONT']); obs=env._get_observations(); base_state={k:v.clone() for k,v in obs['policy'].items()} if isinstance(obs['policy'],dict) else None
        sens_rows=[]
        # keep robot/box fixed; only rewrite goal tensor then rebuild obs.
        for name,g in goals.items():
            v9._set_fixed_eval_task(env,obj,g); oo=env._get_observations()['policy']; a=actor.deterministic(oo)[0].detach().cpu().numpy(); phys=np.r_[.70*max(float(a[0]),0),0.,float(np.clip(1.60*a[2],-1,1)),.25*a[3:11]]; sens_rows.append({'goal':name,'goal_x':g[0],'goal_y':g[1],'raw_vx':a[0],'raw_wz':a[2],'physical_vx':phys[0],'physical_wz':phys[2],'upper8_norm':float(np.linalg.norm(phys[3:])),'action_json':json.dumps(a.tolist())})
        with (sens/'goal_action_sensitivity.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(sens_rows[0])); w.writeheader(); w.writerows(sens_rows)
        arr=np.asarray([[r['physical_vx'],r['physical_wz'],*json.loads(r['action_json'])[3:]] for r in sens_rows]); diffs=np.linalg.norm(arr-arr[0],axis=1); sensitivity={'rows':sens_rows,'delta_from_front':diffs.tolist(),'left_right_wz_sign':{'left':sens_rows[1]['physical_wz'],'right':sens_rows[2]['physical_wz']},'goal_observation_ignored':bool(np.max(diffs)<1e-3 or np.sign(sens_rows[1]['physical_wz'])==np.sign(sens_rows[2]['physical_wz']))}
        (sens/'GOAL_ACTION_SENSITIVITY.json').write_text(json.dumps(sensitivity,indent=2,default=str)+'\n'); outsum['sensitivity']=sensitivity; (root/'V14_ORACLE_SUMMARY.json').write_text(json.dumps(outsum,indent=2,sort_keys=True,default=str)+'\n'); print(json.dumps(outsum,indent=2,default=str),flush=True)
    finally:
        try: env.close()
        finally: v6.simulation_app.close()

if __name__=='__main__': main()
