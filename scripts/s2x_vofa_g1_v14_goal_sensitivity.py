#!/usr/bin/env python3
"""No-physics V13 actor goal sensitivity probe."""
import argparse, importlib.util, json, math, sys, types, csv
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
def load(path,name):
    sp=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(sp); sys.modules[name]=m; sp.loader.exec_module(m); return m
def main():
    import torch
    ap=argparse.ArgumentParser(); ap.add_argument('--run-root',type=Path,required=True); ap.add_argument('--checkpoint',type=Path,required=True); ap.add_argument('--seed',type=int,default=42); a=ap.parse_args(); out=a.run_root.resolve(); out.mkdir(parents=True,exist_ok=True)
    v13=load(HERE/'s2x_vofa_g1_v13_contact_transition.py','v14sens_v13'); v12=v13.load_v12(); v11=v12.load_v11(); v10=v11.load_v10(); ns=types.SimpleNamespace(num_envs=1,seed=a.seed,candidate='v11a'); v9,v6,e=v11.build_env(ns,'eval',out,v10); e._v12_v9=v9; e._v12_simulation_app=v6.simulation_app; e=v13.install_v13(e,v12,face_capture=False)
    p=torch.load(a.checkpoint.resolve(),map_location=e.device,weights_only=False); actor=v13.make_stage_b_actor(v9) if str(p.get('contract',{}).get('stage','')).startswith('B_') else v12.make_v12_actor(v9); actor.load_state_dict(p['actor'],strict=True); actor=actor.to(e.device); actor.eval()
    v9._set_fixed_eval_task(e,(1.8,0.),(3.,0.)); _=e._get_observations()
    # Change only goal tensors; robot, box pose, policy history and all state
    # buffers stay untouched, so each row is a same-state observation probe.
    goals={'FRONT':(3.,0.),'LEFT30':(3*math.cos(math.pi/6),3*math.sin(math.pi/6)),'RIGHT30':(3*math.cos(-math.pi/6),3*math.sin(-math.pi/6)),'LEFT90':(0.,3.),'RIGHT90':(0.,-3.),'REAR':(.6,0.),'ZERO_GOAL':(1.8,0.)}
    rows=[]
    for name,g in goals.items():
        e.v9_goal[:,0]=float(g[0]); e.v9_goal[:,1]=float(g[1]); e.goal_world[:]=e.v9_goal; ob=e._get_observations(); with_=ob['policy'];
        with torch.no_grad(): raw=actor.deterministic(with_)[0].detach().cpu().numpy()
        phys=np.r_[.70*max(float(raw[0]),0.),0.,float(np.clip(1.60*raw[2],-1,1)),.25*raw[3:11]]
        rows.append({'goal':name,'goal_x':g[0],'goal_y':g[1],'raw_vx':float(raw[0]),'raw_wz':float(raw[2]),'physical_vx':float(phys[0]),'physical_wz':float(phys[2]),'upper8_norm':float(np.linalg.norm(phys[3:])),'action':raw.tolist()})
    arr=np.asarray([[r['physical_vx'],r['physical_wz'],*r['action'][3:]] for r in rows]); d=np.linalg.norm(arr-arr[0],axis=1); lr=rows[1]['physical_wz']*rows[2]['physical_wz']<0
    result={'checkpoint':str(a.checkpoint.resolve()),'same_robot_box_state':True,'rows':rows,'delta_action_from_front':d.tolist(),'left_right_wz_opposite_sign':bool(lr),'GOAL_OBSERVATION_IGNORED':bool(np.max(d)<1e-3 or not lr)}
    (out/'goal_sensitivity').mkdir(exist_ok=True); (out/'goal_sensitivity/GOAL_ACTION_SENSITIVITY.json').write_text(json.dumps(result,indent=2)+'\n');
    with (out/'goal_sensitivity/goal_action_sensitivity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['goal','goal_x','goal_y','raw_vx','raw_wz','physical_vx','physical_wz','upper8_norm']); w.writeheader(); w.writerows([{k:r[k] for k in w.fieldnames} for r in rows])
    print(json.dumps(result,indent=2),flush=True); e.close(); v6.simulation_app.close()
if __name__=='__main__': main()
