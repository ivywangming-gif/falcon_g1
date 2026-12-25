#!/usr/bin/env python3
"""Read-only S2X startup-contract and OLD->H0 transition gate.

This runner uses the pinned CP1 Isaac Lab scene and official ONNX only.  It
does not alter the model, asset, gains, or contact settings.  The default CP1
runner remains the historical baseline; this file only adds explicit passive,
ready, stance, and upper-reference transition telemetry.
"""
from __future__ import annotations

import argparse, csv, json, math, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
URDF = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf")
H0_JSON = Path("/root/autodl-tmp/robotics/runs/s2x_g1_height_scaled_push_reference_20260824/HEIGHT_CANDIDATES.json")

def rpy(q):
    w,x,y,z = map(float,q)
    return (math.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),
            math.asin(max(-1.,min(1.,2*(w*y-z*x)))),
            math.atan2(2*(w*z+x*y),1-2*(y*y+z*z)))

def clean(v):
    if isinstance(v, np.ndarray): return v.tolist()
    if isinstance(v, (np.floating,)): return float(v)
    if isinstance(v, (np.integer,)): return int(v)
    if isinstance(v, dict): return {str(k): clean(x) for k,x in v.items()}
    if isinstance(v, (list,tuple)): return [clean(x) for x in v]
    return v

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--run-root',type=Path,required=True); ap.add_argument('--seed',type=int,default=20260824)
    a=ap.parse_args(); run=a.run_root.resolve(); run.mkdir(parents=True,exist_ok=True); (run/'videos').mkdir(exist_ok=True)
    sys.path[:0]=[str(REPO/'src'),str(REPO/'scripts'),'/root/autodl-tmp/robotics/falcon_sandbox/FALCON']
    old=list(sys.argv); sys.argv=[str(REPO/'scripts/s2x_g1_startup_contract_runner.py')]
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,enable_cameras=True).app
    import cv2, torch
    from isaacsim.core.utils.extensions import enable_extension
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
    from falcon_g1.cp1_policy import (ACTION_SCALE,DECIMATION,DEFAULT_JOINT_POS,ISAACLAB_JOINT_ORDER,
        ISAACLAB_TO_OFFICIAL,JOINT_KD,JOINT_KP,OFFICIAL_POLICY_JOINT_ORDER,OFFICIAL_TO_ISAACLAB,
        OnnxReferencePolicy,ObservationHistory,build_frame)
    from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT,JOINT_POS_LOWER,JOINT_POS_UPPER,JOINT_VELOCITY_LIMIT
    sys.argv=old
    torch.manual_seed(a.seed); np.random.seed(a.seed); enable_extension('isaacsim.asset.importer.urdf')
    usd=run/'artifacts/g1_usd'; usd.mkdir(parents=True,exist_ok=True)
    conv=UrdfConverter(UrdfConverterCfg(asset_path=str(URDF),usd_dir=str(usd),usd_file_name='g1_29dof_fakehand.usd',fix_base=False,merge_fixed_joints=True,force_usd_conversion=True,joint_drive=UrdfConverterCfg.JointDriveCfg(gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.,damping=0.),target_type='position')))
    sim=SimulationContext(SimulationCfg(dt=.005,render_interval=1,device='cuda:0'))
    gp=sim_utils.GroundPlaneCfg(); gp.func('/World/defaultGroundPlane',gp)
    acts={n:ImplicitActuatorCfg(joint_names_expr=[n],effort_limit_sim=float(JOINT_EFFORT_LIMIT[i]),velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[i]),stiffness=float(JOINT_KP[i]),damping=float(JOINT_KD[i])) for i,n in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    init={n:float(DEFAULT_JOINT_POS[i]) for i,n in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    robot=Articulation(ArticulationCfg(prim_path='/World/envs/env_0/Robot',spawn=sim_utils.UsdFileCfg(usd_path=conv.usd_path,activate_contact_sensors=True,articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True,enabled_self_collisions=True)),init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,.8),joint_pos=init),actuators=acts))
    lf=ContactSensor(ContactSensorCfg(prim_path='/World/envs/env_0/Robot/left_ankle_roll_link')); rf=ContactSensor(ContactSensorCfg(prim_path='/World/envs/env_0/Robot/right_ankle_roll_link'))
    cam=Camera(CameraCfg(prim_path='/World/StartupFront',update_period=0.,height=480,width=640,data_types=['rgb'],spawn=sim_utils.PinholeCameraCfg(focal_length=24.,focus_distance=4.,horizontal_aperture=20.955,clipping_range=(.1,20.))))
    side=Camera(CameraCfg(prim_path='/World/StartupSide',update_period=0.,height=480,width=640,data_types=['rgb'],spawn=sim_utils.PinholeCameraCfg(focal_length=24.,focus_distance=4.,horizontal_aperture=20.955,clipping_range=(.1,20.))))
    sim.reset(); robot.reset(); lf.reset(); rf.reset()
    if tuple(robot.joint_names)!=ISAACLAB_JOINT_ORDER: raise RuntimeError('JOINT_ORDER_MISMATCH')
    cam.set_world_poses_from_view(torch.tensor([[2.8,-3.8,1.65]],device=sim.device),torch.tensor([[0.,0.,.72]],device=sim.device)); side.set_world_poses_from_view(torch.tensor([[.35,3.8,1.25]],device=sim.device),torch.tensor([[.25,0.,.72]],device=sim.device))
    h0=np.asarray(json.loads(H0_JSON.read_text())['candidates'][0]['q_ref_upper_14d'],dtype=np.float32)
    q0=DEFAULT_JOINT_POS.copy(); q_init=q0.copy(); hist=ObservationHistory.zeros(); prev=np.zeros(29,dtype=np.float32); pol=OnnxReferencePolicy(); rows=[]; routes=[]; fronts=[]; sides=[]; first_lift=None; first_step=None; first_term=None
    # 0.5 s passive, 10 s official-style 500-tick READY, 2 s stance,
    # 2 s minimum-jerk OLD->H0, 1.5 s hold, 1 s walk ramp, 3 s steady.
    phases=[('PASSIVE_RESET',.5),('READY',10.),('POLICY_STANCE',2.),('UPPER_TRANSITION',2.),('HOLD',1.5),('WALK_RAMP',1.),('STEADY_WALK',3.)]
    bounds=[]; total=sum(x[1] for x in phases); n=int(round(total/.005)); t0=0.; current_phase='PASSIVE_RESET'; old_qref=np.zeros(14,np.float32); qtarget=robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].copy(); writer=cv2.VideoWriter(str(run/'videos/GLOBAL_FRONT.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),50.,(640,480)); swriter=cv2.VideoWriter(str(run/'videos/GLOBAL_SIDE.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),50.,(640,480))
    phase_idx=0; phase_start=0.; next_phase_end=phases[0][1]
    for k in range(n):
        t=k*.005
        while t>=next_phase_end-1e-9 and phase_idx<len(phases)-1:
            phase_start=next_phase_end; phase_idx+=1; next_phase_end+=phases[phase_idx][1]
        current_phase=phases[phase_idx][0]; local=t-phase_start
        control=(k%DECIMATION==0); cmd_vx=0.; stand=0.; action=prev.copy(); obs=None; qref=np.zeros(14,np.float32)
        if current_phase in ('UPPER_TRANSITION','HOLD','WALK_RAMP','STEADY_WALK'): qref=h0.copy() if current_phase!='UPPER_TRANSITION' else (10.*(min(1.,local/2.)**3)-15.*(min(1.,local/2.)**4)+6.*(min(1.,local/2.)**5))*h0
        if current_phase=='WALK_RAMP': cmd_vx=.3*min(1.,local/1.0); stand=1.
        elif current_phase=='STEADY_WALK': cmd_vx=.3; stand=1.
        if control:
            q=robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32); dq=robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
            fields={'actions':prev,'base_ang_vel':robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32),'command_ang_vel':np.array([0.],np.float32),'command_base_height':np.array([.75],np.float32),'command_lin_vel':np.array([cmd_vx,0.],np.float32),'command_stand':np.array([stand],np.float32),'command_waist_dofs':np.zeros(3,np.float32),'dof_pos':q-DEFAULT_JOINT_POS,'dof_vel':dq,'projected_gravity':robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32),'ref_upper_dof_pos':qref.copy()}
            obs=hist.push(build_frame(fields)); routes.append({'time_s':t,'phase':current_phase,'command_vx':cmd_vx,'command_stand':stand,'history_norm':float(np.linalg.norm(obs))})
            if current_phase in ('PASSIVE_RESET','READY'):
                # policy disabled/READY: no ONNX action; ready target is the
                # official current->default interpolation (already at default).
                action=np.zeros(29,np.float32); u=min(1.,max(0.,(t-.5)/10.)); qoff=q_init+(DEFAULT_JOINT_POS-q_init)*u; qoff[15:]=qref; qtarget=np.clip(qoff,JOINT_POS_LOWER,JOINT_POS_UPPER)
            else:
                action=pol(obs)[0]; prev=action.copy(); qtarget=np.clip(DEFAULT_JOINT_POS+ACTION_SCALE*action,JOINT_POS_LOWER,JOINT_POS_UPPER); qtarget[15:]=np.clip(qref+ACTION_SCALE*action[15:],JOINT_POS_LOWER[15:],JOINT_POS_UPPER[15:])
        robot.set_joint_position_target(torch.tensor(qtarget[np.asarray(OFFICIAL_TO_ISAACLAB)],device=sim.device).unsqueeze(0)); robot.write_data_to_sim(); sim.step(render=True); robot.update(.005); lf.update(.005); rf.update(.005)
        qact=robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)]; dqact=robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)]; root=robot.data.root_pos_w[0].detach().cpu().numpy(); rv=robot.data.root_lin_vel_b[0].detach().cpu().numpy(); grav=robot.data.projected_gravity_b[0].detach().cpu().numpy(); roll,pitch,yaw=rpy(robot.data.root_quat_w[0].detach().cpu().numpy()); foot_l=float(torch.linalg.vector_norm(lf.data.net_forces_w[0]).item())>5.; foot_r=float(torch.linalg.vector_norm(rf.data.net_forces_w[0]).item())>5.; torque=np.abs(robot.data.applied_torque[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)])/(JOINT_EFFORT_LIMIT+1e-8); fall=bool(root[2]<.55 or abs(roll)>.6 or abs(pitch)>.6)
        if current_phase in ('WALK_RAMP','STEADY_WALK') and first_lift is None and (not foot_l or not foot_r): first_lift=t
        if current_phase in ('WALK_RAMP','STEADY_WALK') and first_lift is not None and first_step is None and foot_l and foot_r: first_step=t
        if fall and first_term is None: first_term=t
        row={'time_s':t,'phase':current_phase,'control_tick':int(control),'command_vx':cmd_vx,'command_stand':stand,'q_ref_upper':json.dumps(qref.tolist()),'q_target_official':json.dumps(qtarget.tolist()),'q_actual_official':json.dumps(qact.tolist()),'dq_actual_official':json.dumps(dqact.tolist()),'root_vx':float(rv[0]),'root_z':float(root[2]),'roll':roll,'pitch':pitch,'yaw':yaw,'gravity_x':float(grav[0]),'gravity_y':float(grav[1]),'gravity_z':float(grav[2]),'foot_left':int(foot_l),'foot_right':int(foot_r),'max_torque_ratio':float(torque.max()),'torque_saturation_fraction':float(np.mean(torque>=.98)),'q_tracking_rms':float(np.sqrt(np.mean((qact[15:]-qref)**2))),'q_tracking_max':float(np.max(np.abs(qact[15:]-qref))),'fall_or_term':int(fall)}; rows.append(row)
        if control:
            center=torch.tensor([root[0],root[1],.72],device=sim.device); eye=center+torch.tensor([2.8,-3.8,1.65],device=sim.device); cam.set_world_poses_from_view(eye.unsqueeze(0),center.unsqueeze(0)); side.set_world_poses_from_view((center+torch.tensor([.35,3.8,.53],device=sim.device)).unsqueeze(0),center.unsqueeze(0)); cam.update(.02); side.update(.02); sim.render();
            im=cv2.cvtColor(cam.data.output['rgb'][0].detach().cpu().numpy()[...,:3],cv2.COLOR_RGB2BGR); si=cv2.cvtColor(side.data.output['rgb'][0].detach().cpu().numpy()[...,:3],cv2.COLOR_RGB2BGR); txt=f'S2X startup {current_phase} t={t:.2f}s cmd={cmd_vx:.2f} stand={int(stand)} vx={rv[0]:+.3f}'; cv2.putText(im,txt,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.45,(245,245,245),1); cv2.putText(si,txt,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.45,(245,245,245),1); writer.write(im); swriter.write(si)
        if first_term is not None: break
    writer.release(); swriter.release();
    with (run/'startup_timeline.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    steady=[r for r in rows if r['phase']=='STEADY_WALK' and r['time_s']>=18.0]; hold=[r for r in rows if r['phase']=='HOLD']; trans=[r for r in rows if r['phase']=='UPPER_TRANSITION']; stance=[r for r in rows if r['phase']=='POLICY_STANCE'];
    out={'passive_reset_s':.5,'ready_cycles_50hz':500,'policy_stance_s':2.,'transition_s':2.,'hold_s':1.5,'walk_ramp_s':1.,'termination_s':first_term,'first_foot_lift_s':first_lift,'first_step_complete_s':first_step,'max_torque_ratio':max((r['max_torque_ratio'] for r in rows),default=None),'longest_continuous_saturation_s':None,'saturation_fraction_all':float(np.mean([r['torque_saturation_fraction'] for r in rows])) if rows else None,'saturation_fraction_stance':float(np.mean([r['torque_saturation_fraction'] for r in stance])) if stance else None,'max_gravity_xy_steady':max(((r['gravity_x']**2+r['gravity_y']**2)**.5 for r in steady),default=None),'final_gravity':steady[-1]['gravity_z'] if steady else (rows[-1]['gravity_z'] if rows else None),'policy_stance_stable':first_term is None and bool(stance),'transition_stable':first_term is None and bool(trans) and max((r['q_tracking_rms'] for r in trans),default=99.)<.5,'hold_stable':first_term is None and bool(hold),'gait_stable':first_term is None and first_step is not None and len(steady)>=100 and .20<=float(np.mean([r['root_vx'] for r in steady]))<=.36,'root_vx_steady':float(np.mean([r['root_vx'] for r in steady])) if steady else None,'q_tracking_rms_transition':float(np.mean([r['q_tracking_rms'] for r in trans])) if trans else None,'q_tracking_rms_hold':float(np.mean([r['q_tracking_rms'] for r in hold])) if hold else None,'videos':{'front':str((run/'videos/GLOBAL_FRONT.mp4').resolve()),'side':str((run/'videos/GLOBAL_SIDE.mp4').resolve())},'no_box':True,'official_onnx':True}
    (run/'CORRECTED_OLD_TO_H0_RESULT.json').write_text(json.dumps(clean(out),indent=2)+'\n'); print(json.dumps(clean(out),indent=2)); app.close(wait_for_replicator=False,skip_cleanup=False)

if __name__=='__main__': main()
