#!/usr/bin/env python3
"""S2V classical capsule-pusher baseline (no training).

D0 is a real PhysX low-force bilateral preload from the human-confirmed
8-mm precontact pose. D1 is run only when D0 passes and adds the classical
object-velocity/standoff loops. The actual solved q_ref and box pose are read
from S2U-G static artifacts; no nominal IK target is regenerated.
"""
from __future__ import annotations
import argparse, csv, json, math, os, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
RUN_DEFAULT=Path('/root/autodl-tmp/robotics/runs/s2v_classical_handles_push_baseline_20260823')
ASSET=Path(os.environ.get('S2V_USD', str(ROOT/'.cache/s2u_g_realistic_pusher/g1_usd/g1_29dof_realistic_capsule_pusher.usda')))
PREVIEW=Path(os.environ.get('S2V_PREVIEW_JSON','/root/autodl-tmp/robotics/runs/s2u_g_realistic_pusher_precontact_preview_20260823/STATIC_PRECONTACT.json'))
IK=Path(os.environ.get('S2V_IK_JSON','/root/autodl-tmp/robotics/runs/s2u_g_realistic_pusher_precontact_preview_20260820/POSITION_ONLY_IK_PRECONTACT.json'))
# Prefer the same preview folder's IK if the override path is stale.
if not IK.is_file(): IK=PREVIEW.parent/'POSITION_ONLY_IK_PRECONTACT.json'
DT=0.005; DECIMATION=4; CONTROL_DT=DT*DECIMATION
BOX_DIMS=np.asarray([1.4,.7,.8],dtype=np.float64); BOX_MASS=5.; BOX_FRICTION=.15
RADIUS=.032; TOUCH_N=.50; FORCE_TARGET_D0=1.75; SOFT_GUARD=8.; HARD_TOTAL=30.
APPROACH_SPEED=.0015; FORCE_K=0.000015; FORCE_STEP=.00006
F_BREAK=8.; F_AT03=12.; KV_BOX=12.; KD_STANDOFF=2.0; DSAFE_MIN=0.25; DSAFE_MAX=.50
EVENTS=('FIRST_LEFT_CONTACT','FIRST_RIGHT_CONTACT','FIRST_BILATERAL','2S_BILATERAL','FIRST_BOX_0P3','FIRST_ILLEGAL')

def clean(v):
    if isinstance(v,dict): return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [clean(x) for x in v]
    if isinstance(v,np.ndarray): return clean(v.tolist())
    if isinstance(v,(np.floating,float)): return float(v) if np.isfinite(v) else None
    if isinstance(v,(np.integer,int,bool)) or v is None or isinstance(v,str): return v
    return str(v)
def write_json(p,v):
    p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(clean(v),indent=2)+'\n')
def qrot(q,v):
    q=np.asarray(q,dtype=np.float64); q=q/max(np.linalg.norm(q),1e-12); w,x,y,z=q; v=np.asarray(v,dtype=np.float64)
    return v*(2*w*w-1)+2*w*np.cross(np.array([x,y,z]),v)+2*np.array([x,y,z])*np.dot(np.array([x,y,z]),v)
def rpy(q):
    w,x,y,z=map(float,q); return (math.atan2(2*(w*x+y*z),1-2*(x*x+y*y)), math.asin(np.clip(2*(w*y-z*x),-1,1)), math.atan2(2*(w*z+x*y),1-2*(y*y+z*z)))
def smooth(u):
    u=float(np.clip(u,0,1)); return 3*u*u-2*u*u*u
def event_png(path,event,front,side,t,observed=True):
    import cv2
    if front is None or side is None:return
    path.mkdir(parents=True,exist_ok=True); color=(0,220,0) if observed else (0,0,255); lab=f'{event} t={t:.3f}s' if observed else f'{event} NOT_OBSERVED t={t:.3f}s'
    for im,name in ((front,'FRONT'),(side,'SIDE')):
        bgr=cv2.cvtColor(np.asarray(im).copy(),cv2.COLOR_RGB2BGR); cv2.putText(bgr,lab,(12,28),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2,cv2.LINE_AA); cv2.imwrite(str(path/f'{event}_{name}.png'),bgr)

def run(args):
    run_root=args.run_root.resolve(); run_root.mkdir(parents=True,exist_ok=True)
    preview=json.loads(PREVIEW.read_text()); ik=json.loads(IK.read_text())
    # These are the actually rendered/frozen targets, not a nominal recompute.
    qref_off=np.asarray(ik['q_ref_upper_14d'],dtype=np.float32)
    box_center=np.asarray(preview['box_center_world_m'],dtype=np.float64)
    initial_rear=float(preview['box_rear_face_x_m']); initial_standoff=float(preview['standoff_m'])
    nose_offsets={'left':np.asarray([.130,-.01462729,.010]),'right':np.asarray([.130,.01462729,.010])}
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,enable_cameras=True).app
    import cv2, torch, isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation,ArticulationCfg,RigidObject,RigidObjectCfg
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.sensors import ContactSensor,ContactSensorCfg
    from isaaclab.sim import SimulationCfg,SimulationContext
    from falcon_g1.cp1_policy import (DEFAULT_JOINT_POS,ISAACLAB_JOINT_ORDER,OFFICIAL_POLICY_JOINT_ORDER,OFFICIAL_TO_ISAACLAB,ISAACLAB_TO_OFFICIAL,JOINT_KP,JOINT_KD,ObservationHistory,OnnxReferencePolicy,build_frame,ACTION_SCALE as POLICY_SCALE)
    from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT,JOINT_VELOCITY_LIMIT,JOINT_POS_LOWER,JOINT_POS_UPPER
    sim=SimulationContext(SimulationCfg(dt=DT,render_interval=1,device='cuda:0'))
    gp=sim_utils.GroundPlaneCfg(); gp.func('/World/defaultGroundPlane',gp)
    acts={n:ImplicitActuatorCfg(joint_names_expr=[n],effort_limit_sim=float(JOINT_EFFORT_LIMIT[i]),velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[i]),stiffness=float(JOINT_KP[i]),damping=float(JOINT_KD[i])) for i,n in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    robot=Articulation(ArticulationCfg(prim_path='/World/envs/env_0/Robot',spawn=sim_utils.UsdFileCfg(usd_path=str(ASSET),activate_contact_sensors=True,articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True,enabled_self_collisions=True,fix_root_link=False)),init_state=ArticulationCfg.InitialStateCfg(pos=(0,0,.8),joint_pos={n:float(DEFAULT_JOINT_POS[i]) for i,n in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}),actuators=acts))
    box=RigidObject(RigidObjectCfg(prim_path='/World/envs/env_0/Box',spawn=sim_utils.CuboidCfg(size=tuple(BOX_DIMS),rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=True,kinematic_enabled=False,disable_gravity=False),collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True,contact_offset=.002,rest_offset=0.),mass_props=sim_utils.MassPropertiesCfg(mass=BOX_MASS),physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=BOX_FRICTION,dynamic_friction=BOX_FRICTION,restitution=0.,friction_combine_mode='average',restitution_combine_mode='average'),visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.58,.31,.12)),activate_contact_sensors=True),init_state=RigidObjectCfg.InitialStateCfg(pos=(10,0,.4),rot=(1,0,0,0))))
    def fsensor(path): return ContactSensor(ContactSensorCfg(prim_path=path,filter_prim_paths_expr=['/World/envs/env_0/Box'],max_contact_data_count_per_prim=32,history_length=0,update_period=DT))
    left=fsensor('/World/envs/env_0/Robot/left_rubber_hand'); right=fsensor('/World/envs/env_0/Robot/right_rubber_hand')
    illegal_names=['left_wrist_roll_link','left_wrist_pitch_link','left_wrist_yaw_link','right_wrist_roll_link','right_wrist_pitch_link','right_wrist_yaw_link','left_elbow_link','right_elbow_link']
    illegal={n:fsensor('/World/envs/env_0/Robot/'+n) for n in illegal_names}
    # Box-filtered non-hand sensor gives an independent illegal-contact source.
    nonhand=[n for n in ('pelvis','left_hip_pitch_link','right_hip_pitch_link','waist_yaw_link','left_hip_roll_link','right_hip_roll_link','waist_roll_link','left_hip_yaw_link','right_hip_yaw_link','torso_link','left_knee_link','right_knee_link','left_ankle_pitch_link','right_ankle_pitch_link','left_ankle_roll_link','right_ankle_roll_link')]
    box_nonhand=ContactSensor(ContactSensorCfg(prim_path='/World/envs/env_0/Box',filter_prim_paths_expr=['/World/envs/env_0/Robot/'+n for n in nonhand],max_contact_data_count_per_prim=64,history_length=0,update_period=DT))
    foot_left=ContactSensor(ContactSensorCfg(prim_path='/World/envs/env_0/Robot/left_ankle_roll_link',filter_prim_paths_expr=['/World/defaultGroundPlane'],max_contact_data_count_per_prim=8,history_length=0,update_period=DT))
    foot_right=ContactSensor(ContactSensorCfg(prim_path='/World/envs/env_0/Robot/right_ankle_roll_link',filter_prim_paths_expr=['/World/defaultGroundPlane'],max_contact_data_count_per_prim=8,history_length=0,update_period=DT))
    def camera(path,fl=24.): return __import__('isaaclab.sensors',fromlist=['Camera']).Camera(__import__('isaaclab.sensors',fromlist=['CameraCfg']).CameraCfg(prim_path=path,update_period=0.,height=480,width=640,data_types=['rgb'],spawn=sim_utils.PinholeCameraCfg(focal_length=fl,focus_distance=4.,horizontal_aperture=20.955,clipping_range=(.1,20.))) )
    front= camera('/World/S2VFront'); side=camera('/World/S2VSide');
    sim.reset(); robot.reset(); box.reset(); left.reset(); right.reset(); box_nonhand.reset(); foot_left.reset(); foot_right.reset(); [s.reset() for s in illegal.values()]; front.reset(); side.reset()
    front.set_world_poses_from_view(torch.tensor([[-3.2,-3.2,1.65]],device=sim.device),torch.tensor([[.45,0,.72]],device=sim.device)); side.set_world_poses_from_view(torch.tensor([[-3.2,3.8,1.55]],device=sim.device),torch.tensor([[.45,0,.72]],device=sim.device))
    bodies=tuple(robot.body_names); li=bodies.index('left_rubber_hand'); ri=bodies.index('right_rubber_hand'); ji=tuple(robot.joint_names); arm_idx={'left':[ji.index(n) for n in OFFICIAL_POLICY_JOINT_ORDER[15:22]],'right':[ji.index(n) for n in OFFICIAL_POLICY_JOINT_ORDER[22:29]]}
    qoff=DEFAULT_JOINT_POS.copy(); qoff[15:]=qref_off; qbase=qoff[np.asarray(OFFICIAL_TO_ISAACLAB)]
    def write_q(q):
        qt=torch.as_tensor(np.asarray(q,dtype=np.float32),device=sim.device).unsqueeze(0); robot.write_joint_state_to_sim(qt,torch.zeros_like(qt)); robot.set_joint_position_target(qt); robot.write_data_to_sim()
    def set_box(c):
        st=torch.zeros((1,7),device=sim.device); st[0,:3]=torch.as_tensor(c,dtype=st.dtype,device=sim.device); st[0,3]=1.; box.write_root_pose_to_sim(st); box.write_root_velocity_to_sim(torch.zeros((1,6),device=sim.device)); box.write_data_to_sim()
    def noses():
        out={}
        for side_,idx in [('left',li),('right',ri)]:
            p=robot.data.body_pos_w[0,idx].detach().cpu().numpy(); q=robot.data.body_quat_w[0,idx].detach().cpu().numpy(); out[side_]=p+qrot(q,nose_offsets[side_])
        return out
    def fvec(s):
        a=s.data.net_forces_w[0].detach().cpu().numpy(); return np.asarray(a,dtype=float).reshape(-1,3).sum(0)
    def setpose(q): write_q(q); sim.render(); robot.update(0.0)
    def set_target(q):
        qt=torch.as_tensor(np.asarray(q,dtype=np.float32),device=sim.device).unsqueeze(0)
        robot.set_joint_position_target(qt); robot.write_data_to_sim()
    # Freeze the exact human-confirmed pose and box transform.
    write_q(qbase); set_box(box_center); sim.render(); robot.update(0.0); box.update(0.0)
    # Build a position-only 1-D Jacobian around the actual Isaac pose without
    # advancing PhysX. Each arm gets its own minimum-norm normal q direction.
    p0=noses(); J={}
    for side_,ids in arm_idx.items():
        row=[]
        for idx in ids:
            qp=qbase.copy(); qp[idx]+=1e-4; setpose(qp); pp=noses()[side_]; row.append((pp-p0[side_])/1e-4)
        setpose(qbase); J[side_]=np.asarray(row).T
    dqdir={}
    for side_ in ('left','right'):
        jx=J[side_][0]; dqdir[side_]=jx/(float(jx@jx)+1e-10)
    policy=OnnxReferencePolicy(Path('/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx'))
    def capture(cam): cam.update(0.0); return np.asarray(cam.data.output['rgb'][0].detach().cpu().numpy() if hasattr(cam.data.output['rgb'][0],'detach') else cam.data.output['rgb'][0])
    def run_audit_case(name, flag, approach=False):
        """S2V-A no-box mode or open-loop 2 mm/s precontact audit."""
        outdir=run_root/name; outdir.mkdir(parents=True,exist_ok=True)
        robot.reset(); box.reset(); front.reset(); side.reset()
        for sensor in (left,right,box_nonhand,foot_left,foot_right,*illegal.values()): sensor.reset()
        # Articulation.reset() alone does not overwrite a previous case's
        # floating-base state in this runner; explicitly restore the exact
        # registered origin pose/velocity before measuring the 8-mm gap.
        rr=robot.data.default_root_state.clone(); rr[:,:3]=torch.tensor([[0.,0.,.8]],device=sim.device); rr[:,3:7]=torch.tensor([[1.,0.,0.,0.]],device=sim.device); rr[:,7:]=0.
        robot.write_root_pose_to_sim(rr[:,:7]); robot.write_root_velocity_to_sim(rr[:,7:]); robot.write_data_to_sim()
        write_q(qbase); set_box(box_center if approach else (10.,0.,.4)); sim.render(); robot.update(0.0); box.update(0.0)
        pstart=noses(); rear0=float(box.data.root_pos_w[0,0].item()-BOX_DIMS[0]/2) if approach else None
        initial_gap=float(min(rear0-pstart['left'][0],rear0-pstart['right'][0])) if approach else None
        writers=(cv2.VideoWriter(str(outdir/'GLOBAL_FRONT.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),50.,(640,480)),cv2.VideoWriter(str(outdir/'GLOBAL_SIDE.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),50.,(640,480)))
        history=ObservationHistory.zeros(); prev_action=np.zeros(29,np.float32); rows=[]; first_contact=None; fall_time=None; qtar_off=qoff.copy(); qtar=qbase.copy(); lastf=lasts=None
        tmax=5.0 if approach else 3.0; stop_reason=None
        for step in range(int(tmax/DT)):
            t=step*DT
            if step%DECIMATION==0:
                depth=APPROACH_SPEED*t if approach else 0.
                targets=qref_off.copy()
                if approach:
                    targets[:7]+=dqdir['left']*depth; targets[7:]+=dqdir['right']*depth
                qoff_obs=robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32); dq_obs=robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                fields={'actions':prev_action,'base_ang_vel':robot.data.root_ang_vel_b[0].detach().cpu().numpy(),'command_ang_vel':np.zeros(1,np.float32),'command_base_height':np.asarray([.75],np.float32),'command_lin_vel':np.zeros(2,np.float32),'command_stand':np.asarray([float(flag)],np.float32),'command_waist_dofs':np.zeros(3,np.float32),'dof_pos':qoff_obs-DEFAULT_JOINT_POS,'dof_vel':dq_obs,'projected_gravity':robot.data.projected_gravity_b[0].detach().cpu().numpy(),'ref_upper_dof_pos':targets}
                prev_action=policy(history.push(build_frame(fields)))[0]
                qtar_off=qoff.copy(); qtar_off[:15]=np.clip(DEFAULT_JOINT_POS[:15]+POLICY_SCALE*prev_action[:15],JOINT_POS_LOWER[:15],JOINT_POS_UPPER[:15]); qtar_off[15:]=targets; qtar=qtar_off[np.asarray(OFFICIAL_TO_ISAACLAB)]
            set_target(qtar); box.write_data_to_sim(); sim.step(render=False); robot.update(DT); box.update(DT); left.update(DT); right.update(DT); box_nonhand.update(DT); foot_left.update(DT); foot_right.update(DT); [ss.update(DT) for ss in illegal.values()]
            if step%DECIMATION==0:
                front.set_world_poses_from_view(torch.tensor([[-3.2,-3.2,1.65]],device=sim.device),torch.tensor([[.45,0,.72]],device=sim.device)); side.set_world_poses_from_view(torch.tensor([[-3.2,3.8,1.55]],device=sim.device),torch.tensor([[.45,0,.72]],device=sim.device)); sim.render(); fi=capture(front); si=capture(side); lastf,lasts=fi,si
            else: fi,si=lastf,lasts
            root=robot.data.root_pos_w[0].detach().cpu().numpy(); quat=robot.data.root_quat_w[0].detach().cpu().numpy(); roll,pitch,yaw=rpy(quat); rv=float(robot.data.root_lin_vel_b[0,0].item()); bp=box.data.root_pos_w[0].detach().cpu().numpy(); bv=float(box.data.root_lin_vel_b[0,0].item()); nose=noses(); rear=float(bp[0]-BOX_DIMS[0]/2); gap_l=float(rear-nose['left'][0]) if approach else None; gap_r=float(rear-nose['right'][0]) if approach else None
            lfvec=fvec(left); rfvec=fvec(right); lf=float(np.linalg.norm(lfvec)); rf=float(np.linalg.norm(rfvec)); contact=bool(approach and (lf>TOUCH_N or rf>TOUCH_N))
            if contact and first_contact is None: first_contact=t
            fl=float(np.linalg.norm(fvec(foot_left))); fr=float(np.linalg.norm(fvec(foot_right))); il={}
            for n,ss in illegal.items():
                ff=float(np.linalg.norm(fvec(ss)))
                if ff>.25: il[n]=ff
            fall=bool(root[2]<.55 or abs(roll)>math.radians(45) or abs(pitch)>math.radians(45))
            if fall and fall_time is None: fall_time=t; stop_reason='FALL'
            row={'time_s':t,'walking_flag_obs':int(flag),'command_lin_vel_x_mps':0.,'command_lin_vel_y_mps':0.,'root_vx_mps':rv,'root_z_m':float(root[2]),'roll_rad':roll,'pitch_rad':pitch,'yaw_rad':yaw,'foot_left_force_N':fl,'foot_right_force_N':fr,'left_force_world_xyz_N':lfvec,'right_force_world_xyz_N':rfvec,'left_normal_projection_N':float(-lfvec[0]),'right_normal_projection_N':float(-rfvec[0]),'left_force_N':lf,'right_force_N':rf,'initial_gap_m':initial_gap,'left_gap_m':gap_l,'right_gap_m':gap_r,'actual_approach_speed_mps':(initial_gap-gap_l)/max(t,DT) if approach and gap_l is not None else None,'q_target_upper_delta_norm_rad':float(np.linalg.norm(qtar_off[15:]-qref_off)),'illegal':bool(il),'illegal_bodies':il,'fall':fall}
            rows.append(row)
            if approach and first_contact is not None and first_contact<3.0: stop_reason='EARLY_CONTACT'; break
            if step%DECIMATION==0 and fi is not None:
                for im,label,w in ((fi,'FRONT',writers[0]),(si,'SIDE',writers[1])):
                    bgr=cv2.cvtColor(im,cv2.COLOR_RGB2BGR); cv2.putText(bgr,f'S2V-A {name} t={t:.3f}s flag={flag}',(12,24),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),2,cv2.LINE_AA); cv2.putText(bgr,f'root vx={rv:+.3f} gap={gap_l if gap_l is not None else -1:.3f}',(12,48),cv2.FONT_HERSHEY_SIMPLEX,.45,(80,240,255),1,cv2.LINE_AA); w.write(bgr)
            if il and stop_reason is None: stop_reason='ILLEGAL_CONTACT'; break
        for w in writers: w.release()
        # Estimate approach speed only on the precontact window.
        pre=[r for r in rows if approach and r['time_s']>=.5 and r['left_force_N']<TOUCH_N and r['right_force_N']<TOUCH_N]
        speeds=[r['actual_approach_speed_mps'] for r in pre if r['actual_approach_speed_mps'] is not None]
        summ={'case':name,'walking_flag_commanded':int(flag),'walking_flag_observation':int(flag),'command_lin_vel':[0.,0.],'approach':approach,'initial_gap_m':initial_gap,'first_contact_time_s':first_contact,'actual_approach_speed_mean_mps':float(np.mean(speeds)) if speeds else None,'actual_approach_speed_p10_mps':float(np.percentile(speeds,10)) if speeds else None,'actual_approach_speed_p90_mps':float(np.percentile(speeds,90)) if speeds else None,'root_vx_mean_mps':float(np.mean([r['root_vx_mps'] for r in rows])) if rows else None,'root_vx_last2s_mps':float(np.mean([r['root_vx_mps'] for r in rows if r['time_s']>=max(0,tmax-2.)])) if rows else None,'base_roll_peak_rad':float(max((abs(r['roll_rad']) for r in rows),default=0.)),'base_pitch_peak_rad':float(max((abs(r['pitch_rad']) for r in rows),default=0.)),'foot_left_contact_fraction':float(np.mean([r['foot_left_force_N']>.25 for r in rows])) if rows else 0.,'foot_right_contact_fraction':float(np.mean([r['foot_right_force_N']>.25 for r in rows])) if rows else 0.,'fall_time_s':fall_time,'first_illegal':next((r['illegal_bodies'] for r in rows if r['illegal']),None),'max_q_target_upper_delta_rad':float(max((r['q_target_upper_delta_norm_rad'] for r in rows),default=0.)),'force_vector_last_world_N':{'left':rows[-1]['left_force_world_xyz_N'],'right':rows[-1]['right_force_world_xyz_N']} if rows else None,'normal_projection_mean_N':{'left':float(np.mean([r['left_normal_projection_N'] for r in rows])) if rows else None,'right':float(np.mean([r['right_normal_projection_N'] for r in rows])) if rows else None},'stop_reason':stop_reason,'video_front':str(outdir/'GLOBAL_FRONT.mp4'),'video_side':str(outdir/'GLOBAL_SIDE.mp4')}
        with (outdir/'telemetry.csv').open('w',newline='') as f:
            if rows:
                w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        write_json(outdir/'metrics.json',summ); return summ

    def run_case(name,d1=False):
        outdir=run_root/name; outdir.mkdir(parents=True,exist_ok=True); [s.reset() for s in (left,right,box_nonhand,*illegal.values())]; robot.reset(); box.reset(); front.reset(); side.reset(); write_q(qbase); set_box(box_center); sim.render(); robot.update(0.0); box.update(0.0)
        # one zero-duration render/reset only; first monitored step is the next
        # 200-Hz physics step.
        writers=(cv2.VideoWriter(str(outdir/'GLOBAL_FRONT.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),50.,(640,480)),cv2.VideoWriter(str(outdir/'GLOBAL_SIDE.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),50.,(640,480)))
        history=ObservationHistory.zeros(); prev_action=np.zeros(29,np.float32); depth={'left':0.,'right':0.}; captured={'left':False,'right':False}; touch_t={'left':None,'right':None}; bilateral_start=None; longest=0.; segs=[]; rows=[]; first_illegal=None; first_box=None; fall_time=None; evt={e:False for e in EVENTS}; lastf=lasts=None; d_des=initial_standoff; tmax=12. if d1 else 10.
        for step in range(int(tmax/DT)):
            t=step*DT; lp=fvec(left); rp=fvec(right); lf=float(np.linalg.norm(lp)); rf=float(np.linalg.norm(rp)); lc=lf>TOUCH_N; rc=rf>TOUCH_N
            if lc and touch_t['left'] is None: touch_t['left']=t; captured['left']=True
            if rc and touch_t['right'] is None: touch_t['right']=t; captured['right']=True
            bilateral=lc and rc
            if bilateral and bilateral_start is None: bilateral_start=t
            if not bilateral and bilateral_start is not None: segs.append(t-bilateral_start); bilateral_start=None
            if bilateral and bilateral_start is not None and t-bilateral_start>=2.0 and not evt['2S_BILATERAL']:
                evt['2S_BILATERAL']=True
            since=(t-bilateral_start) if bilateral_start is not None else 0.
            if d1 and bilateral_start is not None:
                if since<.5: vref=0.; assist_goal=FORCE_TARGET_D0
                else:
                    u=smooth((since-.5)/1.5); vref=.3*u; assist_goal=.5*(F_BREAK+(F_AT03-F_BREAK)*np.clip(vref/.3,0,1)+KV_BOX*(vref-float(box.data.root_lin_vel_b[0,0].item())))
                cmd=float(np.clip(float(box.data.root_lin_vel_b[0,0].item())+KD_STANDOFF*(float(box.data.root_pos_w[0,0].item()-BOX_DIMS[0]/2)-d_des),0.,.3))
            else: vref=0.; assist_goal=FORCE_TARGET_D0; cmd=0.
            # Per-hand capture: the first touching hand stops position penetration;
            # the other retains the 1.5 mm/s normal approach.
            if step%DECIMATION==0:
                if t < 0.001: approach=0.
                else: approach=APPROACH_SPEED*t
                targets=qref_off.copy();
                for si,side_ in enumerate(('left','right')):
                    f=lf if side_=='left' else rf; ids=range(7) if side_=='left' else range(7,14)
                    if not captured[side_]: depth[side_]=min(0.012,approach)
                    else:
                        ramp=smooth((t-(touch_t[side_] or t))/.5); gain=assist_goal/2 if not d1 or since<.5 else assist_goal
                        err=gain-f; depth[side_]+=float(np.clip(err*FORCE_K,-FORCE_STEP,FORCE_STEP)); depth[side_]=float(np.clip(depth[side_],-0.004,.016))
                    targets[list(ids)] += dqdir[side_]*depth[side_]
                qtar_off=np.r_[qoff[:15],targets]; qtar=qtar_off[np.asarray(OFFICIAL_TO_ISAACLAB)]
                qoff_obs=robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32); dq_obs=robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
                fields={'actions':prev_action,'base_ang_vel':robot.data.root_ang_vel_b[0].detach().cpu().numpy(),'command_ang_vel':np.zeros(1,np.float32),'command_base_height':np.asarray([.75],np.float32),'command_lin_vel':np.asarray([cmd,0],np.float32),'command_stand':np.asarray([1.],np.float32),'command_waist_dofs':np.zeros(3,np.float32),'dof_pos':qoff_obs-DEFAULT_JOINT_POS,'dof_vel':dq_obs,'projected_gravity':robot.data.projected_gravity_b[0].detach().cpu().numpy(),'ref_upper_dof_pos':targets}
                prev_action=policy(history.push(build_frame(fields)))[0]
                if d1:
                    qtar_off[:15]=np.clip(DEFAULT_JOINT_POS[:15]+POLICY_SCALE*prev_action[:15],JOINT_POS_LOWER[:15],JOINT_POS_UPPER[:15])
                else:
                    # D0 isolates the contact interface with the verified
                    # standing lower target; D1 re-enables official lower
                    # command tracking once preload has passed.
                    qtar_off[:15]=DEFAULT_JOINT_POS[:15]
                qtar_off[15:]=targets; qtar=qtar_off[np.asarray(OFFICIAL_TO_ISAACLAB)]
            set_target(qtar); box.write_data_to_sim(); sim.step(render=False); robot.update(DT); box.update(DT); left.update(DT); right.update(DT); box_nonhand.update(DT); [s.update(DT) for s in illegal.values()]
            if step%DECIMATION==0:
                front.set_world_poses_from_view(torch.tensor([[-3.2,-3.2,1.65]],device=sim.device),torch.tensor([[.45,0,.72]],device=sim.device)); side.set_world_poses_from_view(torch.tensor([[-3.2,3.8,1.55]],device=sim.device),torch.tensor([[.45,0,.72]],device=sim.device)); sim.render(); fi=capture(front); si=capture(side); lastf,lasts=fi,si
            else: fi,si=lastf,lasts
            root=robot.data.root_pos_w[0].detach().cpu().numpy(); quat=robot.data.root_quat_w[0].detach().cpu().numpy(); roll,pitch,yaw=rpy(quat); bp=box.data.root_pos_w[0].detach().cpu().numpy(); brear=float(bp[0]-BOX_DIMS[0]/2); bv=float(box.data.root_lin_vel_b[0,0].item()); rv=float(robot.data.root_lin_vel_b[0,0].item()); st=float(brear-root[0]); nose=noses(); il={}
            for n,s in illegal.items():
                ff=float(np.linalg.norm(fvec(s))); 
                if ff>.25: il[n]=ff
            # Keep aggregate box-filtered telemetry for audit only. Its
            # net_forces_w includes non-contact solver terms on this sensor
            # and is never used as an illegal-contact gate. Per-link filtered
            # wrist/forearm/elbow sensors above are the legality source.
            nf=np.asarray(box_nonhand.data.net_forces_w[0].detach().cpu().numpy(),dtype=float).reshape(-1,3)
            nfn=float(np.linalg.norm(nf.sum(0))) if nf.size else 0.0
            if il and first_illegal is None: first_illegal={'time_s':t,'bodies':il}; event_png(outdir,'FIRST_ILLEGAL',fi,si,t,True); evt['FIRST_ILLEGAL']=True
            fall=bool(root[2]<.55 or abs(roll)>math.radians(45) or abs(pitch)>math.radians(45))
            if fall and fall_time is None: fall_time=t
            if lc and not evt['FIRST_LEFT_CONTACT']: event_png(outdir,'FIRST_LEFT_CONTACT',fi,si,t,True); evt['FIRST_LEFT_CONTACT']=True
            if rc and not evt['FIRST_RIGHT_CONTACT']: event_png(outdir,'FIRST_RIGHT_CONTACT',fi,si,t,True); evt['FIRST_RIGHT_CONTACT']=True
            if bilateral and not evt['FIRST_BILATERAL']: event_png(outdir,'FIRST_BILATERAL',fi,si,t,True); evt['FIRST_BILATERAL']=True
            if d1 and bv>=.27 and first_box is None: first_box=t; event_png(outdir,'FIRST_BOX_0P3',fi,si,t,True); evt['FIRST_BOX_0P3']=True
            rows.append({'time_s':t,'left_force_N':lf,'right_force_N':rf,'total_force_N':lf+rf,'left_contact':lc,'right_contact':rc,'bilateral':bilateral,'root_vx_mps':rv,'box_vx_mps':bv,'standoff_m':st,'root_box_relative_vx_mps':rv-bv,'left_gap_m':brear-nose['left'][0],'right_gap_m':brear-nose['right'][0],'left_depth_m':depth['left'],'right_depth_m':depth['right'],'vref_mps':vref,'root_cmd_vx_mps':cmd,'roll_rad':roll,'pitch_rad':pitch,'illegal':bool(il),'illegal_bodies':il,'fall':fall,'nonhand_filtered_force_N':nfn})
            if d1 and first_box is not None and t>first_box+1.5+4.: break
            if not d1 and bilateral_start is not None and evt['2S_BILATERAL']: break
            if fall or first_illegal is not None: break
            if step%DECIMATION==0 and fi is not None:
                for im,label,w in ((fi,'FRONT',writers[0]),(si,'SIDE',writers[1])):
                    bgr=cv2.cvtColor(im,cv2.COLOR_RGB2BGR); cv2.putText(bgr,f'S2V {name} t={t:.3f}s',(12,24),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),2,cv2.LINE_AA); cv2.putText(bgr,f'root={rv:+.3f} box={bv:+.3f} bilateral={int(bilateral)}',(12,48),cv2.FONT_HERSHEY_SIMPLEX,.45,(80,240,255),1,cv2.LINE_AA); w.write(bgr)
        if bilateral_start is not None and rows: segs.append(rows[-1]['time_s']-bilateral_start+DT)
        if rows:
            for ev in EVENTS:
                if not evt[ev]: event_png(outdir,ev,rows[-1] and fi,rows[-1] and si,rows[-1]['time_s'],False)
        for w in writers: w.release()
        longest=max(segs,default=0.); bf=float(np.mean([r['bilateral'] for r in rows])) if rows else 0.
        summ={'case':name,'d1':d1,'rows':rows,'first_contact_time_s':touch_t,'first_bilateral_time_s':bilateral_start,'longest_bilateral_s':longest,'bilateral_fraction':bf,'peak_left_force_N':max((r['left_force_N'] for r in rows),default=0.),'peak_right_force_N':max((r['right_force_N'] for r in rows),default=0.),'mean_left_force_bilateral_N':float(np.mean([r['left_force_N'] for r in rows if r['bilateral']])) if any(r['bilateral'] for r in rows) else 0.,'mean_right_force_bilateral_N':float(np.mean([r['right_force_N'] for r in rows if r['bilateral']])) if any(r['bilateral'] for r in rows) else 0.,'box_vx_last1s_mps':float(np.mean([r['box_vx_mps'] for r in rows[-200:]])) if rows else 0.,'root_vx_last1s_mps':float(np.mean([r['root_vx_mps'] for r in rows[-200:]])) if rows else 0.,'standoff_start_m':rows[0]['standoff_m'] if rows else None,'standoff_end_m':rows[-1]['standoff_m'] if rows else None,'standoff_min_m':min((r['standoff_m'] for r in rows),default=None),'standoff_max_m':max((r['standoff_m'] for r in rows),default=None),'first_box_0p3_time_s':first_box,'first_illegal':first_illegal,'fall_time_s':fall_time,'video_front':str(outdir/'GLOBAL_FRONT.mp4'),'video_side':str(outdir/'GLOBAL_SIDE.mp4'),'event_dir':str(outdir),'approach_speed_mps':APPROACH_SPEED,'force_target_d0_N_per_hand':FORCE_TARGET_D0,'d_des_m':d_des}
        with (outdir/'telemetry.csv').open('w',newline='') as f:
            if rows:
                w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        write_json(outdir/'metrics.json',summ); return summ
    if os.environ.get('S2WB_AUDIT','0') == '1':
        # S2W-B: one-step collision-envelope and actuator-state audit.
        outdir=run_root; outdir.mkdir(parents=True,exist_ok=True)
        from pxr import Usd, PhysxSchema
        try:
            import omni.usd
            stage=omni.usd.get_context().get_stage()
        except Exception:
            stage=None
        def attr(prim,name):
            if prim is None:return None
            a=prim.GetAttribute(name)
            if not a or not a.IsValid():return None
            try:
                v=a.Get()
                if v is not None:return float(v) if isinstance(v,(int,float)) else str(v)
            except Exception:pass
            if name in ('physxCollision:contactOffset','physxCollision:restOffset'):
                try:
                    api=PhysxSchema.PhysxCollisionAPI.Get(stage,prim.GetPath())
                    aa=api.GetContactOffsetAttr() if name.endswith('contactOffset') else api.GetRestOffsetAttr()
                    v=aa.Get()
                    return None if v is None else float(v)
                except Exception:pass
            return None
        def prim_records(root):
            vals=[]
            if stage is None:return vals
            for p in stage.Traverse():
                if str(p.GetPath()).startswith(root):
                    vals.append({'path':str(p.GetPath()),'name':p.GetName(),'contactOffset':attr(p,'physxCollision:contactOffset'),'restOffset':attr(p,'physxCollision:restOffset'),'collisionEnabled':attr(p,'physics:collisionEnabled')})
            return vals
        pusher_rec=prim_records('/World/envs/env_0/Robot/left_rubber_hand')+prim_records('/World/envs/env_0/Robot/right_rubber_hand')
        box_rec=prim_records('/World/envs/env_0/Box')
        def fbox(sensor):
            fm=getattr(sensor.data,'force_matrix_w',None)
            if fm is not None:return np.asarray(fm[0].detach().cpu().numpy(),dtype=float).sum(axis=(0,1))
            return fvec(sensor)
        def set_capsule_collision(enabled):
            if stage is None:return
            for p in stage.Traverse():
                if p.GetName()=='RoundedCapsulePusher':
                    a=p.GetAttribute('physics:collisionEnabled')
                    if a and a.IsValid():a.Set(bool(enabled))
        def set_pusher_offset(value):
            if stage is None:return
            for p in stage.Traverse():
                if p.GetName()=='RoundedCapsulePusher':
                    try:
                        api=PhysxSchema.PhysxCollisionAPI.Apply(p)
                        api.GetContactOffsetAttr().Set(float(value))
                    except Exception:
                        a=p.GetAttribute('physxCollision:contactOffset')
                        if a and a.IsValid():a.Set(float(value))
        def runtime_offsets():
            rr=prim_records('/World/envs/env_0/Robot/left_rubber_hand')+prim_records('/World/envs/env_0/Robot/right_rubber_hand'); bb=prim_records('/World/envs/env_0/Box')
            def vals(xs,key):return [x[key] for x in xs if x[key] is not None]
            pv=vals(rr,'contactOffset'); rv=vals(rr,'restOffset'); bv=vals(bb,'contactOffset'); br=vals(bb,'restOffset')
            return {'pusher':{'records':rr,'runtime_contactOffset_m':min(pv) if pv else None,'runtime_restOffset_m':min(rv) if rv else None},'box':{'records':bb,'runtime_contactOffset_m':min(bv) if bv else None,'runtime_restOffset_m':min(br) if br else None}}
        def reset_one(gap,collision=True):
            robot.reset(); box.reset()
            for sensor in (left,right,box_nonhand,foot_left,foot_right,*illegal.values()):sensor.reset()
            rr=robot.data.default_root_state.clone(); rr[:,:3]=torch.tensor([[0.,0.,.8]],device=sim.device); rr[:,3:7]=torch.tensor([[1.,0.,0.,0.]],device=sim.device); rr[:,7:]=0.
            robot.write_root_pose_to_sim(rr[:,:7]); robot.write_root_velocity_to_sim(rr[:,7:]); write_q(qbase); sim.render(); robot.update(0.0)
            qa=robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float64); qt=torch.as_tensor(qa,dtype=torch.float32,device=sim.device).unsqueeze(0)
            robot.write_joint_state_to_sim(qt,torch.zeros_like(qt)); robot.set_joint_position_target(qt); robot.write_data_to_sim()
            p=noses(); rear=float((p['left'][0]+p['right'][0])/2.+gap); c=box_center.copy(); c[0]=rear+BOX_DIMS[0]/2.; set_box(c); set_capsule_collision(collision); sim.render(); robot.update(0.0); box.update(0.0)
            p=noses(); rear=float(box.data.root_pos_w[0,0].item()-BOX_DIMS[0]/2.)
            return qa,qt[0].detach().cpu().numpy(),robot.data.root_pos_w[0].detach().cpu().numpy(),p,rear
        def one_gap(gap,collision=True):
            qa,qtarget0,root0,p0,rear0=reset_one(gap,collision); set_target(qtarget0); box.write_data_to_sim(); sim.step(render=False); robot.update(DT); box.update(DT); left.update(DT); right.update(DT); box_nonhand.update(DT); [s.update(DT) for s in illegal.values()]
            p1=noses(); rear1=float(box.data.root_pos_w[0,0].item()-BOX_DIMS[0]/2.); lf=fbox(left); rf=fbox(right); q1=robot.data.joint_pos[0].detach().cpu().numpy(); root1=robot.data.root_pos_w[0].detach().cpu().numpy(); gaps0={'left':float(rear0-p0['left'][0]),'right':float(rear0-p0['right'][0])}; gaps1={'left':float(rear1-p1['left'][0]),'right':float(rear1-p1['right'][0])}
            return {'requested_gap_m':gap,'pre_step_geometric_gap_m':float(min(gaps0.values())),'pre_step_gap_lr_m':gaps0,'post_step_gap_m':float(min(gaps1.values())),'post_step_gap_lr_m':gaps1,'left_force_matrix_w_N':lf,'right_force_matrix_w_N':rf,'left_force_N':float(np.linalg.norm(lf)),'right_force_N':float(np.linalg.norm(rf)),'contact_flag':bool(np.linalg.norm(lf)>.5 or np.linalg.norm(rf)>.5),'delta_q_norm_rad':float(np.linalg.norm(q1-qa)),'delta_root_m':float(np.linalg.norm(root1-root0)),'delta_pusher_m':float(max(np.linalg.norm(p1[s]-p0[s]) for s in ('left','right'))),'collision_enabled':collision}
        def static_side(gap):
            qa,qt,root,p,rear=reset_one(gap,True); front.set_world_poses_from_view(torch.tensor([[-3.2,-3.2,1.65]],device=sim.device),torch.tensor([[.45,0,.72]],device=sim.device)); side.set_world_poses_from_view(torch.tensor([[-3.2,3.8,1.55]],device=sim.device),torch.tensor([[.45,0,.72]],device=sim.device)); sim.render(); im=capture(side); bgr=cv2.cvtColor(im,cv2.COLOR_RGB2BGR); cv2.putText(bgr,f'S2W-B static pre-step gap={gap*1000:.1f}mm collision ON',(12,28),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),2,cv2.LINE_AA); cv2.imwrite(str(outdir/'STATIC_5MM_GAP_SIDE.png'),bgr)
        original=runtime_offsets(); usd_text=ASSET.read_text(errors='ignore')
        pusher_auth={'contactOffset_m':None,'restOffset_m':None}; box_auth={'contactOffset_m':.002,'restOffset_m':0.0}
        initial=original; pco=initial['pusher']['runtime_contactOffset_m']; bco=initial['box']['runtime_contactOffset_m']; pair=(pco+bco) if pco is not None and bco is not None else None
        sweep=[one_gap(g,True) for g in (.030,.020,.010,.005,.002,.001,0.)]
        b=one_gap(.005,True)
        corrected=[]; corrected_offsets=[]
        empirical_large=bool(sweep[2]['contact_flag'] and not sweep[1]['contact_flag'])
        if (pair is not None and pair>=.005) or empirical_large:
            for off in (.001,.0005):
                set_capsule_collision(True); set_pusher_offset(off); ro=runtime_offsets(); corrected_offsets.append({'pusher_contactOffset_test_m':off,'runtime':ro,'pair_contact_distance_m':(off+bco) if bco is not None else None})
                corrected.append({'offset_m':off,'sweep':[one_gap(g,True) for g in (.005,.002,.001,0.)]})
        # Run collision-off last: PhysX collisionEnabled is not reliably
        # re-enabled after a live stage toggle, so B/offset cases remain valid.
        a=one_gap(.005,False)
        ab={'A_COLLISION_OFF':a,'B_COLLISION_ON':b,'delta_q_ratio_B_over_A':(b['delta_q_norm_rad']/(a['delta_q_norm_rad']+1e-12)),'delta_root_ratio_B_over_A':(b['delta_root_m']/(a['delta_root_m']+1e-12)),'delta_pusher_ratio_B_over_A':(b['delta_pusher_m']/(a['delta_pusher_m']+1e-12))}
        static_side(.005)
        hard={'five_mm_force_zero':bool(b['left_force_N']==0 and b['right_force_N']==0),'two_mm_no_large_force':bool(next((r for r in sweep if abs(r['requested_gap_m']-.002)<1e-9),{'left_force_N':99,'right_force_N':99})['left_force_N']<1.),'near_zero_contact':bool(sweep[-1]['contact_flag'])}
        empirical_large=bool(sweep[2]['contact_flag'] and not sweep[1]['contact_flag'])
        classification='ACTUATOR_TARGET_SYNC_BUG' if a['delta_q_norm_rad']>.01 or a['delta_root_m']>.005 or a['delta_pusher_m']>.005 else ('CONTACT_OFFSET_OR_COLLISION_RESPONSE' if empirical_large else 'NO_FIRST_STEP_ANOMALY')
        result={'experiment':'S2W-B_FIRST_STEP_CONTACT_OFFSET_AUDIT','asset':str(ASSET),'usd_authored':{'pusher':pusher_auth,'box':box_auth,'asset_has_contactOffset_literal':('contactOffset' in usd_text)},'runtime_initial':initial,'PAIR_CONTACT_DISTANCE_m':pair,'empirical_contact_onset_gap_m':next((r['pre_step_geometric_gap_m'] for r in sweep if r['contact_flag']),None),'five_mm_inside_physx_contact_envelope':bool(pair is not None and pair>=.005),'gap_sweep_collision_on':sweep,'first_step_A_B':ab,'corrected_offset_tests':corrected_offsets,'corrected_gap_sweeps':corrected,'hard_gates':hard,'static_side_png':str(outdir/'STATIC_5MM_GAP_SIDE.png'),'classification':classification}
        write_json(outdir/'S2WB_RESULT.json',result)
        try:app.close()
        except Exception:pass
        return 0
    if os.environ.get('S2W_AUDIT','0') == '1':
        # Reset-synchronization and slow contact-acquisition audit. No ONNX
        # action, force servo, virtual force, or velocity loop is active.
        outdir=run_root; settle_s=.75; gap_target=.005; normal_speed=.002; touch=.50
        rows=[]; events={e:False for e in ('SETTLE_END','FIRST_LEFT_CONTACT','FIRST_RIGHT_CONTACT','FIRST_BILATERAL','FIRST_ILLEGAL')}
        first={'left':None,'right':None}; segs=[]; bstart=None; first_illegal=None; fall_time=None
        robot.reset(); box.reset()
        for sensor in (left,right,box_nonhand,foot_left,foot_right,*illegal.values()): sensor.reset()
        rr=robot.data.default_root_state.clone(); rr[:,:3]=torch.tensor([[0.,0.,.8]],device=sim.device); rr[:,3:7]=torch.tensor([[1.,0.,0.,0.]],device=sim.device); rr[:,7:]=0.
        robot.write_root_pose_to_sim(rr[:,:7]); robot.write_root_velocity_to_sim(rr[:,7:])
        write_q(qbase); sim.render(); robot.update(0.0)
        q_actual=robot.data.joint_pos[0].detach().cpu().numpy().astype(np.float64)
        qt=torch.as_tensor(q_actual,dtype=torch.float32,device=sim.device).unsqueeze(0)
        robot.write_joint_state_to_sim(qt,torch.zeros_like(qt)); robot.set_joint_position_target(qt); robot.write_data_to_sim()
        reset_contract={'q_actual_isaac':q_actual.tolist(),'q_ref_upper_actual':q_actual[np.asarray(ISAACLAB_TO_OFFICIAL)][15:].tolist(),'q_target_initial':q_actual.tolist(),'q_cmd_prev':q_actual.tolist(),'target_rate_prev':0.0,'previous_action':np.zeros(29,dtype=float).tolist(),'history_zeroed':True,'contact_force_integral_zeroed':True}
        p0=noses(); rear_target=float((p0['left'][0]+p0['right'][0])/2.+gap_target); box_center_w=box_center.copy(); box_center_w[0]=rear_target+BOX_DIMS[0]/2.; set_box(box_center_w); sim.render(); robot.update(0.0); box.update(0.0)
        qtarget=q_actual.copy(); qprev=qtarget.copy(); prev_gap=None; latched={'left':False,'right':False}; lastf=lasts=None
        def fbox(sensor):
            fm=getattr(sensor.data,'force_matrix_w',None)
            if fm is not None:
                return np.asarray(fm[0].detach().cpu().numpy(),dtype=float).sum(axis=(0,1))
            return fvec(sensor)
        writers=(cv2.VideoWriter(str(outdir/'GLOBAL_FRONT.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),50.,(640,480)),cv2.VideoWriter(str(outdir/'GLOBAL_SIDE.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),50.,(640,480)))
        def obs_row(t,phase):
            nonlocal qprev,prev_gap,lastf,lasts,bstart,first_illegal,fall_time
            root=robot.data.root_pos_w[0].detach().cpu().numpy(); roll,pitch,yaw=rpy(robot.data.root_quat_w[0].detach().cpu().numpy()); rv=float(robot.data.root_lin_vel_b[0,0].item()); nose=noses(); rear=float(box.data.root_pos_w[0,0].item()-BOX_DIMS[0]/2.); gaps={'left':float(rear-nose['left'][0]),'right':float(rear-nose['right'][0])}; speeds={k:(None if prev_gap is None else float((prev_gap[k]-gaps[k])/DT)) for k in gaps}
            lfvec=fbox(left); rfvec=fbox(right); lf=float(np.linalg.norm(lfvec)); rf=float(np.linalg.norm(rfvec)); lc=lf>touch; rc=rf>touch
            if lc and first['left'] is None:first['left']=t
            if rc and first['right'] is None:first['right']=t
            bilateral=lc and rc
            if bilateral and bstart is None:bstart=t
            if not bilateral and bstart is not None:segs.append(t-bstart); bstart=None
            il={}
            for n,s in illegal.items():
                ff=float(np.linalg.norm(fbox(s)))
                if ff>.25:il[n]=ff
            if il and first_illegal is None:first_illegal={'time_s':t,'bodies':il}
            fall=bool(root[2]<.55 or abs(roll)>math.radians(45) or abs(pitch)>math.radians(45))
            if fall and fall_time is None:fall_time=t
            if int(round(t/DT))%DECIMATION==0:
                front.set_world_poses_from_view(torch.tensor([[-3.2,-3.2,1.65]],device=sim.device),torch.tensor([[.45,0,.72]],device=sim.device)); side.set_world_poses_from_view(torch.tensor([[-3.2,3.8,1.55]],device=sim.device),torch.tensor([[.45,0,.72]],device=sim.device)); sim.render(); lastf=capture(front); lasts=capture(side)
                for im,w in ((lastf,writers[0]),(lasts,writers[1])):
                    bgr=cv2.cvtColor(im,cv2.COLOR_RGB2BGR); cv2.putText(bgr,f'S2W {phase} t={t:.3f}s stand=0',(12,24),cv2.FONT_HERSHEY_SIMPLEX,.52,(255,255,255),2,cv2.LINE_AA); cv2.putText(bgr,f'gap={gaps["left"]*1000:.1f}/{gaps["right"]*1000:.1f}mm F={lf:.1f}/{rf:.1f}N',(12,48),cv2.FONT_HERSHEY_SIMPLEX,.45,(80,240,255),1,cv2.LINE_AA); w.write(bgr)
            row={'time_s':t,'phase':phase,'left_gap_m':gaps['left'],'right_gap_m':gaps['right'],'left_normal_speed_mps':speeds['left'],'right_normal_speed_mps':speeds['right'],'root_vx_mps':rv,'root_z_m':float(root[2]),'roll_rad':roll,'pitch_rad':pitch,'left_force_world_xyz_N':lfvec,'right_force_world_xyz_N':rfvec,'left_force_N':lf,'right_force_N':rf,'left_normal_projection_N':float(-lfvec[0]),'right_normal_projection_N':float(-rfvec[0]),'left_contact':lc,'right_contact':rc,'bilateral':bilateral,'q_target_change_norm_rad':float(np.linalg.norm(qtarget-qprev)),'q_ref_target_jump_norm_rad':0.0,'illegal':bool(il),'illegal_bodies':il,'fall':fall}; rows.append(row); prev_gap=gaps; qprev=qtarget.copy()
            for e,hit in (('FIRST_LEFT_CONTACT',lc and first['left']==t),('FIRST_RIGHT_CONTACT',rc and first['right']==t),('FIRST_BILATERAL',bilateral and not events['FIRST_BILATERAL']),('FIRST_ILLEGAL',bool(il) and not events['FIRST_ILLEGAL'])):
                if hit and not events[e]:event_png(outdir,e,lastf,lasts,t,True);events[e]=True
            return row
        settle_ok=True; settle_reason=None
        for step in range(int(settle_s/DT)):
            qtarget=q_actual.copy(); set_target(qtarget); box.write_data_to_sim(); sim.step(render=False); robot.update(DT); box.update(DT); left.update(DT); right.update(DT); box_nonhand.update(DT); foot_left.update(DT); foot_right.update(DT); [s.update(DT) for s in illegal.values()]
            r=obs_row(step*DT,'SETTLE')
            if r['left_contact'] or r['right_contact']:settle_ok=False;settle_reason='RESET_TARGET_SYNC_FAIL';break
            if max(abs(r['left_gap_m']-gap_target),abs(r['right_gap_m']-gap_target))>.001 or abs(r['root_vx_mps'])>.05 or r['q_target_change_norm_rad']>1e-8:settle_ok=False;settle_reason='SETTLE_GATE_FAIL';break
        if settle_ok and rows:event_png(outdir,'SETTLE_END',lastf,lasts,rows[-1]['time_s'],True);events['SETTLE_END']=True
        t0=(rows[-1]['time_s']+DT if rows else 0.); approach_rows=[]
        if settle_ok:
            for k in range(int(4.0/DT)):
                t=t0+k*DT; depth=normal_speed*(k+1)*DT; targets=q_actual.copy()
                for side_,ids in (('left',arm_idx['left']),('right',arm_idx['right'])):
                    if not latched[side_]:targets[list(ids)]+=dqdir[side_]*depth
                qtarget=targets;set_target(qtarget);box.write_data_to_sim();sim.step(render=False);robot.update(DT);box.update(DT);left.update(DT);right.update(DT);box_nonhand.update(DT);foot_left.update(DT);foot_right.update(DT);[s.update(DT) for s in illegal.values()]
                r=obs_row(t,'APPROACH');approach_rows.append(r)
                if r['left_contact'] and not latched['left']:latched['left']=True
                if r['right_contact'] and not latched['right']:latched['right']=True
                if r['left_force_N']+r['right_force_N']>=10.:break
                if first_illegal or fall_time:break
                if first['left'] is not None and first['right'] is not None and bstart is not None and t-bstart>=.1:break
        if bstart is not None and rows:segs.append(rows[-1]['time_s']-bstart+DT)
        for e in ('FIRST_LEFT_CONTACT','FIRST_RIGHT_CONTACT','FIRST_BILATERAL','FIRST_ILLEGAL'):
            if not events[e] and rows:event_png(outdir,e,lastf,lasts,rows[-1]['time_s'],False)
        for w in writers:w.release()
        pre=[r for r in approach_rows if not r['left_contact'] and not r['right_contact']]; speeds=[v for r in pre for v in (r['left_normal_speed_mps'],r['right_normal_speed_mps']) if v is not None]
        bilateral=max(segs,default=0.)
        result={'experiment':'S2W_CONTACT_ACQUISITION_RESET_FIX','mode':'stand','command_stand':0,'velocity_command':[0.,0.,0.],'asset':str(ASSET),'precontact_source':str(PREVIEW),'q_ref_source':str(IK),'reset_sync_contract':reset_contract,'settle_ok':settle_ok,'settle_reason':settle_reason,'settle_duration_s':settle_s,'initial_gap_m':float(min(rows[0]['left_gap_m'],rows[0]['right_gap_m'])) if rows else None,'approach_speed_command_mps':normal_speed,'actual_approach_speed_mean_mps':float(np.mean(speeds)) if speeds else None,'actual_approach_speed_p10_mps':float(np.percentile(speeds,10)) if speeds else None,'actual_approach_speed_p90_mps':float(np.percentile(speeds,90)) if speeds else None,'first_left_contact_time_s':first['left'],'first_right_contact_time_s':first['right'],'first_bilateral_time_s':next((r['time_s'] for r in rows if r['bilateral']),None),'bilateral_duration_s':bilateral,'peak_left_force_N':max((r['left_force_N'] for r in rows),default=0.),'peak_right_force_N':max((r['right_force_N'] for r in rows),default=0.),'peak_total_force_N':max((r['left_force_N']+r['right_force_N'] for r in rows),default=0.),'first_illegal':first_illegal,'fall_time_s':fall_time,'events':events,'video_front':str(outdir/'GLOBAL_FRONT.mp4'),'video_side':str(outdir/'GLOBAL_SIDE.mp4'),'rows':rows,'classification':('RESET_TARGET_SYNC_FAIL' if settle_reason=='RESET_TARGET_SYNC_FAIL' else ('SETTLE_GATE_FAIL' if not settle_ok else ('APPROACH_REFERENCE_OR_RESET_JUMP' if (first['left'] is not None and first['left'] < 1.5 or first['right'] is not None and first['right'] < 1.5) else ('S2W_CONTACT_ACQUISITION_PASS' if bilateral>=.1 and max((r['left_force_N']+r['right_force_N'] for r in rows),default=0.)<10 and not first_illegal and fall_time is None else 'CONTACT_ACQUISITION_FAIL'))))}
        write_json(outdir/'S2W_RESULT.json',result)
        try: app.close()
        except Exception: pass
        return 0
    if os.environ.get('S2V_AUDIT','0') == '1':
        a0=run_audit_case('A0_NOBOX_FLAG0',0,False)
        a1=run_audit_case('A1_NOBOX_FLAG1',1,False)
        stable_flag=1 if (a1['fall_time_s'] is None and (a1['root_vx_last2s_mps'] is not None and abs(a1['root_vx_last2s_mps']) < .25)) else 0
        ap=run_audit_case('APPROACH_AUDIT_FLAG%d'%stable_flag,stable_flag,True)
        initial_ok=ap['initial_gap_m'] is not None and .005 <= ap['initial_gap_m'] <= .011
        speed_ok=ap['actual_approach_speed_mean_mps'] is not None and .0016 <= ap['actual_approach_speed_mean_mps'] <= .0024
        early=ap['first_contact_time_s'] is not None and ap['first_contact_time_s'] < 3.0
        cls='APPROACH_REFERENCE_OR_RESET_JUMP' if early else ('MODE_AND_APPROACH_PASS' if initial_ok and speed_ok and ap['first_contact_time_s'] is None else 'APPROACH_AUDIT_FAIL')
        audit={'experiment':'S2V-A_PRECONTACT_MODE_AND_APPROACH_AUDIT','old_s2v_walking_flag_actual':1,'old_s2v_command_stand_observation':1.0,'walking_semantics':'official commands[:,4]==1 is walking; 0 is stand','A0':a0,'A1':a1,'stable_mode_flag':stable_flag,'approach':ap,'initial_gap_ok':initial_ok,'approach_speed_ok':speed_ok,'early_contact_assertion':not early,'classification':cls,'training_started':False,'box_velocity_tracking_started':False}
        write_json(run_root/'S2V_A_RESULT.json',audit)
        try: app.close()
        except Exception: pass
        return 0
    d0=run_case('D0_CONTACT_PRELOAD',False); d0pass=d0['longest_bilateral_s']>=2.0 and not d0['first_illegal'] and d0['fall_time_s'] is None and max((abs(r['box_vx_mps']) for r in d0['rows']),default=0.)<.05
    result={'experiment':'S2V_CLASSICAL_HANDLES_PUSH_BASELINE','training_started':False,'asset_usd':str(ASSET),'actual_precontact_json':str(PREVIEW),'q_ref_source':str(IK),'D0':{k:v for k,v in d0.items() if k!='rows'},'D0_PASS':bool(d0pass)}
    if d0pass:
        d1=run_case('D1_OBJECT_VELOCITY_PUSH',True); result['D1']={k:v for k,v in d1.items() if k!='rows'}; result['D1_PASS']=bool(d1['bilateral_fraction']>=.8 and d1['fall_time_s'] is None and not d1['first_illegal'] and .27<=d1['box_vx_last1s_mps']<=.33 and d1['standoff_min_m']>=DSAFE_MIN and d1['standoff_max_m']<=DSAFE_MAX); result['classification']='D1_PASS' if result['D1_PASS'] else 'D1_FAIL'
    else:
        result['D1']='SKIPPED'; result['classification']='D0_FAIL'
    write_json(run_root/'S2V_RESULT.json',result)
    try: app.close()
    except Exception: pass
    return 0
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--run-root',type=Path,default=RUN_DEFAULT); run(ap.parse_args())
