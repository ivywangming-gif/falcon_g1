#!/usr/bin/env python3
"""FIG3 finish saved physical state replay only. Never integrate or solve contacts.

Uses exact saved 200Hz qpos, velocities/contacts from matching telemetry. Existing
scene/trace files remain read-only; render-only alpha may reveal the full body.
"""
from pathlib import Path
import argparse,csv,datetime,hashlib,importlib.util,json,os,subprocess,sys
sys.dont_write_bytecode=True
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
from PIL import Image,ImageDraw
R=Path('/home/ivy/robotics/experiments/c4_cross_wbc');N=R/'results/fig3_finish_v1'
SOURCE=R/'campaign/c4_adapt/v3/render_continuous_fig3.py'
spec=importlib.util.spec_from_file_location('_lower_replacement_render_reference',SOURCE);base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
base.WIDTH=960;base.HEIGHT=540;base.HUD=240;base.FPS=20
BASE_POPEN=base.subprocess.Popen
def limited_popen(cmd,**kwargs):
 if isinstance(cmd,list) and cmd and Path(cmd[0]).name=='ffmpeg':cmd=cmd[:-1]+['-threads','1',cmd[-1]]
 return BASE_POPEN(cmd,**kwargs)
base.subprocess.Popen=limited_popen
VIEWS={'FULL_WORLD':'FULL_WORLD_3P','TOP':'TOP_DOWN_TRAJECTORY','FOLLOW':'FOLLOW_ROBOT_BOX','WRIST':'WRIST_CONTACT_CLOSE'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def num(row,*keys):
 for k in keys:
  try:
   v=float(row.get(k,''))
   if np.isfinite(v):return v
  except (TypeError,ValueError):pass
 return None
def disp(x,p=3):return 'NA' if x is None else f'{x:+.{p}f}'
def read_summary(run):
 for name in ('CONTINUOUS_FIG3_RESULT.json','summary.json','trial.json'):
  p=run/name
  if p.exists():return p,json.loads(p.read_text())
 raise FileNotFoundError('No recorded trial summary')
class SavedReplay(base.Replay):
 def __init__(self,run_dir,translucent):
  self.run_dir=run_dir;self.scene_path=run_dir/'scene.xml';self.model=base.mj.MjModel.from_xml_path(str(self.scene_path));self.data=base.mj.MjData(self.model)
  self.summary_path,self.summary=read_summary(run_dir);self.source_paths=[self.scene_path,self.summary_path]
  physics=run_dir/'physics_200hz.npz';frames=run_dir/'frames.npz';trace=run_dir/'trace_200hz.csv';self.arrays={}
  if physics.exists():
   with np.load(physics,allow_pickle=False) as z:self.arrays={k:z[k] for k in z.files}
  if 'qpos' in self.arrays and 'time_s' in self.arrays:
   self.times=np.asarray(self.arrays['time_s']);self.qpos=np.asarray(self.arrays['qpos']);self.source_paths.append(physics)
  else:
   with np.load(frames,allow_pickle=False) as z:self.times=np.asarray(z['time_s']);self.qpos=np.asarray(z['qpos'])
   self.source_paths.append(frames)
  self.n=len(self.times)
  if base.mj.__version__!='3.3.6':raise RuntimeError('Rendering must use locked MuJoCo3.3.6')
  if self.n==0 or self.qpos.shape!=(self.n,self.model.nq) or not np.isfinite(self.qpos).all() or not np.isfinite(self.times).all():raise ValueError('Invalid physical state records')
  if self.n>1 and not np.allclose(np.diff(self.times),.005,atol=1e-7,rtol=0):raise ValueError('Expected original 200Hz states; no interpolation permitted')
  if trace.exists():
   with trace.open(newline='') as f:rr=list(csv.DictReader(f))
   tt=np.array([float(r['time_s']) for r in rr])
   if len(self.times)==len(rr)+1 and abs(self.times[0])<1e-9 and abs(tt[0]-.005)<1e-7:
    initial={k:'' for k in rr[0]};initial.update(time_s='0',stage='INITIAL_STATE');rr.insert(0,initial);tt=np.r_[0.,tt]
   idx=np.searchsorted(tt,self.times)
   if np.any(idx>=len(tt)) or not np.allclose(tt[idx],self.times,atol=1e-7,rtol=0):raise ValueError('Saved trace and qpos time do not match; no invented telemetry')
   self.rows=[rr[i] for i in idx];self.source_paths.append(trace)
  else:
   a=self.arrays;self.rows=[]
   for i,t in enumerate(self.times):
    d={'time_s':t,'phase':str(a['phase'][i]),'cmd_vx_mps':a['command'][i,0],'cmd_vy_mps':a['command'][i,1],'cmd_wz_rad_s':a['command'][i,2],
       'root_vx_body_mps':a['root_body_velocity'][i,0],'root_vy_body_mps':a['root_body_velocity'][i,1],'root_wz_body_rad_s':a['root_body_velocity'][i,2],
       'pelvis_z_m':a['root_xyz_m'][i,2],'root_roll_rad':a['root_roll_pitch_rad'][i,0],'root_pitch_rad':a['root_roll_pitch_rad'][i,1],
       'left_foot_N':a['foot_support_N'][i,0],'right_foot_N':a['foot_support_N'][i,1],'left_foot_slip_mps':a['foot_slip_mps'][i,0],'right_foot_slip_mps':a['foot_slip_mps'][i,1],
       'golden_upper_error_max_rad':a['golden_error_max_rad'][i] if 'golden_error_max_rad' in a else a['upper_error_max_rad'][i],
       'saturation_count':int(a['torque_saturated'][i].sum()),'safety_event':str(a['safety_event'][i])}
    if 'wrist_force_left_right_N' in a:d['applied_load_left_N'],d['applied_load_right_N']=a['wrist_force_left_right_N'][i]
    self.rows.append(d)
  self.pelvis=base.locate_body(self.model,'pelvis');self.wrists=[base.locate_body(self.model,s+'_wrist_yaw_link') for s in ('left','right')]
  self.box=base.mj.mj_name2id(self.model,base.mj.mjtObj.mjOBJ_BODY,'push_box');self.box_qadr=int(self.model.jnt_qposadr[self.model.body_jntadr[self.box]]) if self.box>=0 else None
  self.translucent_obstacles=translucent
  if translucent:
   for g in range(self.model.ngeom):
    if str(self.model.geom(g).name).startswith('obstacle_'):self.model.geom_rgba[g,3]=.18
  rootadr=int(self.model.joint('floating_base_joint').qposadr[0]);points=[self.qpos[:,rootadr:rootadr+2]]
  if self.box>=0:points.append(self.qpos[:,self.box_qadr:self.box_qadr+2])
  for g in range(self.model.ngeom):
   if str(self.model.geom(g).name).startswith('obstacle_'):
    xyz=self.model.geom_pos[g];radius=float(np.linalg.norm(self.model.geom_size[g,:2]));points.append(np.array([xyz[:2]-radius,xyz[:2]+radius]))
  xy=np.concatenate(points);self.bounds=(xy.min(axis=0)-1.,xy.max(axis=0)+1.);self.renderer=None
  ident=self.summary.get('candidate_identity',self.summary.get('lower_identity',self.summary.get('candidate',{})))
  self.identity=ident if isinstance(ident,dict) else {'candidate_id':ident}
  self.candidate=self.identity.get('candidate_id',self.identity.get('name',self.summary.get('lower_candidate',self.summary.get('lower_candidate_id','UNKNOWN_LOWER'))))
  self.cksha=self.identity.get('checkpoint_sha256',self.summary.get('weights',{}).get('lower_checkpoint_sha256','UNKNOWN'))
  if self.cksha=='UNKNOWN':
   try:self.cksha=json.loads((run_dir/'resolved_arguments.json').read_text()).get('lower_checkpoint_sha256','UNKNOWN')
   except (OSError,ValueError):pass
 def camera(self,view,row):
  cam=base.mj.MjvCamera();base.mj.mjv_defaultCamera(cam);cam.type=base.mj.mjtCamera.mjCAMERA_FREE
  p=self.data.xpos[self.pelvis];b=self.data.xpos[self.box] if self.box>=0 else p;lo,hi=self.bounds
  if view in ('FULL_WORLD_3P','TOP_DOWN_TRAJECTORY'):
   center=(lo+hi)/2;cam.lookat[:]=[center[0],center[1],.4];cam.distance=max(4.,float(max(hi-lo))*1.08);cam.azimuth=90.;cam.elevation=-35 if view=='FULL_WORLD_3P' else -89.9;cam.orthographic=int(view=='TOP_DOWN_TRAJECTORY')
  else:
   cam.lookat[:]=[.5*(p[0]+b[0]),.5*(p[1]+b[1]),.65];cam.distance=max(3.2,2.4+1.7*float(np.linalg.norm(p[:2]-b[:2])));cam.azimuth=np.degrees(base.yaw_from_quat(self.data.xquat[self.pelvis]))-50.;cam.elevation=-22.
   if view=='WRIST_CONTACT_CLOSE':cam.distance=1.9;cam.lookat[2]=.9
  return cam
 def hud(self,index,view):
  row=self.rows[index];im=Image.new('RGB',(base.WIDTH,base.HUD),'#101820');d=ImageDraw.Draw(im)
  def s(*keys):return num(row,*keys)
  cmd=[s('cmd_vx_mps','cmd_vx'),s('cmd_vy_mps','cmd_vy'),s('cmd_wz_rad_s','cmd_wz')];act=[s('root_vx_body_mps','root_vx_mps'),s('root_vy_body_mps','root_vy_mps'),s('root_wz_body_rad_s','root_wz_rad_s')]
  rotation=self.data.xmat[self.pelvis].reshape(3,3)
  roll=float(np.arctan2(rotation[2,1],rotation[2,2]));pitch=float(np.arctan2(-rotation[2,0],np.hypot(rotation[2,1],rotation[2,2])))
  golden=json.loads((R/'frozen_c4/config/golden_q_upper.json').read_text())
  upper_error=float(max(abs(self.data.qpos[self.model.joint(n).qposadr[0]]-q) for n,q in zip(golden['joint_names'],golden['angles_rad'])))
  box_xy=self.data.xpos[self.box,:2] if self.box>=0 else np.array([np.nan,np.nan]);box_yaw=base.yaw_from_quat(self.data.xquat[self.box]) if self.box>=0 else np.nan
  stage=str(row.get('stage',row.get('phase','UNKNOWN')))
  active=next((name for name in ('REAR_4P2','RIGHT_0P7','REAR_3P8') if stage.startswith(name)),None)
  if stage=='FINAL_STOP':active='REAR_3P8'
  ref=self.summary.get('references',{}).get(active,{}) if active else {}
  if ref:
   a=float(ref['yaw']);direction=np.array([1.,0.]) if ref['face']=='rear' else np.array([0.,1.]);rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
   tangent=rot@direction;delta=box_xy-np.asarray(ref['start']);path_s=float(delta@tangent);path_cross=float(delta@np.array([-tangent[1],tangent[0]]));path_yaw=float(np.arctan2(np.sin(box_yaw-a),np.cos(box_yaw-a)))
   path_line=f'Active {active}: s {path_s:+.3f}/{float(ref["length"]):.3f}m | e_cross {path_cross:+.3f}m | e_yaw {path_yaw:+.3f}rad'
  else:path_line='Active push-path errors NA during REPOSITION/UNLOAD/FAILED; world coordinates shown above'
  contact=[s('left_wrist_N'),s('right_wrist_N')];load=[s('applied_load_left_N'),s('applied_load_right_N')]
  if any(v is not None for v in load):force=f'Applied wrist load L/R {disp(load[0],1)}/{disp(load[1],1)} N (not box contact)'
  else:force=f'Box contact Wrist L/R {disp(contact[0],1)}/{disp(contact[1],1)} N; Palm {disp(s("left_palm_N"),1)}/{disp(s("right_palm_N"),1)} N'
  lines=[f'ADAPT {self.candidate} | checkpoint {self.cksha[:16]} | {view}',
   (f't={self.times[index]:.3f}s {row.get("phase",row.get("stage","UNKNOWN"))}/{row.get("q2_subphase")} | '
    f'wp {row.get("q2_route_index")}->{row.get("q2_target_index")} | target yaw {disp(num(row,"q2_target_yaw_rad"))}rad'
    if row.get("q2_subphase") else
    f't={self.times[index]:.3f}s  {row.get("phase",row.get("stage","UNKNOWN"))} | {self.summary.get("force_contract",self.summary.get("segment",self.summary.get("scope","")))}'),
   'CMD vx/vy/wz '+('/'.join(disp(v) for v in cmd))+'  ACT '+('/'.join(disp(v) for v in act)),
   f'Pelvis {disp(s("pelvis_z_m"))}m | Roll/Pitch {disp(roll)}/{disp(pitch)}rad | Upper error {disp(upper_error)}rad (saved FK)',force,
   f'Feet N {disp(s("left_foot_N","left_foot_support_N"),1)}/{disp(s("right_foot_N","right_foot_support_N"),1)}; slip {disp(s("left_foot_slip_mps"))}/{disp(s("right_foot_slip_mps"))}m/s',
   f'WORLD Box X/Y {box_xy[0]:+.3f}/{box_xy[1]:+.3f}m | yaw {box_yaw:+.3f}rad | saturation {row.get("saturation_count",row.get("torque_saturated_count",row.get("torque_saturation_fraction","NA")))}',
   path_line,
   f'Fall {row.get("fall","NA")} | obstacle R/B {row.get("obstacle_robot_contact","NA")}/{row.get("obstacle_box_contact","NA")} | forbidden {row.get("forbidden_box_bodies","none") or "none"}',
   f'Result {self.summary.get("status","recorded")} | Frozen policies; render-only translucent walls, collisions unchanged' if self.translucent_obstacles else 'Saved 200Hz Physics; nominal or failure shown without hidden reset/teleport']
  for i,line in enumerate(lines):d.text((9,4+i*23),line,font=base.FONT_LINE if i<3 else base.FONT_SMALL,fill='#ffd27a' if i==4 else '#edf5fa')
  return im

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--views',nargs='+',choices=VIEWS,default=['FULL_WORLD','TOP','FOLLOW']);p.add_argument('--translucent-obstacles',action='store_true');args=p.parse_args()
 run=args.run_dir.resolve();out=args.output_dir.resolve()
 if not run.is_relative_to(R) or not out.is_relative_to(N):raise ValueError('Read project physical records only; all render outputs must stay in results/fig3_finish_v1')
 if (out/'RENDER_MANIFEST.json').exists():raise FileExistsError('Preserve earlier render manifest; choose a new output directory')
 out.mkdir(parents=True,exist_ok=True);replay=SavedReplay(run,args.translucent_obstacles);before={str(x):sha(x) for x in replay.source_paths};started=datetime.datetime.now(datetime.timezone.utc).isoformat();outputs=[]
 for view in dict.fromkeys(args.views):
  path=out/(view+'.mp4');replay.render_view(VIEWS[view],path)
  probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration,size:stream=codec_name,codec_type,width,height,avg_frame_rate,nb_frames','-of','json',str(path)],text=True));v=next(x for x in probe['streams'] if x['codec_type']=='video')
  if v['codec_name']!='h264' or v['width']!=base.WIDTH or v['height']!=base.HEIGHT+base.HUD:raise RuntimeError('ffprobe codec/size verification failed')
  duration=float(probe['format']['duration']);expected_frames=len(np.unique(np.r_[np.arange(0,len(replay.times),200//base.FPS),len(replay.times)-1]))
  if int(v.get('nb_frames',expected_frames))!=expected_frames or abs(duration-expected_frames/base.FPS)>.002:raise RuntimeError('Video frame/duration mismatch')
  preview=out/(view+'.preview.png');subprocess.run(['ffmpeg','-v','error','-y','-ss',str(min(3.5,float(replay.times[-1]))),'-i',str(path),'-frames:v','1',str(preview)],check=True)
  outputs.append({'view':view,'path':str(path),'sha256':sha(path),'ffprobe':probe,'preview_png':str(preview)});print('VERIFIED',path,flush=True)
 for x,h in before.items():
  if sha(x)!=h:raise RuntimeError('Source changed during rendering: '+x)
 indices=np.unique(np.r_[np.arange(0,len(replay.times),200//base.FPS),len(replay.times)-1])
 manifest=dict(schema='FIG3_FINISH_SAVED_PHYSICS_REPLAY.v1',started_utc=started,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),run_dir=str(run),source_sha256=before,renderer_source_sha256=sha(__file__),base_renderer_source_sha256=sha(SOURCE),candidate_identity=replay.identity,scene_physics_modified=False,physics_integrated=False,contacts_recomputed=False,mujoco_version=base.mj.__version__,physical_first_time_s=float(replay.times[0]),physical_last_time_s=float(replay.times[-1]),rendered_recorded_indices=indices.tolist(),rendered_recorded_times_s=replay.times[indices].tolist(),obstacle_render_only_alpha=.18 if args.translucent_obstacles else 1.,outputs=outputs)
 (out/'renderer_source.py').write_bytes(Path(__file__).read_bytes());(out/'RENDER_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n');print(out/'RENDER_MANIFEST.json',flush=True)
if __name__=='__main__':main()
