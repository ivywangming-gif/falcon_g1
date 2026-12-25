#!/usr/bin/env python3
"""Finalize the read-only V21A audit from replay/source artifacts."""
from __future__ import annotations
import csv, json, math, shutil
from pathlib import Path
import numpy as np

RUN = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v21a_face_patch_visual_reward_consistency_audit_20260826")
SOURCE = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v21_template_conditioned_random_se2_push_20260826")
EVAL = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v21_template_conditioned_random_se2_push_20260826_eval")
BOX = np.array([1.4, .7, .8]); HALF=BOX/2; M=.05; LIM=HALF-M

def finite(p, face):
    p=np.asarray(p,float)
    if face in ('rear','front'):
        nf=-HALF[0] if face=='rear' else HALF[0]; n=p[0]; t=np.array([p[1],p[2]]); lim=np.array([LIM[1],LIM[2]])
    else:
        nf=-HALF[1] if face=='right' else HALF[1]; n=p[1]; t=np.array([p[0],p[2]]); lim=np.array([LIM[0],LIM[2]])
    out=np.maximum(np.abs(t)-lim,0); dn=abs(n-nf); d=float(np.sqrt(dn*dn+out@out)); return d,dn,float(out[0]),float(out[1])

def current_2d(p,face):
    p=np.asarray(p,float)
    if face=='rear': n=max(-HALF[0]-p[0],0); t=max(abs(p[1])-(HALF[1]-M),0)
    elif face=='front': n=max(p[0]-HALF[0],0); t=max(abs(p[1])-(HALF[1]-M),0)
    elif face=='right': n=max(-HALF[1]-p[1],0); t=max(abs(p[0])-(HALF[0]-M),0)
    else: n=max(p[1]-HALF[1],0); t=max(abs(p[0])-(HALF[0]-M),0)
    return float(np.sqrt(n*n+t*t))

def score(d): return float(np.exp(-(float(d)/.30)**2))
def harm(a,b): return float(2*a*b/max(a+b,1e-12))

def load_rows(path):
    with path.open() as f:return list(csv.DictReader(f))

def write_rows(path,rows):
    if not rows: path.write_text(''); return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def synthetic(out):
    cases=[('face_center',[-.7,0,0]),('top_plus_5cm',[-.7,0,.4]),('top_plus_15cm',[-.7,0,.5]),('side_edge_plus_10cm',[-.7,.4,0]),('normal_30cm_z_legal',[-1.,0,0])]
    rows=[]
    for name,p in cases:
        d,dn,dy,dz=finite(p,'rear'); old=current_2d(p,'rear')
        rows.append({'case':name,'face':'rear','point_box_xyz':json.dumps(p), 'correct_distance_m':d,'correct_reward':score(d),'current_v21_distance_m':old,'current_v21_reward':score(old),'dn_m':dn,'dy_m':dy,'dz_m':dz})
    for face,p in [('front',[.7,.4,0]),('right',[.75,-.35,0]),('left',[.75,.35,0])]:
        d,dn,dy,dz=finite(p,face); old=current_2d(p,face)
        rows.append({'case':'axis_swap_edge_plus_10cm','face':face,'point_box_xyz':json.dumps(p), 'correct_distance_m':d,'correct_reward':score(d),'current_v21_distance_m':old,'current_v21_reward':score(old),'dn_m':dn,'dy_m':dy,'dz_m':dz})
    write_rows(out/'synthetic_patch_tests.csv',rows)
    try:
        import matplotlib.pyplot as plt
        x=np.arange(len(rows)); w=.38
        fig,ax=plt.subplots(figsize=(10,4.5)); ax.bar(x-w/2,[r['correct_reward'] for r in rows],w,label='correct finite 3D'); ax.bar(x+w/2,[r['current_v21_reward'] for r in rows],w,label='current V21 2D'); ax.set_xticks(x,[r['case']+'\n'+r['face'] for r in rows],rotation=25,ha='right'); ax.set_ylim(0,1.08); ax.set_ylabel('face reach reward'); ax.legend(); ax.grid(axis='y',alpha=.25); fig.tight_layout(); fig.savefig(out/'synthetic_patch_tests.png',dpi=160); plt.close(fig)
    except Exception as e: (out/'synthetic_patch_plot_error.txt').write_text(str(e))
    return rows

def annotate_images(out):
    import cv2
    ao=out/'overlays'; ao.mkdir(exist_ok=True)
    srcs=[('front','GLOBAL_PRECONTACT_FRONT.png'),('side','GLOBAL_PRECONTACT_SIDE.png'),('closeup','LEFT_WRIST_CLOSEUP.png')]
    text=['V21A finite-face audit | capsule SHA 183d0603...e648','capsule r=0.032 m, axis=X, length=0.130 m | visual=collision','finite patch: x/y/z bounds inset 0.050 m; nose != center','box z=[0.000,0.800] m; patch z=[0.050,0.750] m','Bilateral = filtered force_matrix_w left capsule AND right capsule only']
    for label,name in srcs:
        src=SOURCE/'capsule_static'/name
        if not src.exists(): continue
        im=cv2.imread(str(src)); overlay=im.copy(); h,w=im.shape[:2]
        cv2.rectangle(overlay,(5,5),(w-5,112),(20,20,20),-1); im=cv2.addWeighted(overlay,.72,im,.28,0)
        for i,t in enumerate(text): cv2.putText(im,t,(14,25+i*19),cv2.FONT_HERSHEY_SIMPLEX,.46,(255,255,255),1,cv2.LINE_AA)
        cv2.imwrite(str(ao/f'{label}_finite_patch_overlay.png'),im)
    # A geometrically faithful top-down diagnostic diagram (not a physics
    # render): box, selected rear legal patch, two capsule noses and nearest
    # point lines.  It is deliberately labelled as an audit overlay.
    W,H=900,600; im=np.full((H,W,3),245,np.uint8); xmin,xmax=.0,2.8; ymin,ymax=-1.0,1.0
    def xy(p): return (int((p[0]-xmin)/(xmax-xmin)*(W-80)+40),int((ymax-p[1])/(ymax-ymin)*(H-80)+40))
    b0=xy([1.1,-.35]); b1=xy([2.5,.35]); cv2.rectangle(im,b0,b1,(130,90,40),-1)
    # rear face x=1.1, legal y +/- .30
    p0=xy([1.1,-.30]); p1=xy([1.1,.30]); cv2.line(im,p0,p1,(20,180,20),5); cv2.putText(im,'finite legal rear patch',(p0[0]-35,p0[1]-12),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,100,0),1)
    # representative noses from the approved precontact geometry
    for p,c,n in [([.98,-.17],'L','L nose'),([.98,.17],'R','R nose')]:
        q=xy(p); cv2.circle(im,q,8,(30,30,220),-1); cv2.putText(im,n,(q[0]-40,q[1]-12),cv2.FONT_HERSHEY_SIMPLEX,.5,(20,20,180),1); cv2.line(im,q,xy([1.1,np.sign(p[1])*.30]),(0,0,180),1)
    cv2.putText(im,'V21A top-down geometry overlay (audit only)',(20,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),2); cv2.putText(im,'box rear face x=-0.70 in box frame; z patch=[.05,.75] m',(20,55),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1)
    cv2.imwrite(str(ao/'topdown_finite_patch_overlay.png'),im)
    return [str(p) for p in ao.glob('*.png')]

def telemetry_summary(out):
    sums=[]
    for label in ('u0','u40','u100'):
        p=out/f'{label}_frame_telemetry.csv'
        if not p.exists(): continue
        rows=load_rows(p)
        def fl(k): return np.array([float(r[k]) for r in rows if r.get(k) not in ('',None)],float)
        sums.append({'checkpoint':label,'frames':len(rows),'mean_finite_patch_distance_L_m':float(np.mean(fl('finite_patch_distance_L_m'))) if rows else None,'mean_finite_patch_distance_R_m':float(np.mean(fl('finite_patch_distance_R_m'))) if rows else None,'mean_implemented_center_distance_L_m':float(np.mean(fl('implemented_center_patch_distance_L_m'))) if rows else None,'mean_implemented_center_distance_R_m':float(np.mean(fl('implemented_center_patch_distance_R_m'))) if rows else None,'mean_finite_face_reward':float(np.mean(fl('finite_face_reach_reward'))) if rows else None,'mean_implemented_face_reward':float(np.mean(fl('implemented_face_reach_reward'))) if rows else None,'bilateral_fraction':float(np.mean([r['bilateral_box_contact']=='True' for r in rows])) if rows else None,'first_contact_s':next((float(r['time_s']) for r in rows if r['left_box_contact']=='True' or r['right_box_contact']=='True'),None),'max_upper_residual_norm':float(max(np.linalg.norm(np.array(json.loads(r['upper_residual']))) for r in rows)) if rows else None})
    write_rows(out/'V21A_frame_summary.csv',sums); return sums

def main():
    out=RUN; out.mkdir(parents=True,exist_ok=True); rows=synthetic(out); imgs=annotate_images(out); sums=telemetry_summary(out)
    # Source-level exact contract evidence.  This is intentionally explicit so
    # a future V22 cannot silently reinterpret the findings as a training run.
    contact_sem={'sensor_prim_path':'/World/envs/env_.*/Box','force_source':'ContactSensor.data.force_matrix_w','left_body':'left_rubber_hand','right_body':'right_rubber_hand','left_id':30,'right_id':31,'threshold_N':.25,'bilateral_definition':'(norm(force_matrix_w[left])>.25) AND (norm(force_matrix_w[right])>.25)','proximity_is_not_contact':True,'status':'SOURCE_PASS_RUNTIME_ROWS_PENDING'}
    (out/'contact_semantics.json').write_text(json.dumps(contact_sem,indent=2)+'\n')
    (out/'asset_render_manifest.json').write_text(json.dumps({'asset_sha256':'183d0603781cee232a981d56397f5805d078a746396d25445cb79150c847e648','images':imgs},indent=2)+'\n')
    print(json.dumps({'synthetic_rows':len(rows),'overlays':imgs,'telemetry_summary':sums},indent=2))

if __name__=='__main__': main()
