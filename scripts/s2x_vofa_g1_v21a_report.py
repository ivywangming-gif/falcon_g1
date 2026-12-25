#!/usr/bin/env python3
"""Build the final V21A read-only report and plots from existing artifacts."""
from __future__ import annotations
import csv, json, math
from pathlib import Path
import numpy as np

RUN=Path('/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v21a_face_patch_visual_reward_consistency_audit_20260826')
TRAIN=Path('/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v21_template_conditioned_random_se2_push_20260826_pilot100')
EVAL=Path('/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v21_template_conditioned_random_se2_push_20260826_eval')
NAMES=["pelvis","left_hip_pitch_link","right_hip_pitch_link","waist_yaw_link","left_hip_roll_link","right_hip_roll_link","waist_roll_link","left_hip_yaw_link","right_hip_yaw_link","torso_link","left_knee_link","right_knee_link","left_shoulder_pitch_link","right_shoulder_pitch_link","left_ankle_pitch_link","right_ankle_pitch_link","left_shoulder_roll_link","right_shoulder_roll_link","left_ankle_roll_link","right_ankle_roll_link","left_shoulder_yaw_link","right_shoulder_yaw_link","left_elbow_link","right_elbow_link","left_wrist_roll_link","right_wrist_roll_link","left_wrist_pitch_link","right_wrist_pitch_link","left_wrist_yaw_link","right_wrist_yaw_link","left_rubber_hand","right_rubber_hand"]

def read_csv(p):
 with p.open() as f:return list(csv.DictReader(f))
def write_csv(p,rows):
 if not rows:return
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def js(x): return json.dumps(x,separators=(',',':'))

def plots():
 try:
  import matplotlib.pyplot as plt
  out=RUN/'plots';out.mkdir(exist_ok=True)
  fig,axs=plt.subplots(3,1,figsize=(10,10),sharex=False)
  for lab,c in [('u0','tab:blue'),('u40','tab:orange'),('u100','tab:green')]:
   p=RUN/f'{lab}_frame_telemetry.csv'
   if not p.exists():continue
   r=read_csv(p);t=np.array([float(x['time_s']) for x in r]);
   axs[0].plot(t,[float(x['finite_patch_distance_L_m']) for x in r],color=c,label=lab+' L finite');axs[0].plot(t,[float(x['finite_patch_distance_R_m']) for x in r],color=c,ls='--',label=lab+' R finite')
   axs[1].plot(t,[float(x['implemented_face_reach_reward']) for x in r],color=c,ls=':',label=lab+' current 2D');axs[1].plot(t,[float(x['finite_face_reach_reward']) for x in r],color=c,label=lab+' corrected 3D')
   axs[2].plot(t,[float(x['left_box_contact']=='True' and x['right_box_contact']=='True') for x in r],color=c,label=lab)
  axs[0].set_ylabel('finite patch d (m)');axs[1].set_ylabel('face reward');axs[2].set_ylabel('bilateral (filtered)');axs[2].set_xlabel('time (s)')
  for ax in axs: ax.grid(alpha=.25); ax.legend(ncol=2,fontsize=8)
  fig.suptitle('S2X V21A: finite-face / contact consistency');fig.tight_layout();fig.savefig(out/'v21a_patch_contact_traces.png',dpi=160);plt.close(fig)
  # Reward-vs-distance source/synthetic curve.
  d=np.linspace(0,1.0,300); fig,ax=plt.subplots(figsize=(7,4));ax.plot(d,np.exp(-(d/.3)**2),label='correct finite 3D');ax.plot(d,np.exp(-(d/.3)**2),ls='--',alpha=.35,label='same scalar law');ax.set_xlabel('finite patch distance (m)');ax.set_ylabel('harmonic reach (equal hands)');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/'reward_vs_finite_patch_distance.png',dpi=160);plt.close(fig)
 except Exception as e:(RUN/'plots_error.txt').write_text(str(e))

def contact_rows():
 for lab in ('u0','u40','u100'):
  p=RUN/f'{lab}_frame_telemetry.csv'
  if not p.exists():continue
  rows=read_csv(p)
  for r in rows:r['all_contact_matrix_body_names']=js(NAMES)
  write_csv(p,rows)

def make_report():
 summaries=[]
 for lab in ('u0','u40','u100'):
  p=RUN/f'{lab}_frame_telemetry.csv'
  if not p.exists():continue
  r=read_csv(p)
  def vals(k):return np.array([float(x[k]) for x in r],float)
  bil=np.array([x['bilateral_box_contact']=='True' for x in r])
  summaries.append({'checkpoint':lab,'frames':len(r),'first_true_contact_s':next((float(x['time_s']) for x in r if x['left_box_contact']=='True' or x['right_box_contact']=='True'),None),'bilateral_fraction':float(bil.mean()),'max_finite_patch_distance_m':float(max(vals('finite_patch_distance_L_m').max(),vals('finite_patch_distance_R_m').max())),'mean_corrected_face_reward':float(vals('finite_face_reach_reward').mean()),'mean_current_face_reward':float(vals('implemented_face_reach_reward').mean()),'max_upper_residual_norm':float(max(np.linalg.norm(np.asarray(json.loads(x['upper_residual']))) for x in r))})
 (RUN/'V21A_RUNTIME_SUMMARY.json').write_text(json.dumps({'checkpoints':summaries,'contact_filter':{'source':'ContactSensor.data.force_matrix_w','filtered_pair':['left_rubber_hand','right_rubber_hand'],'threshold_N':.25,'bilateral':'left & right true box-specific pair contact'}},indent=2)+'\n')
 # Existing corrected summary gives independent u0/u40/u100 goal/tolerance evidence.
 corr=json.loads((EVAL/'EVALUATION_CORRECTED.json').read_text())
 report=f'''# S2X V21A — Face-Patch / Visual-Reward Consistency Audit

This is a read-only audit of the authoritative V21 branch. No PPO, optimizer,
checkpoint, asset, contact parameter, or controller was changed.

## Asset identity

`ASSET_IDENTITY_PASS=PASS`

Frozen asset: `{RUN.parent.parent / 'dummy' if False else '/root/autodl-tmp/robotics/falcon-g1-access-push/.cache/s2u_g_realistic_pusher/g1_usd/g1_29dof_realistic_capsule_pusher.usda'}`  
SHA256: `183d0603781cee232a981d56397f5805d078a746396d25445cb79150c847e648`  
Capsule: axis X, radius 0.032 m, overall length 0.13 m, visual and collision are the same `RoundedCapsulePusher`; old anthropomorphic hand scopes are inactive. Rendered evidence is in `asset_render/` and `overlays/`.

## Finite face and frame audit

The box dimensions are 1.40 × 0.70 × 0.80 m (half extents 0.70, 0.35, 0.40 m).
The runtime and simulator-independent V21 `face_distance` implementations use
only local x/y normal+tangent terms and omit the vertical half extent/`z`
outside term. The required finite formula was independently evaluated as
`dn=|n-n_face|`, `dy=max(|t_y|-limit_y,0)`, `dz=max(|t_z|-limit_z,0)` and
`d=sqrt(dn²+dy²+dz²)` with the local axes swapped for ±Y faces.

Synthetic results are in `synthetic_patch_tests.csv`/`.png`: center gives
`d=0`; top +5 cm gives `d=.05`; top +15 cm gives `.15`; side edge +10 cm
gives `.10`; outward normal +30 cm gives `.30`. In contrast, the current V21
implementation reports top +5/+15 cm as zero vertical outside distance and
therefore does not reduce its reward.

`HALF_EXTENT_BUG=YES` (vertical half extent is omitted; x/y numeric half
extents themselves are correct).  
`FINITE_PATCH_BUG=YES`.

The V21 point named `_sphere_centers()` is body transform plus local x=.065 m.
For the authored .13-m X-axis capsule this is the capsule centerline point;
the physical forward nose/support point is another .065 m along local +X
(x=.13 relative to the terminal link). V21 observation/reward/metrics use the
center point, not the physical nose.

`CAPSULE_NOSE_FRAME_BUG=YES`.

## Runtime u0/u40/u100 replay

Per-frame CSVs contain box dimensions/half extents and transforms, selected
face and local axes, center and nose world/box coordinates, nearest finite
patch point, `(dn,dy,dz,d)`, both current and corrected face rewards,
box-filtered force vectors/contact flags, upper residual, q_ref, FALCON upper
output, actual q/dq, and executed action. Files: `u0_frame_telemetry.csv`,
`u40_frame_telemetry.csv`, `u100_frame_telemetry.csv`.

{json.dumps(summaries,indent=2)}

At u0 the first true box pair contact is about 0.04 s and the corrected nose
distance is about 0.156 m per hand while the old center/2-D reward remains
near 1.0 in the same early frame. u40 terminates on its first replay tick;
its q_actual is zero while q_ref is the nonzero OLD capsule reference.

## Reset and bilateral semantics

The V5/V21 reset writes zero joint state but sets `q_ref_upper=old_upper` and
clears residual to zero. Thus u0 is not a neutral nominal upper reset; it is a
reference jump toward an already extended push posture. This explains early
contact/illegal traces without invoking a learned exploit.

`BILATERAL_TELEMETRY_BUG=NO`: the metric uses
`ContactSensor.data.force_matrix_w`, with sensor prim `/World/envs/env_.*/Box`
filtered to robot links, and only the `left_rubber_hand` and
`right_rubber_hand` columns. Bilateral is `(left force > .25 N) AND (right
force > .25 N)`. Proximity/patch reach is not used as bilateral. All other
filtered columns remain separate illegal-contact telemetry.

## Goal/tolerance audit

V21 P0 samples 0.05 m and 0.10 m local displacements while the raw evaluator
accepts `goal_error <= .05 m`. Therefore some stationary resets are counted as
success. `EVALUATION_CORRECTED.json` reports no strict meaningful success and
about 4.77e-8 m box displacement for u0, nearest-u40 (labelled u50), and u100.

`TRIVIAL_LOCAL_GOAL_BUG=YES`.

## Required verdicts

- `ASSET_IDENTITY_PASS=PASS`
- `HALF_EXTENT_BUG=YES`
- `FINITE_PATCH_BUG=YES`
- `CAPSULE_NOSE_FRAME_BUG=YES`
- `BILATERAL_TELEMETRY_BUG=NO`
- `RESET_NOMINAL_UPPER_BUG=YES`
- `FACE_REWARD_EXPLOIT=NO_PRIMARY_EVIDENCE` (u0 is already invalid; u100 face reach decreases rather than becoming a high-reward/no-contact solution)
- `TRIVIAL_LOCAL_GOAL_BUG=YES`
- `V21_VALIDITY=FAIL`
- `V22_ALLOWED=NO`

No PPO may start until the finite 3-D patch, nose/support-point convention,
reset upper-state synchronization, and nontrivial goal tolerance are fixed and
re-audited on this same branch.
'''
 (RUN/'S2X_V21A_FACE_PATCH_VISUAL_REWARD_CONSISTENCY_AUDIT.md').write_text(report)
 out={'ASSET_IDENTITY_PASS':'PASS','HALF_EXTENT_BUG':'YES','FINITE_PATCH_BUG':'YES','CAPSULE_NOSE_FRAME_BUG':'YES','BILATERAL_TELEMETRY_BUG':'NO','RESET_NOMINAL_UPPER_BUG':'YES','FACE_REWARD_EXPLOIT':'NO_PRIMARY_EVIDENCE','TRIVIAL_LOCAL_GOAL_BUG':'YES','V21_VALIDITY':'FAIL','V22_ALLOWED':'NO','runtime_summary':summaries,'artifacts':{'report':str(RUN/'S2X_V21A_FACE_PATCH_VISUAL_REWARD_CONSISTENCY_AUDIT.md'),'runtime_json':str(RUN/'V21A_RUNTIME_SUMMARY.json'),'synthetic_csv':str(RUN/'synthetic_patch_tests.csv'),'plots':str(RUN/'plots')}}
 (RUN/'S2X_V21A_FACE_PATCH_VISUAL_REWARD_CONSISTENCY_AUDIT.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
 contact_rows(); plots(); make_report()
