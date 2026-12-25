#!/usr/bin/env python3
from pathlib import Path
import csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/root/autodl-tmp/robotics/runs')
src=ROOT/'u300_u10_missing_formal_gates_20260911'
csv_path=src/'numeric/U300/full_dr_clean_retry/U300_C1_PAIRED_BATCH.csv'
manifest=json.loads((src/'full_dr_clean/paired_trace_manifest.json').read_text())
rows=list(csv.DictReader(csv_path.open()))
by_id={e['pair_id']:e for e in manifest['entries']}
for r in rows:
    e=by_id[r['paired_trace_id']]; phys=e['physics']; r['mass']=float(phys['mass_kg']); r['mu']=float(phys['box_ground_mu_target']); r['com_abs']=float(np.linalg.norm(phys['com_offset_m'])); r['dim_abs']=float(np.linalg.norm(np.asarray(phys['dimensions_m'])-np.asarray([1.4,.7,.8]))); r['success']=r['box_goal_reached'].lower()=='true' and r['fall'].lower()=='false' and r['separation'].lower()=='false' and r['physics_explosion'].lower()=='false'
out=ROOT/'icra_paper_package_20260911'; out.mkdir(parents=True,exist_ok=True)
payload={'schema':'FIG_DR_ROBUSTNESS.v1','source_csv':str(csv_path),'source_manifest':str(src/'full_dr_clean/paired_trace_manifest.json'),'sample_count':len(rows),'descriptive_only':True,'rows':rows}
(out/'FIG_DR_ROBUSTNESS_DATA.json').write_text(json.dumps(payload,indent=2)+'\n')
fig,axs=plt.subplots(1,4,figsize=(14,3.8),dpi=220)
for ax,key,label in zip(axs,['mass','mu','com_abs','dim_abs'],['mass (kg)','box-ground friction μ','|COM offset| (m)','dimension deviation (m)']):
    x=np.array([float(r[key]) for r in rows]); y=np.array([float(r['max_cross_track_m']) for r in rows]); s=np.array([float(r['success']) for r in rows]);
    ax.scatter(x,y,c=np.where(s>0.5,'#16803c','#c62828'),s=20,alpha=.75); ax.set_xlabel(label); ax.set_ylabel('max cross-track (m)'); ax.grid(alpha=.2)
fig.suptitle('U300 full-DR held-out descriptive robustness'); fig.tight_layout(); fig.savefig(out/'FIG_DR_ROBUSTNESS.png',dpi=320); fig.savefig(out/'FIG_DR_ROBUSTNESS.pdf'); fig.savefig(out/'FIG_DR_ROBUSTNESS.svg'); plt.close(fig)
print(out/'FIG_DR_ROBUSTNESS.png')
