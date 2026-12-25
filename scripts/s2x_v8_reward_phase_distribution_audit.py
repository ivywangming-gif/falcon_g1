#!/usr/bin/env python3
"""Read-only S2X V8 reward/phase/distribution audit.

Consumes archived CSVs and the already completed no-physics action coverage
tables.  It performs no Isaac step, optimizer update, checkpoint write, or
controller modification.
"""
from __future__ import annotations
import csv, json, math
from pathlib import Path
import numpy as np

RUN = Path('/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v8_front_goal_reproduction_20260824_retry1')
ROOT = RUN / 'learning_root_cause_gate_20260824'
OUT = RUN / 'reward_phase_distribution_gate_20260824'
OUT.mkdir(parents=True, exist_ok=True)
GAMMA = .995

def read_rows(path):
    with path.open() as f: return list(csv.DictReader(f))

def f(row, key): return float(row[key])

def phase_stats(rows, lo, hi):
    rr = [r for r in rows if f(r,'time_s') > lo + 1e-9 and f(r,'time_s') <= hi + 1e-9]
    keys = ['reward_reach','reward_push','reward_alignment','reward_action_rate_penalty',
            'reward_object_balance_penalty','reward_upper_action_penalty',
            'reward_total_raw_rate','reward_buffer']
    out = {'n': len(rr), 'start_s': lo, 'end_s': hi}
    for k in keys: out[k+'_mean'] = float(np.mean([f(r,k) for r in rr])) if rr else None
    return out

def segment_case(name):
    rows = read_rows(ROOT / name / 'metrics.csv')
    first_contact = next((f(r,'time_s') for r in rows if r['left_contact']=='True' or r['right_contact']=='True'), None)
    enters = [f(r,'time_s') for r in rows if f(r,'box_goal_distance') <= .30]
    t_enter = enters[0] if enters else None
    min_row = min(rows, key=lambda r:f(r,'box_goal_distance'))
    t_min, min_dist = f(min_row,'time_s'), f(min_row,'box_goal_distance')
    t_cross = None
    for a,b in zip(rows, rows[1:]):
        if (f(a,'box_x')-3.0)*(f(b,'box_x')-3.0) <= 0 and f(a,'box_x') != f(b,'box_x'):
            t_cross=f(b,'time_s'); break
    t_exit = next((f(r,'time_s') for r in rows if t_enter is not None and f(r,'time_s') > t_enter and f(r,'box_goal_distance') > .30), None)
    H = min(x for x in (t_min,t_enter) if x is not None) if (t_min is not None or t_enter is not None) else f(rows[-1],'time_s')
    # Phase segmentation uses the physical event boundary T_MIN_GOAL_DIST.
    # H=min(T_MIN_GOAL_DIST,T_GOAL_ENTER) is only for equal-horizon returns.
    phase_end = t_min
    bounds = []
    if first_contact is not None:
        bounds.append(('PRE_CONTACT',0.0,first_contact))
        bounds.append(('PUSH_PRE_GOAL',first_contact,phase_end))
    else:
        bounds.append(('NO_CONTACT_EARLY',0.0,phase_end))
    bounds.append(('POST_GOAL_OVERSHOOT',phase_end,f(rows[-1],'time_s')))
    phases={p:phase_stats(rows,a,b) for p,a,b in bounds if b>a+1e-9}
    return {'case':name,'T_FIRST_CONTACT':first_contact,'T_GOAL_ENTER':t_enter,
            'T_MIN_GOAL_DIST':t_min,'MIN_GOAL_DIST_M':min_dist,'T_GOAL_CROSS':t_cross,
            'T_GOAL_EXIT':t_exit,'H_PRE_GOAL_S':H,'phases':phases,'rows':rows}

def equal_horizon(case, H=8.0):
    rr=[r for r in case['rows'] if f(r,'time_s') <= H+1e-9]
    ret=sum((GAMMA**i)*f(r,'reward_buffer') for i,r in enumerate(rr))
    return {'case':case['case'],'H_s':H,'n':len(rr),'discounted_return':ret,
            'mean_reach':float(np.mean([f(r,'reward_reach') for r in rr])),
            'mean_push':float(np.mean([f(r,'reward_push') for r in rr])),
            'mean_alignment':float(np.mean([f(r,'reward_alignment') for r in rr])),
            'mean_total_raw':float(np.mean([f(r,'reward_total_raw_rate') for r in rr])),
            'ee_distance_start_m':.5*(f(rr[0],'left_distance_center')+f(rr[0],'right_distance_center')),
            'ee_distance_end_m':.5*(f(rr[-1],'left_distance_center')+f(rr[-1],'right_distance_center')),
            'box_goal_start_m':f(rr[0],'box_goal_distance'),'box_goal_end_m':f(rr[-1],'box_goal_distance')}

def percentile(a, qs): return {f'p{q}':float(np.percentile(a,q)) for q in qs}

def main():
    cases={n:segment_case(n) for n in ('oracle_forward','zero','u0_mean')}
    H=cases['oracle_forward']['H_PRE_GOAL_S']
    returns=[equal_horizon(c,H) for c in cases.values()]
    with (OUT/'PHASE_SEGMENTATION.json').open('w') as fp:
        json.dump({k:{x:y for x,y in v.items() if x!='rows'} for k,v in cases.items()},fp,indent=2)
    with (OUT/'PRE_GOAL_RETURN_COMPARISON.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(returns[0])); w.writeheader(); w.writerows(returns)
    phase_rows=[]
    for c in cases.values():
        for p,s in c['phases'].items(): phase_rows.append({'case':c['case'],'phase':p,**s})
    with (OUT/'ALIGNMENT_PHASE_AUDIT.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(phase_rows[0])); w.writeheader(); w.writerows(phase_rows)

    # Offline VOFA paper object/goal sampling, exactly the requested ranges.
    rng=np.random.default_rng(20260824); n=100000
    ro=rng.uniform(1.8,2.2,n); ao=rng.uniform(-math.pi/3,math.pi/3,n)
    rg=rng.uniform(2.5,3.5,n); ag=rng.uniform(-math.pi,math.pi,n)
    obj=np.c_[ro*np.cos(ao),ro*np.sin(ao)]; goal=np.c_[rg*np.cos(ag),rg*np.sin(ag)]
    d=np.linalg.norm(goal-obj,axis=1); push=2.5*np.exp(-(d*d)/100.0)
    fixed_d=1.2; fixed_raw=math.exp(-(fixed_d*fixed_d)/100.0); fixed_weighted=2.5*fixed_raw
    sat={'fixed_distance_m':fixed_d,'fixed_raw':fixed_raw,'fixed_weighted':fixed_weighted,
         'goal_raw':1.0,'goal_weighted':2.5,'max_available_gain':2.5-fixed_weighted,
         'paper_distance_m':percentile(d,[5,25,50,75,95,100]),
         'paper_push_weighted':percentile(push,[5,25,50,75,95]),
         'fixed_front_distance_percentile':float(np.mean(d<=fixed_d)*100.0)}
    json.dump(sat,(OUT/'REWARD_SATURATION.json').open('w'),indent=2)
    try:
        import matplotlib.pyplot as plt
        x=np.linspace(0,5,500); plt.figure(figsize=(7,4)); plt.plot(x,2.5*np.exp(-x*x/100)); plt.axvline(1.2,color='r',label='fixed front 1.2m'); plt.xlabel('box-goal distance (m)'); plt.ylabel('weighted Rpush'); plt.legend(); plt.tight_layout(); plt.savefig(OUT/'PUSH_REWARD_LANDSCAPE.png',dpi=150); plt.close()
        plt.figure(figsize=(7,4)); plt.hist(d,bins=80,color='steelblue'); plt.axvline(1.2,color='r',label='fixed front'); plt.xlabel('box-goal distance (m)'); plt.ylabel('count'); plt.legend(); plt.tight_layout(); plt.savefig(OUT/'PAPER_BOX_GOAL_DISTANCE_HIST.png',dpi=150); plt.close()
    except Exception as e: sat['plot_error']=str(e)

    # Reuse the already completed no-physics action coverage.  Add the
    # requested toward-object/yaw summaries and copies with the new names.
    actions=read_rows(ROOT/'exploration_audit'/'VOFA_RANDOMIZED_RESET_ACTIONS.csv')
    toward=np.asarray([float(r['toward_object_velocity_component']) for r in actions])
    wz=np.asarray([float(r['physical_wz_mean']) for r in actions])
    objang=np.asarray([float(r['object_angle_rad']) for r in actions])
    yaw_same=np.sign(wz)*np.sign(objang)
    action_summary={'fixed_front':{},'paper_randomized':{'states':len(actions),
        'toward_object':{'mean':float(toward.mean()),'std':float(toward.std()),**percentile(toward,[5,50,95]),
                         'fraction_gt_0':float(np.mean(toward>0)),'fraction_gt_005':float(np.mean(toward>.05)),
                         'fraction_gt_010':float(np.mean(toward>.10)),'fraction_gt_015':float(np.mean(toward>.15)),
                         'fraction_gt_020':float(np.mean(toward>.20))},
        'physical_wz':{'mean':float(wz.mean()),'std':float(wz.std()),**percentile(wz,[5,50,95])},
        'yaw_sign_agreement_fraction':float(np.mean(yaw_same>=0))}}
    cov=list(csv.DictReader(open(ROOT/'exploration_audit'/'V8_EXPLORATION_COVERAGE.csv')))
    fixed=[r for r in cov if r['scope']=='fixed_reset' and r['checkpoint']=='u0'][0]
    action_summary['fixed_front']={'physical_vx_mean':float(fixed['physical_mean_vx']),'physical_vx_std':float(fixed['physical_std_vx']),
        'fraction_gt_0':float(fixed['p_physical_vx_gt_0.00']),'fraction_gt_005':float(fixed['p_physical_vx_gt_0.05']),
        'fraction_gt_010':float(fixed['p_physical_vx_gt_0.10']),'fraction_gt_015':float(fixed['p_physical_vx_gt_0.15']),'fraction_gt_020':float(fixed['p_physical_vx_gt_0.20'])}
    json.dump(action_summary,(OUT/'ACTION_COVERAGE_SUMMARY.json').open('w'),indent=2)
    # Requested names are generated from the archived no-physics tables.
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(7,4)); plt.hist(toward,bins=60,color='darkorange'); plt.axvline(0,color='k'); plt.xlabel('toward-object velocity component (m/s)'); plt.ylabel('count'); plt.tight_layout(); plt.savefig(OUT/'PAPER_DISTRIBUTION_ACTION_COVERAGE.png',dpi=150); plt.close()
        vals=np.array([float(fixed['physical_mean_vx']),float(fixed['physical_std_vx']),float(fixed['p_physical_vx_gt_0.00']),float(fixed['p_physical_vx_gt_0.05']),float(fixed['p_physical_vx_gt_0.10']),float(fixed['p_physical_vx_gt_0.15']),float(fixed['p_physical_vx_gt_0.20'])])
        plt.figure(figsize=(7,4)); plt.bar(['mean','std','P>0','P>.05','P>.10','P>.15','P>.20'],vals); plt.ylabel('value'); plt.tight_layout(); plt.savefig(OUT/'FIXED_ACTION_COVERAGE.png',dpi=150); plt.close()
    except Exception: pass
    # Exact keys occur only in the downloaded config/spec; no executable
    # implementation was found in local source/history.
    align={'keys':['align_robot_goal_close_obj_dist','align_robot_goal_misaligned_angle','align_robot_goal_sigma2'],
           'config_locations':['/root/autodl-tmp/robotics/runs/s2x_vofa_official_teacher_fidelity_lock_20260823/teacher_policy/config.yaml'],
           'implementation_source_found':False,'OFFICIAL_ALIGNMENT_EXTRA_SEMANTICS':'UNRESOLVED'}
    json.dump(align,(OUT/'OFFICIAL_ALIGNMENT_KEYS_AUDIT.json').open('w'),indent=2)
    oracle_phases = cases['oracle_forward']['phases']
    alignment_pre_contact = oracle_phases.get('PRE_CONTACT', {}).get('reward_alignment_mean')
    alignment_push_pre_goal = oracle_phases.get('PUSH_PRE_GOAL', {}).get('reward_alignment_mean')
    alignment_post = oracle_phases.get('POST_GOAL_OVERSHOOT', {}).get('reward_alignment_mean')
    alignment_drop_cause = ('GOAL_OVERSHOOT_EXPECTED'
                            if alignment_push_pre_goal is not None and alignment_post is not None
                            and alignment_post < 0.25 * alignment_push_pre_goal
                            else 'NOT_ESTABLISHED')
    result={'LOW_LEVEL_FULL_TASK_PUSH_CAPABILITY':'PASS','CONSTANT_FORWARD_10S_GOAL_RETURN_ORDERING':'FAIL',
      'T_FIRST_CONTACT':cases['oracle_forward']['T_FIRST_CONTACT'],'T_GOAL_ENTER':cases['oracle_forward']['T_GOAL_ENTER'],
      'T_MIN_GOAL_DIST':cases['oracle_forward']['T_MIN_GOAL_DIST'],'T_GOAL_CROSS':cases['oracle_forward']['T_GOAL_CROSS'],'T_GOAL_EXIT':cases['oracle_forward']['T_GOAL_EXIT'],
      'H_PRE_GOAL_S':H,'PRE_GOAL_REWARD_CAUSALITY':'PASS' if returns[0]['discounted_return']>returns[1]['discounted_return'] and returns[0]['discounted_return']>returns[2]['discounted_return'] else 'FAIL',
      'ALIGNMENT_PRE_CONTACT':alignment_pre_contact,'ALIGNMENT_PUSH_PRE_GOAL':alignment_push_pre_goal,
      'ALIGNMENT_POST_OVERSHOOT':alignment_post,'ALIGNMENT_DROP_CAUSE':alignment_drop_cause,
      'OFFICIAL_ALIGNMENT_EXTRA_SEMANTICS':'UNRESOLVED','VOFA_STATE_DIVERSITY_RESTORES_USEFUL_EXPLORATION':'NO',
      'FIXED_FRONT_PUSH_SIGNAL_PERCENTILE':sat['fixed_front_distance_percentile'],'READY_FOR_V9':'NO',
      'artifacts':str(OUT)}
    json.dump(result,(OUT/'S2X_V8_REWARD_PHASE_AND_DISTRIBUTION_GATE.json').open('w'),indent=2)
    md=f'''# S2X V8 reward phase/distribution gate\n\n- LOW_LEVEL_FULL_TASK_PUSH_CAPABILITY: **PASS** (archived oracle physically moved the box 1.659 m).\n- PRE_GOAL_REWARD_CAUSALITY: **{result["PRE_GOAL_REWARD_CAUSALITY"]}**. Equal horizon H={H:.2f}s still gives oracle return {returns[0]["discounted_return"]:.6f}, ZERO {returns[1]["discounted_return"]:.6f}, U0 {returns[2]["discounted_return"]:.6f}.\n- OFFICIAL_ALIGNMENT_EXTRA_SEMANTICS: **UNRESOLVED** (keys found only in config/spec, no executable implementation).\n- VOFA_STATE_DIVERSITY_RESTORES_USEFUL_EXPLORATION: **NO** (archived no-physics coverage audit).\n- READY_FOR_V9: **NO**.\n\nThe fixed-front push reward is saturated: d=1.2 m gives weighted Rpush={fixed_weighted:.6f}, leaving only {2.5-fixed_weighted:.6f} to the goal maximum; it is at the {sat["fixed_front_distance_percentile"]:.2f}th percentile of the sampled paper box-goal distances.\n'''
    (OUT/'S2X_V8_REWARD_PHASE_AND_DISTRIBUTION_GATE.md').write_text(md)
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
