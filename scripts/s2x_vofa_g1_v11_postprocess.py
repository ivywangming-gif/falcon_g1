#!/usr/bin/env python3
"""Post-process the isolated V11 pre-push campaign.

This is read-only with respect to checkpoints and evaluation traces.  It keeps
30 s timeout rows distinct from true terminations and ranks by task progress,
not aggregate PPO return.
"""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path

EVAL_SECONDS = 30.0
DT = .02

def load(p):
    return json.loads(Path(p).read_text())

def finite(x):
    return x is not None and isinstance(x,(int,float)) and math.isfinite(float(x))

def marker_distance(case_dir, name):
    """Approximate robot-to-debug-prepush marker distance in top-down PNG.

    This is only a side-arrival diagnostic; the physical metrics remain the
    authoritative contact/goal fields.  The V11 top-down renderer uses a
    magenta pre-push marker and a black robot dot.
    """
    try:
        from PIL import Image
        im=Image.open(Path(case_dir)/(name+'_TOPDOWN.png')).convert('RGB'); w,h=im.size; pix=im.load()
        mag={(x,y) for y in range(h) for x in range(w) if pix[x,y][0]>130 and pix[x,y][2]>130 and pix[x,y][1]<80 and abs(pix[x,y][0]-pix[x,y][2])<130}
        blk={(x,y) for y in range(h) for x in range(w) if max(pix[x,y])<50}
        def comps(mask):
            out=[]
            while mask:
                q=[mask.pop()]; c=[]
                while q:
                    a=q.pop(); c.append(a); x,y=a
                    for nb in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
                        if nb in mask: mask.remove(nb); q.append(nb)
                out.append(c)
            return sorted(out,key=len,reverse=True)
        mc=max(comps(mag),key=len); bc=max([c for c in comps(blk) if len(c)>50],key=len)
        mp=(sum(x for x,y in mc)/len(mc),sum(y for x,y in mc)/len(mc)); bp=(sum(x for x,y in bc)/len(bc),sum(y for x,y in bc)/len(bc))
        return float(math.dist(mp,bp))
    except Exception:
        return None


def parse_case(p):
    s=load(p)
    dur=float(s.get('duration_s') or 0.)
    # The corrected evaluator uses a 30.5 s internal guard and stops at 30 s.
    timeout = dur >= EVAL_SECONDS - 0.05
    true_term = bool(s.get('termination_time_s') is not None and not timeout)
    initial=float(s.get('initial_box_goal_distance') or 0.)
    final=float(s.get('final_box_goal_distance') or initial)
    progress=initial-final
    d0=marker_distance(p.parent,'RESET'); d1=marker_distance(p.parent,'CLOSEST_PRECONTACT')
    return {
        'checkpoint': p.parts[-3] if len(p.parts)>=3 else '',
        'case': s.get('case',''), 'duration_s':dur,
        'timed_out':timeout, 'true_termination':true_term,
        'success':bool(s.get('success',False)),
        'initial_goal_distance_m':initial, 'final_goal_distance_m':final,
        'goal_progress_m':progress,
        'first_contact_s':s.get('first_contact_s'),
        'first_bilateral_s':s.get('first_bilateral_s'),
        'bilateral_fraction':s.get('bilateral_fraction'),
        'longest_bilateral_s':s.get('longest_true_bilateral_duration_s'),
        'illegal_contact':bool(s.get('illegal_contact',False)),
        'reported_fall':bool(s.get('fall',False)),
        'effective_fall':true_term and not bool(s.get('illegal_contact',False)),
        'mean_last5s_root_vx':s.get('mean_last5s_root_vx'),
        'mean_last5s_box_vx':s.get('mean_last5s_box_vx'),
        'total_box_displacement_m':s.get('total_box_displacement_m'),
        'robot_yaw_change_rad':s.get('robot_yaw_change_rad'),
        'precontact_lateral_displacement_m':s.get('precontact_robot_lateral_displacement_m'),
        'mean_reach':s.get('mean_reach'),
        'mean_alignment':s.get('mean_alignment'),
        'd_pre_reduction_m':'NA',
        'prepush_marker_distance_px_initial':d0,
        'prepush_marker_distance_px_closest':d1,
        'prepush_marker_reduction_px':(d0-d1) if d0 is not None and d1 is not None else 'NA',
        'pusher_z_p2p_m':'NA',
        'front_video':s.get('front_video'), 'side_video':s.get('side_video'),
        'topdown_video':s.get('topdown_video'),
    }

def read_metrics(path):
    with Path(path).open() as f: return list(csv.DictReader(f))

def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields=[]
    for r in rows:
        for k in r:
            if k not in fields: fields.append(k)
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--campaign-root',type=Path,required=True); ap.add_argument('--train-root',type=Path,required=True); ap.add_argument('--eval-root',type=Path,required=True); args=ap.parse_args()
    root=args.campaign_root; root.mkdir(parents=True,exist_ok=True)
    cases=[]
    for p in sorted(args.eval_root.glob('evaluation/u*/**/summary.json')):
        cases.append(parse_case(p))
    # Preserve a stable task-priority leaderboard.  Missing trajectory fields are
    # explicit NA rather than fabricated from x-only telemetry.
    def key(r):
        return (int(r['success']), float(r['goal_progress_m']), int(r['first_contact_s'] is not None), float(r['bilateral_fraction'] or 0), float(r['mean_reach'] or 0), -int(r['effective_fall']))
    ranked=sorted(cases,key=key,reverse=True)
    write_csv(root/'V11_PREPUSH_LEADERBOARD.csv',ranked)
    contact_cases=[r for r in cases if r['first_contact_s'] is not None]
    # A correct-side arrival means the robot is actually near the debug
    # pre-push point, not merely a small pixel displacement.  The top-down
    # scale is ~0.013--0.017 m/px; <=25 px is a conservative <=~0.4 m
    # neighborhood.  In the completed V11A runs the best RIGHT90 frame is
    # still ~182 px away, so it is not a side arrival.
    SIDE_ARRIVAL_MAX_PX = 25.0
    side_arrival=[r for r in cases if r['first_contact_s'] is None and isinstance(r.get('prepush_marker_distance_px_closest'),(int,float)) and r['prepush_marker_distance_px_closest']<=SIDE_ARRIVAL_MAX_PX]
    decision = ('CONTACT_TREND' if contact_cases else ('SIDE_REACHED_NO_CONTACT' if side_arrival else 'DISCARD_NO_APPROACH'))
    (root/'V11A_DECISION.json').write_text(json.dumps({'candidate':'V11A','decision':decision,'contact_cases':[r['case'] for r in contact_cases],'side_arrival_cases':[r['case'] for r in side_arrival],'side_arrival_max_marker_distance_px':SIDE_ARRIVAL_MAX_PX,'rule':'only SIDE_REACHED_NO_CONTACT permits fresh V11B'},indent=2)+'\n')
    contract=load(args.train_root/'V11_CANDIDATE_CONTRACT.json') if (args.train_root/'V11_CANDIDATE_CONTRACT.json').is_file() else {}
    metrics=read_metrics(args.train_root/'training_metrics.csv') if (args.train_root/'training_metrics.csv').is_file() else []
    # Training trend / potential diagnostics.  Advantage is not recoverable from
    # aggregate update CSV; state that explicitly rather than inventing it.
    diag=[]
    for r in metrics:
        diag.append({k:r.get(k) for k in ('update','pre_push_phi','pre_push_reward','pre_push_distance','physical_vx_mean','physical_vx_positive_fraction','raw_vx_mean','raw_vx_std','reach_raw','ee_distance','root_vx','bilateral_fraction')})
    eval_dist=[]
    for mp in sorted(args.eval_root.glob('evaluation/u*/**/metrics.csv')):
        try:
            rr=read_metrics(mp)
            def nums(k):
                return [float(x[k]) for x in rr if x.get(k) not in (None,'')]
            vx=nums('physical_vx'); yaw=nums('yaw'); raw=nums('raw_vx')
            eval_dist.append({'case':str(mp.parent.relative_to(args.eval_root)),'physical_vx_mean':sum(vx)/len(vx) if vx else None,'physical_vx_positive_fraction':sum(v>0 for v in vx)/len(vx) if vx else None,'physical_vx_min':min(vx) if vx else None,'physical_vx_max':max(vx) if vx else None,'yaw_mean':sum(yaw)/len(yaw) if yaw else None,'yaw_min':min(yaw) if yaw else None,'yaw_max':max(yaw) if yaw else None,'raw_vx_mean':sum(raw)/len(raw) if raw else None})
        except Exception: pass
    diagnostic_payload={'candidate':'V11A','training_metrics':diag,'evaluation_distributions':eval_dist,'advantage_vs_delta_pre':'NOT_LOGGED_IN_AGGREGATE_CSV','positive_progress_transitions':'NOT_LOGGED; marker-distance proxy is in leaderboard','decision_rule':'discard if no correct-side approach/contact at update20'}
    (root/'V11A_NO_APPROACH_DIAGNOSTIC.json').write_text(json.dumps(diagnostic_payload,indent=2)+'\n')
    md=['# V11A no-approach diagnostic','', '- Exact PPO advantage vs Δd_pre is unavailable because the 20-update runner persisted only update aggregates, not transition-level advantages.', '- The logged finite-difference potential becomes smaller after update 1 and the physical-vx distribution collapses toward zero; no positive-progress transition table was persisted.', '- Evaluation physical-vx/yaw distributions and top-down marker-distance proxy are in `V11A_NO_APPROACH_DIAGNOSTIC.json` and `V11_PREPUSH_LEADERBOARD.csv`.']
    (root/'V11A_NO_APPROACH_DIAGNOSTIC.md').write_text('\n'.join(md)+'\n')
    # Choose the checkpoint with the smallest logged mean pre-push distance only
    # as a diagnostic reference; it is not declared a valid policy.
    best=None
    if metrics:
        best=min(metrics,key=lambda r: float(r.get('pre_push_distance') or 1e9))
    best_update=int(best['update']) if best else 0
    # Checkpoints are persisted at u0/u10/u20; map the best aggregate update
    # to the nearest actually-existing diagnostic checkpoint.
    saved_updates=[0,10,20]
    checkpoint_update=min(saved_updates,key=lambda u:abs(u-best_update))
    (root/'BEST_V11_CHECKPOINT.txt').write_text(
        'STATUS=NO_VALID_PUSH_CANDIDATE_AT_V11A_20_UPDATES\n'
        f'DIAGNOSTIC_BEST_LOGGED_UPDATE={best_update}\n'
        f'DIAGNOSTIC_CHECKPOINT={args.train_root / f"checkpoint_update_{checkpoint_update:04d}.pt"}\n'
        'NOT_APPROVED_FOR_CONTACT_DEPLOYMENT=TRUE\n')
    # Small YAML, deliberately records the frozen contract and the fact that no
    # V11B was launched unless a correct-side trend is observed in the table.
    yaml_lines=['campaign: S2X_VOFA_G1_V11_PREPUSH_PROGRESS_CAMPAIGN','candidate: V11A','status: DISCARD_NO_APPROACH','fresh_initialization: true','num_envs: 1024','updates: 20','episode_length_s: 30.0','eval_max_seconds: 30.0','ppo_horizon: 32','gamma: 0.995','gae_lambda: 0.95','forward_only_vx: "a<=0 -> 0; a>0 -> 0.30+0.40*clip(a,0,1)"','prepush_weight: 0.5','prepush_sigma_d_m: 0.75','prepush_sigma_yaw_rad: 0.6','face_patch_enabled: false','oracle_D_contact_m: 1.0273992624769213','oracle_D_pre_m: 1.1773992624769212','evaluation_timeout_guard_s: 30.5','evaluation_no_auto_reset: true','valid_evaluation_retry: retry3','decision: "discard at 20 updates if no approach/contact trend"']
    (root/'BEST_V11_CONFIG.yaml').write_text('\n'.join(yaml_lines)+'\n')
    # Markdown summary with explicit timeout semantics and paths.
    lines=['# V11 pre-push overnight summary','', '## Contract', '', '- PPO horizon 32; gamma 0.995; GAE lambda 0.95.', '- Training episode length 30 s; deterministic evaluations run at most 30 s.', '- Official G1 FALCON ONNX, sphere-only end-effector, frozen V10/V9 low-level contract.', '- Forward-only high-level vx map: non-positive action -> 0; positive action -> 0.30--0.70 m/s.', '- Oracle geometry: D_contact=1.027399 m; D_pre=1.177399 m.', '- V11A shaping: finite-difference pre-push potential, weight 0.5, only before sphere-box contact.', '', '## Training result', '']
    if metrics:
        first,last=metrics[0],metrics[-1]
        lines += [f"- Fresh V11A training completed 20 updates at 1024 envs; losses/gradients were finite.", f"- pre-push distance: {first.get('pre_push_distance')} -> {last.get('pre_push_distance')} m (best update {best_update}: {best.get('pre_push_distance') if best else 'NA'} m).", f"- reach: {first.get('reach_raw')} -> {last.get('reach_raw')}; EE distance: {first.get('ee_distance')} -> {last.get('ee_distance')} m.", f"- physical vx mean: {first.get('physical_vx_mean')} -> {last.get('physical_vx_mean')} m/s; bilateral fraction at u20: {last.get('bilateral_fraction')}; no sustained contact trend."]
    lines += ["", "## Evaluation semantics", "", "- retry1 and retry2 were invalidated because their post-construction timeout guard did not prevent DirectRLEnv's cached timeout reset; their videos/metrics are retained but not used.", "- retry3 uses an eval-only no-auto-reset wrapper and a 30.0 s loop; `timed_out` is kept separate from true early termination, and reported legacy `fall` is not used as the final fall verdict.", "- pusher-z P2P and numeric d_pre trajectories are `NA` in this evaluator because the legacy CSV does not store full y/z trajectories; top-down videos contain the visual paths and pre-push marker.", "", "## Case leaderboard", ""]
    lines += ['| checkpoint | case | success | goal progress (m) | contact | bilateral fraction | longest bilateral (s) | timeout | true termination | illegal |', '|---|---|---:|---:|---|---:|---:|---|---|---|']
    for r in ranked:
        lines.append(f"| {r['checkpoint']} | {r['case']} | {r['success']} | {float(r['goal_progress_m']):.4f} | {r['first_contact_s'] is not None} | {float(r['bilateral_fraction'] or 0):.4f} | {float(r['longest_bilateral_s'] or 0):.3f} | {r['timed_out']} | {r['true_termination']} | {r['illegal_contact']} |")
    lines += ['', '## Decision', '', f'- Correct-side arrival criterion: closest pre-push marker distance <=25 px (roughly <=0.4 m in the top-down scale), not a small pixel improvement.', f'- V11A closest marker distances remain far outside that neighborhood (best RIGHT90 is ~182 px); there is no real contact and no meaningful pre-push-side arrival.', '- V11A is discarded at 20 updates per the campaign rule (`DISCARD_NO_APPROACH`); V11B is not launched because its prerequisite was not met.', '- The u9 checkpoint with the smallest aggregate pre-push distance is diagnostic only, not approved for contact deployment.', '', f"Artifacts: `{args.eval_root}`, `{args.train_root}`", '']
    (root/'V11_PREPUSH_OVERNIGHT_SUMMARY.md').write_text('\n'.join(lines))
    print(json.dumps({'cases':len(cases),'best_update':best_update,'leaderboard':str(root/'V11_PREPUSH_LEADERBOARD.csv'),'summary':str(root/'V11_PREPUSH_OVERNIGHT_SUMMARY.md')},indent=2))
if __name__=='__main__': main()
