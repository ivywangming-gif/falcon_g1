"""Read-only whole-body contact and settled endpoint cross-check."""
from collections import defaultdict
import gzip
import json
from math import degrees
from pathlib import Path

base = Path(__file__).resolve().parent/'evidence/nominal'
result = json.loads((base/'CONTINUOUS_FIG3_RESULT.json').read_bytes())
events = []
active = {}
release = result['q1_q2_release_stage_events']
start, end = [e['time_s'] for e in release if e['case']=='REAR_TO_RIGHT' and
              e['stage_before'] != e['stage_after'] and 'ALIGN_ROUTE' in (e['stage_before'],e['stage_after'])]
violations = []
with gzip.open(base/'contacts_200hz.jsonl.gz') as stream:
    for i, line in enumerate(stream):
        row = json.loads(line)
        forces = defaultdict(float)
        for c in row['contacts']:
            if c['other_body'] != 'world' and c['normal_force_N'] > 0:
                forces[c['other_body']] += c['normal_force_N']
        if start < row['time_s'] <= end and sum(forces.values()) > 1:
            violations.append(dict(step_end_s=row['time_s'], forces_N=dict(forces)))
        for body, force in forces.items():
            key = body, row['stage']
            if key not in active or active[key]['last_step'] != i:
                active[key] = dict(body=body, stage=row['stage'], start_s=row['time_s']-.005,
                                   peak_N=0, impulse_Ns=0, samples=0)
                events.append(active[key])
            event = active[key]
            event.update(last_step=i+1, end_s=row['time_s'], peak_N=max(force,event['peak_N']),
                         impulse_Ns=event['impulse_Ns']+force*.005, samples=event['samples']+1)
segments = result['push_segments']
routes = result['q1_q2_route_records']
passed = len(segments)==3 and all(abs(s['progress_m']-s['target_m']) <= .18 and
    abs(s['final_cross_track_m']) <= .15 and degrees(s['final_abs_yaw_error_rad']) <= 15
    and s['stop_settled'] for s in segments)
print(json.dumps(dict(unified_task='FAIL_Q1_ALIGN_ROUTE_CONTACT' if violations else 'REVIEW_OTHER_PHASES',
    q1_align_violations=violations, shared_endpoint_pass=passed, route_pass=len(routes)==2 and
    all(r['route_pose_gate_pass'] for r in routes), events=events), indent=2))
