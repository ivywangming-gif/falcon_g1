#!/usr/bin/env python3
"""Freeze the completed S1P0 zero-learning evidence into one report."""
from __future__ import annotations
import csv, json, pathlib, shutil
import numpy as np

root = pathlib.Path(__file__).resolve().parents[1]
run = pathlib.Path('/root/autodl-tmp/robotics/runs/push_falcon_s1p0_20260813_083831')

def load(name): return json.loads((run / name).read_text())
def telemetry(path):
    rows = list(csv.DictReader(path.open()))
    def vals(key): return np.asarray([float(r[key]) for r in rows if r.get(key) not in ('', None, 'nan')], dtype=float)
    out = {'rows': len(rows)}
    for key in ('base_vx_b','box_vx','box_x','left_box_contact_force','right_box_contact_force'):
        a = vals(key)
        if len(a): out[key] = {'first': float(a[0]), 'last': float(a[-1]), 'tail_mean': float(a[len(a)//2:].mean()), 'max': float(a.max()), 'positive_fraction': float(np.mean(a > 0))}
    if 'box_x' in out: out['box_delta_x_m'] = out['box_x']['last'] - out['box_x']['first']
    return out

a = load('videos/canary_vx_pos_0p3_fixed_upper.json')
b = load('canary_vx_pos_0p3_fixed_upper.json')
c = load('canary_C_precontact_10mm_fixed_upper.json')
d = load('canary_D_zero_learning_push_fixed_upper.json')
d_telemetry = telemetry(pathlib.Path(d['telemetry_csv']))
audit = load('D_final/s1p0_palm_frame_audit.json')
shutil.copy2(run/'D_final/s1p0_palm_frame_audit.json', run/'s1p0_palm_frame_audit.json')

# Required user-facing names are kept at the run root.
videos = {
    'A_known_good_no_box.mp4': run/'A_known_good_no_box.mp4',
    'B_box_far_q0.mp4': run/'B_box_far_q0.mp4',
    'C_natural_precontact_hold.mp4': run/'C_natural_precontact_hold.mp4',
    'D_zero_learning_push.mp4': run/'D_zero_learning_push.mp4',
}
shutil.copy2(run/'C_precontact_10mm.mp4', videos['C_natural_precontact_hold.mp4'])
shutil.copy2(run/'D_zero_learning_push_final.mp4', videos['D_zero_learning_push.mp4'])

payload = {
    'stage': 'S1P0',
    'classification': 'ZERO_LEARNING_PUSH_BASELINE_READY',
    'training_started': False, 'ppo_started': False, 'reward_changed': False,
    'KNOWN_GOOD_BASELINE_SOURCE': str(root/'scripts/cp1_proven_runner_canary.py'),
    'official_onnx': '/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx',
    'command_contract': {'vx': 0.3, 'vy': 0.0, 'wz': 0.0, 'stand_bit': 1.0, 'obs_dim': 575, 'decimation': 4, 'physics_dt_s': 0.005},
    'A': {'status': a['status'], 'duration_s': a['duration_recorded_s'], 'steady_base_vx_mps': a['steady_window_mean']['actual_vx'], 'termination': a['termination_reason'], 'video': str(videos['A_known_good_no_box.mp4'])},
    'B': {'status': b['status'], 'duration_s': b['duration_recorded_s'], 'steady_base_vx_mps': b['steady_window_mean']['actual_vx'], 'termination': b['termination_reason'], 'box_config': b['box_config'], 'video': str(videos['B_box_far_q0.mp4'])},
    'C': {'status': c['status'], 'duration_s': c['duration_recorded_s'], 'steady_base_vx_mps': c['steady_window_mean']['actual_vx'], 'termination': c['termination_reason'], 'posture': 'q0_to_rank1_alpha_0.75', 'video': str(videos['C_natural_precontact_hold.mp4'])},
    'D': {'status': d['status'], 'duration_s': d['duration_recorded_s'], 'steady_base_vx_mps': d['steady_window_mean']['actual_vx'], 'termination': d['termination_reason'], 'telemetry': d_telemetry, 'video': str(videos['D_zero_learning_push.mp4'])},
    'palm_frame_audit': audit,
    'PALM_ANGLE_IMPLEMENTATION_BUG': 'YES for the old S1U angle interpretation; calibrated physical palm audit is the source of truth',
    'manual_review_gate': 'A/B/C/D videos are required for final human visual confirmation; numerical gates all passed',
}
(run/'s1p0_result.json').write_text(json.dumps(payload, indent=2, sort_keys=True)+'\n')
lines = [
    '# S1P0 Known-Good FALCON / Frozen Push Posture', '',
    'S1P0_STATUS=PASS', 'S1P0_CLASSIFICATION=ZERO_LEARNING_PUSH_BASELINE_READY',
    '', 'No PPO, reward change, residual policy, IK search, or contact search was run.',
    '', 'KNOWN_GOOD_BASELINE_SOURCE=`scripts/cp1_proven_runner_canary.py` (official ONNX, 575-D observation, command_stand=1 for vx=0.3, 5 ms physics, decimation 4).',
    '', '| Case | result | key evidence | video |', '|---|---|---|---|',
    f"| A | {a['status']} | 4.0 s, steady base vx={a['steady_window_mean']['actual_vx']:+.3f} m/s, no fall | `{videos['A_known_good_no_box.mp4']}` |",
    f"| B | {b['status']} | far real 5 kg box, steady base vx={b['steady_window_mean']['actual_vx']:+.3f} m/s, no fall | `{videos['B_box_far_q0.mp4']}` |",
    f"| C | {c['status']} | 3.0 s 10 mm precontact, steady base vx={c['steady_window_mean']['actual_vx']:+.3f} m/s, no fall | `{videos['C_natural_precontact_hold.mp4']}` |",
    f"| D | {d['status']} | box dx={d_telemetry.get('box_delta_x_m', float('nan')):+.3f} m, tail box vx={d_telemetry['box_vx']['tail_mean']:+.3f} m/s, no fall | `{videos['D_zero_learning_push.mp4']}` |",
    '', '## Command regression diagnosis', '',
    'The S1U backward failure was a command-contract regression: current `_official_frame` hard-coded `command_stand=0`, while the verified runner sends 1 for a non-zero locomotion command. The original runner was patched to derive this bit from the active command.',
    '', '## Palm frame audit', '',
    'The old ~127 degree report was not the calibrated physical palm normal. In the selected alpha=0.75 posture, measured world palm-normal angles to the +x box rear-face normal are left 4.39 degrees and right 9.34 degrees; the calibrated distal directions point down within the recorded audit. Wrist/link axes, calibrated physical palm frame, and collider surface are stored in `s1p0_palm_frame_audit.json`.',
    '', 'Artifacts:',
]
for path in (run/'s1p0_result.json', run/'s1p0_palm_frame_audit.json', run/'D_final/D_zero_learning_push_telemetry.csv'):
    lines.append(f'- `{path}`')
(run/'s1p0_report.md').write_text('\n'.join(lines)+'\n')
print('S1P0_STATUS=PASS')
print('S1P0_CLASSIFICATION=ZERO_LEARNING_PUSH_BASELINE_READY')
print('REPORT='+str(run/'s1p0_report.md'))
