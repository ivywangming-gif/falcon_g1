#!/usr/bin/env python3
"""Write the terminal S1W blocked-gate report without starting PPO."""
from __future__ import annotations
import argparse, json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run-root',type=Path,required=True); a=p.parse_args(); root=a.run_root.resolve()
    q=json.loads((root/'s1w_attach_qualification.json').read_text())
    runtime=q['runtime']; rows=[]
    for name,value in runtime.items():
        first=value['rows'][0]; last=value['rows'][-1]
        rows.append((name,value['status'],value['max_foot_slip_m'],max(first['palm_normal_error_left_deg'],first['palm_normal_error_right_deg']),first['wrist_forearm_clearance_m'],value['reasons'],last['illegal_force_N']))
    lines=['# S1W — Separate Attach and Push Equilibria','',f'`S1W_RESULT={q["status"]}`', '`S1W_TRAINING_STARTED=NO`','', '## Gate result','', 'The direct-PD diagnostic is valid: official static stand slipped only 0.009 mm in 0.5 s, while a frozen walking phase slipped 120.4 mm. This confirms the S1V direct-PD push-pose gate is not applicable to dynamic gait.','', 'S1W then used the authorized procedure: a real official lower actor, zero locomotion command, fixed upper attach reference, real 5 kg box at 20 mm precontact, and a one-second precontact replay. The original 48 upper-only samples plus exactly one 32-sample upper-only local fallback produced no `TRAINABLE_PASS`.','', '## Runtime evidence','', '| candidate | status | max foot slip | first-frame max palm error | first-frame wrist clearance | last illegal force | reasons |','|---|---:|---:|---:|---:|---:|---|']
    for name,status,slip,palm,wrist,reasons,illegal in rows:
        lines.append(f'| {name} | {status} | {slip*1000:.1f} mm | {palm:.1f}° | {wrist*1000:.1f} mm | {illegal:.2f} N | {"; ".join(reasons) or "—"} |')
    lines += ['', '## Interpretation','', 'Static geometry was not the blocker: A1–A4 were true-palmar and hard-safe at `ATTACH_LOWER_S0`. In the physical replay, however, the official lower response to the fixed A reference changed the lower-body/root configuration before any hand-box force: first-frame palm errors became roughly 30–43° and wrist clearance collapsed. The later illegal/contact events follow this precontact compatibility loss. This is not a contact-supported pushing failure and it is not evidence that a PPO objective should be trained.', '', 'Per S1W §8, the one permitted upper-only local fallback is exhausted. No whole-body atlas, physics change, reward change, or PPO was run.', '', '## Artifacts','', '- `s1w_gate_calibration.json`', '- `s1w_attach_lower_s0.json`', '- `S1W_ATTACH_6WAY.png`', '- `s1w_attach_candidates.csv`', '- `s1w_attach_qualification.json`', '- `A*/F*_attach_runtime_main.mp4` and `*_side.mp4`', '']
    (root/'s1w_report.md').write_text('\n'.join(lines))
    (root/'s1w_final_status.json').write_text(json.dumps({'S1W_STATUS':'S1W_ATTACH_REFERENCE_BLOCKED','S1W_RESULT':'S1W_ATTACH_REFERENCE_BLOCKED','S1W_TRAINING_STARTED':False,'reason':'0_TRAINABLE_PASS_AFTER_AUTHORIZED_UPPER_ONLY_FALLBACK','ppo_updates':0,'next_permitted_action':'investigate_official-lower/ref_upper coupling before any new posture search or PPO'},indent=2)+'\n')
    print('S1W_RESULT=S1W_ATTACH_REFERENCE_BLOCKED')
if __name__=='__main__': main()
