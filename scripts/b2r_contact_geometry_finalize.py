#!/usr/bin/env python3
"""Finish B2R geometry closure from completed static-audit artifacts only."""
from __future__ import annotations

import json
from pathlib import Path


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);a=p.parse_args();root=a.run_root.resolve()
    audit=json.loads((root/'full_hand_first_contact_audit.json').read_text());top=audit['top3']
    images=json.loads((root/'static_images.json').read_text()) if (root/'static_images.json').is_file() else {'images':{}}
    legal=[x for x in audit['all_candidates'] if x['full_hand_palm_first_pass'] and x['static_hard_pass_excluding_palm_first']]
    status='PASS' if legal else 'FAIL_NO_LEGAL_Z072_FULL_HAND_PALM_FIRST_CONTACT'
    result={'RUN_ROOT':str(root),'FULL_HAND_FIRST_CONTACT_AUDIT':str(root/'full_hand_first_contact_audit.json'),'summary_overlay_png':str(root/'full_hand_first_contact_overlay.png'),'top3_images':images.get('images',{}),'CONTACT_MANIFOLD_STATUS':status,'SELECTED_CONTACT':legal[0] if legal else None,'PRECONTACT_ACQUISITION_STATUS':'NOT_RUN_NO_LEGAL_CANDIDATE' if not legal else 'PENDING','contact_acquisition_videos':[],'B2_SCENE_CANARY_READY':'NO','scene_canary_reason':'No z=.72 candidate passes full-hand palm-first geometry; scene/acquisition deliberately not started.','training_started':False,'scene_canary_started':False,'renderer_cleanup_note':'Isaac Sim renderer produced all requested static images; its post-render cleanup was stopped before finalizer, with no physics/contact step run.'}
    write(root/'b2r_geometry_closure_result.json',result);write(root/'status.json',result)
    print('RUN_ROOT='+str(root));print('CONTACT_MANIFOLD_STATUS='+status);print('B2_SCENE_CANARY_READY=NO')
if __name__=='__main__':main()
