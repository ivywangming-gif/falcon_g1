#!/usr/bin/env python3
"""Create explicitly bounded, zero-learning local posture candidates for S1D0."""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path("/root/autodl-tmp/robotics/runs/s1d0_posture_candidates_20260813_1212")
Q1 = [
    -0.36262167337031825, -0.09414282785708972, 0.8408974512105964,
    1.3104146928911962, -0.8276436459546008, 0.06921243143546614,
    0.4971968005586519, -0.3573544669058994, 0.09615907106479667,
    -0.7786523310965408, 1.311250772887135, 0.7576546484672108,
    0.101020801465707, -0.49264406016454615,
]

VARIANTS = {
    "Q1_baseline": {},
    "left_wrist_pitch_plus_0p10": {5: 0.10},
    "left_wrist_pitch_minus_0p10": {5: -0.10},
    "both_wrist_pitch_plus_0p10": {5: 0.10, 12: 0.10},
    "both_elbow_minus_0p10": {3: -0.10, 10: -0.10},
}

OUT.mkdir(parents=True, exist_ok=True)
for name, delta in VARIANTS.items():
    q = list(Q1)
    for index, offset in delta.items():
        q[index] += offset
    (OUT / f"{name}.json").write_text(json.dumps({
        "candidate_id": name,
        "source": "S1D0 local upper posture perturbation from verified Q1",
        "zero_learning": True,
        "modified_indices": {str(k): v for k, v in delta.items()},
        "q_14d": q,
    }, indent=2) + "\n")
print(str(OUT))
