#!/usr/bin/env python3
"""Run one per-height full-wrist static solve in the CasADi environment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]

from cp2b_fixed_palm_height_body_posture_sweep import (  # noqa: E402
    atomic_json,
    load_static_components,
    solve_height,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    cp3, search, patches, solver, solver_indices, rank1_q, bent_q = load_static_components()
    result = solve_height(
        float(request["height"]),
        np.asarray(request["settle_root"], dtype=np.float64),
        np.asarray(request["settle_quat"], dtype=np.float64),
        patches,
        solver,
        solver_indices,
        rank1_q,
        bent_q,
        cp3,
        search,
        np.asarray(request["stable_official"], dtype=np.float64),
    )
    atomic_json(args.output, result)
    print(f"STATIC_IK_COMPLETE height={request['height']:.2f} pass_count={result['static_pass_count']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
