#!/usr/bin/env python3
"""Finish S1X's bounded static contact-mode comparison from captured S0.

This deliberately contains no Isaac imports.  The official-lower S0 snapshot
is captured by ``push_falcon_s1x_static.py`` in a separate process; keeping
Pinocchio/SciPy and Kit out of the same process avoids a native-extension
lifecycle interaction and does not change the evaluated robot state.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
for path in (REPO / "src", REPO / "scripts", FALCON):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from push_falcon_s1w_attach import context_from_frozen_geometry
from push_falcon_s1x_static import clean, dump, rank, render, solve


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.run_root.resolve()
    s0_path = root / "s1x_attach_lower_s0.json"
    if not s0_path.exists():
        raise RuntimeError("S1X_STATIC_S0_MISSING")
    manifest_path = root / "m2_adapter" / "s1x_m2_adapter_manifest.json"
    if not manifest_path.exists():
        raise RuntimeError("S1X_M2_ADAPTER_MANIFEST_MISSING")
    snapshot = json.loads(s0_path.read_text())
    m2 = json.loads(manifest_path.read_text())
    context = context_from_frozen_geometry()

    from scipy.stats import qmc

    bounds = np.asarray(((.285, .345), (.62, .75), (.28, .52)), dtype=np.float64)
    all_rows: list[dict] = []
    selected: list[dict] = []
    for mode, seed in (("M0", 101), ("M1", 102), ("M2", 103)):
        global_points = qmc.Sobol(3, scramble=True, seed=seed).random_base2(5)[:24]
        rows = [solve(context, snapshot, mode, m2, bounds[:, 0] + point * (bounds[:, 1] - bounds[:, 0])) for point in global_points]
        for row in sorted(rows, key=rank)[:6]:
            rows.append(
                solve(
                    context, snapshot, mode, m2, np.asarray(list(row["eta"].values())),
                    start=np.asarray(row["q_upper_14d"]), nfev=600,
                )
            )
        rows = sorted(rows, key=rank)
        pool = [row for row in rows if row["hard_pass"]] or rows
        keep = []
        for row in pool:
            eta = np.asarray(list(row["eta"].values()), dtype=np.float64)
            if all(np.max(np.abs(eta - np.asarray(list(other["eta"].values()), dtype=np.float64))) > 1.e-4 for other in keep):
                keep.append(row)
            if len(keep) == 2:
                break
        if len(keep) < 2:
            keep = pool[:2]
        for index, row in enumerate(keep):
            row["candidate_id"] = f"{mode}_{chr(65 + index)}"
            np.savez_compressed(
                root / f"{row['candidate_id']}_reference.npz",
                q_upper_14d=np.asarray(row["q_upper_14d"]),
                q_lower_15d=np.asarray(row["q_lower_15d"]),
                eta=np.asarray(list(row["eta"].values())),
            )
            selected.append(row)
        all_rows.extend(rows)

    image = render(root, context, selected)
    payload = {
        "status": "PASS",
        "S1X_STATIC": {
            "samples_per_mode": 24,
            "local_refine_top": 6,
            "contact_gap_m": .020,
            "s0": "official stable zero-command lower",
            "process_contract": "Kit captured S0; this no-Kit process ran bounded upper-only geometry",
        },
        "m2_adapter": m2,
        "selected": selected,
        "all_candidates": all_rows,
        "image": image,
    }
    dump(root / "s1x_static_candidates.json", payload)
    print("S1X_STATIC=PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
