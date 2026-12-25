#!/usr/bin/env python3
"""S2H-Z3 body-relative dynamic sanity (no training, no real box)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
STATIC_ROOT = RUNS / "s2h_z_whole_body_push_template_20260822_044827"
for p in (REPO / "src", REPO / "scripts", FALCON):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from falcon_g1.verified_push_executor import PushReset, VerifiedPushExecutor, rotation_wxyz

DT = .020
BOX_DIMS = np.asarray((1.40, .70, .80), dtype=np.float64)


def clean(v):
    if isinstance(v, np.ndarray): return clean(v.tolist())
    if isinstance(v, np.generic): return clean(v.item())
    if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)): return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool): return int(v)
    return v if v is None or isinstance(v, (str, bool)) else str(v)


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp"); tmp.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n"); tmp.replace(path)


def patch_pose(ex, state, side):
    idx = ex._hand_indices[side]
    Rh = rotation_wxyz(np.asarray(state["body_quat_wxyz"][idx], dtype=np.float64))
    ph = np.asarray(state["body_pos_w"][idx], dtype=np.float64)
    f = ex.physical_frame[side]
    p = ph + Rh @ np.asarray(f["offset"], dtype=np.float64)
    R = Rh @ np.asarray(f["rotation"], dtype=np.float64)
    return p, R


def root_pose(state):
    p = np.asarray(state["root_pos_w"], dtype=np.float64)
    R = rotation_wxyz(np.asarray(state["root_quat_wxyz"], dtype=np.float64))
    return p, R


def rel_error(ex, state, refs):
    root_p, root_R = root_pose(state)
    pos, normals = [], []
    for side in ("left", "right"):
        p, R = patch_pose(ex, state, side)
        target_p = root_p + root_R @ refs[side]["p_rel"]
        target_n = root_R @ refs[side]["n_rel"]
        pos.append(float(np.linalg.norm(p - target_p)))
        normals.append(float(np.degrees(np.arccos(np.clip(np.dot(R[:, 0], target_n) / max(np.linalg.norm(R[:, 0]) * np.linalg.norm(target_n), 1e-12), -1., 1.)))))
    return pos, normals


def relative_clearance(ex, state, standoff=.38):
    root_p, root_R = root_pose(state)
    rear = root_p + root_R @ np.asarray((standoff, 0., 0.))
    best, offender = float("inf"), ""
    # Virtual box follows the pelvis, including yaw/roll/pitch, so this is a
    # body-relative sanity metric rather than a fixed world target.
    bR = root_R.T
    for i, name in enumerate(ex.robot.body_names):
        lname = str(name).lower()
        if not any(k in lname for k in ("wrist", "forearm", "elbow")):
            continue
        p = np.asarray(state["body_pos_w"][i], dtype=np.float64)
        pb = bR @ (p - rear)
        q = np.maximum(np.maximum(-pb, pb - np.asarray((1.40, .70, .80))), 0.)
        d = float(np.linalg.norm(q))
        inside = bool(np.all(pb >= 0.) and np.all(pb <= np.asarray((1.40, .70, .80))))
        if inside: d = -float(np.min(np.minimum(pb, np.asarray((1.40, .70, .80)) - pb)))
        if d < best: best, offender = d, str(name)
    return best, offender


def load_best_upper():
    compact = json.loads((STATIC_ROOT / "STATIC_BEST.json").read_text())
    sweep = json.loads((STATIC_ROOT / "static_template_sweep.json").read_text())
    cid = compact["candidate_id"]
    cands = [c for c in sweep["candidates"] if c["candidate_id"] == cid]
    if len(cands) != 1: raise RuntimeError("S2H_Z3_BEST_ARTIFACT_MISSING")
    return np.asarray(cands[0]["q_reduced"], dtype=np.float32)[3:17]


def run_case(ex, upper, *, label, duration=3.0, standoff=.38, measure_body_relative=False):
    state0 = ex.reset(PushReset(upper_q_14d=np.asarray(upper, dtype=np.float32), rear_face_x_m=4.0))
    refs = {}
    root_p0, root_R0 = root_pose(state0)
    for side in ("left", "right"):
        p, R = patch_pose(ex, state0, side)
        refs[side] = {"p_rel": root_R0.T @ (p - root_p0), "n_rel": root_R0.T @ R[:, 0]}
    rows = []
    steps = int(round(duration / DT))
    for _ in range(steps):
        state = ex.step((.3, 0., 0.), upper, base_height_command=.75, waist_dofs_command=(0., 0., 0.), stand_command=1.0)
        route = state["route"]
        p_err, n_err = rel_error(ex, state, refs)
        clearance, offender = relative_clearance(ex, state, standoff)
        rows.append({
            "time_s": float(state["time_s"]), "root_vx_mps": float(state["base_vx_b"]),
            "fall": bool(state["fall"]), "illegal_contact": bool(state["illegal_contact"]),
            "left_body_relative_position_error_m": p_err[0], "right_body_relative_position_error_m": p_err[1],
            "left_body_relative_normal_error_deg": n_err[0], "right_body_relative_normal_error_deg": n_err[1],
            "virtual_nonpalm_clearance_m": clearance, "clearance_offender": offender,
            "command_api": route["command"], "command_obs": route["onnx_observation_command"],
            "command_stand_api": route["command_stand"],
            "command_stand_obs": float(ex._history.frames[-1][ex._obs_offset["command_stand"][0]]),
            "q_ref_max_change_rad": float(np.max(np.abs(np.asarray(state["upper_target_14"], dtype=np.float64) - np.asarray(upper, dtype=np.float64)))),
        })
    root_last2 = [r["root_vx_mps"] for r in rows if r["time_s"] >= rows[-1]["time_s"] - 2.0]
    result = {
        "label": label, "duration_s": float(rows[-1]["time_s"] if rows else 0.), "rows": rows,
        "root_vx_mean_mps": float(np.mean([r["root_vx_mps"] for r in rows])),
        "root_vx_last2s_mps": float(np.mean(root_last2)), "fall": bool(any(r["fall"] for r in rows)),
        "command_api_unique": sorted({tuple(r["command_api"]) for r in rows}),
        "command_obs_unique": sorted({tuple(r["command_obs"]) for r in rows}),
        "command_stand_api_unique": sorted({float(r["command_stand_api"]) for r in rows}),
        "command_stand_obs_unique": sorted({float(r["command_stand_obs"]) for r in rows}),
        "q_ref_max_change_rad": float(max(r["q_ref_max_change_rad"] for r in rows)),
        "body_relative_position_error_max_m": float(max(max(r["left_body_relative_position_error_m"], r["right_body_relative_position_error_m"]) for r in rows)),
        "body_relative_normal_error_max_deg": float(max(max(r["left_body_relative_normal_error_deg"], r["right_body_relative_normal_error_deg"]) for r in rows)),
        "virtual_nonpalm_clearance_min_m": float(min(r["virtual_nonpalm_clearance_m"] for r in rows)),
        "virtual_clearance_offender": min(rows, key=lambda r: r["virtual_nonpalm_clearance_m"])["clearance_offender"],
    }
    return result


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run-root", type=Path, required=True); args = ap.parse_args()
    root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS
    baseline_upper = np.asarray(DEFAULT_JOINT_POS[15:], dtype=np.float32)
    best_upper = load_best_upper()
    app = VerifiedPushExecutor.launch_app(enable_cameras=False)
    ex = VerifiedPushExecutor(root, render=False, camera_views=False)
    try:
        ex.construct()
        baseline = run_case(ex, baseline_upper, label="A_BASELINE")
        best = run_case(ex, best_upper, label="B_BEST_TEMPLATE", measure_body_relative=True)
        for label, data in (("A_BASELINE", baseline), ("B_BEST_TEMPLATE", best)):
            rows = data.pop("rows")
            with (root / f"{label}.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            dump(root / f"{label}.json", data)
        obs_ok = all(np.allclose(np.asarray(x), np.asarray([.3, 0., 0.]), atol=1e-6) for x in baseline["command_obs_unique"])
        baseline_contract = bool(abs(baseline["root_vx_last2s_mps"]) < 10 and obs_ok and baseline["command_stand_api_unique"] == [1.0] and baseline["command_stand_obs_unique"] == [1.0])
        best_pass = bool(not best["fall"] and best["root_vx_last2s_mps"] < .6 and best["body_relative_position_error_max_m"] <= .05 and best["body_relative_normal_error_max_deg"] <= 15. and best["virtual_nonpalm_clearance_min_m"] >= .03)
        classification = "RUNNER_CONTRACT_BUG" if not baseline_contract else ("BODY_RELATIVE_TEMPLATE_PASS" if best_pass else "TEMPLATE_DYNAMIC_OOD")
        result = {"A": baseline, "B": best, "q_ref_overwrite_max_rad": best["q_ref_max_change_rad"], "q_ref_overwritten": bool(best["q_ref_max_change_rad"] > 1e-8), "baseline_contract_pass": baseline_contract, "B_PASS": best_pass, "classification": classification, "training_started": False, "real_box": False}
        dump(root / "S2H_Z3_RESULT.json", result)
        print(json.dumps({"A_root_vx_last2s": baseline["root_vx_last2s_mps"], "A_command_obs": baseline["command_obs_unique"], "B_root_vx_last2s": best["root_vx_last2s_mps"], "B_body_rel_pos_max": best["body_relative_position_error_max_m"], "B_body_rel_normal_max_deg": best["body_relative_normal_error_max_deg"], "q_ref_overwritten": result["q_ref_overwritten"], "classification": classification}, indent=2), flush=True)
    finally:
        ex.close(); app.close(wait_for_replicator=False, skip_cleanup=False)


if __name__ == "__main__": main()
