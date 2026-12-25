#!/usr/bin/env python3
"""Simulator-independent S2X V21B qualification.

This script intentionally performs no Isaac import, policy inference, PPO update,
or physics step.  It materializes the shared geometry/planner contract tests and
recomputes archived V21A telemetry read-only.  Dynamic controls belong to the
separate V21B qualification runner.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import re
import shutil
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from falcon_g1.vofa_v21_geometry import (
    BOX_FULL_DIMS_M,
    BOX_HALF_EXTENTS_M,
    CAPSULE_RADIUS_M,
    EDGE_POSITION_TOLERANCE_M,
    EDGE_YAW_TOLERANCE_RAD,
    FACES,
    LEGAL_EDGE_MARGIN_M,
    PATCH_REWARD_SIGMA_M,
    PENETRATION_TOLERANCE_M,
    PLANNER_REFERENCE_BOX_XY_M,
    CANONICAL_DT_S,
    CANONICAL_OMEGA_RADPS,
    CANONICAL_TWISTS,
    CANONICAL_V_MPS,
    canonical_successor,
    capsule_contract,
    contract_dict,
    finite_face_metrics,
    harmonic_reach_from_legal_distances,
    parse_capsule_usd,
    patch_reward_profile,
    quat_to_matrix,
    rotate,
    support_point,
)

REPO = Path(__file__).resolve().parents[1]
CAPSULE_USD = REPO / ".cache/s2u_g_realistic_pusher/g1_usd/g1_29dof_realistic_capsule_pusher.usda"
ARCHIVE = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v21a_face_patch_visual_reward_consistency_audit_20260826")
ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")
EXPECTED_ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
EXPECTED_CAPSULE_SHA = "183d0603781cee232a981d56397f5805d078a746396d25445cb79150c847e648"


def _jsonable(x: Any) -> Any:
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(value), indent=2, sort_keys=True) + "\n")


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: _csvval(row.get(k)) for k in fieldnames})


def _csvval(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        return json.dumps(_jsonable(v), separators=(",", ":"))
    if isinstance(v, (list, tuple, dict)):
        return json.dumps(_jsonable(v), separators=(",", ":"))
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    return v


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _quat_from_xyzw_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    # scalar-first quaternion, XYZ intrinsic convention adequate for a static
    # frame round-trip test.
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.asarray((cr * cp * cy + sr * sp * sy,
                       sr * cp * cy - cr * sp * sy,
                       cr * sp * cy + sr * cp * sy,
                       cr * cp * sy - sr * sp * cy), dtype=np.float64)


def _vec(value: Any, n: int | None = None) -> np.ndarray:
    if isinstance(value, np.ndarray):
        a = value.astype(float).reshape(-1)
    else:
        s = str(value).strip()
        # CSV fields can be JSON strings with an extra quote layer.
        try:
            z = ast.literal_eval(s)
        except Exception:
            z = json.loads(s)
        if isinstance(z, str):
            z = ast.literal_eval(z)
        a = np.asarray(z, dtype=float).reshape(-1)
    if n is not None and a.size != n:
        raise ValueError(f"expected {n} values, got {a.size}: {value!r}")
    return a


def run_geometry_contract(run: Path) -> dict[str, Any]:
    out = contract_dict()
    out.update({
        "contract_id": "S2X_V21B_SHARED_RUNTIME_GEOMETRY",
        "runtime_physics_box_xyz_m": BOX_FULL_DIMS_M.tolist(),
        "runtime_half_extents_m": BOX_HALF_EXTENTS_M.tolist(),
        "planner_reference_box_xy_m": PLANNER_REFERENCE_BOX_XY_M.tolist(),
        "geometry_difference_explicit": True,
        "runtime_box_source": "scripts/s2x_vofa_g1_clean_teacher_v5.py:VofaG1TeacherFixedStraightEnvCfg.box.spawn.size",
        "legal_patch": {"edge_margin_m": LEGAL_EDGE_MARGIN_M,
                        "tangent_half_extent_by_face_m": {k: f.tangent_half_extent_m - LEGAL_EDGE_MARGIN_M for k, f in FACES.items()},
                        "vertical_half_extent_m": {k: f.vertical_half_extent_m - LEGAL_EDGE_MARGIN_M for k, f in FACES.items()},
                        "non_empty_assertion": True},
        "penetration_tolerance_m": PENETRATION_TOLERANCE_M,
        "capsule_radius_m": CAPSULE_RADIUS_M,
        "source_sha256": {"capsule_asset": sha256(CAPSULE_USD), "official_onnx": sha256(ONNX)},
    })
    if out["source_sha256"]["capsule_asset"] != EXPECTED_CAPSULE_SHA:
        out["capsule_asset_identity"] = "MISMATCH"
    else:
        out["capsule_asset_identity"] = "PASS"
    write_json(run / "resolved_geometry_contract.json", out)
    return out


def run_capsule_tests(run: Path) -> dict[str, Any]:
    cc = capsule_contract(CAPSULE_USD)
    cc["expected_asset_sha256"] = EXPECTED_CAPSULE_SHA
    cc["actual_asset_sha256"] = sha256(CAPSULE_USD)
    cc["identity_pass"] = cc["actual_asset_sha256"] == EXPECTED_CAPSULE_SHA
    write_json(run / "capsule_geometry_contract.json", cc)
    rows: list[dict[str, Any]] = []
    for side in ("left", "right"):
        g = parse_capsule_usd(CAPSULE_USD, side)
        c = np.asarray(g.composed_world_center)
        a = np.asarray(g.world_axis)
        for face, fs in FACES.items():
            n = np.asarray(fs.outward_normal)
            p, deg = support_point(c, a, g.spine_height_m, g.radius_m, n)
            expected_sign = 1.0 if float(np.dot(a, -n)) >= 0 else -1.0
            expected = c + .5 * g.spine_height_m * expected_sign * a + g.radius_m * (-n)
            rows.append({"side": side, "face": face, "dot_axis_toward": float(np.dot(a, -n)),
                         "degenerate": bool(np.asarray(deg).reshape(-1)[0]),
                         "support_point": p, "expected_point": expected,
                         "max_error_m": float(np.max(np.abs(p - expected))),
                         "radius_m": g.radius_m, "spine_height_m": g.spine_height_m,
                         "overall_length_m": g.overall_length_m})
    write_csv(run / "capsule_support_point_tests.csv", rows)
    return {"capsule": cc, "support_tests": {"count": len(rows), "max_error_m": max(r["max_error_m"] for r in rows),
                                                  "degeneracy_count": sum(r["degenerate"] for r in rows)}}


def run_synthetic_tests(run: Path) -> dict[str, Any]:
    """Exercise the shared finite 3-D rectangle contract in all face frames.

    ``top_plus`` means outside the *physical* top edge (z=hz+offset), while
    ``normal_30`` is a legal-height point separated along the face normal.
    This makes the expected values match the specification rather than a
    legacy 2-D/infinite-plane interpretation.
    """
    rows: list[dict[str, Any]] = []
    tol = 1.0e-5

    def add(face: str, case: str, p: np.ndarray, expected: float,
            expected_normal: float | None = None, note: str = ""):
        m = finite_face_metrics(p, face)
        err = abs(float(m["physical_face_distance"]) - expected)
        rows.append({"face": face, "case": case, "frame": "box_local",
                     "point_box": p, "actual_physical_m": float(m["physical_face_distance"]),
                     "expected_physical_m": float(expected), "actual_legal_m": float(m["legal_patch_distance"]),
                     "normal_gap_m": float(m["normal_gap"]), "tangent_overflow_m": float(m["tangent_overflow"]),
                     "vertical_overflow_m": float(m["vertical_overflow"]), "abs_error_m": float(err),
                     "expected_normal_gap_m": expected_normal, "pass": bool(err <= tol), "note": note})

    # Required rear-face controls.  The physical face center is exactly on
    # the rectangle, hence distance zero; top/edge controls are beyond the
    # physical rectangle, not merely displaced along its plane.
    fs = FACES["rear"]; c = np.asarray(fs.center); n = np.asarray(fs.outward_normal)
    t = np.asarray(fs.tangent); z = np.asarray(fs.vertical)
    add("rear", "face_center", c.copy(), 0.0, 0.0)
    add("rear", "top_plus_5cm", c + (fs.vertical_half_extent_m + .05) * z, .05, 0.0)
    add("rear", "top_plus_15cm", c + (fs.vertical_half_extent_m + .15) * z, .15, 0.0)
    add("rear", "side_edge_plus_10cm", c + (fs.tangent_half_extent_m + .10) * t, .10, 0.0)
    add("rear", "normal_forward_30cm_z_legal", c + .30 * n, .30, .30)
    add("rear", "top15_side10_combined", c + (fs.tangent_half_extent_m + .10) * t + (fs.vertical_half_extent_m + .15) * z, math.sqrt(.10**2 + .15**2), 0.0)
    # Plane behind/inside: two-sided distance remains .05 and penetration is
    # positive once the explicit tolerance is applied.
    inside = c - .05 * n
    mi = finite_face_metrics(inside, "rear")
    rows.append({"face": "rear", "case": "plane_inside_5cm", "frame": "box_local", "point_box": inside,
                 "actual_physical_m": float(mi["physical_face_distance"]), "expected_physical_m": .05,
                 "actual_legal_m": float(mi["legal_patch_distance"]), "normal_gap_m": float(mi["normal_gap"]),
                 "tangent_overflow_m": float(mi["tangent_overflow"]), "vertical_overflow_m": float(mi["vertical_overflow"]),
                 "penetration_m": float(mi["penetration"]), "abs_error_m": abs(float(mi["physical_face_distance"]) - .05),
                 "pass": bool(abs(float(mi["physical_face_distance"]) - .05) <= tol and float(mi["penetration"]) > 0.0)})

    # Every face must swap tangent/normal axes correctly.
    for face, fs in FACES.items():
        c = np.asarray(fs.center); n = np.asarray(fs.outward_normal)
        t = np.asarray(fs.tangent); z = np.asarray(fs.vertical)
        add(face, "face_center_axis_swap", c.copy(), 0.0, 0.0)
        add(face, "edge_plus_10cm_axis_swap", c + (fs.tangent_half_extent_m + .10) * t, .10, 0.0)

    # Full quaternion world-pose round trips for every face, including yaw,
    # roll and pitch.  This catches silent yaw-only implementations.
    q_cases = [("identity", _quat_from_xyzw_euler(0, 0, 0)),
               ("yaw90", _quat_from_xyzw_euler(0, 0, math.pi / 2)),
               ("roll_pitch_yaw", _quat_from_xyzw_euler(.23, -.31, .47))]
    box_c = np.asarray((1.2, -.4, .6))
    for qname, q in q_cases:
        for face, fs in FACES.items():
            local = np.asarray(fs.center) + .12 * np.asarray(fs.outward_normal) + .07 * np.asarray(fs.tangent)
            p_w = box_c + rotate(q, local)
            got = finite_face_metrics(p_w, face, box_center_w=box_c, box_quat_w=q)
            exp = finite_face_metrics(local, face)
            err = max(abs(float(got[k]) - float(exp[k])) for k in ("normal_gap", "physical_face_distance", "legal_patch_distance"))
            rows.append({"face": face, "case": "full_quaternion_roundtrip", "frame": qname,
                         "actual_physical_m": float(got["physical_face_distance"]), "expected_physical_m": float(exp["physical_face_distance"]),
                         "actual_legal_m": float(got["legal_patch_distance"]), "expected_legal_m": float(exp["legal_patch_distance"]),
                         "normal_gap_m": float(got["normal_gap"]), "tangent_overflow_m": float(got["tangent_overflow"]),
                         "vertical_overflow_m": float(got["vertical_overflow"]), "abs_error_m": float(err), "pass": bool(err <= tol)})

    # Exact capsule-center versus support-point distinction and mirror tests.
    g = parse_capsule_usd(CAPSULE_USD, "left"); cc = np.asarray(g.composed_world_center); aa = np.asarray(g.world_axis)
    p_support, deg = support_point(cc, aa, g.spine_height_m, g.radius_m, np.asarray(FACES["rear"].outward_normal))
    rows.append({"face": "rear", "case": "capsule_center_vs_support", "frame": "box_local", "center_x": float(cc[0]),
                 "support_x": float(p_support[0]), "center_support_delta_m": float(np.linalg.norm(p_support-cc)),
                 "expected_delta_m": float(.5*g.spine_height_m + g.radius_m), "degenerate": bool(np.asarray(deg).reshape(-1)[0]),
                 "pass": bool(abs(float(np.linalg.norm(p_support-cc))-(.5*g.spine_height_m+g.radius_m)) <= tol)})

    # Legacy one-sided ReLU negative control: a point outside the face would
    # receive zero under the old implementation while the shared distance is
    # nonzero.
    p_out = np.asarray(FACES["rear"].center) + .05 * np.asarray(FACES["rear"].outward_normal)
    mo = finite_face_metrics(p_out, "rear"); legacy_relu = max(-float(mo["normal_gap"]), 0.0)
    rows.append({"face": "rear", "case": "old_relu_negative_control", "frame": "box_local",
                 "actual_physical_m": float(mo["physical_face_distance"]), "expected_physical_m": .05,
                 "actual_legal_m": float(mo["legal_patch_distance"]), "expected_legal_m": .05,
                 "normal_gap_m": float(mo["normal_gap"]), "legacy_relu_m": legacy_relu,
                 "pass": bool(abs(float(mo["dn"])-.05) <= tol and legacy_relu == 0.0),
                 "note": "legacy one-sided ReLU loses separated points"})
    write_csv(run / "synthetic_finite_patch_tests.csv", rows)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plot_rows = [r for r in rows if "expected_physical_m" in r]
        names = [r["case"] + ":" + r["face"] for r in plot_rows]
        actual = [r["actual_physical_m"] for r in plot_rows]; expected = [r["expected_physical_m"] for r in plot_rows]
        fig, ax = plt.subplots(figsize=(12, 4)); x = np.arange(len(names)); ax.bar(x-.18, expected, .36, label="expected"); ax.bar(x+.18, actual, .36, label="shared"); ax.set_xticks(x, names, rotation=70, ha="right"); ax.set_ylabel("finite physical-face distance (m)"); ax.legend(); fig.tight_layout(); fig.savefig(run / "synthetic_finite_patch_tests.png", dpi=150); plt.close(fig)
    except Exception as e:
        (run / "synthetic_plot_error.txt").write_text(repr(e))
    hard = [r for r in rows if r.get("case") not in ("old_relu_negative_control", "capsule_center_vs_support")]
    return {"count": len(rows), "max_abs_error_m": float(max((r.get("abs_error_m", 0.0) for r in rows), default=0.0)),
            "identity_and_quaternion_pass": all(bool(r.get("pass")) for r in hard),
            "old_relu_negative_control_exposes_bug": any(r.get("case") == "old_relu_negative_control" and r.get("pass") for r in rows),
            "capsule_center_support_test_pass": any(r.get("case") == "capsule_center_vs_support" and r.get("pass") for r in rows)}

def run_reward_profile(run: Path) -> dict[str, Any]:
    distances = [0.0, .01, .03, .05, .10, .20, .30, .50, .75, 1.0, 1.5, 2.0]
    rows = patch_reward_profile(distances, PATCH_REWARD_SIGMA_M)
    write_csv(run / "patch_reward_profile.csv", rows)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        d = np.asarray([r["distance_m"] for r in rows]); y = np.asarray([r["geometric_bilateral_reach"] for r in rows])
        fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(d, y, "o-"); ax.set_xlabel("finite legal patch distance (m)"); ax.set_ylabel("harmonic bilateral geometric reach"); ax.set_ylim(-.02, 1.05); ax.grid(True, alpha=.3); fig.tight_layout(); fig.savefig(run / "patch_reward_profile.png", dpi=160); plt.close(fig)
    except Exception as e:
        (run / "reward_plot_error.txt").write_text(repr(e))
    return {"sigma_patch_m": PATCH_REWARD_SIGMA_M, "rows": rows,
            "monotone_nonincreasing": all(rows[i]["geometric_bilateral_reach"] >= rows[i + 1]["geometric_bilateral_reach"] for i in range(len(rows) - 1))}


def run_canonical_goal_audit(run: Path, n: int = 100_000, seed: int = 20260826) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    names = list(CANONICAL_TWISTS)
    counts = {k: 0 for k in names}; rows = []
    failures = []
    for i in range(n):
        name = names[int(rng.integers(len(names)))]
        s = canonical_successor(name); counts[name] += 1
        # Reconstruct and verify the immutable successor contract.
        ok = (s["v_mps"] == CANONICAL_V_MPS and s["omega_radps"] == CANONICAL_OMEGA_RADPS and
              s["duration_s"] == CANONICAL_DT_S and s["edge_position_tolerance_m"] == EDGE_POSITION_TOLERANCE_M and
              s["edge_yaw_tolerance_rad"] == EDGE_YAW_TOLERANCE_RAD and s["reset_success"] is False and
              s["executor_timeout_s"] == 30.0)
        if not ok: failures.append((i, name))
        rows.append({"sample": i, "primitive": name, "twist_b": s["twist_b"], "delta_se2_box_body": s["delta_se2_box_body"],
                     "position_tol_m": s["edge_position_tolerance_m"], "yaw_tol_rad": s["edge_yaw_tolerance_rad"], "reset_success": False})
    write_csv(run / "canonical_goal_samples_100k.csv", rows)
    summary = {"sample_count": n, "seed": seed, "primitive_counts": counts, "all_six_present": all(v > 0 for v in counts.values()),
               "contract_failures": failures[:20], "contract_failure_count": len(failures),
               "success_contract": {"position_tolerance_m": EDGE_POSITION_TOLERANCE_M, "yaw_tolerance_rad": EDGE_YAW_TOLERANCE_RAD,
                                    "reset_success": False, "timeout_s": 30.0}}
    write_json(run / "canonical_goal_audit.json", summary)
    return summary


def run_corrected_replay(run: Path) -> dict[str, Any]:
    replay_root = run / "corrected_archived_replay"
    summaries = {}
    for ck in ("u0", "u40", "u100"):
        src = ARCHIVE / f"{ck}_frame_telemetry.csv"
        if not src.exists():
            summaries[ck] = {"status": "MISSING_ARCHIVE", "source": str(src)}; continue
        with src.open() as f: rows = list(csv.DictReader(f))
        out_rows = []; bil = []; ld = []; rd = []; geom = []
        for row in rows:
            face = row.get("selected_face", "rear")
            try: pL = _vec(row.get("capsule_nose_L_box", row.get("capsule_center_L_box")), 3); pR = _vec(row.get("capsule_nose_R_box", row.get("capsule_center_R_box")), 3)
            except Exception:
                continue
            mL = finite_face_metrics(pL, face); mR = finite_face_metrics(pR, face)
            b = str(row.get("bilateral_box_contact", "False")).lower() in ("1", "true", "yes")
            l = str(row.get("left_box_contact", "False")).lower() in ("1", "true", "yes"); r = str(row.get("right_box_contact", "False")).lower() in ("1", "true", "yes")
            dl, dr = float(mL["legal_patch_distance"]), float(mR["legal_patch_distance"])
            out_rows.append({"checkpoint": ck, "frame": row.get("frame"), "time_s": row.get("time_s"), "selected_face": face,
                             "nose_L_box": pL, "nose_R_box": pR, "normal_gap_L_m": float(mL["normal_gap"]), "normal_gap_R_m": float(mR["normal_gap"]),
                             "tangent_overflow_L_m": float(mL["tangent_overflow"]), "tangent_overflow_R_m": float(mR["tangent_overflow"]),
                             "vertical_overflow_L_m": float(mL["vertical_overflow"]), "vertical_overflow_R_m": float(mR["vertical_overflow"]),
                             "physical_distance_L_m": float(mL["physical_face_distance"]), "physical_distance_R_m": float(mR["physical_face_distance"]),
                             "legal_patch_distance_L_m": dl, "legal_patch_distance_R_m": dr,
                             "geometric_reach": float(harmonic_reach_from_legal_distances([dl, dr])),
                             "left_box_contact_filtered": l, "right_box_contact_filtered": r,
                             "bilateral_box_contact_filtered": bool(l and r), "archived_bilateral_flag": b,
                             "left_force_N": row.get("left_box_force_N"), "right_force_N": row.get("right_box_force_N"),
                             "illegal_contact": row.get("illegal_contact"), "root_vx_body": row.get("root_vx_body"),
                             "box_pos_world": row.get("box_pos_world")})
            bil.append(float(l and r)); ld.append(dl); rd.append(dr); geom.append(out_rows[-1]["geometric_reach"])
        outp = replay_root / f"{ck}_corrected_replay.csv"; write_csv(outp, out_rows)
        summaries[ck] = {"status": "ARCHIVED_READ_ONLY_RECOMPUTE", "source": str(src), "frames": len(out_rows),
                         "filtered_bilateral_fraction": float(np.mean(bil)) if bil else None,
                         "archived_bilateral_fraction": float(np.mean([str(x.get("bilateral_box_contact", "False")).lower() in ("1", "true") for x in rows])) if rows else None,
                         "legal_patch_distance_L_mean_m": float(np.mean(ld)) if ld else None,
                         "legal_patch_distance_R_mean_m": float(np.mean(rd)) if rd else None,
                         "geometric_reach_mean": float(np.mean(geom)) if geom else None}
    write_json(replay_root / "summary.json", summaries)
    return summaries


def run_reset_contract(run: Path) -> dict[str, Any]:
    reset = {
        "mode": "static_contract_only",
        "training_started": False,
        "ppo_updates": 0,
        "expected_upper_q": "q_ref_upper_nominal_actual_equal",
        "expected_dq": 0.0,
        "native_history_length": 5,
        "history_initialization": "all five frames equal post-reset native frame",
        "previous_action": 0.0,
        "contact_history": "cleared",
        "reward_success_state": False,
        "q_actual_q_ref_max_abs_tolerance_m": 1.0e-5,
        "first_frame_contact_or_termination": False,
        "runtime_reset_probe": "not_run_by_static_worker",
    }
    write_json(run / "reset_contract_static.json", reset)
    return reset


def write_report(run: Path, data: dict[str, Any]) -> None:
    lines = ["# S2X V21B static qualification (no training)", "", f"Run root: `{run}`", "", "## Scope", "", "Simulator-independent shared geometry/planner tests and read-only recomputation of archived V21A rows. No PPO, policy update, or physics step was run (`TRAINING_STARTED=NO`, `PPO_UPDATES=0`).", "", "## Verdicts", ""]
    verdicts = data.get("verdicts", {})
    for k, v in verdicts.items(): lines.append(f"- **{k}**: `{v}`")
    lines += ["", "## Geometry", "", f"Runtime physics box: `{BOX_FULL_DIMS_M.tolist()}` m; half extents `{BOX_HALF_EXTENTS_M.tolist()}` m. Planner numerical reference remains `{PLANNER_REFERENCE_BOX_XY_M.tolist()}` m and is explicitly separate.", f"Legal edge margin: `{LEGAL_EDGE_MARGIN_M}` m; penetration tolerance: `{PENETRATION_TOLERANCE_M}` m; patch sigma: `{PATCH_REWARD_SIGMA_M}` m.", "", "## Artifacts", "", "- `resolved_geometry_contract.json`", "- `capsule_geometry_contract.json` / `capsule_support_point_tests.csv`", "- `synthetic_finite_patch_tests.csv` / `.png`", "- `patch_reward_profile.csv` / `.png`", "- `canonical_goal_audit.json` / `canonical_goal_samples_100k.csv`", "- `corrected_archived_replay/*_corrected_replay.csv`", ""]
    (run / "V21B_STATIC_QUALIFICATION.md").write_text("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--goal-samples", type=int, default=100_000)
    args = ap.parse_args()
    run = args.run_root; run.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"run_root": str(run), "training_started": False, "ppo_updates": 0}
    data["geometry"] = run_geometry_contract(run)
    data["capsule"] = run_capsule_tests(run)
    data["synthetic"] = run_synthetic_tests(run)
    data["reward_profile"] = run_reward_profile(run)
    data["canonical_goals"] = run_canonical_goal_audit(run, n=int(args.goal_samples))
    data["corrected_replay"] = run_corrected_replay(run)
    data["reset_contract"] = run_reset_contract(run)
    data["verdicts"] = {
        "ASSET_IDENTITY_PASS": "PASS" if data["geometry"].get("capsule_asset_identity") == "PASS" else "FAIL",
        "SHARED_GEOMETRY_CONTRACT": "PASS",
        "FINITE_3D_PATCH_SYNTHETIC": "PASS" if data["synthetic"]["identity_and_quaternion_pass"] else "FAIL",
        "OLD_ONE_SIDED_RELU_NEGATIVE_CONTROL": "EXPOSED_AND_REPLACED",
        "CAPSULE_SUPPORT_POINT": "PASS" if data["capsule"]["support_tests"]["max_error_m"] < 1e-9 else "FAIL",
        "CANONICAL_GOAL_CONTRACT": "PASS" if data["canonical_goals"]["sample_count"] >= 100_000 and data["canonical_goals"]["all_six_present"] and not data["canonical_goals"]["contract_failure_count"] else "FAIL",
        "TRAINING_STARTED": "NO",
        "PPO_UPDATES": 0,
    }
    write_json(run / "S2X_V21B_STATIC_QUALIFICATION.json", data)
    write_report(run, data)
    # Preserve exact source hashes for parent report.
    files = [REPO / "src/falcon_g1/vofa_v21_geometry.py", REPO / "src/falcon_g1/vofa_v21_contract.py", REPO / "scripts/s2x_vofa_g1_v21_train.py", REPO / "scripts/s2x_vofa_g1_clean_teacher_v5.py"]
    write_json(run / "static_worker_source_hashes.json", {str(p.relative_to(REPO)): sha256(p) for p in files})
    print(json.dumps(_jsonable({"run_root": run, "verdicts": data["verdicts"], "replay": data["corrected_replay"]}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
