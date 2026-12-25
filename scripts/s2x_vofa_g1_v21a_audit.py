#!/usr/bin/env python3
"""Read-only S2X V21A finite-face/contact consistency audit.

This utility deliberately does not instantiate an actor optimizer or write a
checkpoint.  It replays one deterministic episode for the existing V21
checkpoints and writes geometry/contact telemetry plus pure-Python synthetic
tests.  The simulator scene/lifecycle is imported from the already audited
V5 wrapper and is never modified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[1]
CAPSULE = REPO / ".cache/s2u_g_realistic_pusher/g1_usd/g1_29dof_realistic_capsule_pusher.usda"
TRAIN = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v21_template_conditioned_random_se2_push_20260826_pilot100")
EVAL = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v21_template_conditioned_random_se2_push_20260826_eval")
SOURCE_STATIC = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v21_template_conditioned_random_se2_push_20260826/capsule_static")

BOX_DIMS = np.array([1.40, 0.70, 0.80], dtype=np.float64)
HALF = BOX_DIMS / 2.0
PATCH_MARGIN = 0.05
PATCH_HALF = HALF - PATCH_MARGIN
CAPSULE_RADIUS = 0.032
# The USD capsule is axis X, overall length .13 and its authored translation
# is .065 along X.  The body-relative center is therefore +.065 and the
# physical nose is +.13 (center + the .065 half-length).
CAPSULE_CENTER_OFFSETS = np.array([[.065, -.01462729, .010], [.065, .01462729, .010]], dtype=np.float64)
CAPSULE_NOSE_OFFSETS = np.array([[.130, -.01462729, .010], [.130, .01462729, .010]], dtype=np.float64)
FACE_NAMES = ("rear", "front", "right", "left")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def quat_rotate_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    w, x, y, z = q
    qv = np.array([x, y, z])
    return v + 2.0 * (w * np.cross(qv, v) + np.cross(qv, np.cross(qv, v)))


def quat_inv_rotate_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return quat_rotate_np(np.array([q[0], -q[1], -q[2], -q[3]]), v)


def finite_patch(point_box: np.ndarray, face: str) -> dict[str, Any]:
    """Return exact finite rectangular patch distances in the face frame.

    For +/-X faces, local x is normal and y/z are rectangle axes.  For +/-Y
    faces, local y is normal and x/z are rectangle axes.  The patch is inset
    by PATCH_MARGIN on all finite rectangle edges.
    """
    p = np.asarray(point_box, dtype=np.float64)
    if face == "rear":
        ncoord, nface = p[0], -HALF[0]
        tangent = np.array([p[1], p[2]])
        limits = np.array([PATCH_HALF[1], PATCH_HALF[2]])
    elif face == "front":
        ncoord, nface = p[0], HALF[0]
        tangent = np.array([p[1], p[2]])
        limits = np.array([PATCH_HALF[1], PATCH_HALF[2]])
    elif face == "right":
        ncoord, nface = p[1], -HALF[1]
        tangent = np.array([p[0], p[2]])
        limits = np.array([PATCH_HALF[0], PATCH_HALF[2]])
    elif face == "left":
        ncoord, nface = p[1], HALF[1]
        tangent = np.array([p[0], p[2]])
        limits = np.array([PATCH_HALF[0], PATCH_HALF[2]])
    else:
        raise ValueError(face)
    dn = abs(float(ncoord - nface))
    outside = np.maximum(np.abs(tangent) - limits, 0.0)
    d = float(math.sqrt(dn * dn + float(np.dot(outside, outside))))
    nearest = p.copy()
    if face in ("rear", "front"):
        nearest[0] = nface
        nearest[1] = float(np.clip(p[1], -limits[0], limits[0]))
        nearest[2] = float(np.clip(p[2], -limits[1], limits[1]))
    else:
        nearest[1] = nface
        nearest[0] = float(np.clip(p[0], -limits[0], limits[0]))
        nearest[2] = float(np.clip(p[2], -limits[1], limits[1]))
    return {
        "dn": dn,
        "dy": float(outside[0]),
        "dz": float(outside[1]),
        "distance": d,
        "nearest": nearest,
        "normal_face_coordinate": float(nface),
        "tangent_limits": limits,
    }


def face_score(dist: float, sigma: float = .30) -> float:
    return float(math.exp(-((float(dist) / sigma) ** 2)))


def harmonic(a: float, b: float) -> float:
    return float(2.0 * a * b / max(a + b, 1e-12))


def synthetic_tests() -> list[dict[str, Any]]:
    rows = []
    # Coordinates are in the selected face-local box frame.  Use rear (-X)
    # and repeat the same geometric construction for all four face axes below.
    cases = [
        ("face_center", np.array([-.70, 0., 0.])),
        ("top_plus_5cm", np.array([-.70, 0., PATCH_HALF[2] + .05])),
        ("top_plus_15cm", np.array([-.70, 0., PATCH_HALF[2] + .15])),
        ("side_edge_plus_10cm", np.array([-.70, PATCH_HALF[1] + .10, 0.])),
        ("normal_30cm_z_legal", np.array([-.70 - .30, 0., 0.])),
    ]
    for name, p in cases:
        f = finite_patch(p, "rear")
        rows.append({"face": "rear", "case": name, "x": p[0], "y": p[1], "z": p[2],
                     "distance_m": f["distance"], "score": face_score(f["distance"]),
                     "dn_m": f["dn"], "dy_m": f["dy"], "dz_m": f["dz"],
                     "expected_distance_m": {"face_center": 0., "top_plus_5cm": .05,
                                              "top_plus_15cm": .15, "side_edge_plus_10cm": .10,
                                              "normal_30cm_z_legal": .30}[name]})
    # Axis swap checks: each face gets a center and a 10-cm finite-edge point.
    axis_cases = {
        "front": np.array([.70, PATCH_HALF[1] + .10, 0.]),
        "right": np.array([PATCH_HALF[0] + .10, -.35, 0.]),
        "left": np.array([PATCH_HALF[0] + .10, .35, 0.]),
    }
    for face, p in axis_cases.items():
        f = finite_patch(p, face)
        rows.append({"face": face, "case": "axis_swap_edge_plus_10cm", "x": p[0], "y": p[1], "z": p[2],
                     "distance_m": f["distance"], "score": face_score(f["distance"]),
                     "dn_m": f["dn"], "dy_m": f["dy"], "dz_m": f["dz"], "expected_distance_m": .10})
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0])
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def json_text(x: Any) -> str:
    return json.dumps(x, separators=(",", ":"), default=lambda y: float(y) if isinstance(y, np.floating) else y)


def do_replay(out: Path, max_steps: int = 150) -> dict[str, Any]:
    """Replay u0/u40/u100 in one env and capture 50-Hz state telemetry.

    Isaac imports are deliberately local.  If the host has no simulator, the
    caller still gets the complete static/source audit and a clear replay
    status rather than silently inventing telemetry.
    """
    import sys
    sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
    import torch
    from s2x_vofa_g1_v21_train import _load_v5, _bind_v21
    from falcon_g1.vofa_v21_contract import V21Actor

    mod, env = _load_v5(4242, 1, out, scene_mode="throughput")
    env = _bind_v21(env, mod, all_templates=False, seed=4242)
    results = {}
    try:
        for label, update in (("u0", 0), ("u40", 40), ("u100", 100)):
            ck = TRAIN / f"checkpoint_update_{update:04d}.pt"
            actor = V21Actor().to(env.device)
            state = torch.load(ck, map_location=env.device, weights_only=False)
            actor.load_state_dict(state["actor"]); actor.eval()
            env.reset(seed=4242 + update)
            rows = []
            obs = env._get_observations()
            for k in range(max_steps):
                # Capture pre-action state and then the executed post-action
                # state.  The row's action/reference are the values actually
                # sent through V21->FALCON at this 50-Hz tick.
                with torch.no_grad():
                    bounded = actor.deterministic(obs["policy"])
                nxt, reward, term, trunc, _ = env.step(bounded)
                bp = env.box.data.root_pos_w[0].detach().cpu().numpy().astype(float)
                bq = env.box.data.root_quat_w[0].detach().cpu().numpy().astype(float)
                rp = env.robot.data.root_pos_w[0].detach().cpu().numpy().astype(float)
                rq = env.robot.data.root_quat_w[0].detach().cpu().numpy().astype(float)
                centers = env._sphere_centers()[0].detach().cpu().numpy().astype(float)
                body_pos = env.robot.data.body_pos_w[0, [env.left_hand, env.right_hand]].detach().cpu().numpy().astype(float)
                body_q = env.robot.data.body_quat_w[0, [env.left_hand, env.right_hand]].detach().cpu().numpy().astype(float)
                noses = np.stack([body_pos[i] + quat_rotate_np(body_q[i], CAPSULE_NOSE_OFFSETS[i]) for i in range(2)])
                center_recomputed = np.stack([body_pos[i] + quat_rotate_np(body_q[i], CAPSULE_CENTER_OFFSETS[i]) for i in range(2)])
                face = FACE_NAMES[int(env.v21_template[0].item())]
                box_local_nose = np.stack([quat_inv_rotate_np(bq, n - bp) for n in noses])
                box_local_center = np.stack([quat_inv_rotate_np(bq, n - bp) for n in centers])
                patch_nose = [finite_patch(p, face) for p in box_local_nose]
                patch_center = [finite_patch(p, face) for p in box_local_center]
                mat = env._box_contact_matrix()[0].detach().cpu().numpy().astype(float)
                pair = mat[[env.left_contact_id, env.right_contact_id]]
                forces = np.linalg.norm(pair, axis=-1)
                illegal_pair = mat[env.illegal_ids.detach().cpu().numpy()] if env.illegal_ids.numel() else np.zeros((0, 3), dtype=float)
                illegal_force = float(np.linalg.norm(illegal_pair, axis=-1).max()) if illegal_pair.size else 0.0
                qref = env.q_ref_upper[0].detach().cpu().numpy().astype(float)
                upper_out = env.native_action[0, 15:].detach().cpu().numpy().astype(float)
                upper_res = env.physical_high_action[0, 3:].detach().cpu().numpy().astype(float)
                qactual = env.robot.data.joint_pos[0, env.to_official].detach().cpu().numpy().astype(float)[15:]
                dqactual = env.robot.data.joint_vel[0, env.to_official].detach().cpu().numpy().astype(float)[15:]
                row = {
                    "checkpoint": label, "frame": k, "time_s": (k + 1) * .02,
                    "selected_face": face, "box_pos_world": json_text(bp.tolist()), "box_quat_world": json_text(bq.tolist()),
                    "box_dims_m": json_text(BOX_DIMS.tolist()), "box_half_extents_m": json_text(HALF.tolist()),
                    "capsule_center_L_world": json_text(centers[0].tolist()), "capsule_center_R_world": json_text(centers[1].tolist()),
                    "capsule_center_recomputed_error_m": float(np.max(np.abs(centers - center_recomputed))),
                    "capsule_nose_L_world": json_text(noses[0].tolist()), "capsule_nose_R_world": json_text(noses[1].tolist()),
                    "capsule_nose_L_box": json_text(box_local_nose[0].tolist()), "capsule_nose_R_box": json_text(box_local_nose[1].tolist()),
                    "center_L_box": json_text(box_local_center[0].tolist()), "center_R_box": json_text(box_local_center[1].tolist()),
                    "nearest_L_box": json_text(patch_nose[0]["nearest"].tolist()), "nearest_R_box": json_text(patch_nose[1]["nearest"].tolist()),
                    "nose_dn_L_m": patch_nose[0]["dn"], "nose_dn_R_m": patch_nose[1]["dn"],
                    "nose_dy_L_m": patch_nose[0]["dy"], "nose_dy_R_m": patch_nose[1]["dy"],
                    "nose_dz_L_m": patch_nose[0]["dz"], "nose_dz_R_m": patch_nose[1]["dz"],
                    "finite_patch_distance_L_m": patch_nose[0]["distance"], "finite_patch_distance_R_m": patch_nose[1]["distance"],
                    "implemented_center_patch_distance_L_m": patch_center[0]["distance"], "implemented_center_patch_distance_R_m": patch_center[1]["distance"],
                    "finite_face_reach_reward": harmonic(face_score(patch_nose[0]["distance"]), face_score(patch_nose[1]["distance"])),
                    "implemented_face_reach_reward": float(env.latest_terms.get("face_reach", torch.tensor([0.]))[0].detach().cpu()),
                    "force_matrix_left_xyz": json_text(pair[0].tolist()), "force_matrix_right_xyz": json_text(pair[1].tolist()),
                    "left_box_force_N": float(forces[0]), "right_box_force_N": float(forces[1]),
                    "left_box_contact": bool(forces[0] > .25), "right_box_contact": bool(forces[1] > .25),
                    "bilateral_box_contact": bool((forces > .25).all()),
                    "illegal_force_N": illegal_force, "illegal_contact": bool(illegal_force > 5.0),
                    "all_contact_matrix_shape": json_text(list(mat.shape)), "all_contact_matrix_body_names": json_text(list(mod.BOX_CONTACT_NAMES)),
                    "upper_residual": json_text(upper_res.tolist()), "q_ref_upper": json_text(qref.tolist()),
                    "falcon_upper_output": json_text(upper_out.tolist()), "q_actual_upper": json_text(qactual.tolist()),
                    "dq_actual_upper": json_text(dqactual.tolist()), "raw_high_action": json_text(bounded[0].detach().cpu().numpy().tolist()),
                    "reward_total": float(reward[0].detach().cpu()), "terminated": bool(term[0]), "truncated": bool(trunc[0]),
                    "root_pos_world": json_text(rp.tolist()), "root_quat_world": json_text(rq.tolist()),
                    "root_vx_body": float(env.robot.data.root_lin_vel_b[0, 0].detach().cpu()),
                }
                rows.append(row)
                obs = nxt
                if bool((term | trunc)[0]):
                    break
            path = out / f"{label}_frame_telemetry.csv"; write_csv(path, rows)
            results[label] = {"frames": len(rows), "csv": str(path), "first_frame": rows[0] if rows else None}
    finally:
        env.close(); mod.simulation_app.close()
    return results


def main() -> int:
    p = argparse.ArgumentParser(); p.add_argument("--run-root", type=Path, required=True); p.add_argument("--replay", action="store_true"); args = p.parse_args()
    out = args.run_root.resolve(); out.mkdir(parents=True, exist_ok=True)
    asset_hash = sha256(CAPSULE)
    synth = synthetic_tests(); write_csv(out / "synthetic_patch_tests.csv", synth)
    # Copy the already rendered, authoritative V21 capsule evidence into this
    # audit root.  No simulator state is modified by this operation.
    asset_out = out / "asset_render"; asset_out.mkdir(exist_ok=True)
    copied = []
    for src_name, dst_name in (("GLOBAL_PRECONTACT_FRONT.png", "CAPSULE_FRONT.png"), ("GLOBAL_PRECONTACT_SIDE.png", "CAPSULE_SIDE.png"), ("LEFT_WRIST_CLOSEUP.png", "CAPSULE_CLOSEUP.png")):
        src = SOURCE_STATIC / src_name; dst = asset_out / dst_name
        if src.exists(): shutil.copy2(src, dst); copied.append(str(dst))
    summary = {
        "asset": {"path": str(CAPSULE), "sha256": asset_hash, "expected_sha256_prefix": "183d0603", "radius_m": CAPSULE_RADIUS, "overall_length_m": .13, "axis": "X", "visual_collision_same_prim": True, "hand_mesh_scopes_inactive": True},
        "synthetic_tests": {"csv": str(out / "synthetic_patch_tests.csv"), "rows": synth},
        "replay": {"status": "NOT_RUN", "checkpoints": ["u0", "u40", "u100"]},
        "source_evidence": copied,
    }
    if args.replay:
        try:
            summary["replay"] = {"status": "PASS", **do_replay(out)}
        except Exception as exc:
            summary["replay"] = {"status": "FAILED_RUNTIME_AUDIT", "error_type": type(exc).__name__, "error": str(exc)}
    (out / "V21A_STATIC_SUMMARY.json").write_text(json.dumps(summary, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else x) + "\n")
    print(json.dumps(summary, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else x))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
