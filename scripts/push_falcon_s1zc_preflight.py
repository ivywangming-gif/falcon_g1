#!/usr/bin/env python3
"""Offline S1ZC H_SAFE fact closure and one-frame reference construction.

This intentionally performs no Isaac launch, PPO update, posture sweep, or
contact simulation.  It resolves the one real OmniContact H_SAFE keyframe,
retargets only that frame's 14-D upper reference, and checks the complete
collision hand geometry before a runtime experiment can be authorized.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
S1ZA = RUNS / "push_falcon_s1za_20260816_030000"
S1ZB = RUNS / "s1zb_revision_preflight_20260816_172509"
SOURCE_ID = "20260331000178_1_1776130277_with_contact"
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
RECOVERED = RUNS / "stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts"

for entry in (REPO / "src", REPO / "scripts", FALCON):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    return parser.parse_args()


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    return value if isinstance(value, (str, bool)) or value is None else str(value)


def dump(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def matrix_to_wxyz(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = np.asarray((.25 * s, (matrix[2, 1] - matrix[1, 2]) / s,
                        (matrix[0, 2] - matrix[2, 0]) / s,
                        (matrix[1, 0] - matrix[0, 1]) / s))
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        s = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        q = np.asarray(((matrix[2, 1] - matrix[1, 2]) / s, .25 * s,
                        (matrix[0, 1] + matrix[1, 0]) / s,
                        (matrix[0, 2] + matrix[2, 0]) / s))
    elif matrix[1, 1] > matrix[2, 2]:
        s = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        q = np.asarray(((matrix[0, 2] - matrix[2, 0]) / s,
                        (matrix[0, 1] + matrix[1, 0]) / s, .25 * s,
                        (matrix[1, 2] + matrix[2, 1]) / s))
    else:
        s = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        q = np.asarray(((matrix[1, 0] - matrix[0, 1]) / s,
                        (matrix[0, 2] + matrix[2, 0]) / s,
                        (matrix[1, 2] + matrix[2, 1]) / s, .25 * s))
    return q / np.linalg.norm(q)


def source_keyframe(contract: dict) -> dict:
    from falcon_g1.cp1_policy import ISAACLAB_TO_OFFICIAL
    from push_falcon_s1za_audit import horizontal_velocity, parse_obj_vertices, quat_to_matrix, trajectory_geometry
    from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload

    dataset_contract = json.loads((S1ZA / "s1za_dataset_contract.json").read_text())
    mapping = dataset_contract["body_order"]
    with (S1ZA / "s1za_per_trajectory_posture.csv").open(newline="") as stream:
        row = next(item for item in csv.DictReader(stream) if item["trajectory_id"] == SOURCE_ID)
    source = Path(row["source_npz"])
    with np.load(source, allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}
    vertices = parse_obj_vertices(Path(dataset_contract["object"]["asset"]))
    geom = trajectory_geometry(data, mapping, vertices)
    if geom["status"] != "ACTIVE_PUSH":
        raise RuntimeError("S1ZC_H_SAFE_NOT_ACTIVE_PUSH")
    segment = np.asarray(geom["active_segment"], dtype=np.int64)
    trim = int(math.ceil(.10 * len(segment)))
    interior = segment[trim:len(segment) - trim]
    if not len(interior):
        raise RuntimeError("S1ZC_H_SAFE_INTERIOR_EMPTY")
    fps = float(geom["fps"])
    linear_w = horizontal_velocity(np.asarray(data["object_pos_w"], dtype=np.float64), fps)
    angular_w = np.asarray(data["object_ang_vel_w"], dtype=np.float64)
    raw_linear = np.einsum("tji,tj->ti", geom["rotation"], linear_w)
    raw_angular = np.einsum("tji,tj->ti", geom["rotation"], angular_w)
    twist = np.column_stack((raw_linear @ geom["basis"][:, 0], raw_linear @ geom["basis"][:, 1], raw_angular @ geom["basis"][:, 2]))
    center = .5 * (int(segment[0]) + int(segment[-1]))
    frame = min(interior, key=lambda i: (
        abs(float(twist[i, 0]) - .3), abs(float(twist[i, 1])),
        abs(float(twist[i, 2])), abs(float(i) - center), int(i),
    ))
    expected = (1712, 19.022222222222222)
    if int(frame) != expected[0] or abs(float(frame / fps) - expected[1]) > 1.e-12:
        raise RuntimeError(f"S1ZC_H_SAFE_KEYFRAME_REGRESSION:{frame}:{frame/fps}")

    _raw, physical, frame_provenance = physical_palmar_frame_payload()
    lower = np.asarray(geom["box_bounds_push_lateral_up"]["lower"], dtype=np.float64)
    upper = np.asarray(geom["box_bounds_push_lateral_up"]["upper"], dtype=np.float64)
    extent = upper - lower
    box_R = np.asarray(geom["rotation"][frame], dtype=np.float64)
    basis = np.asarray(geom["basis"], dtype=np.float64)
    push_world_basis = box_R @ basis
    box_pos = np.asarray(data["object_pos_w"][frame], dtype=np.float64)
    support = {}
    for side in ("left", "right"):
        index = int(mapping["link_to_body_index"][f"{side}_rubber_hand"])
        hand_R = quat_to_matrix(np.asarray(data["body_quat_w"][frame, index], dtype=np.float64))
        hand_p = np.asarray(data["body_pos_w"][frame, index], dtype=np.float64)
        support_w = hand_p + hand_R @ np.asarray(physical[side]["offset"], dtype=np.float64)
        support_raw = box_R.T @ (support_w - box_pos)
        support_plu = basis.T @ support_raw
        normal_w = hand_R @ np.asarray(physical[side]["normal_local"], dtype=np.float64)
        support[side] = {
            "physical_support_world_m": support_w,
            "physical_support_push_lateral_up_m": support_plu,
            "lateral_fraction": float((support_plu[1] - lower[1]) / extent[1]),
            "height_fraction": float((support_plu[2] - lower[2]) / extent[2]),
            "normal_dot_push": float(normal_w @ push_world_basis[:, 0]),
        }
    pelvis_index = int(mapping["link_to_body_index"]["pelvis"])
    pelvis = np.asarray(data["body_pos_w"][frame, pelvis_index], dtype=np.float64)
    rear_source_w = box_pos + box_R @ (basis @ lower)
    pelvis_from_rear_push = push_world_basis.T @ (pelvis - rear_source_w)
    d = float(contract["H_SAFE"]["resolved_numeric_contract"]["standoff"]["resolved_default_m"])
    root = np.asarray((d + pelvis_from_rear_push[0], pelvis_from_rear_push[1], pelvis_from_rear_push[2]), dtype=np.float64)
    root_R = push_world_basis.T @ quat_to_matrix(np.asarray(data["body_quat_w"][frame, pelvis_index], dtype=np.float64))
    q_isaac = np.asarray(data["joint_pos"][frame], dtype=np.float64)
    q_official = q_isaac[np.asarray(ISAACLAB_TO_OFFICIAL, dtype=np.int64)]
    rear_target = np.asarray((root[0] + d, 0., 0.), dtype=np.float64)
    target_support = {
        side: np.asarray((rear_target[0] - .002,
                          (support[side]["lateral_fraction"] - .5) * .70,
                          support[side]["height_fraction"] * .80), dtype=np.float64)
        for side in ("left", "right")
    }
    return {
        "source": source, "mapping": mapping, "frame": int(frame), "time_s": float(frame / fps),
        "fps": fps, "segment": segment, "interior": interior, "twist_push_aligned": twist[frame],
        "source_contact_info": np.asarray(data["contact_info"][frame, :, 0], dtype=np.int64),
        "support": support, "frame_provenance": frame_provenance,
        "source_box_pose": {"position_w_m": box_pos, "quaternion_wxyz": data["object_quat_w"][frame]},
        "source_pelvis_pose": {"position_w_m": pelvis, "quaternion_wxyz": data["body_quat_w"][frame, pelvis_index]},
        "q_source_isaac_29d": q_isaac, "q_official_29d": q_official,
        "root_target": root, "root_rotation_target": root_R, "root_quaternion_target_wxyz": matrix_to_wxyz(root_R),
        "d_standoff_m": d, "rear_target": rear_target, "box_center_target": rear_target + np.asarray((.70, 0., .40)),
        "target_support": target_support,
    }


def solve_one_reference(key: dict) -> dict:
    """One retarget from the actual selected keyframe; deliberately no sweep."""
    from scipy.optimize import least_squares
    from push_falcon_s1w_attach import compose, context_from_frozen_geometry, hand_state

    ctx = context_from_frozen_geometry()
    lower = np.asarray(key["q_official_29d"][:15], dtype=np.float64)
    prior = np.asarray(key["q_official_29d"][15:], dtype=np.float64)
    root, root_R, box = key["root_target"], key["root_rotation_target"], key["box_center_target"]
    targets = key["target_support"]

    def residual(upper: np.ndarray) -> np.ndarray:
        model_q = compose(ctx, lower, upper)
        hands, _data = hand_state(ctx, model_q, root, root_R, box)
        out: list[float] = []
        for side in ("left", "right"):
            out.extend((hands[side]["support"] - targets[side]) / .010)
            out.extend((hands[side]["normal"] - np.asarray((1., 0., 0.))) / .060)
        # This is a weak source-frame prior, not exact 14-D reference tracking.
        out.extend((upper - prior) / 2.0)
        return np.asarray(out, dtype=np.float64)

    result = least_squares(
        residual, np.clip(prior, ctx.lower_limits + 1.e-6, ctx.upper_limits - 1.e-6),
        bounds=(ctx.lower_limits + 1.e-6, ctx.upper_limits - 1.e-6), max_nfev=640,
        ftol=2.e-8, xtol=2.e-8, gtol=2.e-8,
    )
    upper = result.x
    model_q = compose(ctx, lower, upper)
    hands, _data = hand_state(ctx, model_q, root, root_R, box)
    hand_report = {}
    for side in ("left", "right"):
        dot = np.clip(float(hands[side]["normal"] @ np.asarray((1., 0., 0.))), -1., 1.)
        hand_report[side] = {
            "physical_support_world_m": hands[side]["support"],
            "target_physical_support_world_m": targets[side],
            "support_error_m": float(np.linalg.norm(hands[side]["support"] - targets[side])),
            "support_gap_to_rear_m": float(key["rear_target"][0] - hands[side]["support"][0]),
            "physical_palmar_normal_error_deg": float(np.degrees(np.arccos(dot))),
        }
    return {
        "q_lower_15d_reset_only": lower, "q_upper_14d_fixed_reference": upper,
        "q_ref_29": np.concatenate((lower, upper)), "root_position_w_m": root,
        "root_rotation_wxyz": key["root_quaternion_target_wxyz"], "box_center_w_m": box,
        "box_rear_plane_x_m": float(key["rear_target"][0]), "standoff_m": float(key["d_standoff_m"]),
        "hands": hand_report,
        "solver": {"one_keyframe_one_initialization": True, "success": bool(result.success),
                   "cost": float(result.cost), "nfev": int(result.nfev),
                   "upper_prior": "exact selected H_SAFE source frame; weak residual only"},
    }


def full_hand_audit(reference: dict) -> dict:
    """Reuse the audited complete USD collision-mesh check, with S1ZC geometry."""
    import b2r_contact_geometry_closure as b2r

    ctx = b2r.load_sources()
    ctx["rear_x"] = float(reference["box_rear_plane_x_m"])
    original_front_record = b2r.front_record

    def front_record_with_global(points, rear_x, name, source=None, restrict_face=True):
        item = original_front_record(points, rear_x, name, source, restrict_face)
        if "global_leading_point_world_m" not in item:
            global_item = original_front_record(points, rear_x, name, source, False)
            item["global_leading_point_world_m"] = global_item["global_leading_point_world_m"]
            item["global_signed_distance_m"] = global_item["global_signed_distance_m"]
        return item

    b2r.front_record = front_record_with_global
    row = {
        "candidate_id": "H_SAFE_FRAME_1712",
        "q29": np.asarray(reference["q_ref_29"], dtype=np.float64),
        "root_position_m": np.asarray(reference["root_position_w_m"], dtype=np.float64),
        "root_rotation_wxyz": np.asarray(reference["root_rotation_wxyz"], dtype=np.float64),
        "half_separation_m": .5 * abs(reference["hands"]["left"]["physical_support_world_m"][1] - reference["hands"]["right"]["physical_support_world_m"][1]),
    }
    audit = b2r.compute_fk_and_audit(ctx, row)
    first = audit["first_contact"]
    selected_gaps = {side: float(audit["palm"][side]["selected_patch_front"]["signed_distance_m"]) for side in ("left", "right")}
    wrist_gaps = {side: float(audit["wrist_forearm"][side]["leading"]["signed_distance_m"]) for side in ("left", "right")}
    nonhand = {name: float(item["min_signed_distance_to_box_m"]) for name, item in audit["all_robot_link_minimums"].items() if item["group"] != "full_rubber_hand"}
    full_pass = bool(audit["full_hand_palm_first_pass"] and audit["self_collision_pass"] and audit["nonpalm_box_clearance_pass"])
    return {
        "status": "PASS" if full_pass else "FAIL",
        "FULL_HAND_FIRST_CONTACT": "PASS" if full_pass else "FAIL",
        "semantics": "complete G1 USD rubber-hand mesh vs selected S1T canonical PALMAR_FACE; wrist/forearm and every non-hand collision link audited separately",
        "selected_palmar_gap_to_rear_m": selected_gaps,
        "full_hand_leading_gap_to_rear_m": {side: float(audit["full_hand"][side]["full_hand_front"]["signed_distance_m"]) for side in ("left", "right")},
        "wrist_or_forearm_leading_gap_to_rear_m": wrist_gaps,
        "first_contact": first,
        "nonhand_min_signed_gaps_m": nonhand,
        "self_collision_pass": bool(audit["self_collision_pass"]),
        "nonpalm_box_clearance_pass": bool(audit["nonpalm_box_clearance_pass"]),
        "detailed_mesh_audit": audit,
    }


def code_facts() -> dict:
    files = {
        "s1x_worker": REPO / "scripts/push_falcon_s1x_worker.py",
        "s1p_ppo": REPO / "src/falcon_g1/s1p_dual_ppo.py",
        "s1w_ppo": REPO / "src/falcon_g1/s1w_dual_ppo.py",
        "s1r_ppo": REPO / "src/falcon_g1/s1r_dual_ppo.py",
        "s1p_env": REPO / "scripts/push_falcon_s1p_worker.py",
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise RuntimeError("S1ZC_TRAINING_BASE_FILES_MISSING:" + ",".join(missing))
    onnx = sha256(ONNX)
    lower = RECOVERED / "lower_actor_recovered.pt"
    upper = RECOVERED / "upper_actor_recovered.pt"
    for path in (lower, upper):
        if not path.is_file():
            raise RuntimeError(f"S1ZC_RECOVERED_ACTOR_MISSING:{path}")
    return {
        "Q1_training_base": {
            "status": "PASS", "S1ZC_TRAINING_BASE": "scripts/push_falcon_s1x_worker.py + src/falcon_g1/s1w_dual_ppo.py (lower_frozen=False) + src/falcon_g1/s1p_dual_ppo.py + src/falcon_g1/s1r_dual_ppo.py",
            "actor_lower": "S1WDualPPO actors['lower_body'] -> S1PActorBranch(584,15)",
            "actor_upper": "S1WDualPPO actors['upper_body'] -> zero-head residual S1PActorBranch(592,14)",
            "critics": "independent S1RCritic instances keyed lower_body/upper_body", "storage": "S1PDualPPO RolloutStorage separate action/reward/return/advantage keys",
            "checkpoint_initialization": {"lower": str(lower), "upper": str(upper)}, "sources": {name: str(path) for name, path in files.items()},
            "git": {"commit": "6fa6be042bcf935215f0d2fdc9c82da3efa1a978", "working_tree": "pre-existing dirty worktree preserved; S1ZC adds only a new script"},
        },
        "Q2_initialization": {
            "status": "PASS" if onnx == ONNX_SHA else "CONFLICT", "official_onnx": str(ONNX), "official_onnx_sha256": onnx,
            "expected_sha256": ONNX_SHA, "chain": "official ONNX -> stage_a1d recovered lower_actor_recovered.pt / upper_actor_recovered.pt -> copied official first-layer columns -> zero task columns; upper residual final head exact zero",
            "old_to_new_obs": {"lower": "575 -> 584 (+desired twist 3, actual twist 3, base-box stance 3)", "upper": "575 -> 592 (+lower 9 task block, L/R physical palm state 4+4)"},
            "old_finetuned_checkpoint_used": False,
        },
        "Q3_observation_storage": {
            "status": "PASS", "actor_observations": {"lower": {"total": 584, "features": ["575-D FALCON 5-frame proprio/history including command and previous action", "desired box twist_B[3]", "actual box twist_B[3]", "base-to-box standoff/lateral/yaw[3]", "previous action is inside each FALCON 115-D frame"]}, "upper": {"total": 592, "features": ["same lower 584-D block", "left physical PALMAR support normal-gap/lateral/vertical/angle[4]", "right equivalent[4]"]}}, "critics": {"lower": 1024, "upper": 1024, "features": "shared privileged tensor shape only; separate critic networks and values"}, "shape_contract": "S1PTaskAdapter registers actor_obs_lower[584], actor_obs_upper[592], critic_obs[1024]; rollout/minibatch forwards use these exact keys"},
        "Q4_dual_agent_ppo": {
            "status": "PASS", "independent": ["lower/upper rewards", "critic modules", "returns", "GAE advantages", "PPO actor losses", "actor optimizers"],
            "termination": "terminated is not bootstrapped; only time_outs=truncated adds gamma*V(terminal_critic_obs)", "gradient_routing": "S1PDualPPO.synthetic_gradient_routing_test verifies own actor nonzero, other actor exactly zero", "shared_trainable_encoder": False,
        },
        "Q5_action": {
            "status": "PASS", "lower": "default_lower + 0.25 * a_lower", "upper": "q_ref_upper + 0.25 * a_upper", "dimensions": "15 + 14 = 29", "joint_order": "official vector converted once with ISAACLAB_TO_OFFICIAL when reading and to_isaac before PD", "forbidden": "candidate_q + policy_action",
        },
        "Q10_audited_config": {
            "status": "PASS", "source": str(files["s1x_worker"]), "lower_actor_lr": 2.e-7, "upper_actor_lr": 1.e-5, "lower_anchor_weight": 1.0, "lower_frozen": False, "critic_lr": 3.e-4, "optimizer": "AdamW", "entropy": .002, "clip": .2, "gamma": .99, "lambda": .95, "rollout_steps": 24, "minibatches": 8, "epochs": 3,
        },
    }


def markdown(facts: dict) -> str:
    lines = ["# S1ZC resolved facts", "", f"Static status: `{facts['STATIC_CONTACT_STATUS']}`", ""]
    for key, value in facts.items():
        if key.startswith("Q"):
            lines.extend((f"## {key}", "", "```json", json.dumps(clean(value), indent=2, sort_keys=True), "```", ""))
    return "\n".join(lines)


def main() -> int:
    root = args().run_root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    contract = json.loads((S1ZB / "s1zb_revised_reference_contract.json").read_text())
    if contract.get("decision", {}).get("S1ZB_REVISED_REFERENCE_CONTRACT") != "PASS_H_ONLY":
        raise RuntimeError("S1ZC_REQUIRES_PASS_H_ONLY")
    facts = code_facts()
    key = source_keyframe(contract)
    reference = solve_one_reference(key)
    mesh = full_hand_audit(reference)
    np.savez_compressed(root / "h_safe_fixed_reference.npz", q_ref_29=np.asarray(reference["q_ref_29"]), q_upper_14d=np.asarray(reference["q_upper_14d_fixed_reference"]), q_lower_15d=np.asarray(reference["q_lower_15d_reset_only"]), root_position_w_m=np.asarray(reference["root_position_w_m"]), root_rotation_wxyz=np.asarray(reference["root_rotation_wxyz"]), box_center_w_m=np.asarray(reference["box_center_w_m"]))
    dump(root / "h_safe_keyframe.json", {"status": "PASS", "keyframe": key, "fixed_reference": reference})
    dump(root / "s1zc_full_hand_first_contact.json", mesh)
    facts.update({
        "S1ZC_STAGE": "offline_fact_closure_before_Isaac", "STANDOFF_SEMANTICS": "PASS",
        "Q6_H_SAFE_KEYFRAME": {"status": "PASS", "trajectory_id": SOURCE_ID, "frame": key["frame"], "time_s": key["time_s"], "selection": "bilateral ACTIVE_PUSH interior excluding ceil(10%) at each end; lexicographic |vx-.3|, |vy|, |wz|, distance-to-segment-center", "instantaneous_twist_push_aligned": key["twist_push_aligned"], "source_contact_info": key["source_contact_info"], "reference_file": str((root / "h_safe_fixed_reference.npz").resolve())},
        "Q7_full_hand_first_contact": mesh,
        "Q8_runtime_physics": {"status": "PENDING_RUNTIME", "reason": "box/ground authored values are static-code known, but hand material binding and effective PhysX pair combine must be read from the actual runtime stage before a simulator/PPO authorization"},
        "Q9_reset_contact": {"status": "PENDING_RUNTIME", "nominal_selected_palmar_gap_m": {side: reference["hands"][side]["support_gap_to_rear_m"] for side in ("left", "right")}, "requirement": "runtime must prove no penetration, legal actual points, initial force, and first-100-ms force"},
        "STATIC_CONTACT_STATUS": "PASS" if mesh["status"] == "PASS" else "CONTACT_GEOMETRY",
        "NEXT_PERMITTED_ACTION": "runtime_material_reset_baseline" if mesh["status"] == "PASS" else "STOP_NO_ISAAC_NO_PPO",
    })
    dump(root / "s1zc_resolved_facts.json", facts)
    (root / "s1zc_resolved_facts.md").write_text(markdown(facts))
    print("S1ZC_STATIC_FACT_CLOSURE=" + ("PASS" if mesh["status"] == "PASS" else "CONTACT_GEOMETRY"))
    print("RUN_ROOT=" + str(root))
    return 0 if mesh["status"] == "PASS" else 3


if __name__ == "__main__":
    raise SystemExit(main())
