#!/usr/bin/env python3
"""Prepare/finalize V0's VOFA-style G1 local executor audit.

The only geometry calculation is an offline re-audit of the already saved,
collision-free B2 s=.18 state.  It does not call IK, contact acquisition,
locomotion, or PPO.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
OFFICIAL_ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
OFFICIAL_ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
AUTHORITATIVE_B2R = RUNS / "b2r_contact_geometry_closure_20260812_104500"
HISTORICAL_B2 = RUNS / "stage_b2_contact_geometry_blocker_resolution_20260812_092000/phase_analysis.json"
CONFIG_SOURCE = REPO / "configs/vofa_g1/rear_bimanual_teacher.yaml"
BOX_DIMS = np.asarray((1.40, 0.70, 0.80), dtype=np.float64)
BOX_MASS_KG = 5.0
BOX_MU = 0.15
FULL_HAND_PRECONTACT_GAP_M = 0.010
FROZEN_STANDOFF_M = 0.195997


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, str) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def write_yaml(path: Path, payload) -> None:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(yaml.safe_dump(clean(payload), sort_keys=False))
    temporary.replace(path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def now_name() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def require_assets() -> None:
    for path in (AUTHORITATIVE_B2R, HISTORICAL_B2, FROZEN_USD, URDF, OFFICIAL_ONNX, CONFIG_SOURCE):
        if not path.exists():
            raise RuntimeError(f"V0_REQUIRED_ASSET_MISSING:{path}")
    if file_sha256(OFFICIAL_ONNX) != OFFICIAL_ONNX_SHA:
        raise RuntimeError("V0_OFFICIAL_ONNX_SHA_MISMATCH")


def upstream_audit() -> dict:
    """Record only publicly confirmable VOFA information and uncertainty."""

    return {
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "paper": {
            "title": "Vision-Based Whole-Body Mobile Manipulation via High-Low Hierarchical Learning",
            "arxiv": "https://arxiv.org/abs/2605.01518v4",
            "version": "v4",
            "version_date": "2026-07-21",
            "venue": "IROS 2026",
            "control_frequency": {
                "high_level_hz": 50,
                "low_level_falcon_hz": 50,
                "source": "paper v4",
            },
            "frozen_low_level_relationship": {
                "description": "FALCON is pretrained for 10k PPO epochs, then frozen while VOFA learns the high-level policy.",
                "source": "paper v4",
            },
            "teacher_actor_observation": {
                "dimension": 56,
                "fields": [
                    ["end_effector_object_relative_position", 9],
                    ["object_orientation", 3],
                    ["arm_dof_position", 10],
                    ["arm_dof_velocity", 10],
                    ["base_linear_velocity", 3],
                    ["base_angular_velocity", 3],
                    ["projected_gravity", 3],
                    ["relative_goal_position", 2],
                    ["last_high_level_action", 13],
                ],
                "source": "paper v4 observation table",
            },
            "privileged_critic_observation": {
                "dimension": 84,
                "description": "Teacher actor observation plus object contact, CoM, mass, dimensions, linear and angular velocity privileged state.",
                "source": "paper v4 observation table",
            },
            "high_level_action": {
                "dimension": 13,
                "physical_meaning": "Paper text routes a high-level command through frozen FALCON lower-body command variables and upper-body residual arm action.",
                "per_index_order_status": "NOT_PUBLICLY_RESOLVABLE: training code is not released; no G1 inference is made from Booster T1 dimensions.",
            },
            "low_level_falcon_command": {
                "description": "Paper describes lower command variables as root linear/angular velocity, walking mode, root height, and waist yaw; upper command is a reference posture plus residual behavior.",
                "source": "paper v4",
            },
            "reward": {
                "confirmed_terms": {
                    "bilateral_reach_harmonic": 1.25,
                    "object_goal_push": 2.5,
                    "head_tracking": 1.0,
                    "alignment": 2.0,
                    "command_smoothness_penalty": -1.0,
                    "object_balance_penalty": -0.5,
                    "upper_joint_action_penalty": -0.5,
                },
                "source": "paper v4 reward table",
            },
            "domain_randomization": {
                "box_mass_kg": [1.0, 8.0],
                "friction": [0.1, 1.0],
                "object_goal_sampling": "paper-specific object/goal pose ranges",
                "visual_randomization": "camera perturbation and depth noise for its student policy",
                "source": "paper v4",
            },
        },
        "upstream_repository": {
            "url": "https://github.com/ut-amrl/VOFA",
            "default_branch": "main",
            "observed_commit": "0354c0960a9f5acb824cf6885b57a7e8333401e5",
            "observed_commit_date": "2026-07-23",
            "observed_contents": [".gitignore", "README.md", "docs", "requirements"],
            "training_environment_policy_code_present": False,
            "repository_statement": "README documents project materials as to be released.",
            "UPSTREAM_VOFA_TRAINING_CODE": "NOT_RELEASED",
        },
        "official_model_link": {
            "repository_or_project_explicit_link": None,
            "huggingface_access_status": "NOT_DISCOVERED_OR_ACCESS_TIMEOUT",
            "metadata_or_tensor_dims_inspected": False,
            "booster_t1_checkpoint_loaded_into_g1": False,
            "reason": "No explicit official model link was present in the observed repository; a Hugging Face access probe did not return usable metadata. No checkpoint is guessed or loaded.",
        },
        "g1_port_decision": "PAPER_BASED_PRIVILEGED_TEACHER_PORT_ONLY; no visual/depth student and no Booster checkpoint reuse",
    }


def _load_contact_semantics() -> dict:
    """Reinterpret one saved s=.18 pose using full-rubber-hand contact semantics."""

    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import b2r_contact_geometry_closure as closure

    phase = json.loads(HISTORICAL_B2.read_text())
    saved = phase["precontact_reset"]
    row = {
        "candidate_id": "B2_S018_REUSED_FULL_RUBBER_HAND_PRECONTACT",
        "half_separation_m": 0.18,
        "q29": saved["q29"],
        "root_position_m": saved["root_position_m"],
        "root_rotation_wxyz": saved["root_rotation_wxyz"],
    }
    context = closure.load_sources()
    frozen_rear_x = float(context["rear_x"])
    frozen_audit = closure.compute_fk_and_audit(context, row)
    frozen_leads = {
        side: frozen_audit["full_hand"][side]["full_hand_front"]["contact_point_world_m"]
        for side in ("left", "right")
    }
    if any(value is None for value in frozen_leads.values()):
        raise RuntimeError("V0_FULL_RUBBER_HAND_FACE_LEADING_POINT_MISSING")
    counterfactual_rear_x = max(float(np.asarray(point)[0]) for point in frozen_leads.values()) + FULL_HAND_PRECONTACT_GAP_M
    required_rear_plane_shift_m = counterfactual_rear_x - frozen_rear_x
    frozen_standoff = float(frozen_audit["feet_box_standoff_m"])
    # This second audit quantifies the otherwise-forbidden standoff increase.
    # It is a diagnostic only and is never used as the current task reset.
    context["rear_x"] = counterfactual_rear_x
    counterfactual_audit = closure.compute_fk_and_audit(context, row)
    context["rear_x"] = frozen_rear_x
    sides = {}
    full_hand_gap_pass_at_frozen_standoff = True
    all_nonhand_clearance_pass_at_frozen_standoff = True
    for side in ("left", "right"):
        full = frozen_audit["full_hand"][side]["full_hand_front"]
        patch = frozen_audit["palm"][side]["selected_patch_front"]
        wrist = frozen_audit["wrist_forearm"][side]["leading"]
        hand_gap = float(full["signed_distance_m"])
        full_hand_gap_pass_at_frozen_standoff = (
            full_hand_gap_pass_at_frozen_standoff and hand_gap >= FULL_HAND_PRECONTACT_GAP_M - 1.0e-6
        )
        wrist_gap = frozen_audit["wrist_forearm"][side]["min_signed_distance_to_box_m"]
        all_nonhand_clearance_pass_at_frozen_standoff = (
            all_nonhand_clearance_pass_at_frozen_standoff and float(wrist_gap) > 0.0
        )
        counterfactual_full = counterfactual_audit["full_hand"][side]["full_hand_front"]
        sides[side] = {
            "allowed_hand_link": f"{side}_rubber_hand",
            "allowed_collision_shape_id": frozen_audit["full_hand"][side]["leading_shape_id"],
            "allowed_collision_prim": full["source_prim"],
            "full_hand_leading_support": full,
            "full_hand_precontact_signed_distance_m": hand_gap,
            "required_full_hand_precontact_gap_m": FULL_HAND_PRECONTACT_GAP_M,
            "selected_old_calibrated_patch_leading_support": patch,
            "selected_old_patch_signed_distance_m": float(patch["signed_distance_m"]),
            "full_hand_ahead_of_old_patch_mm": 1000.0 * float(
                patch["signed_distance_m"] - full["signed_distance_m"]
            ),
            "calibrated_anchor_xyz_world_m": frozen_audit["palm"][side]["calibrated_anchor_xyz_world_m"],
            "normal_error_to_plus_x_deg": frozen_audit["palm"][side]["normal_error_to_plus_x_deg"],
            "distal_error_to_minus_z_deg": frozen_audit["palm"][side]["distal_error_to_minus_z_deg"],
            "selected_patch_z_min_max_m": frozen_audit["palm"][side]["selected_patch_z_min_max_m"],
            "full_hand_leading_z_world_m": float(full["contact_point_world_m"][2]),
            "wrist_forearm_leading": wrist,
            "wrist_forearm_min_signed_distance_to_box_m": wrist_gap,
            "elbow_leading": frozen_audit["wrist_forearm"][side]["elbow"]["leading"],
            "counterfactual_standoff_increase_only": {
                "full_hand_signed_distance_m": float(counterfactual_full["signed_distance_m"]),
                "available_for_reset": False,
            },
        }
    nonhand = {
        key: value
        for key, value in frozen_audit["all_robot_link_minimums"].items()
        if value["group"] != "full_rubber_hand"
    }
    nonhand_min = min(nonhand.values(), key=lambda value: float(value["min_signed_distance_to_box_m"]))
    all_nonhand_clearance_pass_at_frozen_standoff = all_nonhand_clearance_pass_at_frozen_standoff and all(
        float(value["min_signed_distance_to_box_m"]) > 0.0 for value in nonhand.values()
    )
    accepted = bool(
        frozen_audit["joint_limits_pass"]
        and frozen_audit["self_collision_pass"]
        and frozen_audit["standoff_pass"]
        and full_hand_gap_pass_at_frozen_standoff
        and all_nonhand_clearance_pass_at_frozen_standoff
    )
    full_contact_z_note = (
        "The historical calibrated selected-patch target remains z=0.72 m. "
        "The literal full-mesh leading support point has its recorded mesh z; "
        "future contact tracking must use the legal full-hand support surface, "
        "not relabel that leading mesh point as a central-patch z=0.72 target."
    )
    return {
        "stage": "V0_VOFA_G1_LOCAL_EXECUTOR_AUDIT",
        "authoritative_prior_geometry": {
            "run_root": str(AUTHORITATIVE_B2R),
            "status": "FAIL_NO_LEGAL_Z072_FULL_HAND_PALM_FIRST_CONTACT",
            "classification": "GEOMETRY_CONTACT_DEFINITION_BLOCKER",
            "frozen_constraints": [
                "no repeat s=.12-.24 manifold",
                "no contact acquisition",
                "no fixed-q/residual training",
                "no contact-z change",
                "no feet-box-standoff shortening",
            ],
        },
        "asset_provenance": {
            "frozen_g1_usd": str(FROZEN_USD),
            "frozen_g1_usd_sha256": file_sha256(FROZEN_USD),
            "g1_urdf": str(URDF),
            "g1_urdf_sha256": file_sha256(URDF),
            "usd_collision_geometry": str(closure.USD_COLLISION_JSON),
            "physical_palm_frame": str(closure.FRAME_JSON),
            "official_falcon_g1_config": str(FALCON / "sim2real/config/g1/g1_29dof_falcon.yaml"),
            "official_falcon_force_control_config": str(FALCON / "humanoidverse/config/robot/g1/g1_29dof_waist_fakehand.yaml"),
        },
        "intended_end_effector_evidence": {
            "left_shape": "shape_0030 is the mesh collision geometry for link left_rubber_hand",
            "right_shape": "shape_0038 is the mesh collision geometry for link right_rubber_hand",
            "urdf": "Both rubber-hand links have their actual rubber-hand STL as collision geometry and are children of wrist-yaw links.",
            "official_falcon": "g1_29dof_falcon.yaml names left_rubber_hand/right_rubber_hand as hand links; humanoidverse force_control applies force to those same links.",
            "decision": "Asset evidence is sufficient to define only these two full rubber-hand colliders as ALLOWED_HAND_CONTACT. Wrist, forearm, elbow, torso, pelvis, and legs remain illegal.",
        },
        "saved_pose_provenance": {
            "source": str(HISTORICAL_B2),
            "source_status": saved["status"],
            "source_description": saved["source"],
            "half_separation_m": 0.18,
            "calibrated_patch_contact_z_reference_m": 0.72,
            "q29_official": row["q29"],
            "root_position_m": row["root_position_m"],
            "root_rotation_wxyz": row["root_rotation_wxyz"],
        },
        "real_box_precontact_contract": {
            "dimensions_m": BOX_DIMS,
            "mass_kg": BOX_MASS_KG,
            "ground_friction": BOX_MU,
            "collision_enabled": True,
            "kinematic_enabled": False,
            "rear_plane_world_x_m": frozen_rear_x,
            "full_rubber_hand_leading_surface_gap_m": FULL_HAND_PRECONTACT_GAP_M,
            "precontact_definition": "A legal reset would require the most-forward eligible point of either allowed full rubber-hand collision mesh to be +10 mm outside the rear plane.",
            "frozen_feet_standoff_min_m": FROZEN_STANDOFF_M,
            "actual_feet_standoff_m": frozen_standoff,
            "feet_standoff_not_shortened": bool(frozen_standoff >= FROZEN_STANDOFF_M),
            "full_hand_precontact_pass_at_frozen_standoff": full_hand_gap_pass_at_frozen_standoff,
            "counterfactual_required_rear_plane_world_x_m": counterfactual_rear_x,
            "counterfactual_required_rear_plane_shift_m": required_rear_plane_shift_m,
            "counterfactual_standoff_m": float(counterfactual_audit["feet_box_standoff_m"]),
            "counterfactual_changes_frozen_standoff": True,
            "counterfactual_usable_for_v0": False,
        },
        "per_hand": sides,
        "all_nonhand_robot_link_minimums": nonhand,
        "closest_illegal_robot_geometry": nonhand_min,
        "joint_limits_pass": frozen_audit["joint_limits_pass"],
        "self_collision_pass": frozen_audit["self_collision_pass"],
        "self_collision_pairs": frozen_audit["self_collision_pairs"],
        "full_hand_gap_pass_at_frozen_standoff": full_hand_gap_pass_at_frozen_standoff,
        "all_nonhand_box_clearance_pass_at_frozen_standoff": all_nonhand_clearance_pass_at_frozen_standoff,
        "FULL_RUBBER_HAND_CONTACT_ACCEPTABLE": "YES" if accepted else "NO",
        "CONTACT_SEMANTICS_DECISION_REQUIRED": "NO",
        "interpretation": {
            "result": (
                "The saved s=.18 collision-free pose has a lawful full-rubber-hand precontact at the frozen standoff."
                if accepted else
                "At the frozen feet-box standoff, the full rubber-hand mesh is already 20.92-20.94 mm through the rear plane. Achieving the required +10 mm full-hand precontact would move the rear plane +30.94 mm and change the frozen standoff. That counterfactual is recorded but not adopted."
            ),
            "z_contract_caveat": full_contact_z_note,
            "not_proven": [
                "dynamic push capability",
                "bilateral contact persistence",
                "box velocity tracking",
                "wrist/forearm collision tolerance",
            ],
        },
    }


def interface_audit() -> dict:
    sys.path[:0] = [str(REPO / "src")]
    from falcon_g1.vofa_g1_local_executor import interface_schema

    schema = interface_schema()
    schema.update({
        "stage": "V0_VOFA_G1_LOCAL_EXECUTOR_AUDIT",
        "official_onnx": str(OFFICIAL_ONNX),
        "official_onnx_sha256": file_sha256(OFFICIAL_ONNX),
        "official_falcon_commit": "a967a6d8494f57777cf8d266a644ac8e45833301",
        "g1_action_order_provenance": str(REPO / "src/falcon_g1/cp1_policy.py"),
        "action_to_falcon_mapping": {
            "high_level_action": "[delta_vx, delta_vy, delta_wz, delta_q_upper[14]]",
            "nominal_straight_command": [0.3, 0.0, 0.0],
            "frozen_lower_base": "official ONNX consumes its ordinary 575-D history with the residualized vx/vy/wz command.",
            "upper_reference": "legal full-rubber-hand reference provider yields q_upper_ref; high delta_q_upper offsets it; official ONNX upper residual is then added with action_scale=0.25.",
            "walking_mode_root_height_waist": "left at FALCON default values; the high-level action has no control channel for them.",
            "no_onnx_modification": True,
        },
        "contact_reference_provider": {
            "name": "full_rubber_hand_support_surface_reference",
            "allowed_links": ["left_rubber_hand", "right_rubber_hand"],
            "forbidden_links": ["wrist", "forearm", "elbow", "torso", "pelvis", "knee", "shin", "thigh"],
            "old_selected_calibrated_patch_is_literal_first_contact_requirement": False,
            "future_runtime_contract": "derive legal hand support/contact state from full collision meshes against the current box frame; do not use an arbitrary selected patch as a first-contact gate.",
        },
        "reward_interface": {
            "implemented_without_tuning": [
                "bilateral reach harmonic mean",
                "object-goal push",
                "command smoothness",
                "object balance",
                "upper action penalty",
            ],
            "reserved_project_terms": ["local goal yaw error", "template violation", "illegal non-hand box collision"],
        },
        "training_started": False,
    })
    return schema


def resolved_config(contact: dict, interface: dict) -> dict:
    import yaml

    config = yaml.safe_load(CONFIG_SOURCE.read_text())
    config["run_contract"] = {
        "official_onnx": str(OFFICIAL_ONNX),
        "official_onnx_sha256": file_sha256(OFFICIAL_ONNX),
        "frozen_g1_usd": str(FROZEN_USD),
        "contact_semantics": "ALLOWED_HAND_CONTACT = full left/right rubber-hand collision meshes only",
        "precontact_rear_plane_world_x_m": contact["real_box_precontact_contract"]["rear_plane_world_x_m"],
        "precontact_full_hand_gap_m": FULL_HAND_PRECONTACT_GAP_M,
        "full_rubber_hand_contact_acceptable": contact["FULL_RUBBER_HAND_CONTACT_ACCEPTABLE"],
        "teacher_actor_dim": interface["teacher_actor"]["dimension"],
        "critic_dim": interface["privileged_critic"]["dimension"],
        "high_action_dim": interface["high_action"]["dimension"],
        "smoke_only": True,
        "ppo_started": False,
    }
    return config


def smoke_input(contact: dict) -> dict:
    markers = {}
    for side, item in contact["per_hand"].items():
        markers[side] = {
            "selected_patch": item["selected_old_calibrated_patch_leading_support"]["contact_point_world_m"],
            "full_hand_lead": item["full_hand_leading_support"]["contact_point_world_m"],
            "wrist_chain": item["wrist_forearm_leading"]["contact_point_world_m"],
        }
    saved = contact["saved_pose_provenance"]
    return {
        "q29_official": saved["q29_official"],
        "root_position_m": saved["root_position_m"],
        "root_rotation_wxyz": saved["root_rotation_wxyz"],
        "box_rear_plane_world_x_m": contact["real_box_precontact_contract"]["rear_plane_world_x_m"],
        "box_dimensions_m": BOX_DIMS,
        "markers": markers,
    }


def report_markdown(run_root: Path, upstream: dict, contact: dict, interface: dict, smoke: dict | None) -> str:
    status = smoke.get("status") if smoke else "PENDING"
    rows = [
        (
            "Frozen FALCON after 10k pretraining epochs; high-level learned above it",
            "Exact G1 official ONNX remains frozen, SHA256 pinned; no Booster checkpoint reuse",
            "The released VOFA repository has no training code/model interface and Booster T1 tensors cannot be loaded into G1 safely.",
        ),
        (
            "56-D teacher actor / 84-D privileged critic on Booster T1",
            f"67-D G1 teacher actor / {interface['privileged_critic']['dimension']}-D critic; complete field schema is in vofa_to_g1_interface.json",
            "G1 has 14 upper DOFs and the planner needs explicit local-goal/template ownership.",
        ),
        (
            "13-D high-level action; exact index order not released",
            "17-D [delta_vx, delta_vy, delta_wz, delta_q_upper(14)]",
            "The code-confirmed G1 FALCON contract exposes vx/vy/wz command fields and a 14-D upper reference/residual chain.",
        ),
        (
            "Frozen FALCON command abstraction",
            "575-D history -> frozen ONNX -> 29-D action; `ref_upper_dof_pos` carries the legal-hand upper reference",
            "Preserves current trusted mapping, PD, action scale, control rate, and official ONNX unchanged.",
        ),
        (
            "Bilateral harmonic reach, object-goal push, command smoothness, object balance, upper-action penalty",
            "Same five un-tuned reward interfaces, plus reserved local-yaw/template/illegal-contact terms",
            "V0 validates interface ownership only; it does not tune rewards or launch PPO.",
        ),
        (
            "Paper includes visual/depth student distillation",
            "Privileged-state teacher only; vision/depth student disabled",
            "The access-aware planner owns task/contact-side transitions and V0 has no visual policy scope.",
        ),
        (
            "End-effector contact on paper robot",
            "ALLOWED_HAND_CONTACT is exactly full `left_rubber_hand`/`right_rubber_hand` collision meshes; wrists/forearms/body remain illegal",
            "Official G1 config and force-control config both identify rubber-hand links as end effectors; shape_0030/0038 are their real collision meshes.",
        ),
        (
            "Published code unavailable",
            "Independent IsaacLab scene skeleton with real dynamic 5 kg, mu=.15 box and 1 s smoke",
            "Avoids polluting old B2 scripts while keeping collision enabled and no attach/ghost path.",
        ),
    ]
    table = "\n".join(f"| {a} | {b} | {c} |" for a, b, c in rows)
    full_hand_status = contact["FULL_RUBBER_HAND_CONTACT_ACCEPTABLE"]
    frozen_contract = contact["real_box_precontact_contract"]
    return f"""# V0 VOFA-style G1 Local Push Executor Audit

This report is an interface and geometry-semantics audit only. It did not run PPO, dynamic push, contact acquisition, or an old contact-manifold search.

| VOFA ORIGINAL | OUR ADAPTATION | REASON |
| --- | --- | --- |
{table}

## Frozen Geometry Result

The prior authoritative result remains `FAIL_NO_LEGAL_Z072_FULL_HAND_PALM_FIRST_CONTACT`, classified as `GEOMETRY_CONTACT_DEFINITION_BLOCKER`. Its selected-patch-first requirement is not reused as a full-hand collision semantic. The saved s=.18 pose is re-audited only with the whole approved rubber-hand collision mesh as the allowed contact body. `FULL_RUBBER_HAND_CONTACT_ACCEPTABLE={full_hand_status}`.

At the frozen rear plane, the full hand leads by approximately 20.9 mm into the box. A +10 mm full-hand precontact would require a rear-plane shift of `{frozen_contract['counterfactual_required_rear_plane_shift_m']:.6f}` m and therefore change the frozen standoff. That counterfactual is recorded only as a diagnostic and is not adopted. Wrist, forearm, elbow, torso, pelvis, and leg contact remain illegal. The old calibrated patch remains a reference diagnostic, not the literal first-contact definition.

## Upstream Release State

`UPSTREAM_VOFA_TRAINING_CODE={upstream['upstream_repository']['UPSTREAM_VOFA_TRAINING_CODE']}`. The observed upstream commit is `{upstream['upstream_repository']['observed_commit']}`. There is no usable official model link/metadata to inspect, and no Booster T1 checkpoint was loaded into G1.

## Smoke

`ISAACLAB_SMOKE_STATUS={status}`. The free-base smoke is a 1-second no-training/no-contact/no-walking scene initialization with the real dynamic rigid box parked 4 m from the robot. The geometry images use a fixed-root real G1 USD plus a clearly labeled visual frozen-rear-plane diagnostic; they are not collision-acquisition evidence.
"""


def final_statuses(contact: dict, smoke: dict | None) -> dict:
    smoke_pass = bool(smoke and smoke.get("status") == "PASS")
    interface_ready = bool(smoke_pass)
    training_ready = bool(interface_ready and contact["FULL_RUBBER_HAND_CONTACT_ACCEPTABLE"] == "YES")
    return {
        "UPSTREAM_VOFA_TRAINING_CODE": "NOT_RELEASED",
        "FULL_RUBBER_HAND_CONTACT_ACCEPTABLE": contact["FULL_RUBBER_HAND_CONTACT_ACCEPTABLE"],
        "VOFA_G1_INTERFACE_READY": "YES" if interface_ready else "NO",
        "V1_HIGH_LEVEL_TRAINING_READY": "YES" if training_ready else "NO",
        "V1_SCOPE_CONDITION": (
            "Use full-rubber-hand legal support/contact telemetry; retain planner ownership of template/side/reposition; do not reinstate selected central-patch-first contact."
            if training_ready else
            "The VOFA-G1 interface smoke passed, but V1 is blocked because no legal full-rubber-hand +10 mm precontact reset exists at the frozen standoff."
        ),
    }


def v1_recommendation(statuses: dict) -> dict:
    if statuses["V1_HIGH_LEVEL_TRAINING_READY"] != "YES":
        return {"authorized": False}
    return {
        "authorized": "SUGGESTED_ONLY_PENDING_USER_APPROVAL",
        "policy": "Privileged PPO teacher above frozen official G1 FALCON; no vision/depth student.",
        "environment_count": 256,
        "high_level_hz": 50,
        "low_level_falcon_hz": 50,
        "scene": "dynamic 5 kg, mu=.15, 1.40x.70x.80 m real collider; no attach/ghost; feet standoff >= .195997 m.",
        "action": "17-D bounded residual [dvx,dvy,dwz,dq_upper14] around (0.3,0,0); default walk mode/root height/waist remain frozen-FALCON defaults.",
        "reward": "Start with paper-confirmed bilateral harmonic reach, object-goal push, command smoothness, object balance, and upper-action penalty; enable local-yaw/template/illegal-contact terms only as separately logged project additions.",
        "curriculum": "Keep vx=.3 throughout. Start only REAR_BIMANUAL and legal full-rubber-hand precontact resets; expand object mass/friction only after bilateral legal contact is persistent and non-hand collision remains zero.",
        "estimated_time": "2-4 h for first 20/50/100-iteration checkpoints and deterministic videos, with an early stop on illegal non-hand contact or absent bilateral reach improvement.",
    }


def prepare(run_root: Path) -> None:
    require_assets()
    contact = _load_contact_semantics()
    upstream = upstream_audit()
    interface = interface_audit()
    write_json(run_root / "contact_semantics_audit.json", contact)
    write_json(run_root / "vofa_upstream_audit.json", upstream)
    write_json(run_root / "vofa_to_g1_interface.json", interface)
    write_yaml(run_root / "resolved_config.yaml", resolved_config(contact, interface))
    write_json(run_root / "smoke_input.json", smoke_input(contact))
    write_json(run_root / "status.json", final_statuses(contact, None))
    (run_root / "vofa_g1_adaptation_report.md").write_text(report_markdown(run_root, upstream, contact, interface, None))


def finalize(run_root: Path) -> None:
    contact = json.loads((run_root / "contact_semantics_audit.json").read_text())
    upstream = json.loads((run_root / "vofa_upstream_audit.json").read_text())
    interface = json.loads((run_root / "vofa_to_g1_interface.json").read_text())
    smoke_path = run_root / "isaaclab_smoke.json"
    smoke = json.loads(smoke_path.read_text()) if smoke_path.is_file() else None
    statuses = final_statuses(contact, smoke)
    write_json(run_root / "status.json", statuses)
    write_json(run_root / "v1_suggested_ppo_config.json", v1_recommendation(statuses))
    (run_root / "vofa_g1_adaptation_report.md").write_text(report_markdown(run_root, upstream, contact, interface, smoke))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--phase", choices=("prepare", "finalize"), default="prepare")
    args = parser.parse_args()
    run_root = args.run_root.resolve() if args.run_root else RUNS / f"v0_vofa_g1_local_executor_audit_{now_name()}"
    run_root.mkdir(parents=True, exist_ok=True)
    if args.phase == "prepare":
        prepare(run_root)
    else:
        finalize(run_root)
    print(run_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
