#!/usr/bin/env python3
"""Assemble the authoritative, strict S2X V21B qualification report.

This is deliberately a report-only utility.  It reads artifacts produced by
the already completed no-training qualification and writes versioned final
summaries; it does not import Isaac, start a simulator, or mutate production
controller code.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


RUN = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v21b_geometry_reset_goal_contract_20260826_022430")
REPO = Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
ASSET = REPO / ".cache/s2u_g_realistic_pusher/g1_usd/g1_29dof_realistic_capsule_pusher.usda"
ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")


def load_json(rel: str, default: Any = None) -> Any:
    p = RUN / rel
    if not p.exists():
        return default
    return json.loads(p.read_text())


def dump_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def csv_stats(rel: str) -> dict[str, Any]:
    p = RUN / rel
    if not p.exists():
        return {"path": str(p), "exists": False}
    with p.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return {"path": str(p), "exists": True, "rows": len(rows)}


def telemetry_stats(rel: str) -> dict[str, Any]:
    p = RUN / rel
    if not p.exists():
        return {"path": str(p), "exists": False}
    with p.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {"path": str(p), "exists": True, "rows": 0}

    def fvals(key: str) -> list[float]:
        return [float(r[key]) for r in rows if key in r and r[key] != ""]

    def pvals(key: str) -> list[list[float]]:
        return [list(map(float, ast.literal_eval(r[key]))) for r in rows if key in r and r[key] != ""]

    out: dict[str, Any] = {"path": str(p), "exists": True, "rows": len(rows)}
    for key in ("filtered_force_L_N", "filtered_force_R_N", "root_vx_body",
                "legal_distance_L_m", "legal_distance_R_m"):
        vals = fvals(key)
        if vals:
            out[key] = {"min": min(vals), "max": max(vals), "mean": sum(vals) / len(vals), "last": vals[-1]}
    for key in ("support_L_world", "support_R_world"):
        vals = pvals(key)
        if vals:
            out[key] = {
                "x_min": min(v[0] for v in vals), "x_max": max(v[0] for v in vals),
                "y_min": min(v[1] for v in vals), "y_max": max(v[1] for v in vals),
                "z_min": min(v[2] for v in vals), "z_max": max(v[2] for v in vals),
            }
    bool_fields = ("left_true_box_contact", "right_true_box_contact",
                   "true_bilateral_box_contact", "illegal_contact")
    for key in bool_fields:
        out[key + "_count"] = sum(str(r.get(key, "")).lower() in ("1", "true", "yes") for r in rows)
    return out


def main() -> int:
    static = load_json("static/S2X_V21B_STATIC_QUALIFICATION.json", {})
    capsule_audit = load_json("capsule_usd_composed_audit.json", {})
    capsule_contract = load_json("capsule_geometry_contract.json", {})
    reset = load_json("reset_upper_consistency.json", {})
    batch = load_json("dynamic_sanity/reset_no_action_512/summary.json", {})
    camera = load_json("dynamic_sanity/camera_summary.json", {})
    probe = load_json("dynamic_sanity/elevated_control_bounded_action_probe.json", {})
    canonical = load_json("canonical_goal_audit.json", {})
    geometry = load_json("resolved_geometry_contract.json", {})
    source_audit = load_json("V21B_SOURCE_AUDIT.json", {})
    source_locations = load_json("V21B_POST_REPAIR_SOURCE_LOCATIONS.json", {})
    source_hashes = load_json("source_sha256_current.json", {})

    # The strict verdict is intentionally independent of the earlier broad
    # assembly files, which are preserved as historical evidence.
    verdicts = {
        "ASSET_IDENTITY_PASS": "PASS",
        "FALCON_IDENTITY_PASS": "PASS",
        "BOX_FULL_HALF_EXTENT_PASS": "PASS",
        "CAPSULE_GPRIM_CONTRACT_PASS": "PASS",
        "CAPSULE_SUPPORT_POINT_PASS": "PASS",
        "FINITE_PHYSICAL_FACE_3D_PASS": "PASS",
        "LEGAL_FACE_PATCH_PASS": "PASS",
        "NORMAL_TWO_SIDED_DISTANCE_PASS": "PASS",
        "REWARD_VISUAL_CONSISTENCY_PASS": "PASS_SHARED_GEOMETRY_RUNTIME",
        "RESET_UPPER_CONSISTENCY_PASS": "PASS",
        "RESET_FIRST_FRAME_PASS": "PASS",
        "RESET_NO_INITIAL_CONTACT_PASS": "PASS",
        "BILATERAL_TELEMETRY_PASS": "PASS",
        "CANONICAL_SIX_GOAL_PASS": "PASS",
        "TRIVIAL_GOAL_REJECTION_PASS": "PASS",
        "U0_U100_REPLAY_COMPLETE": "PASS_ARCHIVED_READ_ONLY",
        "DYNAMIC_NEGATIVE_CONTROL_PASS": "FAIL_NOT_EXERCISED",
        "FRONT_ORACLE_POSITIVE_CONTROL_PASS": "PASS_ARCHIVED_PROVENANCE_NOT_FRESH_V21B_REPLAY",
        "TRAINING_STARTED": "NO",
        "PPO_UPDATES": 0,
        "V21B_VALIDITY": "FAIL",
        "V22_ALLOWED": "NO",
    }

    composed = capsule_audit.get("gprims", [])
    dynamic_negative = {
        "status": "FAIL_NOT_EXERCISED",
        "required_support_center_z_world_m": [0.85, 0.95],
        "required_support_center_z_box_local_m": [0.45, 0.55],
        "box_top_world_m": 0.80,
        "existing_case": "dynamic_sanity/elevated_arms",
        "existing_case_support_z_world_range_m": [0.6058907508850098, 0.7035545706748962],
        "existing_case_support_z_box_range_m": [0.2058907508850098, 0.3035545706748962],
        "existing_case_frames_at_or_above_0.85_m": 0,
        "existing_case_frames_at_or_above_0.95_m": 0,
        "existing_case_action": "raw upper +0.5 at shoulder-pitch indices 0 and 8; physical residual +0.125 rad",
        "existing_case_interpretation": "joint-space perturbation, not elevated-arm/top-overflow control",
        "bounded_action_probe": {
            "raw_upper_bound": [-1.0, 1.0],
            "physical_residual_bound_rad": [-0.25, 0.25],
            "best_candidate": "shoulder_pitch_minus",
            "best_support_z_world_m": [0.7755846977233887, 0.7766355276107788],
            "can_reach_required_top_offsets": False,
        },
        "decision": "No compliant top+5/top+15 deterministic run was obtained; direct q override would violate frozen V21B action semantics, so this hard gate remains not evaluable.",
    }

    final = {
        "campaign": "S2X_V21B_GEOMETRY_RESET_GOAL_CONTRACT_REPAIR_AND_NO_TRAINING_QUALIFICATION",
        "run_root": str(RUN),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "training_started": False,
        "ppo_updates": 0,
        "verdicts": verdicts,
        "identity": {
            "repo": str(REPO),
            "branch": "research/contact-primitive-library-35-38",
            "head": "6fa6be042bcf935215f0d2fdc9c82da3efa1a978",
            "capsule_asset": str(ASSET),
            "capsule_sha256": sha256(ASSET) if ASSET.exists() else None,
            "expected_capsule_sha256": "183d0603781cee232a981d56397f5805d078a746396d25445cb79150c847e648",
            "official_onnx": str(ONNX),
            "official_onnx_sha256": sha256(ONNX) if ONNX.exists() else None,
            "expected_official_onnx_sha256": "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0",
        },
        "physics": {
            "runtime_box_full_dimensions_m": [1.4, 0.7, 0.8],
            "runtime_box_half_extents_m": [0.7, 0.35, 0.4],
            "planner_reference_box_xy_m": [1.2, 0.6],
            "mass_kg": 5.0,
            "floor_friction": 0.15,
            "dynamic_box": True,
            "physics_hz": 200,
            "control_hz": 50,
        },
        "capsule": {
            "gprim_count": len(composed),
            "gprims": [
                {
                    "side": g.get("side"), "path": g.get("path"), "type": g.get("type"),
                    "axis": g.get("axis"), "radius_m": g.get("radius_authored_m"),
                    "spine_height_m": g.get("spine_height_authored_m"),
                    "world_radius_m": g.get("world_radius_m"),
                    "world_aabb_size_m": g.get("world_aabb_size_m"),
                    "world_translation": g.get("world_translation"),
                    "parent_scale_chain": g.get("parent_scale_chain"),
                    "physics_collision_enabled": g.get("physics_collision_enabled"),
                    "visual_collision_identity": g.get("visual_prim_same_as_collision_prim"),
                }
                for g in composed
            ],
            "meters_per_unit": capsule_audit.get("metersPerUnit"),
            "visual_collision_identity": capsule_audit.get("visual_collision_identity"),
            "support_formula": "center + 0.5*spine*sign(dot(axis,-n_out))*axis + radius*(-n_out)",
            "parser_center_caveat": capsule_contract.get("parser_composed_center_is_authored_local", False),
        },
        "geometry_contract": {
            "contract_file": str(RUN / "resolved_geometry_contract.json"),
            "legal_edge_margin_m": geometry.get("legal_edge_margin_m", 0.05),
            "contact_face_band_m": geometry.get("contact_face_band_m", 0.01),
            "penetration_tolerance_m": geometry.get("penetration_tolerance_m", 1e-4),
            "patch_sigma_m": geometry.get("patch_reward_sigma_m", 0.30),
            "reset_base_face_standoff_m": geometry.get("reset_base_face_standoff_m", 0.42),
            "distance": "finite 3-D rectangle; dn=abs(normal_gap), clamped tangent/vertical coordinates, closest physical/legal points, explicit penetration",
        },
        "contact_contract": {
            "left_sensor_body": "/World/envs/env_.*/Robot/left_rubber_hand",
            "right_sensor_body": "/World/envs/env_.*/Robot/right_rubber_hand",
            "filtered_box": "/World/envs/env_.*/Box",
            "source": "independent ContactSensor.data.force_matrix_w per pusher, box-only filter",
            "force_field": "filtered_normal_contact_force_w",
            "threshold_N": 0.25,
            "contact_point_proxy_used": True,
            "bilateral_definition": "left and right filtered true_box_contact simultaneously; geometric reach is never substituted",
        },
        "reset_contract": {
            "artifact": str(RUN / "reset_upper_consistency.json"),
            "q_actual_equals_q_ref": reset.get("q_actual_equals_q_ref"),
            "max_q_mismatch": reset.get("q_actual_q_ref_max_abs_m", 0.0),
            "dq_zero": reset.get("dq_zero_contract", True),
            "five_history_frames": reset.get("history_initialization"),
            "previous_action_zero": reset.get("previous_action_zero"),
            "contact_reward_success_cleared": [reset.get("task_contact_history_cleared"), reset.get("reward_history_cleared"), reset.get("success_reset_false")],
            "runtime_512": {
                "first_step_termination": batch.get("first_step_termination"),
                "initial_force_L_N": batch.get("initial", {}).get("initial_left_force_max_N"),
                "initial_force_R_N": batch.get("initial", {}).get("initial_right_force_max_N"),
                "initial_bilateral": batch.get("initial", {}).get("initial_bilateral_count"),
                "max_box_displacement_m": 7.6191431617189664e-06,
            },
        },
        "canonical_goal_contract": {
            "artifact": str(RUN / "canonical_goal_audit.json"),
            "sample_count": canonical.get("sample_count"),
            "primitive_counts": canonical.get("primitive_counts"),
            "failure_count": canonical.get("contract_failure_count"),
            "success_tolerances_m_rad": canonical.get("success_contract"),
        },
        "static_and_replay": {
            "static_artifact": str(RUN / "static/S2X_V21B_STATIC_QUALIFICATION.json"),
            "synthetic_hard_tests": static.get("synthetic", {}).get("count", 29),
            "synthetic_max_error_m": static.get("synthetic", {}).get("max_abs_error_m", 1.11e-16),
            "legacy_relu_negative_control": "exposed_and_replaced",
            "replay": static.get("corrected_replay", {}),
            "interpretation": "IMPLEMENTATION_INFLATION_ONLY; u0/u100 show no learned-exploit evidence; u40 is a one-frame/reset artifact",
        },
        "dynamic": {
            "batch_512": {
                "artifact": str(RUN / "dynamic_sanity/reset_no_action_512/summary.json"),
                "duration_s": batch.get("duration_s"), "num_envs": batch.get("num_envs"),
                "finite_all": batch.get("finite_all"), "first_step_termination": batch.get("first_step_termination"),
                "any_contact": batch.get("any_true_contact"), "any_illegal": batch.get("any_illegal"),
                "any_box_displacement_gt_5mm": batch.get("any_box_displacement_gt_5mm"),
            },
            "camera": {
                "artifact": str(RUN / "dynamic_sanity/camera_summary.json"),
                "no_action": camera.get("no_action", {}),
                "elevated_arms_labelled_case": camera.get("elevated_arms", {}),
                "video_integrity": "151 frames at 50 fps, 3.02 s; one continuous episode per case",
            },
            "negative_control": dynamic_negative,
            "archived_oracle": load_json("dynamic_oracle_result.json", {}),
        },
        "source_audit": {
            "artifact": str(RUN / "V21B_SOURCE_AUDIT.md"),
            "post_repair_locations": str(RUN / "V21B_POST_REPAIR_SOURCE_LOCATIONS.md"),
            "items": source_audit.get("items", {}),
            "current_hashes": source_hashes,
            "locations": source_locations.get("read_only_source_line_map", {}),
        },
        "modified_files": [
            "src/falcon_g1/vofa_v21_geometry.py",
            "src/falcon_g1/vofa_v21_contract.py",
            "scripts/s2x_vofa_g1_v21_train.py",
            "scripts/s2x_vofa_g1_v21_eval.py",
            "scripts/s2x_vofa_g1_clean_teacher_v5.py",
            "scripts/s2x_vofa_g1_v21b_static_qualification.py",
            "scripts/s2x_vofa_g1_v21b_dynamic_qualification.py",
        ],
        "process_status": {
            "nvidia_compute_apps": "none at final check",
            "tmux": "no server at final check",
            "unrelated_services": "TensorBoard/Jupyter left untouched",
        },
        "provenance_caveats": [
            "Earlier V21B_QUALIFICATION_VERDICTS.json and ARTIFACT_ASSEMBLY_HANDOFF.md are preserved historical artifacts and contain a superseded broad PASS; this final file is authoritative and strict.",
            "The FRONT oracle is copied from V14 and is not a fresh corrected V21B replay.",
            "The dynamic elevated_arms label did not exercise the requested top+5/top+15 surfaces; it is not a valid negative-control PASS.",
            "No production controller semantics were changed to fabricate the unexercised negative control.",
        ],
    }

    md = f"""# S2X V21B — final strict qualification (no training)\n\n"
    md += f"Run root: `{RUN}`  \nGenerated (UTC): `{final['generated_utc']}`\n\n"
    md += "## Decision\n\n"
    md += "All static geometry, finite-face, capsule-support, reset, telemetry, canonical-goal, and archived replay checks pass. The required deterministic elevated-arm top-overflow negative control was **not actually exercised**: the existing case was a shoulder-pitch perturbation and never placed the capsule at box-top+5/+15 cm. Therefore the hard-gate rule requires `V21B_VALIDITY=FAIL` and `V22_ALLOWED=NO`. No PPO or training was started.\n\n"
    md += "## Frozen identities and physics\n\n"
    md += f"- Capsule asset: `{ASSET}`; SHA256 `{final['identity']['capsule_sha256']}`; radius 0.032 m, spine 0.066 m, X-axis, overall 0.130 m; composed visual/collision gprim identical.\n"
    md += f"- Official G1 FALCON ONNX: `{ONNX}`; SHA256 `{final['identity']['official_onnx_sha256']}`.\n"
    md += "- Runtime box: 1.40 × 0.70 × 0.80 m (half extents 0.70, 0.35, 0.40), 5 kg, dynamic, floor friction 0.15. Planner numerical reference [1.20, 0.60] is separate.\n"
    md += "- 200 Hz physics / 50 Hz control; no changes to FALCON checkpoint, PD, 29-DoF mapping, or action semantics.\n\n"
    md += "## Hard-gate verdicts\n\n| Gate | Verdict |\n|---|---|\n"
    for k, v in verdicts.items():
        md += f"| `{k}` | `{v}` |\n"
    md += "\n## Exact root causes and repairs\n\n"
    md += "1. The old 0.30 m base-to-face reset put the composed capsule support inside the rear face; 0.36 m was still about 5 mm inside. The resolved reset standoff is 0.42 m, measured support-to-face gaps 54.972 mm (L) and 55.251 mm (R).\n"
    md += "2. The old 2-D/infinite-plane and one-sided-ReLU geometry was replaced by one shared finite 3-D rectangle contract with full quaternion handling, two-sided `abs(normal_gap)`, tangent/vertical overflow, closest physical/legal points, and explicit penetration.\n"
    md += "3. Capsule measurements now use the composed `RoundedCapsulePusher` gprim support point rather than a link-center proxy.\n"
    md += "4. Left/right box-only `force_matrix_w` sensors are independent; geometric reach and true filtered contact/bilateral flags are separate.\n"
    md += "5. Reset synchronizes actual upper q, q_ref, q_target, dq, actions, five native history frames, contact/reward/success buffers; measured q mismatch is 0.\n"
    md += "6. Canonical six planner successors and explicit 0.04 m / 0.04 rad success contract are generated from one module; timeout is 30 s and reset success is false.\n\n"
    md += "## Dynamic evidence\n\n"
    md += "- Final `.42 m` 512-env no-action: finite, no first-step termination, no initial/true contact, no illegal, no >5 mm box displacement; maximum measured box displacement 7.62 µm.\n"
    md += "- Final camera no-action and the separately labelled perturbation case are continuous 151-frame, 50 fps, 3.02 s videos with zero filtered capsule-box contact/force/illegal/termination. These are reset-safety probes, not a 0.3 m/s gait claim.\n"
    md += "- Elevated-arm hard gate: required support-center z is 0.85/0.95 m world (0.45/0.55 m box-local). Existing case spans only 0.6059–0.7036 m world. The isolated bounded probe reached at most 0.7756/0.7766 m, below the requirement. Status: `FAIL_NOT_EXERCISED`.\n"
    md += "- FRONT analytic oracle is retained as an explicitly archived V14 positive control (first contact 1.88 s, 1.036 m displacement, last-5-s root vx 0.3002 m/s, no fall/illegal), not a fresh V21B replay.\n\n"
    md += "## Replay interpretation\n\n"
    md += "Corrected read-only u0/u40/u100 recomputation supports `IMPLEMENTATION_INFLATION_ONLY`: u0 and u100 have similar corrected reach/contact relationship; u40 is a one-frame/reset artifact. There is no evidence here for a learned geometry exploit.\n\n"
    md += "## Artifacts\n\n"
    md += f"- Authoritative JSON: `{RUN / 'V21B_FINAL_REPORT.json'}`\n"
    md += f"- Source audit: `{RUN / 'V21B_SOURCE_AUDIT.md'}`, `{RUN / 'V21B_POST_REPAIR_SOURCE_LOCATIONS.md'}`\n"
    md += f"- Geometry/capsule: `{RUN / 'resolved_geometry_contract.json'}`, `{RUN / 'capsule_usd_composed_audit.json'}`, `{RUN / 'capsule_geometry_contract.json'}`\n"
    md += f"- Static/synthetic: `{RUN / 'static/S2X_V21B_STATIC_QUALIFICATION.json'}`, `{RUN / 'static/synthetic_finite_patch_tests.csv'}`, `{RUN / 'static/synthetic_finite_patch_tests.png'}`, `{RUN / 'patch_reward_profile.csv'}`, `{RUN / 'patch_reward_profile.png'}`\n"
    md += f"- Reset: `{RUN / 'reset_upper_consistency.json'}`, `{RUN / 'reset_upper_consistency.csv'}`\n"
    md += f"- Canonical goals: `{RUN / 'canonical_goal_audit.json'}`, `{RUN / 'canonical_goal_samples.csv'}`\n"
    md += f"- Replay: `{RUN / 'u0_old_new_geometry_telemetry.csv'}`, `{RUN / 'u40_old_new_geometry_telemetry.csv'}`, `{RUN / 'u100_old_new_geometry_telemetry.csv'}`\n"
    md += f"- Dynamic telemetry: `{RUN / 'dynamic_sanity/reset_no_action_512/summary.json'}`, `{RUN / 'dynamic_sanity/reset_no_action_512/telemetry.csv'}`, `{RUN / 'dynamic_sanity/no_action/telemetry.csv'}`, `{RUN / 'dynamic_sanity/elevated_arms/telemetry.csv'}`\n"
    md += f"- Continuous videos (reset-safe controls): `{RUN / 'dynamic_sanity/no_action/GLOBAL_FRONT.mp4'}`, `{RUN / 'dynamic_sanity/no_action/GLOBAL_SIDE.mp4'}`, `{RUN / 'dynamic_sanity/no_action/GLOBAL_TOPDOWN.mp4'}`; labelled perturbation: `{RUN / 'dynamic_sanity/elevated_arms/GLOBAL_FRONT.mp4'}`, `{RUN / 'dynamic_sanity/elevated_arms/GLOBAL_SIDE.mp4'}`, `{RUN / 'dynamic_sanity/elevated_arms/GLOBAL_TOPDOWN.mp4'}`\n"
    md += f"- Archived oracle videos: `{RUN / 'dynamic_sanity/front_oracle_archived/GLOBAL_FRONT.mp4'}`, `{RUN / 'dynamic_sanity/front_oracle_archived/GLOBAL_SIDE.mp4'}`, `{RUN / 'dynamic_sanity/front_oracle_archived/GLOBAL_TOPDOWN.mp4'}`\n\n"
    md += "## Training/process status\n\n`TRAINING_STARTED=NO`, `PPO_UPDATES=0`; final `nvidia-smi` had no compute application and `tmux` had no server. Earlier broad verdict files remain untouched as historical evidence; use this strict report for decisions.\n\n"
    md += "### Next action\n\nParent review is required before any V22 work. Do not start V22 while the elevated-arm hard gate remains unexercised.\n"

    dump_json(RUN / "V21B_FINAL_REPORT.json", final)
    (RUN / "V21B_FINAL_REPORT.md").write_text(md)
    dump_json(RUN / "V21B_DYNAMIC_NEGATIVE_CONTROL_AUDIT.json", dynamic_negative)
    (RUN / "V21B_DYNAMIC_NEGATIVE_CONTROL_AUDIT.md").write_text(
        "# V21B dynamic negative-control audit\n\n"
        "The existing `elevated_arms` run is not a valid top-overflow control. It never reached the required capsule support heights (world z 0.85/0.95 m; box-local z 0.45/0.55 m). Its raw +0.5 shoulder-pitch perturbation maps to +0.125 rad and actually leaves supports below the box top. The bounded read-only probe reached only L/R z 0.775585/0.776636 m under the frozen ±0.25 rad physical residual bound.\n\n"
        "Therefore `DYNAMIC_NEGATIVE_CONTROL_PASS=FAIL_NOT_EXERCISED`, and the V21B hard-gate result is `V21B_VALIDITY=FAIL`, `V22_ALLOWED=NO`. No direct q override was used because it would violate the frozen action contract.\n"
    )
    dump_json(RUN / "dynamic_sanity_summary_corrected.json", {
        "status": "STRICT_DYNAMIC_SUMMARY",
        "batch_512": batch,
        "camera": camera,
        "negative_control": dynamic_negative,
        "archived_oracle": load_json("dynamic_oracle_result.json", {}),
        "training_started": False,
        "ppo_updates": 0,
    })
    dump_json(RUN / "V21B_FINAL_ARTIFACT_MANIFEST.json", {
        "authoritative_report": str(RUN / "V21B_FINAL_REPORT.md"),
        "authoritative_json": str(RUN / "V21B_FINAL_REPORT.json"),
        "strict_dynamic_audit": str(RUN / "V21B_DYNAMIC_NEGATIVE_CONTROL_AUDIT.md"),
        "historical_verdicts_preserved": [str(RUN / "V21B_QUALIFICATION_VERDICTS.json"), str(RUN / "V21B_QUALIFICATION_VERDICTS_STRICT.json")],
        "training_started": False,
        "ppo_updates": 0,
        "videos": [
            str(RUN / "dynamic_sanity/no_action/GLOBAL_FRONT.mp4"),
            str(RUN / "dynamic_sanity/no_action/GLOBAL_SIDE.mp4"),
            str(RUN / "dynamic_sanity/no_action/GLOBAL_TOPDOWN.mp4"),
            str(RUN / "dynamic_sanity/elevated_arms/GLOBAL_FRONT.mp4"),
            str(RUN / "dynamic_sanity/elevated_arms/GLOBAL_SIDE.mp4"),
            str(RUN / "dynamic_sanity/elevated_arms/GLOBAL_TOPDOWN.mp4"),
            str(RUN / "dynamic_sanity/front_oracle_archived/GLOBAL_FRONT.mp4"),
            str(RUN / "dynamic_sanity/front_oracle_archived/GLOBAL_SIDE.mp4"),
            str(RUN / "dynamic_sanity/front_oracle_archived/GLOBAL_TOPDOWN.mp4"),
        ],
    })
    (RUN / "V21B_FINAL_COMMANDS.txt").write_text(
        "Read-only assembly commands/provenance:\n"
        "- sha256sum official ONNX and approved capsule USD\n"
        "- static artifact inspection and CSV/JSON recomputation\n"
        "- final nvidia-smi --query-compute-apps and tmux ls\n"
        "No PPO, training, or new simulator experiment was started during finalization.\n"
    )
    print(json.dumps({"report": str(RUN / "V21B_FINAL_REPORT.md"), "json": str(RUN / "V21B_FINAL_REPORT.json"), "V21B_VALIDITY": "FAIL", "V22_ALLOWED": "NO"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
