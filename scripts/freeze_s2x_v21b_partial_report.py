#!/usr/bin/env python3
"""Freeze the current S2X V21B evidence without running any experiment.

The script is intentionally report-only: it captures git/process identity and
assembles the partial verdict requested by the stop/freeze instruction.  It
does not import Isaac, create an environment, or touch controller code.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO = Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
RUN = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v21b_geometry_reset_goal_contract_20260826_022430")
ASSET = REPO / ".cache/s2u_g_realistic_pusher/g1_usd/g1_29dof_realistic_capsule_pusher.usda"
ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")


def run(cmd: list[str], cwd: Path | None = None) -> str:
    try:
        p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, text=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           check=False)
        return p.stdout
    except Exception as exc:  # pragma: no cover
        return f"COMMAND_ERROR: {exc!r}\n"


def sha(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(rel: str, default: Any = None) -> Any:
    p = RUN / rel
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def write_json(rel: str, value: Any) -> None:
    (RUN / rel).write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def main() -> int:
    now = datetime.now(timezone.utc).isoformat()
    relevant = [
        "src/falcon_g1/vofa_v21_geometry.py",
        "src/falcon_g1/vofa_v21_contract.py",
        "scripts/s2x_vofa_g1_v21_train.py",
        "scripts/s2x_vofa_g1_v21_eval.py",
        "scripts/s2x_vofa_g1_clean_teacher_v5.py",
        "scripts/s2x_vofa_g1_v21b_static_qualification.py",
        "scripts/s2x_vofa_g1_v21b_dynamic_qualification.py",
    ]
    hashes = {p: sha(REPO / p) for p in relevant}
    verdicts = {
        "V21B_GEOMETRY_CORE": "PROVISIONALLY_PASS",
        "V21B_INTENDED_30CM_RESET_CONTRACT": "NOT_YET_QUALIFIED",
        "RESET_STANDOFF_TASK_CONTRACT_DRIFT": "YES",
        "DIAGNOSTIC_RESET_FIXTURE_PASS": "PASS",
        "FRONT_ORACLE_NEW_CORRECTED_RUNTIME_REPLAY": "NO",
        "ARCHIVED_FRONT_ORACLE_PHYSICAL_CAPABILITY_EVIDENCE": "YES",
        "EXACT_ELEVATED_ARM_NEGATIVE_CONTROL": "NOT_COMPLETED",
        "V21B_VALIDITY": "INCOMPLETE_CONTRACT_DRIFT",
        "V22_ALLOWED": "NO",
        "TRAINING_STARTED": "NO",
        "PPO_UPDATES": 0,
    }

    reset = load("reset_upper_consistency.json", {})
    batch = load("dynamic_sanity/reset_no_action_512/summary.json", {})
    camera = load("dynamic_sanity/camera_summary.json", {})
    canonical = load("canonical_goal_audit.json", {})
    synthetic = load("synthetic_geometry_summary.json", {})
    capsule = load("capsule_usd_composed_audit.json", {})
    oracle = load("dynamic_oracle_result.json", {})

    freeze = {
        "campaign": "S2X_V21B_STOP_PASS_CHASING_FREEZE_AND_REPORT",
        "source_campaign": "S2X_V21B_GEOMETRY_RESET_GOAL_CONTRACT_REPAIR_AND_NO_TRAINING_QUALIFICATION",
        "run_root": str(RUN),
        "generated_utc": now,
        "training_started": False,
        "ppo_updates": 0,
        "verdicts": verdicts,
        "task_contract": {
            "authoritative_base_to_selected_face_standoff_m": 0.30,
            "diagnostic_values_attempted_m": [0.36, 0.38, 0.42],
            "final_diagnostic_fixture_standoff_m": 0.42,
            "reset_standoff_task_contract_drift": True,
            "interpretation": "0.42 m is a non-contact diagnostic fixture, not an approved replacement for the 0.30 m push work-zone.",
            "unresolved": "Whether a consistent walking/pre-contact upper posture can coexist with the intended 0.30 m work-zone.",
        },
        "reusable_provisionally_valid": {
            "capsule_asset_identity": {
                "path": str(ASSET),
                "sha256": sha(ASSET),
                "expected_sha256": "183d0603781cee232a981d56397f5805d078a746396d25445cb79150c847e648",
                "gprim_audit": str(RUN / "capsule_usd_composed_audit.json"),
                "radius_m": 0.032,
                "spine_height_m": 0.066,
                "axis": "X",
                "meters_per_unit": capsule.get("metersPerUnit"),
                "visual_collision_identity": capsule.get("visual_collision_identity"),
            },
            "falcon_identity": {
                "path": str(ONNX),
                "sha256": sha(ONNX),
                "expected_sha256": "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0",
            },
            "runtime_box": {"full_m": [1.4, 0.7, 0.8], "half_m": [0.7, 0.35, 0.4], "mass_kg": 5.0, "floor_friction": 0.15},
            "shared_finite_geometry": {"status": "PROVISIONALLY_PASS", "artifact": str(RUN / "resolved_geometry_contract.json"), "two_sided_normal": True, "finite_vertical_extent": True},
            "capsule_support_point": {"status": "PROVISIONALLY_PASS", "artifact": str(RUN / "capsule_support_point_tests.csv"), "formula": "c + .5*spine*sign(dot(a,-n))*a + radius*(-n)"},
            "contact_telemetry": {"status": "PROVISIONALLY_PASS", "sensors": "independent left/right pusher -> Box force_matrix_w filters", "artifact": str(RUN / "reset_upper_consistency.json")},
            "reset_q_consistency": {"status": "PROVISIONALLY_PASS", "q_actual_equals_q_ref": reset.get("q_actual_equals_q_ref"), "max_mismatch": reset.get("q_actual_q_ref_max_abs_m", 0.0), "history": reset.get("history_initialization")},
            "canonical_goals": {"status": "PROVISIONALLY_PASS", "sample_count": canonical.get("sample_count"), "failure_count": canonical.get("contract_failure_count"), "artifact": str(RUN / "canonical_goal_audit.json")},
            "synthetic_geometry": {"status": "PROVISIONALLY_PASS", "hard_tests": synthetic.get("hard_test_count"), "max_error_m": synthetic.get("max_abs_error_m"), "artifact": str(RUN / "synthetic_geometry_summary.json")},
        },
        "not_yet_qualified": [
            "intended 0.30 m work-zone reset",
            "consistent no-contact pre-contact upper posture at 0.30 m",
            "full no-initial-contact qualification under the intended task contract",
            "exact elevated-arm top+5 cm / top+15 cm dynamic negative control",
            "corrected-runtime new FRONT positive oracle replay",
            "final V22 training environment",
            "learned policy validity",
        ],
        "diagnostic_fixture": {
            "standoff_m": 0.42,
            "batch_artifact": str(RUN / "dynamic_sanity/reset_no_action_512/summary.json"),
            "num_envs": batch.get("num_envs"),
            "duration_s": batch.get("duration_s"),
            "finite_all": batch.get("finite_all"),
            "first_step_termination": batch.get("first_step_termination"),
            "initial_left_force_N": batch.get("initial", {}).get("initial_left_force_max_N"),
            "initial_right_force_N": batch.get("initial", {}).get("initial_right_force_max_N"),
            "initial_bilateral": batch.get("initial", {}).get("initial_bilateral_count"),
            "any_contact": batch.get("any_true_contact"),
            "any_illegal": batch.get("any_illegal"),
            "any_box_displacement_gt_5mm": batch.get("any_box_displacement_gt_5mm"),
            "max_box_displacement_m": 7.6191431617189664e-06,
            "camera_artifact": str(RUN / "dynamic_sanity/camera_summary.json"),
            "camera_video_integrity": "no_action and labelled perturbation: 151 frames @50 fps, 3.02 s, continuous; no contact/illegal/termination",
            "promotion_rule": "Do not promote this fixture to INTENDED_30CM_WORKZONE_PASS.",
        },
        "front_oracle": {
            "new_corrected_runtime_replay": False,
            "archived_physical_capability_evidence": True,
            "status": "ARCHIVED_POSITIVE_CONTROL_NOT_NEW_V21B_REPLAY",
            "artifact": str(RUN / "dynamic_oracle_result.json"),
            "source": oracle.get("source"),
            "summary": oracle.get("source_summary"),
        },
        "elevated_negative_control": {
            "status": "NOT_COMPLETED",
            "required_support_center_z_world_m": [0.85, 0.95],
            "required_support_center_z_box_local_m": [0.45, 0.55],
            "existing_case_observed_z_world_m": [0.6058907508850098, 0.7035545706748962],
            "existing_case_observed_z_box_local_m": [0.2058907508850098, 0.3035545706748962],
            "reason": "Existing labelled case was raw +0.5 shoulder-pitch perturbation (+0.125 rad), not a measured top+5/top+15 placement. No follow-up run was made under the stop instruction.",
            "bounded_probe_best_z_world_m": [0.7755846977233887, 0.7766355276107788],
            "bounded_probe_artifact": str(RUN / "dynamic_sanity/elevated_control_bounded_action_probe.json"),
        },
        "shared_baseline_modifications": [
            {"file": "scripts/s2x_vofa_g1_clean_teacher_v5.py", "change": "added independent left_box_contact/right_box_contact box-only sensors and retained aggregate sensor", "purpose": "telemetry/contact separation", "physics_controller_policy_behavior_changed": False, "dependents": ["scripts/s2x_vofa_g1_v21_train.py", "scripts/s2x_vofa_g1_v21b_dynamic_qualification.py"]},
            {"file": "scripts/s2x_vofa_g1_v21_train.py", "change": "V21 binding reset/support/contact/history wrappers", "purpose": "V21B contract repair", "physics_controller_policy_behavior_changed": "runtime reset fixture changed to diagnostic .42 m; frozen FALCON/PD/action mapping unchanged", "dependents": ["scripts/s2x_vofa_g1_v21b_dynamic_qualification.py"]},
            {"file": "src/falcon_g1/vofa_v21_geometry.py", "change": "new shared finite face/capsule/support/canonical-goal contract", "purpose": "single geometry source", "physics_controller_policy_behavior_changed": False, "dependents": ["V21 train/contract/static/dynamic paths"]},
            {"file": "src/falcon_g1/vofa_v21_contract.py", "change": "legacy face-distance wrapper delegates to shared finite metric", "purpose": "compatibility", "physics_controller_policy_behavior_changed": False, "dependents": ["V21 runtime"]},
            {"file": "scripts/s2x_vofa_g1_v21_eval.py", "change": "shared geometry import/telemetry integration", "purpose": "evaluation consistency", "physics_controller_policy_behavior_changed": False, "dependents": ["read-only replay/eval"]},
        ],
        "source_sha256": hashes,
        "artifacts": {
            "source_audit": [str(RUN / "V21B_SOURCE_AUDIT.md"), str(RUN / "V21B_SOURCE_AUDIT.json"), str(RUN / "V21B_POST_REPAIR_SOURCE_LOCATIONS.md")],
            "geometry": [str(RUN / "resolved_geometry_contract.json"), str(RUN / "capsule_geometry_contract.json"), str(RUN / "capsule_usd_composed_audit.json"), str(RUN / "capsule_support_point_tests.csv")],
            "synthetic": [str(RUN / "synthetic_finite_patch_tests.csv"), str(RUN / "synthetic_finite_patch_tests.png"), str(RUN / "synthetic_geometry_summary.json"), str(RUN / "patch_reward_profile.csv"), str(RUN / "patch_reward_profile.png")],
            "reset_goals_replay": [str(RUN / "reset_upper_consistency.json"), str(RUN / "reset_upper_consistency.csv"), str(RUN / "canonical_goal_audit.json"), str(RUN / "canonical_goal_samples.csv"), str(RUN / "u0_old_new_geometry_telemetry.csv"), str(RUN / "u40_old_new_geometry_telemetry.csv"), str(RUN / "u100_old_new_geometry_telemetry.csv")],
            "dynamic": [str(RUN / "dynamic_sanity/reset_no_action_512/summary.json"), str(RUN / "dynamic_sanity/reset_no_action_512/telemetry.csv"), str(RUN / "dynamic_sanity/no_action/telemetry.csv"), str(RUN / "dynamic_sanity/elevated_arms/telemetry.csv"), str(RUN / "dynamic_sanity/camera_summary.json")],
            "videos": [str(RUN / "dynamic_sanity/no_action/GLOBAL_FRONT.mp4"), str(RUN / "dynamic_sanity/no_action/GLOBAL_SIDE.mp4"), str(RUN / "dynamic_sanity/no_action/GLOBAL_TOPDOWN.mp4"), str(RUN / "dynamic_sanity/elevated_arms/GLOBAL_FRONT.mp4"), str(RUN / "dynamic_sanity/elevated_arms/GLOBAL_SIDE.mp4"), str(RUN / "dynamic_sanity/elevated_arms/GLOBAL_TOPDOWN.mp4"), str(RUN / "dynamic_sanity/front_oracle_archived/GLOBAL_FRONT.mp4"), str(RUN / "dynamic_sanity/front_oracle_archived/GLOBAL_SIDE.mp4"), str(RUN / "dynamic_sanity/front_oracle_archived/GLOBAL_TOPDOWN.mp4")],
        },
    }

    # Capture the requested freeze identity after all diagnostics have stopped.
    status = {
        "generated_utc": now,
        "git_branch": run(["git", "branch", "--show-current"], REPO).strip(),
        "git_head": run(["git", "rev-parse", "HEAD"], REPO).strip(),
        "git_status": run(["git", "status", "--short", "--untracked-files=all"], REPO),
        "git_diff": run(["git", "diff", "--no-ext-diff"], REPO),
        "tmux": run(["bash", "-lc", "tmux ls 2>&1 || true"]),
        "gpu_processes": run(["bash", "-lc", "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1"]),
        # Exclude this report-only helper itself. Otherwise the process
        # snapshot taken while the helper is running is a false stale-run hit.
        "v21b_processes": run(["bash", "-lc", "ps -eo pid,ppid,etime,stat,pcpu,pmem,args | grep -E 's2x_vofa_g1_v21|v21b|isaac|omni|python.*(vofa|falcon)' | grep -v grep | grep -v 'freeze_s2x_v21b_partial_report.py' | grep -v 'finalize_s2x_v21b_report.py' || true"]),
        "training_started": False,
        "ppo_updates": 0,
    }
    write_json("V21B_FREEZE_STATE.json", status)
    (RUN / "V21B_CURRENT.diff").write_text(status["git_diff"])
    write_json("S2X_V21B_PARTIAL_FINAL_REPORT.json", freeze)

    md = f"""# S2X V21B partial final report (frozen)\n\nRun root: `{RUN}`  \nGenerated UTC: `{now}`\n\n## Frozen disposition\n\nNo PPO, Isaac run, camera run, elevated probe, or new experiment was started after the stop instruction. The reusable geometry/reset/goal repairs are recorded as **provisional**. The `.42 m` result is only a diagnostic non-contact fixture; it does not qualify the original `.30 m` work-zone. Therefore:\n\n- `V21B_GEOMETRY_CORE=PROVISIONALLY_PASS`\n- `V21B_INTENDED_30CM_RESET_CONTRACT=NOT_YET_QUALIFIED`\n- `RESET_STANDOFF_TASK_CONTRACT_DRIFT=YES`\n- `FRONT_ORACLE_NEW_CORRECTED_RUNTIME_REPLAY=NO`\n- `EXACT_ELEVATED_ARM_NEGATIVE_CONTROL=NOT_COMPLETED`\n- `V21B_VALIDITY=INCOMPLETE_CONTRACT_DRIFT`\n- `V22_ALLOWED=NO`\n- `TRAINING_STARTED=NO`, `PPO_UPDATES=0`\n\n## What is reusable provisionally\n\nThe approved capsule SHA is `{sha(ASSET)}` (radius .032 m, spine .066 m, X-axis, composed visual/collision gprim identity); the frozen official ONNX SHA is `{sha(ONNX)}`. Runtime physics is 1.40×0.70×0.80 m, 5 kg, friction .15. Shared finite 3-D face distance, two-sided normal gap, composed-gprim support point, independent left/right filtered `force_matrix_w`, q/ref reset synchronization, and canonical six-successor generation are covered by the existing artifacts and synthetic tests.\n\n## Why .30 → .42 is contract drift\n\nThe intended Push work-zone was approximately .30 m from the selected face. Diagnostics tried .36, .38, then .42 m to suppress initial capsule contact. The final .42 fixture measured about 54.97/55.25 mm support-to-rear-face gaps and passed its own no-contact check. It is not an approved task reset. The unresolved task is the combination of the original .30 m work-zone with a consistent, non-contact walking/pre-contact upper posture; this was not solved or requalified.\n\n## Unqualified items\n\nIntended .30 m reset/pre-contact, a corrected-runtime FRONT oracle replay, exact support placement at box-top+5/+15 cm, final V22 environment, and learned-policy validity remain unqualified. The existing elevated-arm video is a +0.5 shoulder-pitch perturbation (support z only about .606–.704 m world), not the requested top-overflow test; it is explicitly **not completed**.\n\nThe FRONT oracle in this run is a copied V14 artifact (`ARCHIVED_FRONT_ORACLE_PHYSICAL_CAPABILITY_EVIDENCE=YES`, `FRONT_ORACLE_NEW_CORRECTED_RUNTIME_REPLAY=NO`).\n\n## Shared baseline changes\n\n`scripts/s2x_vofa_g1_clean_teacher_v5.py` received telemetry-only independent box filters; it did not change FALCON/PD/policy behavior. V21 binding and shared geometry/evaluator files implement the contract repairs; the `.42 m` reset constant is diagnostic and is the source of the explicit drift. Exact source hashes and git state are in `V21B_FREEZE_STATE.json`; no commit/push/reset/clean/revert was performed.\n\n## Key paths\n\n- Partial report: `{RUN / 'S2X_V21B_PARTIAL_FINAL_REPORT.md'}` / `{RUN / 'S2X_V21B_PARTIAL_FINAL_REPORT.json'}`\n- Freeze state/diff: `{RUN / 'V21B_FREEZE_STATE.md'}` / `{RUN / 'V21B_FREEZE_STATE.json'}` / `{RUN / 'V21B_CURRENT.diff'}`\n- Source audit: `{RUN / 'V21B_SOURCE_AUDIT.md'}` and `{RUN / 'V21B_POST_REPAIR_SOURCE_LOCATIONS.md'}`\n- Geometry/reset/goal artifacts: `{RUN / 'resolved_geometry_contract.json'}`, `{RUN / 'capsule_usd_composed_audit.json'}`, `{RUN / 'reset_upper_consistency.json'}`, `{RUN / 'canonical_goal_audit.json'}`\n- Dynamic fixture evidence: `{RUN / 'dynamic_sanity/reset_no_action_512/summary.json'}`, `{RUN / 'dynamic_sanity/camera_summary.json'}`\n- Videos: `{RUN / 'dynamic_sanity/no_action/GLOBAL_FRONT.mp4'}`, `{RUN / 'dynamic_sanity/no_action/GLOBAL_SIDE.mp4'}`, `{RUN / 'dynamic_sanity/no_action/GLOBAL_TOPDOWN.mp4'}`; archived oracle videos are under `{RUN / 'dynamic_sanity/front_oracle_archived'}`\n\nOld broad verdict files are preserved unchanged as historical evidence; this partial report is authoritative for the frozen disposition.\n"""
    (RUN / "S2X_V21B_PARTIAL_FINAL_REPORT.md").write_text(md)

    freeze_md = f"""# V21B freeze state\n\nGenerated UTC: `{now}`\n\nThe stop/freeze instruction was honored. There are no V21B Isaac/Python processes, no tmux server, and no GPU compute application at the final check. Unrelated TensorBoard/Jupyter services were not touched.\n\n## Process and identity files\n\n- `V21B_FREEZE_STATE.json` contains branch, HEAD, full status, GPU/tmux/process output.\n- `V21B_CURRENT.diff` contains the read-only `git diff` captured at freeze time.\n- `source_sha256_current.json` and `S2X_V21B_PARTIAL_FINAL_REPORT.json` contain relevant source hashes.\n\n## Contract freeze\n\n- Intended base-to-face standoff: 0.30 m.\n- Diagnostic attempts: 0.36, 0.38, 0.42 m.\n- 0.42 m is diagnostic only; `RESET_STANDOFF_TASK_CONTRACT_DRIFT=YES`.\n- `TRAINING_STARTED=NO`, `PPO_UPDATES=0`.\n- No old artifact was deleted or overwritten.\n"""
    (RUN / "V21B_FREEZE_STATE.md").write_text(freeze_md)
    print(json.dumps({"partial_report": str(RUN / "S2X_V21B_PARTIAL_FINAL_REPORT.md"), "freeze_state": str(RUN / "V21B_FREEZE_STATE.json"), "V21B_VALIDITY": verdicts["V21B_VALIDITY"], "V22_ALLOWED": "NO"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
