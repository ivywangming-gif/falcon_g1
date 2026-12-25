#!/usr/bin/env python3
"""Generate a read-only source audit for the V11A runtime contract.

This utility does not import Isaac/torch or execute training.  It records the
actual V11->V10->V9 call path, source line references, reward equations, and
statistics available from archived V11 rollout/evaluation CSVs.  Observation
vectors were not persisted by the old run, so the report explicitly marks
per-field batch statistics as unavailable rather than fabricating them.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUN = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v12_acquisition_rebuild_20260825")
OUT = RUN / "ACTUAL_V11_TENSOR_AND_REWARD_AUDIT.json"
V11 = REPO / "scripts/s2x_vofa_g1_v11_prepush.py"
V10 = REPO / "scripts/s2x_vofa_g1_v10_overnight.py"
V9 = REPO / "scripts/s2x_vofa_g1_v9_paper_teacher.py"
V9C = REPO / "src/falcon_g1/vofa_v9_contract.py"
V7C = REPO / "src/falcon_g1/vofa_v7_contract.py"
METRICS = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v11_prepush_progress_campaign_20260825/V11A_u20_1024/training_metrics.csv")
EVAL_METRICS = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v11_prepush_progress_campaign_20260825/V11A_eval_u0_u10_u20_retry3/evaluation/u10/FRONT/metrics.csv")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stats_csv(path: Path, columns: list[str]) -> dict:
    if not path.is_file():
        return {"status": "MISSING", "path": str(path)}
    vals = {k: [] for k in columns}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            for key in columns:
                try:
                    x = float(row[key])
                    if math.isfinite(x):
                        vals[key].append(x)
                except (KeyError, TypeError, ValueError):
                    pass
    out = {"status": "ARCHIVED_ROLLOUT_STATS", "path": str(path), "n_rows": max((len(v) for v in vals.values()), default=0), "fields": {}}
    for key, xs in vals.items():
        if not xs:
            out["fields"][key] = {"n": 0, "mean": None, "std": None, "min": None, "max": None}
        else:
            n = len(xs); mean = sum(xs) / n
            out["fields"][key] = {"n": n, "mean": mean, "std": math.sqrt(sum((x - mean) ** 2 for x in xs) / n), "min": min(xs), "max": max(xs)}
    return out


def src(path: Path, lines: str, note: str) -> dict:
    return {"file": str(path), "lines": lines, "note": note}


def main() -> None:
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, text=True, capture_output=True, check=False).stdout.strip()
    actor_fields = [
        {"name": "base_linear_velocity_b", "offset": 0, "dim": 3, "index": "[0:3]", "source": src(V9, "315-325", "self.robot.data.root_lin_vel_b"), "frame": "robot_base", "units": "m/s", "expected_scale": 1.0, "actual_scale": 1.0, "filter": "none", "status": "ACTUAL"},
        {"name": "base_angular_velocity_b", "offset": 3, "dim": 3, "index": "[3:6]", "source": src(V9, "315-325", "self.robot.data.root_ang_vel_b"), "frame": "robot_base", "units": "rad/s", "expected_scale": 1.0, "actual_scale": 1.0, "filter": "none", "status": "ACTUAL"},
        {"name": "projected_gravity_b", "offset": 6, "dim": 3, "index": "[6:9]", "source": src(V9, "315-325", "self.robot.data.projected_gravity_b"), "frame": "robot_base", "units": "unitless", "expected_scale": 1.0, "actual_scale": 1.0, "filter": "none", "status": "ACTUAL"},
        {"name": "previous_raw_high_level_action", "offset": 9, "dim": 11, "index": "[9:20]", "source": src(V9, "296-297,325", "self.raw_high_action; reset zeros"), "frame": "normalized/raw policy space", "units": "mixed normalized action", "expected_scale": 1.0, "actual_scale": 1.0, "status": "ACTUAL (unbounded raw tensor before adapter clamp)"},
        {"name": "proximal_arm_q", "offset": 20, "dim": 8, "index": "[20:28]", "source": src(V9, "324-325", "q[:,15:][:,PROX_IDX]"), "frame": "native joint coordinates", "units": "rad", "expected_semantics": "actual - approved nominal upper", "actual_semantics": "absolute actual joint q; no subtraction", "expected_scale": 1.0, "actual_scale": 1.0, "status": "MISMATCH"},
        {"name": "proximal_arm_dq", "offset": 28, "dim": 8, "index": "[28:36]", "source": src(V9, "324-325", "dq[:,15:][:,PROX_IDX]"), "frame": "native joint coordinates", "units": "rad/s", "expected_scale": 0.1, "actual_scale": 1.0, "status": "MISMATCH (.1 scale absent)"},
        {"name": "left_right_ee_object_relative_position_b", "offset": 36, "dim": 6, "index": "[36:42]", "source": src(V9, "317-321,325", "quat_rotate_inverse(root_q, sphere-box_p)"), "frame": "robot_base", "units": "m", "expected_scale": 1.0, "actual_scale": 1.0, "status": "ACTUAL"},
        {"name": "object_rotation_matrix_b", "offset": 42, "dim": 9, "index": "[42:51]", "source": src(V9, "321-322", "R_root^T R_box"), "frame": "robot_base", "units": "unitless", "expected_scale": 1.0, "actual_scale": 1.0, "status": "ACTUAL"},
        {"name": "relative_goal_xy_b", "offset": 51, "dim": 2, "index": "[51:53]", "source": src(V9, "323,325", "quat_rotate_inverse(root_q, v9_goal-root_p)[:,:2]"), "frame": "robot_base", "units": "m", "expected_scale": 0.2, "actual_scale": 1.0, "status": "MISMATCH (.2 scale absent)"},
    ]
    privileged = [
        {"name": "object_contact_flag", "offset": 53, "dim": 1, "index": "[53:54]", "source": src(V9, "326", "pair force norm max > .25 N"), "frame": "scalar", "units": "bool/float", "actual_scale": 1.0},
        {"name": "object_com_b", "offset": 54, "dim": 3, "index": "[54:57]", "source": src(V9, "327-328", "quat_rotate_inverse(root_q, box_p-root_p)"), "frame": "robot_base", "units": "m", "actual_scale": 1.0},
        {"name": "object_mass_kg", "offset": 57, "dim": 1, "index": "[57:58]", "source": src(V9, "328", "self.v9_mass"), "frame": "scalar", "units": "kg", "actual_scale": 1.0},
        {"name": "object_dimensions_m", "offset": 58, "dim": 3, "index": "[58:61]", "source": src(V9, "328", "BOX_DIMS"), "frame": "object native", "units": "m", "actual_scale": 1.0},
        {"name": "object_linear_velocity_b", "offset": 61, "dim": 3, "index": "[61:64]", "source": src(V9, "327-328", "quat_rotate_inverse(root_q, box root_lin_vel_w)"), "frame": "robot_base", "units": "m/s", "actual_scale": 1.0},
        {"name": "object_angular_velocity_b", "offset": 64, "dim": 3, "index": "[64:67]", "source": src(V9, "327-328", "quat_rotate_inverse(root_q, box root_ang_vel_w)"), "frame": "robot_base", "units": "rad/s", "actual_scale": 1.0},
    ]

    reward = {
        "call_chain": [
            src(V9, "334-345", "V9 base reward; returns total * CONTROL_DT"),
            src(V10, "270-307", "V10A wraps V9: adds track*dt; approach weight=0; reach delta=0"),
            src(V11, "185-221", "V11 wraps V10: adds pre_delta*CONTROL_DT"),
        ],
        "control_dt_s": 0.02,
        "penalty_coef": 0.2,
        "terms": {
            "reach": {"raw": "harmonic_mean(exp(-d_L^2/4), exp(-d_R^2/4))", "weight": 1.25, "after_penalty_coef": "same positive weighted term", "final_buffer": "0.02 * 1.25 * reach"},
            "push": {"raw": "exp(-||goal-box||^2/100)", "weight": 2.5, "after_penalty_coef": "same positive weighted term", "final_buffer": "0.02 * 2.5 * push"},
            "alignment": {"raw": "exp(-angle(robot-object, object-goal)^2 / 0.25^2), with V9 close/aligned override", "weight": 2.0, "after_penalty_coef": "same positive weighted term", "final_buffer": "0.02 * 2.0 * alignment"},
            "head_track": {"raw": "exp(-angle(head_proxy, object)^2 / 0.5^2), forward half-plane gate", "weight": 1.0, "after_penalty_coef": "same positive term", "final_buffer": "0.02 * track"},
            "command_smoothness": {"raw": "2*||physical_high_action[:3]-previous_physical_high_action[:3]||^2 + 0.5*||physical_upper_delta-previous_physical_upper_delta||^2", "weight": -1.0, "after_penalty_coef": "-0.2*raw", "final_buffer": "-0.02*0.2*raw", "input_semantics": "PHYSICAL_COMMAND (not raw action)"},
            "object_balance": {"raw": "||box_up_xy||^2", "weight": -0.5, "after_penalty_coef": "-0.5*0.2*raw = -0.1*raw", "final_buffer": "-0.02*0.1*raw"},
            "upper_action": {"raw": "||physical_upper_delta||^2", "weight": -0.5, "after_penalty_coef": "-0.5*0.2*raw = -0.1*raw", "final_buffer": "-0.02*0.1*raw"},
            "approach_velocity": {"raw": "exp(-||root_v-target_v||^2/.25^2), gated no contact and dist>1.15m", "weight": 0.0, "after_penalty_coef": 0.0, "final_buffer": 0.0},
            "pre_push": {"raw": "0.5*(0.995*Phi_next-Phi_prev) when no contact", "weight": 0.5, "after_penalty_coef": "not a penalty", "final_buffer": "0.02 * raw (V11 adds an additional dt)", "phi": "exp(-(d_pre/.75)^2)*exp(-(yaw/.6)^2)", "status": "V11 implementation; logged pre_push_reward is before final dt"},
        },
        "total_buffer_formula": "0.02*(1.25*reach + 2.5*push + 2*alignment - .2*rate - .1*tilt - .1*upper + track + pre_delta)",
    }

    # Existing V11 archive has no saved policy/critic observation tensors.  Do
    # not fabricate a batch; report archived scalar telemetry separately.
    batch = {
        "status": "OBSERVATION_BATCH_NOT_PERSISTED",
        "reason": "V11 train/eval saved scalar metrics and checkpoints only; no actor/critic observation tensor dump exists. No simulator was launched for this source-only audit.",
        "source_schema_stats": {"actor_dim": 53, "critic_dim": 67, "expected_batch_shape": ["N", 53], "critic_batch_shape": ["N", 67]},
        "archived_scalar_rollout_stats": {
            "training": stats_csv(METRICS, ["reach_raw", "push_raw", "alignment_raw", "pre_push_phi", "pre_push_distance", "pre_push_yaw_error", "pre_push_reward", "ee_distance", "root_vx", "physical_vx_mean", "raw_vx_mean", "raw_vx_std", "mean_reward"]),
            "evaluation_u10_front": stats_csv(EVAL_METRICS, ["raw_vx", "physical_vx", "root_vx", "ee_distance", "reach_raw", "push_raw", "alignment_raw", "reward"]),
        },
    }

    payload = {
        "schema": "ACTUAL_V11_TENSOR_AND_REWARD_AUDIT",
        "audit_scope": "V11A actual source path; no training; no simulator launch",
        "generated_utc": "2026-08-25",
        "repo": str(REPO),
        "git_commit": git,
        "source_sha256": {str(p): sha(p) for p in (V11, V10, V9, V9C, V7C)},
        "runtime_call_path": [
            "V11 build_env -> V10.load_v9_module",
            "V9.install_v9_env",
            "V10.install_candidate_reward(candidate=v10a, approach_weight=0)",
            "V11.install_v11_adapter(candidate=v11a, weight_pre=0.5)",
            "V11 actor/critic = V9Actor/V9Critic",
        ],
        "network": {"actor": [53, 256, 128, 128, 11], "critic": [67, 256, 256, 128, 1], "ppo": {"lr_actor": 2e-5, "lr_critic": 2e-5, "gamma": 0.995, "gae_lambda": 0.95, "entropy": 0.0, "initial_logstd": -2.9, "horizon": 32, "epochs": 10, "minibatches": 4}},
        "observation": {"actor_dim": 53, "critic_dim": 67, "fields": actor_fields, "privileged_fields": privileged, "batch_stats": batch, "expected_v7_normalization_reference": {"source": str(V7C), "lines": "123-129", "base_lin_filter": "0.1 current + 0.9 previous", "base_ang_filter": "0.1 current + 0.9 previous", "upper_q": "actual - approved OLD reference", "upper_dq_scale": 0.1, "goal_xy_scale": 0.2}, "actual_v11_normalization_verdict": {"base_lin_filter": "MISSING", "base_ang_filter": "MISSING", "upper_q_relative_nominal": "MISSING", "upper_dq_x0.1": "MISSING", "goal_xy_x0.2": "MISSING"}},
        "action": {"dim": 11, "source": src(V11, "150-183", "V11 pre-step"), "raw_channels": ["a_vx", "a_vy_ignored", "a_wz", "upper_prox8"], "mapping": {"vx": "a_vx<=0 -> 0; a_vx>0 -> 0.30+0.40*clip(a_vx,0,1)", "vy": "0", "wz": "clip(1.6*clip(a_wz,-1,1),-1,1)", "upper_delta_rad": "0.25*clip(a_upper,-1,1)", "upper_indices": [0,1,2,3,7,8,9,10], "wrists": "immutable OLD upper reference"}, "raw_vs_physical": "raw action retained only in obs; reward smoothness uses physical_high_action"},
        "reward": reward,
        "verdict": {"source_audit": "PASS_WITH_CRITICAL_OBSERVATION_SCALE_MISMATCH", "reward_formula_audit": "PASS_FOR_V11A_IMPLEMENTATION", "command_smoothness_semantics": "PHYSICAL_COMMAND", "must_fix_before_v12_training": ["restore intended V7 observation filtering/scales or explicitly update contract; current V11 actor sees unfiltered absolute q/dq and unscaled goal"], "no_training_performed": True},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
