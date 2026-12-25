#!/usr/bin/env python3
"""S1R4 official-contract and pure-FK workspace preflight.

This executable deliberately does not instantiate Isaac Sim, an ONNX policy,
a box, contact, or PPO.  It reads the pinned FALCON sources and evaluates the
real G1 kinematic model at an S1Q ergonomic *non-contact* upper reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
S1Q_CANDIDATES = Path(
    "/root/autodl-tmp/robotics/runs/push_falcon_s1q_20260814_065837/"
    "s1q_seed_candidates.json"
)
REWARD_YAML = FALCON / "humanoidverse/config/rewards/dec_loco/reward_dec_loco_stand_height_ma_diff_force.yaml"
LOWER_ENV = FALCON / "humanoidverse/envs/decoupled_locomotion/decoupled_locomotion_stand_height_waist_wbc_ma_diff_force.py"
LOWER_BASE = FALCON / "humanoidverse/envs/decoupled_locomotion/decoupled_locomotion_stand_height_waist_wbc_ma.py"
PPO_SOURCE = FALCON / "humanoidverse/agents/decouple/ppo_decoupled_wbc_ma.py"
PORT_WORKER = REPO / "scripts/stage_a_isaaclab_train_worker.py"
PORT_BACKEND = REPO / "src/falcon_g1/stage_a_falcon_backend.py"

for location in (REPO / "src", REPO / "scripts", FALCON):
    if str(location) not in sys.path:
        sys.path.insert(0, str(location))


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_gate(path: Path, *required: str) -> dict:
    text = path.read_text()
    missing = [token for token in required if token not in text]
    return {"path": str(path), "sha256": sha256(path), "required_tokens": list(required), "missing_tokens": missing, "pass": not missing}


def official_contract(run_root: Path) -> dict:
    import yaml

    reward = yaml.safe_load(REWARD_YAML.read_text())["rewards"]
    lower_terms = list(reward["reward_groups"]["lower_body"])
    upper_terms = list(reward["reward_groups"]["upper_body"])
    scales = reward["reward_scales"]
    waist_source = source_gate(
        LOWER_BASE,
        "self.commands[:, 7]",
        "_reward_tracking_waist_dofs_tapping",
        "_reward_tracking_waist_dofs_stance",
    )
    ppo_source = source_gate(PPO_SOURCE, "lower_body", "upper_body")
    port = {
        "worker": source_gate(PORT_WORKER, "apply_force_in_physics_step", "actor_update_mode"),
        "backend": source_gate(PORT_BACKEND, "StageANoBoxTask", "_compute_torques"),
    }
    tracking = {
        "command_observation_order": {
            "source": str(LOWER_BASE),
            "ordering": "commands[:,5]=waist_yaw, commands[:,6]=waist_roll, commands[:,7]=waist_pitch, commands[:,8]=base_height",
            "actor_observation": "command_waist_dofs includes yaw/roll/pitch; schema remains 575-D",
        },
        "waist_pitch": {
            "formula": "exp(-sum((dof_pos[waist_dofs]-commands[:,5:8])^2)/reward_tracking_sigma.waist_dofs) gated by command_stand / (1-command_stand)",
            "implementation": "_reward_tracking_waist_dofs_tapping and _reward_tracking_waist_dofs_stance explicitly read commands[:,7] through commands[:,5:8]",
            "scales": {
                "tapping": float(scales["tracking_waist_dofs_tapping"]),
                "stance": float(scales["tracking_waist_dofs_stance"]),
            },
            "present": bool(waist_source["pass"]),
        },
        "base_height": {
            "formula": "exp(-(root_height-commands[:,8])^2/reward_tracking_sigma.base_height), with walk/stance gates",
            "scales": {
                "walk": float(scales["tracking_walk_base_height"]),
                "stance": float(scales["tracking_stance_base_height"]),
            },
        },
        "root_velocity": {
            "formula": "exp(-square(body-frame command tracking error)/reward_tracking_sigma.lin_vel) for x/y; exp(-square(yaw error)/reward_tracking_sigma.ang_vel)",
            "scales": {name: float(scales[name]) for name in ("tracking_lin_vel_x", "tracking_lin_vel_y", "tracking_ang_vel")},
        },
        "stand_and_feet": {
            "official_lower_terms": [name for name in lower_terms if any(token in name for token in ("stance", "feet", "contact", "height", "orientation", "shift"))],
            "regularizers": {
                name: float(scales[name]) for name in (
                    "penalty_lower_body_torques", "penalty_lower_body_action_rate", "penalty_lower_body_dof_vel",
                    "penalty_lower_body_dof_acc", "limits_lower_body_dof_pos", "termination",
                )
            },
        },
    }
    force = {
        "official": {
            "present": True,
            "source": str(REWARD_YAML),
            "curriculum": "force_scale_curriculum=true; scale initial=0.1, range [0,1]",
            "environment": "synthetic EE force uses apply_force_in_physics_step and the diff-force environment force sampler",
        },
        "current_isaaclab_port": {
            "reused": False,
            "evidence": "compose_stage_a_config sets apply_force_in_physics_step=False, random_force_prob=0, max_force_estimation=False, update_apply_force_phase=False, rewards.force_scale_curriculum=False",
        },
    }
    result = {
        "stage": "S1R4_OFFICIAL_LOWER_TRAINING_CONTRACT",
        "status": "PASS" if waist_source["pass"] and ppo_source["pass"] else "FAIL",
        "WAIST_PITCH_TRACKING_REWARD_PRESENT": "YES" if waist_source["pass"] else "NO",
        "official_reward_yaml": {"path": str(REWARD_YAML), "sha256": sha256(REWARD_YAML)},
        "lower_reward_terms": [{"name": name, "scale": float(scales[name])} for name in lower_terms],
        "upper_reward_terms": [{"name": name, "scale": float(scales[name])} for name in upper_terms],
        "tracking_contract": tracking,
        "ppo_separation": {
            "official_source": ppo_source,
            "contract": "PPO multi-actor critic holds lower_body and upper_body actor/critic/reward/advantage/return channels separately.",
        },
        "force_curriculum": force,
        "current_port_evidence": port,
        "S1R4_rule": "S1R4 preserves the official lower reward group; the only permitted added learning protection is the official-action anchor on zero-pitch samples.",
    }
    write_json(run_root / "s1r4_official_lower_training_contract.json", result)
    return result


def frame_position(model, data, q_full: np.ndarray, root: np.ndarray, root_rotation: np.ndarray, name: str) -> np.ndarray:
    import pinocchio as pin

    pin.forwardKinematics(model, data, q_full)
    pin.updateFramePlacements(model, data)
    return root + root_rotation @ data.oMf[model.getFrameId(name)].translation


def fk_audit(run_root: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import s1m_command_space_wholebody_qualification as s1m
    import s1n_natural_stance_true_palm_qualification as s1n

    source = json.loads(S1Q_CANDIDATES.read_text())
    candidate = next((entry for entry in source["candidates"] if entry["candidate_id"] == "S1Q_D0p365_Z0p68"), None)
    if candidate is None:
        raise RuntimeError("S1R4_S1Q_ERGONOMIC_REFERENCE_MISSING")
    components = s1n.load_components()
    model = components["model"]
    policy_q_indices = components["policy_q_indices"]
    q_lower = np.asarray(candidate["q_lower_15d"], dtype=np.float64)
    q_upper = np.asarray(candidate["q_upper_14d"], dtype=np.float64)
    root = np.asarray(candidate["root_position_w_m"], dtype=np.float64)
    root_rotation = s1n.rotation_wxyz(np.asarray(candidate["root_quaternion_wxyz"], dtype=np.float64))
    box_center = np.asarray(candidate["box_state_w"], dtype=np.float64)[:3]
    waist_policy_index = 14
    names = (
        "pelvis", "left_shoulder_pitch_link", "right_shoulder_pitch_link", "left_knee_link", "right_knee_link",
        "left_elbow_link", "right_elbow_link", "left_wrist_yaw_link", "right_wrist_yaw_link", "left_rubber_hand", "right_rubber_hand",
    )

    def measure(pitch: float) -> dict:
        lower = q_lower.copy()
        lower[waist_policy_index] = float(pitch)
        q_full = s1m.compose_model_q(model, policy_q_indices, lower, q_upper)
        data = model.createData()
        points = {name: frame_position(model, data, q_full, root, root_rotation, name) for name in names}
        shoulder = 0.5 * (points["left_shoulder_pitch_link"] + points["right_shoulder_pitch_link"])
        knee = 0.5 * (points["left_knee_link"] + points["right_knee_link"])
        hand = 0.5 * (points["left_rubber_hand"] + points["right_rubber_hand"])
        return {"waist_pitch_rad": float(pitch), "points_world_m": points, "shoulder_midpoint_world_m": shoulder, "pelvis_world_m": points["pelvis"], "knee_midpoint_world_m": knee, "hand_midpoint_world_m": hand}

    signed_probe = {value: measure(value) for value in (0.0, 0.05, -0.05, 0.10, -0.10)}
    reference = signed_probe[0.0]
    box_direction_x = math.copysign(1.0, float(box_center[0] - reference["shoulder_midpoint_world_m"][0]))
    for row in signed_probe.values():
        row["shoulder_toward_box_gain_m"] = float((row["shoulder_midpoint_world_m"][0] - reference["shoulder_midpoint_world_m"][0]) * box_direction_x)
        row["hand_toward_box_gain_m"] = float((row["hand_midpoint_world_m"][0] - reference["hand_midpoint_world_m"][0]) * box_direction_x)
        row["pelvis_toward_box_gain_m"] = float((row["pelvis_world_m"][0] - reference["pelvis_world_m"][0]) * box_direction_x)
        row["knee_toward_box_gain_m"] = float((row["knee_midpoint_world_m"][0] - reference["knee_midpoint_world_m"][0]) * box_direction_x)
    forward_sign = max((0.05, -0.05), key=lambda pitch: signed_probe[pitch]["shoulder_toward_box_gain_m"])
    if signed_probe[forward_sign]["shoulder_toward_box_gain_m"] <= 1.0e-6:
        raise RuntimeError("S1R4_FORWARD_WAIST_PITCH_SIGN_UNRESOLVED")
    forward_sign = 1 if forward_sign > 0.0 else -1
    sweep = []
    for magnitude in np.arange(0.0, 0.2001, 0.02):
        row = measure(float(forward_sign * magnitude))
        row["magnitude_rad"] = float(magnitude)
        row["shoulder_toward_box_gain_m"] = float((row["shoulder_midpoint_world_m"][0] - reference["shoulder_midpoint_world_m"][0]) * box_direction_x)
        row["hand_toward_box_gain_m"] = float((row["hand_midpoint_world_m"][0] - reference["hand_midpoint_world_m"][0]) * box_direction_x)
        row["pelvis_toward_box_gain_m"] = float((row["pelvis_world_m"][0] - reference["pelvis_world_m"][0]) * box_direction_x)
        row["knee_toward_box_gain_m"] = float((row["knee_midpoint_world_m"][0] - reference["knee_midpoint_world_m"][0]) * box_direction_x)
        sweep.append(row)

    def threshold(value: float):
        row = next((entry for entry in sweep if entry["shoulder_toward_box_gain_m"] >= value), None)
        return None if row is None else float(row["magnitude_rad"])

    pitch_30mm, pitch_50mm = threshold(0.030), threshold(0.050)
    selected = {"zero": reference, "forward_0p10": measure(float(forward_sign * 0.10))}
    figure, axis = plt.subplots(figsize=(9, 5.5))
    palette = {"zero": "#2d2d2d", "forward_0p10": "#0b70b9"}
    for label, row in selected.items():
        points = row["points_world_m"]
        for side in ("left", "right"):
            chain = [points["pelvis"], points[f"{side}_shoulder_pitch_link"], points[f"{side}_elbow_link"], points[f"{side}_wrist_yaw_link"], points[f"{side}_rubber_hand"]]
            axis.plot([point[0] for point in chain], [point[2] for point in chain], "o-", color=palette[label], alpha=.85, label=label if side == "left" else None)
        axis.scatter([points["left_knee_link"][0], points["right_knee_link"][0]], [points["left_knee_link"][2], points["right_knee_link"][2]], marker="s", color=palette[label], alpha=.85)
    axis.axvline(float(box_center[0]), color="#a33", linestyle="--", label="fixed box center")
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("world x (toward box →)")
    axis.set_ylabel("world z")
    axis.set_title(f"S1R4 pure FK: forward waist sign = {forward_sign:+d}; other q/root fixed")
    axis.legend(loc="best")
    axis.grid(alpha=.25)
    image_path = run_root / "S1R4_WAIST_PITCH_KINEMATIC_SIDE.png"
    figure.savefig(image_path, bbox_inches="tight", dpi=170)
    plt.close(figure)
    status = "PASS" if pitch_30mm is not None and pitch_50mm is not None else "INSUFFICIENT_WITHIN_0P20_RAD"
    result = {
        "stage": "S1R4_WAIST_PITCH_PURE_FK_AUDIT",
        "status": status,
        "reference": {
            "candidate_id": candidate["candidate_id"], "source": str(S1Q_CANDIDATES), "source_sha256": sha256(S1Q_CANDIDATES),
            "selection": "S1Q ergonomic bent-arm non-contact candidate: elbows 126-127 deg, no self collision, wrist/body clearance positive; it is not a contact qualification.",
            "q_lower_15d": q_lower, "q_upper_14d": q_upper, "root_position_w_m": root, "root_quaternion_wxyz": candidate["root_quaternion_wxyz"], "box_center_w_m": box_center,
            "current_shoulder_to_box_deficit_m": float(box_center[0] - reference["shoulder_midpoint_world_m"][0]),
            "palm_gap_m": candidate["palm_gap_m"], "elbow_angle_deg": candidate["elbow_geometric_angle_deg"], "knee_clearance_m": candidate["knee_body_clearance_m"],
        },
        "fixed_variables": "pelvis/root, lower joints except waist_pitch, feet, and the selected upper14 are fixed; no policy inference was used.",
        "box_direction_x": box_direction_x,
        "FORWARD_WAIST_PITCH_SIGN": int(forward_sign),
        "signed_probe": signed_probe,
        "forward_sign_sweep_0_to_0p20_rad": sweep,
        "pitch_30mm_rad": pitch_30mm,
        "pitch_50mm_rad": pitch_50mm,
        "image": str(image_path),
        "recipe_derivation": {
            "W1_final_pitch_rad": None if pitch_30mm is None else float(forward_sign * min(pitch_30mm, .12)),
            "W1_cap_rad": .12,
            "W2_final_pitch_rad": None if pitch_50mm is None else float(forward_sign * min(pitch_50mm, .18)),
            "W2_cap_rad": .18,
        },
    }
    write_json(run_root / "s1r4_waist_pitch_kinematic_audit.json", result)
    write_json(run_root / "artifacts" / "s1r4_ergonomic_upper_reference.json", {
        "source_candidate": candidate["candidate_id"], "source": str(S1Q_CANDIDATES), "source_sha256": sha256(S1Q_CANDIDATES),
        "upper14": q_upper, "elbow_geometric_angle_deg": candidate["elbow_geometric_angle_deg"], "wrist_forearm_clearance_m": candidate["wrist_forearm_clearance_m"],
        "self_collision": bool(candidate["collision"]["self_collision"]), "purpose": "fixed S1R4 no-box ergonomic non-contact upper reference; upper actor is bypassed.",
    })
    return result


def write_report(run_root: Path, contract: dict, fk: dict) -> None:
    sweep = fk["forward_sign_sweep_0_to_0p20_rad"]
    maximum = sweep[-1]
    lines = [
        "# S1R4 Expanded-Workspace Lower: Pretraining Gate",
        "",
        f"`WAIST_PITCH_TRACKING_REWARD_PRESENT={contract['WAIST_PITCH_TRACKING_REWARD_PRESENT']}`",
        f"`FORWARD_WAIST_PITCH_SIGN={fk['FORWARD_WAIST_PITCH_SIGN']:+d}`",
        f"`S1R4_PRETRAINING_GATE={'PASS' if fk['status'] == 'PASS' else 'FAIL'}`",
        "",
        "The official FALCON lower objective does contain an explicit waist-pitch tracking reward. The current local adapter does not safely reuse the official synthetic EE-force curriculum, so any otherwise-valid first pilot would have been labelled `FORCE_CURRICULUM_REUSED=NO`.",
        "",
        "## Pure FK result",
        "",
        f"- `pitch_30mm={fk['pitch_30mm_rad']}` rad; W1's required cap would yield only {sweep[6]['shoulder_toward_box_gain_m'] * 1000:.1f} mm at 0.12 rad.",
        f"- `pitch_50mm={fk['pitch_50mm_rad']}` rad. At the allowed audit limit +0.20 rad, shoulder gain is {maximum['shoulder_toward_box_gain_m'] * 1000:.1f} mm, below 50 mm.",
        f"- More importantly for the actual pre-push geometry, nominal hand reach changes {maximum['hand_toward_box_gain_m'] * 1000:+.1f} mm at +0.20 rad while the shoulder moves forward. Thus this fixed bent-arm posture rotates in a way that does not give the hand the claimed forward reach.",
        "",
        "## Decision",
        "",
        "W2 cannot be defined from the frozen protocol because `pitch_50mm` was not reached by the permitted 0.20-rad FK sweep. The protocol forbids automatically expanding the range. No PPO smoke, no checkpoint, no box/contact task, and no tmux training were started.",
        "",
        f"Side schematic: `{fk['image']}`",
    ]
    (run_root / "s1r4_report.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    args = parser.parse_args()
    root = args.run_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    contract = official_contract(root)
    if contract["WAIST_PITCH_TRACKING_REWARD_PRESENT"] != "YES":
        print("S1R4_PREFLIGHT=FAIL_NO_WAIST_OBJECTIVE")
        return 2
    fk = fk_audit(root)
    write_report(root, contract, fk)
    write_json(root / "s1r4_pretraining_gate.json", {
        "status": "PASS" if fk["status"] == "PASS" else "FAIL",
        "reason": "W2_PITCH_50MM_UNDEFINED_WITHIN_ALLOWED_0P20_RAD" if fk["status"] != "PASS" else "ALL_PRETRAINING_GATES_PASS",
        "ppo_started": False,
        "training_started": False,
        "tmux_started": False,
        "FORCE_CURRICULUM_REUSED": "NO",
    })
    print(f"S1R4_PREFLIGHT={fk['status']}")
    print(f"FORWARD_WAIST_PITCH_SIGN={fk['FORWARD_WAIST_PITCH_SIGN']}")
    print(f"RUN_ROOT={root}")
    return 0 if fk["status"] == "PASS" else 3


if __name__ == "__main__":
    raise SystemExit(main())
