#!/usr/bin/env python3
"""Phase 1 forensic and dataset builder for the long Stage-A campaign.

The input observations are produced by the existing no-box evaluator.  This
tool only rebuilds the official 575-D frame; it does not create synthetic
states and does not modify a simulator or an ONNX file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
OFFICIAL_ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
ACTION_SCALE = 0.25
CONTROL_DT = 0.02
WALK_START_S = 5.0
WALK_END_S = 9.0
COMMANDS_DEG = (0.0, 2.0, 4.0, 6.0, 8.0)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return safe(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(safe(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_sources(npz_paths: list[Path], csv_paths: list[Path]):
    if len(npz_paths) != len(csv_paths):
        raise RuntimeError("OBSERVATION_AND_TELEMETRY_SOURCE_COUNTS_DIFFER")
    observations = []
    telemetry = []
    provenance = []
    for npz_path, csv_path in zip(npz_paths, csv_paths):
        if not npz_path.is_file() or not csv_path.is_file():
            raise RuntimeError(f"SOURCE_MISSING:{npz_path}:{csv_path}")
        with np.load(npz_path, allow_pickle=False) as capture:
            value = np.asarray(capture["actor_obs"], dtype=np.float32)
        if value.ndim != 2 or value.shape[1] != 575 or not np.isfinite(value).all():
            raise RuntimeError(f"OBSERVATION_CONTRACT_INVALID:{npz_path}:{value.shape}")
        with csv_path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) < value.shape[0] * 4:
            raise RuntimeError(f"TELEMETRY_TOO_SHORT:{csv_path}:{len(rows)}")
        # The evaluator writes one physics row per 5 ms and one actor frame
        # every four rows.  The last row in each control interval is the state
        # paired with the saved observation.
        control_rows = rows[3::4][: value.shape[0]]
        if len(control_rows) != value.shape[0]:
            raise RuntimeError(f"CONTROL_ALIGNMENT_FAILED:{npz_path}")
        walk_mask = np.asarray([row.get("phase") == "WALK" for row in control_rows], dtype=bool)
        if not np.any(walk_mask):
            raise RuntimeError(f"WALK_WINDOW_MISSING:{csv_path}")
        observations.append(value[walk_mask])
        telemetry.extend([row for row, keep in zip(control_rows, walk_mask) if keep])
        provenance.append({
            "actor_obs_npz": str(npz_path),
            "actor_obs_sha256": sha256(npz_path),
            "telemetry_csv": str(csv_path),
            "telemetry_sha256": sha256(csv_path),
            "all_control_observations": int(value.shape[0]),
            "walk_observations": int(np.count_nonzero(walk_mask)),
            "walk_time_s": [float(control_rows[np.flatnonzero(walk_mask)[0]]["time_s"]), float(control_rows[np.flatnonzero(walk_mask)[-1]]["time_s"])],
        })
    result = np.concatenate(observations, axis=0).astype(np.float32, copy=False)
    if result.shape[0] < 1000:
        raise RuntimeError(f"REAL_Q0_WALK_OBSERVATIONS_BELOW_1000:{result.shape[0]}")
    return result, telemetry, provenance


def rebuild_command(obs: np.ndarray, beta_rad: float, observation_module):
    """Replace command fields in every history frame through build_frame."""
    dims = observation_module.OBSERVATION_DIMS
    order = observation_module.OBSERVATION_ORDER
    scales = observation_module.OBSERVATION_SCALES
    frame_dim = observation_module.SINGLE_FRAME_DIM
    history = np.asarray(obs, dtype=np.float32).reshape(5, frame_dim)
    offsets = {}
    cursor = 0
    for name in order:
        offsets[name] = (cursor, cursor + dims[name])
        cursor += dims[name]
    rebuilt = []
    for frame in history:
        fields = {}
        for name in order:
            start, end = offsets[name]
            fields[name] = frame[start:end].astype(np.float32) / np.float32(scales[name])
        fields["command_waist_dofs"] = np.asarray([0.0, 0.0, beta_rad], dtype=np.float32)
        rebuilt.append(observation_module.build_frame(fields))
    return np.asarray(rebuilt, dtype=np.float32).reshape(575)


def actor_output(actor, values: np.ndarray, torch):
    with torch.no_grad():
        return actor.act_inference(torch.from_numpy(values).to(next(actor.parameters()).device)).detach().cpu().numpy().astype(np.float32)


def reward_decomposition(rows: list[dict], actions: np.ndarray, commands: tuple[float, ...]):
    """Compute observable official terms and document unavailable simulator terms."""
    def f(row, key, default=0.0):
        try:
            return float(row[key])
        except (KeyError, TypeError, ValueError):
            return default

    output = {}
    sigma_vel = 0.25
    sigma_waist = 0.05
    # The evaluator's control rows are q0/command-zero rows.  Velocity and
    # root values are exact.  Torso orientation uses the root pose proxy here;
    # exact torso-link values are emitted by the IsaacLab task instrumentation.
    for deg in commands:
        beta = math.radians(deg)
        values = {
            "tracking_lin_vel_x": [], "tracking_lin_vel_y": [], "tracking_ang_vel": [],
            "tracking_waist_dofs_tapping": [], "tracking_waist_dofs_stance": [],
            "penalty_torso_orientation_root_proxy": [],
        }
        for row in rows:
            vx, vy, wz = f(row, "vx_mps"), f(row, "vy_mps"), f(row, "wz_rps")
            waist = f(row, "waist_pitch_actual_rad")
            values["tracking_lin_vel_x"].append(math.exp(-((0.3 - vx) ** 2) / sigma_vel) * 2.0)
            values["tracking_lin_vel_y"].append(math.exp(-(vy ** 2) / sigma_vel) * 1.5)
            values["tracking_ang_vel"].append(math.exp(-(wz ** 2) / sigma_vel) * 4.0)
            tapping = math.exp(-((waist - beta) ** 2) / sigma_waist) * 1.0
            values["tracking_waist_dofs_tapping"].append(tapping * 0.5)
            values["tracking_waist_dofs_stance"].append(0.0)
            values["penalty_torso_orientation_root_proxy"].append(abs(f(row, "root_pitch_rad") - beta) + abs(f(row, "root_roll_rad")))
        output[f"beta_{int(deg):02d}"] = {
            "means_scaled_as_configured": {key: float(np.mean(value)) for key, value in values.items()},
            "command_relative_torso_formula": "abs(wrap(torso_pitch-command_pitch))+abs(torso_roll); root-pose proxy in this offline report",
            "unavailable_without_task_telemetry": ["torque", "dof_vel", "dof_acc", "action_rate", "contact/feet terms", "exact torso_link orientation"],
        }
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--observation-npz", action="append", required=True, type=Path)
    parser.add_argument("--telemetry-csv", action="append", required=True, type=Path)
    parser.add_argument("--lower-actor", required=True, type=Path)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]
    import torch
    import stage_a_onnx_actor_recovery as recovery
    import falcon_g1.cp1_policy as policy

    if recovery.sha256(recovery.OFFICIAL_ONNX) != OFFICIAL_ONNX_SHA:
        raise RuntimeError("OFFICIAL_ONNX_SHA_MISMATCH")
    observations, rows, sources = load_sources(args.observation_npz, args.telemetry_csv)
    payload = torch.load(args.lower_actor, map_location="cpu", weights_only=False)
    if payload.get("body_key") != "lower_body" or int(payload.get("action_dim", -1)) != 15:
        raise RuntimeError("LOWER_ACTOR_PROVENANCE_INVALID")
    actor = recovery.make_official_actor(15, 0.8).eval()
    actor.load_state_dict(payload["actor_state_dict"], strict=True)
    actor_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    actor.to(actor_device)

    base_action = actor_output(actor, observations, torch)
    waist_index = policy.OFFICIAL_POLICY_JOINT_ORDER.index("waist_pitch_joint")
    non_sagittal_names = (
        "left_hip_yaw_joint", "right_hip_yaw_joint", "left_hip_roll_joint", "right_hip_roll_joint",
        "left_ankle_roll_joint", "right_ankle_roll_joint", "waist_yaw_joint", "waist_roll_joint",
    )
    non_sagittal_indices = [policy.OFFICIAL_POLICY_JOINT_ORDER.index(name) for name in non_sagittal_names]
    variants, actions, targets, command_values = [], [], [], []
    sensitivity = {}
    for deg in COMMANDS_DEG:
        beta = math.radians(deg)
        obs_variant = np.stack([rebuild_command(item, beta, policy) for item in observations])
        action_variant = actor_output(actor, obs_variant, torch)
        delta = action_variant - base_action
        sensitivity[f"{deg:g}"] = {
            "command_rad": beta,
            "waist_action_index": waist_index,
            "waist_action_delta_mean": float(np.mean(delta[:, waist_index])),
            "waist_action_delta_std": float(np.std(delta[:, waist_index])),
            "waist_action_delta_min": float(np.min(delta[:, waist_index])),
            "waist_action_delta_max": float(np.max(delta[:, waist_index])),
            "S_waist_mean_action_per_rad": float(np.mean(delta[:, waist_index]) / beta) if beta else 0.0,
            "S_waist_median_action_per_rad": float(np.median(delta[:, waist_index]) / beta) if beta else 0.0,
            "non_sagittal_leakage_max_abs": float(np.max(np.abs(delta[:, non_sagittal_indices]))),
            "non_sagittal_leakage_mean_abs": float(np.mean(np.abs(delta[:, non_sagittal_indices]))),
            "all_action_delta_mean_abs": float(np.mean(np.abs(delta))),
        }
        teacher = base_action
        target = teacher.copy()
        target[:, waist_index] = np.clip(
            teacher[:, waist_index] + beta / ACTION_SCALE,
            -100.0,
            100.0,
        )
        variants.append(obs_variant)
        actions.append(action_variant)
        targets.append(target)
        command_values.append(np.full(observations.shape[0], beta, dtype=np.float32))

    variants_array = np.concatenate(variants, axis=0)
    action_array = np.concatenate(actions, axis=0)
    target_array = np.concatenate(targets, axis=0)
    commands_array = np.concatenate(command_values, axis=0)
    base_indices = np.tile(np.arange(observations.shape[0], dtype=np.int64), len(COMMANDS_DEG))
    np.savez_compressed(
        run_root / "supervised_dataset.npz",
        base_obs=observations,
        obs=variants_array,
        commands_rad=commands_array,
        teacher_action=np.concatenate([base_action] * len(COMMANDS_DEG), axis=0),
        stock_action=action_array,
        target_action=target_array,
        base_index=base_indices,
    )
    sensitivity_payload = {
        "status": "PASS",
        "real_q0_walk_observations": int(observations.shape[0]),
        "source_provenance": sources,
        "action_mapping": {"waist_joint": "waist_pitch_joint", "waist_action_index": waist_index, "official_order": list(policy.OFFICIAL_POLICY_JOINT_ORDER)},
        "observation_contract": {"dim": 575, "history": 5, "single_frame": 115, "command_field": "command_waist_dofs", "builder": "falcon_g1.cp1_policy.build_frame"},
        "commands_deg": list(COMMANDS_DEG),
        "action_scale": ACTION_SCALE,
        "target_contract": "q_target=default_joint_pos+action_scale*action; target waist uses command displacement from command-zero teacher and clips to +/-100",
        "sensitivity": sensitivity,
        "reward_decomposition": reward_decomposition(rows, base_action, COMMANDS_DEG),
        "reward_provenance": "official YAML scales and upstream formulas; observable telemetry terms exact, torque/dof/action-rate/torso-link terms unavailable in standalone CSV",
        "supervised_dataset": str(run_root / "supervised_dataset.npz"),
        "supervised_dataset_sha256": sha256(run_root / "supervised_dataset.npz"),
    }
    write_json(run_root / "phase1_forensic.json", sensitivity_payload)
    # CSV is intentionally flat so it can be inspected without a custom reader.
    with (run_root / "waist_sensitivity.csv").open("w", newline="") as stream:
        fields = ["command_deg"] + sorted(next(iter(sensitivity.values())).keys())
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for deg in COMMANDS_DEG:
            writer.writerow({"command_deg": deg, **sensitivity[f"{deg:g}"]})
    try:
        import matplotlib.pyplot as plt
        x = np.asarray(COMMANDS_DEG, dtype=float)
        y = np.asarray([sensitivity[f"{deg:g}"]["waist_action_delta_mean"] for deg in COMMANDS_DEG])
        leak = np.asarray([sensitivity[f"{deg:g}"]["non_sagittal_leakage_max_abs"] for deg in COMMANDS_DEG])
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
        axes[0].plot(x, y, "o-"); axes[0].set(xlabel="waist command (deg)", ylabel="mean waist action delta", title="S_waist forensic")
        axes[1].plot(x, leak, "o-", color="tab:red"); axes[1].set(xlabel="waist command (deg)", ylabel="max non-sagittal leakage", title="leakage")
        fig.savefig(run_root / "waist_sensitivity.png", dpi=140); plt.close(fig)
    except Exception as exc:
        sensitivity_payload["plot_error"] = f"{type(exc).__name__}: {exc}"
        write_json(run_root / "phase1_forensic.json", sensitivity_payload)
    print(json.dumps(safe(sensitivity_payload), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
