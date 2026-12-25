#!/usr/bin/env python3
"""Supervised waist-command bootstrap for the long Stage-A campaign.

Only the recovered lower actor is optimized.  The upper actor is copied
unchanged and the resulting artifacts keep the established 575 -> 15/14
contract.  This script never starts Isaac and never changes the official ONNX.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
OFFICIAL_ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
ACTION_SCALE = 0.25
WAIST_INDEX = 14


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


def load_actor(path: Path, recovery, torch, expected_key: str, dim: int):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {"stage", "provenance", "official_onnx", "official_onnx_sha256", "official_falcon_commit", "iteration", "critic_present", "optimizer_present", "actor_observation_dim", "body_key", "action_dim", "actor_state_dict"}
    if not required.issubset(payload):
        raise RuntimeError(f"ACTOR_METADATA_INCOMPLETE:{path}")
    if payload["body_key"] != expected_key or int(payload["action_dim"]) != dim:
        raise RuntimeError(f"ACTOR_BRANCH_MISMATCH:{path}")
    if int(payload["actor_observation_dim"]) != 575 or payload["official_onnx_sha256"] != OFFICIAL_SHA:
        raise RuntimeError(f"ACTOR_CONTRACT_MISMATCH:{path}")
    actor = recovery.make_official_actor(dim, 0.8 if dim == 15 else 0.6)
    actor.load_state_dict(payload["actor_state_dict"], strict=True)
    return actor, payload


def output_layers(actor, torch):
    return [layer for layer in actor.actor.module if isinstance(layer, torch.nn.Linear)]


def predict(actor, values, torch, device):
    actor.eval()
    with torch.no_grad():
        chunks = []
        for start in range(0, len(values), 1024):
            chunks.append(actor.act_inference(torch.from_numpy(values[start:start + 1024]).to(device)).cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32)


def fit(actor, obs, target, commands, train_mask, mode, torch, device, steps, seed):
    rng = np.random.default_rng(seed)
    layers = output_layers(actor, torch)
    for parameter in actor.parameters():
        parameter.requires_grad_(False)
    # Keep exploration exactly as recovered; only deterministic means are
    # supervised and std is never silently repurposed as a trainable signal.
    if mode == "head_only":
        layers[-1].weight.requires_grad_(True)
        layers[-1].bias.requires_grad_(True)
        allowed_rows = [WAIST_INDEX]
        fallback = False
    else:
        layers[-2].weight.requires_grad_(True)
        layers[-2].bias.requires_grad_(True)
        layers[-1].weight.requires_grad_(True)
        layers[-1].bias.requires_grad_(True)
        allowed_rows = [WAIST_INDEX]
        fallback = True
    params = [p for p in actor.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=2.0e-3 if mode == "head_only" else 3.0e-4)
    indices = np.flatnonzero(train_mask)
    if not len(indices):
        raise RuntimeError("EMPTY_SUPERVISED_TRAIN_SPLIT")
    obs_t = torch.from_numpy(obs).to(device)
    target_t = torch.from_numpy(target).to(device)
    command_t = torch.from_numpy(commands).to(device)
    batch_size = min(512, len(indices))
    history = []
    for step in range(int(steps)):
        selected = rng.choice(indices, size=batch_size, replace=len(indices) < batch_size)
        selected_t = torch.from_numpy(selected).to(device)
        output = actor.act_inference(obs_t[selected_t])
        waist_loss = torch.mean(torch.square(output[:, WAIST_INDEX] - target_t[selected_t, WAIST_INDEX]))
        # Preserve the exact command-zero teacher even in the fallback.
        zero_mask = torch.abs(command_t[selected_t]) < 1.0e-7
        if torch.any(zero_mask):
            zero_teacher = target_t[selected_t[zero_mask]]
            zero_loss = torch.mean(torch.square(output[zero_mask] - zero_teacher))
        else:
            zero_loss = torch.zeros((), device=device)
        if fallback:
            nonwaist = [i for i in range(15) if i != WAIST_INDEX]
            distill = torch.mean(torch.square(output[:, nonwaist] - target_t[selected_t][:, nonwaist]))
            loss = waist_loss + 4.0 * distill + 2.0 * zero_loss
        else:
            loss = waist_loss + 2.0 * zero_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # In fallback the last hidden layer can affect every output.  Freeze
        # all final output rows except waist exactly through a gradient mask.
        if layers[-1].weight.grad is not None:
            frozen_rows = [i for i in range(15) if i not in allowed_rows]
            layers[-1].weight.grad[frozen_rows] = 0.0
            layers[-1].bias.grad[frozen_rows] = 0.0
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        optimizer.step()
        if step % max(1, steps // 20) == 0 or step == steps - 1:
            history.append({"step": step, "loss": float(loss.item()), "waist_loss": float(waist_loss.item()), "zero_loss": float(zero_loss.item())})
    return history


def fit_paired_fallback(actor, obs, target, commands, base_index, train_mask, torch, device, steps, seed):
    """Teach command response as a paired delta while preserving q0 exactly.

    Absolute action targets are dominated by gait-state variance because the
    recovered network intentionally gives command_waist_dofs almost no weight.
    Pairing each command variant with the same real q0 state isolates the
    requested ``beta/action_scale`` residual without unfreezing earlier layers.
    """
    rng = np.random.default_rng(seed)
    layers = output_layers(actor, torch)
    for parameter in actor.parameters():
        parameter.requires_grad_(False)
    layers[-2].weight.requires_grad_(True)
    layers[-2].bias.requires_grad_(True)
    layers[-1].weight.requires_grad_(True)
    layers[-1].bias.requires_grad_(True)
    params = [layers[-2].weight, layers[-2].bias, layers[-1].weight, layers[-1].bias]
    optimizer = torch.optim.Adam(params, lr=1.0e-3)
    train_base = np.unique(base_index[train_mask])
    command_levels = sorted(float(value) for value in np.unique(commands) if value > 1.0e-7)
    index_by_command = {}
    for command in [0.0] + command_levels:
        indices = np.flatnonzero(np.isclose(commands, command))
        lookup = {int(base_index[index]): int(index) for index in indices if bool(train_mask[index])}
        if set(train_base.tolist()) - set(lookup):
            raise RuntimeError(f"PAIRED_DATASET_MISSING_COMMAND:{command}")
        index_by_command[command] = np.asarray([lookup[int(value)] for value in train_base], dtype=np.int64)
    obs_t = torch.from_numpy(obs).to(device)
    target_t = torch.from_numpy(target).to(device)
    base_lookup = index_by_command[0.0]
    batch_size = min(512, len(train_base))
    frozen_rows = [index for index in range(15) if index != WAIST_INDEX]
    history = []
    for step in range(int(steps)):
        chosen = rng.integers(0, len(train_base), size=batch_size)
        zero_indices = torch.from_numpy(base_lookup[chosen]).to(device)
        level = command_levels[int(rng.integers(0, len(command_levels)))]
        command_indices = torch.from_numpy(index_by_command[level][chosen]).to(device)
        zero_output = actor.act_inference(obs_t[zero_indices])
        command_output = actor.act_inference(obs_t[command_indices])
        wanted_delta = torch.full((batch_size,), level / ACTION_SCALE, dtype=torch.float32, device=device)
        delta_loss = torch.mean(torch.square(command_output[:, WAIST_INDEX] - zero_output[:, WAIST_INDEX] - wanted_delta))
        zero_preservation = torch.mean(torch.square(zero_output - target_t[zero_indices]))
        nonwaist_pair = torch.mean(torch.square(command_output[:, frozen_rows] - zero_output[:, frozen_rows]))
        loss = delta_loss + 30.0 * zero_preservation + 2.0 * nonwaist_pair
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        layers[-1].weight.grad[frozen_rows] = 0.0
        layers[-1].bias.grad[frozen_rows] = 0.0
        torch.nn.utils.clip_grad_norm_(params, 20.0)
        optimizer.step()
        if step % max(1, steps // 20) == 0 or step == steps - 1:
            history.append({
                "step": step,
                "loss": float(loss.item()),
                "paired_delta_loss": float(delta_loss.item()),
                "zero_preservation_loss": float(zero_preservation.item()),
                "nonwaist_pair_loss": float(nonwaist_pair.item()),
            })
    return history


def evaluate(actor, obs, target, commands, heldout_mask, torch, device):
    prediction = predict(actor, obs, torch, device)
    nonwaist_indices = [i for i in range(15) if i != WAIST_INDEX]
    zero_prediction = prediction[heldout_mask & (np.abs(commands) < 1.0e-7), WAIST_INDEX]
    rows = []
    for deg in (0.0, 2.0, 4.0, 6.0, 8.0):
        beta = np.deg2rad(deg)
        mask = heldout_mask & (np.abs(commands - beta) < 1.0e-7)
        if not np.any(mask):
            continue
        expected = target[mask, WAIST_INDEX]
        rows.append({
            "command_deg": deg,
            "count": int(np.count_nonzero(mask)),
            "predicted_waist_action_mean": float(np.mean(prediction[mask, WAIST_INDEX])),
            "target_waist_action_mean": float(np.mean(expected)),
            "waist_target_mae": float(np.mean(np.abs(prediction[mask, WAIST_INDEX] - expected))),
            "predicted_minus_zero_mean": float(np.mean(prediction[mask, WAIST_INDEX] - zero_prediction.mean())) if deg else 0.0,
            "nonwaist_mae_to_teacher": float(np.mean(np.abs(prediction[mask][:, nonwaist_indices] - target[mask][:, nonwaist_indices]))),
        })
    nonzero = [row for row in rows if row["command_deg"] > 0]
    means = np.asarray([row["predicted_waist_action_mean"] for row in rows], dtype=float)
    target_means = np.asarray([row["target_waist_action_mean"] for row in rows], dtype=float)
    monotonic = bool(np.all(np.diff(means) >= -0.02)) if len(means) >= 2 else False
    sign = bool(np.mean(means[-1] - means[0]) > 0.02) if len(means) else False
    response_ratio = float(np.mean([row["waist_target_mae"] for row in nonzero])) if nonzero else float("inf")
    command_span = math.radians(8.0)
    actual_slope = float((means[-1] - means[0]) / command_span) if len(means) >= 2 else 0.0
    target_slope = float((target_means[-1] - target_means[0]) / command_span) if len(target_means) >= 2 else 0.0
    slope_ratio = float(actual_slope / target_slope) if abs(target_slope) > 1.0e-9 else 0.0
    zero_mae = float(rows[0]["waist_target_mae"]) if rows else float("inf")
    return {
        "rows": rows,
        "monotonic_non_decreasing": monotonic,
        "positive_forward_lean_response": sign,
        "mean_nonzero_waist_target_mae": response_ratio,
        "response_slope_action_per_rad": actual_slope,
        "target_slope_action_per_rad": target_slope,
        "response_slope_fraction_of_target": slope_ratio,
        "zero_command_waist_action_mae": zero_mae,
        "heldout_prediction": prediction,
        # This is a bootstrap validity check, not a locomotion gate.  It asks
        # for a visible monotonic response, a material fraction of the PD
        # residual target, and retained command-zero behavior; Phase 3 is the
        # first dynamics decision point.
        "pass": bool(monotonic and sign and slope_ratio >= 0.35 and zero_mae <= 0.12),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--source-lower", required=True, type=Path)
    parser.add_argument("--source-upper", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument("--head-steps", type=int, default=1800)
    parser.add_argument("--fallback-steps", type=int, default=10000)
    args = parser.parse_args()
    run_root = args.run_root.resolve(); artifact_root = run_root / "artifacts"
    artifact_root.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import torch
    import stage_a_onnx_actor_recovery as recovery

    if sha256(OFFICIAL_ONNX) != OFFICIAL_SHA:
        raise RuntimeError("OFFICIAL_ONNX_SHA_MISMATCH")
    lower, lower_meta = load_actor(args.source_lower, recovery, torch, "lower_body", 15)
    upper, upper_meta = load_actor(args.source_upper, recovery, torch, "upper_body", 14)
    with np.load(args.dataset, allow_pickle=False) as data:
        obs = np.asarray(data["obs"], dtype=np.float32)
        commands = np.asarray(data["commands_rad"], dtype=np.float32)
        target = np.asarray(data["target_action"], dtype=np.float32)
        base_index = np.asarray(data["base_index"], dtype=np.int64)
    if obs.ndim != 2 or obs.shape[1] != 575 or len(obs) != len(commands) or len(obs) != len(target):
        raise RuntimeError("SUPERVISED_DATASET_CONTRACT_INVALID")
    rng = np.random.default_rng(args.seed)
    unique_base = np.unique(base_index)
    rng.shuffle(unique_base)
    split = max(1, int(round(0.8 * len(unique_base))))
    train_base = set(unique_base[:split].tolist())
    train_mask = np.asarray([value in train_base for value in base_index], dtype=bool)
    heldout_mask = ~train_mask
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    lower.to(device)
    before = {key: value.detach().clone() for key, value in lower.state_dict().items()}
    started = time.time()
    head_history = fit(lower, obs, target, commands, train_mask, "head_only", torch, device, args.head_steps, args.seed)
    head_eval = evaluate(lower, obs, target, commands, heldout_mask, torch, device)
    mode = "head_only"
    fallback_history = []
    final_eval = head_eval
    if not head_eval["pass"]:
        # Revert before the fallback so the fallback is a clean comparison
        # against the recovered official actor, not a compound update.
        lower.load_state_dict(before, strict=True)
        fallback_history = fit_paired_fallback(
            lower, obs, target, commands, base_index, train_mask, torch, device, args.fallback_steps, args.seed + 1
        )
        final_eval = evaluate(lower, obs, target, commands, heldout_mask, torch, device)
        mode = "last_hidden_plus_head"
    lower.eval(); upper.eval()
    lower_cpu, upper_cpu = lower.cpu(), upper.cpu()
    lower_path = artifact_root / "lower_actor_recovered.pt"
    upper_path = artifact_root / "upper_actor_recovered.pt"
    common = {
        "stage": "STAGE_A_LONG_CAMPAIGN_WAIST_THEN_UPPER_ADAPTATION",
        "provenance": "SUPERVISED_WAIST_BOOTSTRAP_FROM_EXACT_RECOVERED_OFFICIAL_ACTOR",
        "official_onnx": str(OFFICIAL_ONNX),
        "official_onnx_sha256": OFFICIAL_SHA,
        "official_falcon_commit": COMMIT,
        "iteration": "SUPERVISED_BOOTSTRAP",
        "critic_present": False,
        "optimizer_present": False,
        "actor_observation_dim": 575,
        "source_actor": {"lower": str(args.source_lower), "lower_sha256": sha256(args.source_lower), "upper": str(args.source_upper), "upper_sha256": sha256(args.source_upper)},
        "supervised_contract": {"action_scale": ACTION_SCALE, "waist_action_index": WAIST_INDEX, "mode": mode, "target": "command-zero teacher + (q_cmd-q_ref0)/action_scale, clipped +/-100"},
    }
    torch.save({**common, "body_key": "lower_body", "action_dim": 15, "actor_state_dict": lower_cpu.state_dict()}, lower_path)
    torch.save({
        **upper_meta,
        "stage": common["stage"],
        "provenance": "COPIED_EXACT_RECOVERED_OFFICIAL_UPPER_ACTOR_FOR_SUPERVISED_WAIST_BOOTSTRAP",
        "source_actor_sha256": sha256(args.source_upper),
    }, upper_path)
    onnx_path = artifact_root / "supervised_waist_bootstrap.onnx"
    recovery.export_bootstrap(lower_cpu, upper_cpu, onnx_path, torch)
    checkpoint = {
        "stage": common["stage"], "provenance": common["provenance"], "mode": mode,
        "lower_actor_state_dict": lower_cpu.state_dict(), "upper_actor_state_dict": upper_cpu.state_dict(),
        "optimizer_present": False, "critic_present": False,
    }
    torch.save(checkpoint, artifact_root / "supervised_waist_bootstrap.pt")
    # Flat response CSV and plot are part of the user-visible Phase-2 artifact.
    response_rows = final_eval["rows"]
    import csv
    with (run_root / "waist_supervised_response.csv").open("w", newline="") as stream:
        if response_rows:
            writer = csv.DictWriter(stream, fieldnames=list(response_rows[0])); writer.writeheader(); writer.writerows(response_rows)
    try:
        import matplotlib.pyplot as plt
        x = [row["command_deg"] for row in response_rows]
        pred = [row["predicted_waist_action_mean"] for row in response_rows]
        expected = [row["target_waist_action_mean"] for row in response_rows]
        fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(x, pred, "o-", label="bootstrap"); ax.plot(x, expected, "--", label="target"); ax.set(xlabel="command (deg)", ylabel="waist action", title=f"supervised waist response: {mode}"); ax.legend(); fig.tight_layout(); fig.savefig(run_root / "waist_supervised_response.png", dpi=140); plt.close(fig)
    except Exception:
        pass
    report = {
        "status": "PASS" if final_eval["pass"] else "FAIL",
        "mode": mode,
        "head_only": {"history": head_history, "evaluation": {key: value for key, value in head_eval.items() if key != "heldout_prediction"}},
        "fallback": {"history": fallback_history, "evaluation": {key: value for key, value in final_eval.items() if key != "heldout_prediction"}} if fallback_history else None,
        "train_samples": int(np.count_nonzero(train_mask)), "heldout_samples": int(np.count_nonzero(heldout_mask)),
        "wall_time_s": float(time.time() - started),
        "artifacts": {"lower": str(lower_path), "upper": str(upper_path), "onnx": str(onnx_path), "checkpoint": str(artifact_root / "supervised_waist_bootstrap.pt")},
        "provenance": common,
    }
    write_json(run_root / "phase2_supervised_bootstrap.json", report)
    print(json.dumps(safe(report), indent=2), flush=True)
    return 0 if final_eval["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
