#!/usr/bin/env python3
"""Read-only V8 action/exploration coverage audit.

This script intentionally does not import Isaac Sim or create an environment.
It reconstructs the exact 53-D V8 actor observation at the registered fixed
reset from archived reset geometry, then evaluates the serialized *actor
weights only*.  A second population of 1,024 observations is synthesized from
the paper-level object/goal reset ranges specified by S2X_VOFA_G1_V8 learning
root-cause gate.  Normal tails and seeded Monte-Carlo samples are diagnostic
only; no optimizer, PPO update, physics step, or checkpoint write is done.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.falcon_g1.vofa_v6_contract import (
    PROXIMAL_ARM_UPPER_INDICES,
    V6TeacherActor,
    build_actor_observation,
)


DEFAULT_RUN = Path(
    "/root/autodl-tmp/robotics/runs/"
    "s2x_vofa_g1_v8_front_goal_reproduction_20260824_retry1"
)
OLD_REF = Path(
    "/root/autodl-tmp/robotics/runs/"
    "s2x_vofa_g1_baseline_contract_reset_v3_20260824/OLD_SPHERE_REFERENCE.json"
)
RESET_STATE = Path(
    "/root/autodl-tmp/robotics/runs/"
    "s2x_vofa_g1_v8_front_goal_reproduction_20260824/RESET_STATE.json"
)
THRESHOLDS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)
SEED = 20260824
STD_RAW_DEFAULT = math.exp(-2.9)
PHYSICAL_VX_SCALE = 0.7
PHYSICAL_WZ_SCALE = 1.6


def normal_sf(x: np.ndarray | float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * np.vectorize(math.erfc)(x / np.sqrt(2.0))


def clean(v):
    if isinstance(v, torch.Tensor):
        return clean(v.detach().cpu().tolist())
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return float(v)
    if isinstance(v, (np.integer, int, bool)) or v is None or isinstance(v, str):
        return v
    return str(v)


def load_actor(path: Path) -> tuple[V6TeacherActor, dict]:
    # weights_only=True is deliberate: checkpoints are treated as untrusted
    # tensor containers in this read-only audit.
    payload = torch.load(path, map_location="cpu", weights_only=True)
    actor = V6TeacherActor().cpu().eval()
    actor.load_state_dict(payload["actor"], strict=True)
    return actor, payload


def fixed_observation() -> torch.Tensor:
    reset = json.loads(RESET_STATE.read_text())
    old = json.loads(OLD_REF.read_text())["upper_q_14d"]
    sphere = torch.tensor(reset["sphere_centers_world_xyz"], dtype=torch.float32)
    box = torch.tensor([1.8, 0.0, 0.4], dtype=torch.float32)
    old = torch.tensor(old, dtype=torch.float32)
    pi = torch.tensor(PROXIMAL_ARM_UPPER_INDICES, dtype=torch.long)
    return build_actor_observation({
        "left_right_ee_object_relative_position_b": (sphere - box).reshape(1, 6),
        "object_rotation_matrix_b": torch.eye(3, dtype=torch.float32).reshape(1, 9),
        "controlled_proximal_arm_q": old[pi].reshape(1, 8),
        "controlled_proximal_arm_dq": torch.zeros(1, 8),
        "base_linear_velocity_b": torch.zeros(1, 3),
        "base_angular_velocity_b": torch.zeros(1, 3),
        "projected_gravity_b": torch.tensor([[0.0, 0.0, -1.0]]),
        "relative_goal_xy_b": torch.tensor([[3.0, 0.0]]),
        "previous_physical_high_level_action": torch.zeros(1, 11),
    })


def randomized_observations(n: int, seed: int = SEED) -> tuple[torch.Tensor, dict[str, np.ndarray]]:
    """Build paper-level reset observations without stepping a simulator."""
    rng = np.random.default_rng(seed)
    object_distance = rng.uniform(1.8, 2.2, n)
    object_angle = rng.uniform(-math.pi / 3.0, math.pi / 3.0, n)
    goal_radius = rng.uniform(2.5, 3.5, n)
    goal_angle = rng.uniform(-math.pi, math.pi, n)
    object_xy = np.stack((object_distance * np.cos(object_angle), object_distance * np.sin(object_angle)), -1)
    goal_xy = object_xy + np.stack((goal_radius * np.cos(goal_angle), goal_radius * np.sin(goal_angle)), -1)

    reset = json.loads(RESET_STATE.read_text())
    sphere = np.asarray(reset["sphere_centers_world_xyz"], dtype=np.float32)
    box_z = 0.4
    ee_rel = sphere[None, :, :].copy() - np.concatenate((object_xy, np.full((n, 1), box_z)), axis=-1)[:, None, :]
    old = np.asarray(json.loads(OLD_REF.read_text())["upper_q_14d"], dtype=np.float32)
    pi = np.asarray(PROXIMAL_ARM_UPPER_INDICES, dtype=np.int64)
    actor = build_actor_observation({
        "left_right_ee_object_relative_position_b": torch.from_numpy(ee_rel.reshape(n, 6)).float(),
        "object_rotation_matrix_b": torch.eye(3, dtype=torch.float32).reshape(1, 9).expand(n, -1),
        "controlled_proximal_arm_q": torch.from_numpy(np.broadcast_to(old[pi], (n, 8)).copy()),
        "controlled_proximal_arm_dq": torch.zeros(n, 8),
        "base_linear_velocity_b": torch.zeros(n, 3),
        "base_angular_velocity_b": torch.zeros(n, 3),
        "projected_gravity_b": torch.tensor([[0.0, 0.0, -1.0]]).expand(n, -1),
        "relative_goal_xy_b": torch.from_numpy(goal_xy.astype(np.float32)).float(),
        "previous_physical_high_level_action": torch.zeros(n, 11),
    })
    meta = {
        "object_distance_m": object_distance,
        "object_angle_rad": object_angle,
        "goal_radius_m": goal_radius,
        "goal_angle_rad": goal_angle,
        "object_x": object_xy[:, 0],
        "object_y": object_xy[:, 1],
        "goal_x": goal_xy[:, 0],
        "goal_y": goal_xy[:, 1],
    }
    return actor, meta


def tails(mean_raw: np.ndarray, logstd: np.ndarray, *, samples: int, rng: np.random.Generator | None = None) -> dict:
    std_raw = np.exp(logstd)
    m = np.asarray(PHYSICAL_VX_SCALE * mean_raw[..., 0], dtype=np.float64)
    s = np.asarray(PHYSICAL_VX_SCALE * std_raw[..., 0], dtype=np.float64)
    s = np.broadcast_to(s, m.shape)
    result = {
        "raw_mean_vx": float(np.mean(mean_raw[..., 0])),
        "raw_std_vx": float(np.mean(std_raw[..., 0])),
        "physical_mean_vx": float(np.mean(m)),
        "physical_std_vx": float(np.mean(s)),
    }
    for threshold in THRESHOLDS:
        key = f"p_physical_vx_gt_{threshold:.2f}"
        result[key] = float(np.mean(normal_sf((threshold - m) / s)))
        result[f"expected_count_gt_{threshold:.2f}"] = float(result[key] * samples)
    if rng is not None:
        # Seeded diagnostic sample; this is an equivalent-distribution replay,
        # not the historical PPO action stream (which was not serialized).
        noise = rng.standard_normal((32, mean_raw.shape[0]))
        draws = m[None, :] + s[None, :] * noise
        for threshold in THRESHOLDS:
            result[f"sampled_count_gt_{threshold:.2f}"] = int(np.count_nonzero(draws > threshold))
        result["sample_count"] = int(draws.size)
    return result


def per_state_csv(path: Path, means: np.ndarray, meta: dict[str, np.ndarray]) -> None:
    fields = ["state_index", "object_distance_m", "object_angle_rad", "goal_radius_m", "goal_angle_rad", "object_x", "object_y", "goal_x", "goal_y", "raw_vx_mean", "physical_vx_mean", "raw_wz_mean", "physical_wz_mean", "upper_raw_rms", "upper_physical_rms", "toward_object_velocity_component"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        obj = np.stack((meta["object_x"], meta["object_y"]), -1)
        obj_norm = np.linalg.norm(obj, axis=-1).clip(1e-8)
        for i in range(means.shape[0]):
            raw = means[i]
            vx = float(np.clip(PHYSICAL_VX_SCALE * raw[0], -1.0, 1.0))
            wz = float(np.clip(PHYSICAL_WZ_SCALE * raw[2], -1.0, 1.0))
            w.writerow({
                "state_index": i,
                **{k: float(v[i]) for k, v in meta.items()},
                "raw_vx_mean": float(raw[0]), "physical_vx_mean": vx,
                "raw_wz_mean": float(raw[2]), "physical_wz_mean": wz,
                "upper_raw_rms": float(np.sqrt(np.mean(raw[3:] ** 2))),
                "upper_physical_rms": float(0.25 * np.sqrt(np.mean(raw[3:] ** 2))),
                "toward_object_velocity_component": float(vx * obj[i, 0] / obj_norm[i]),
            })


def make_plots(out: Path, fixed: dict, random_by_ckpt: dict[str, np.ndarray], fixed_by_ckpt: dict[str, np.ndarray], random_meta: dict[str, np.ndarray]) -> None:
    import matplotlib.pyplot as plt
    # Density/histogram plot in physical vx for fixed reset and randomized states.
    fig, ax = plt.subplots(figsize=(8, 5))
    rng = np.random.default_rng(SEED + 11)
    for label, means in [("fixed u0", fixed_by_ckpt["u0"]), ("paper reset u0", random_by_ckpt["u0"])]:
        std = np.exp(fixed["logstd_by_checkpoint"]["u0"])[0]
        draws = (PHYSICAL_VX_SCALE * means[:, 0])[None, :] + PHYSICAL_VX_SCALE * std * rng.standard_normal((32, means.shape[0]))
        ax.hist(draws.ravel(), bins=80, density=True, alpha=.45, label=label)
    ax.axvline(0, color="k", lw=1); ax.axvline(.15, color="r", ls="--", lw=1)
    ax.set_xlabel("physical vx (m/s)"); ax.set_ylabel("density"); ax.set_title("V8 exploration physical vx tails"); ax.legend(); fig.tight_layout(); fig.savefig(out / "V8_VX_DISTRIBUTION.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for label, means in [("fixed reset u0", fixed_by_ckpt["u0"]), ("paper reset u0", random_by_ckpt["u0"])]:
        std = np.exp(fixed["logstd_by_checkpoint"]["u0"])[0]
        draws = (PHYSICAL_VX_SCALE * means[:, 0])[None, :] + PHYSICAL_VX_SCALE * std * rng.standard_normal((32, means.shape[0]))
        axes[0].hist(draws.ravel(), bins=80, alpha=.6, label=label)
    axes[0].set_title("physical vx"); axes[0].set_xlabel("m/s"); axes[0].legend()
    for label, means in [("fixed reset u0", fixed_by_ckpt["u0"]), ("paper reset u0", random_by_ckpt["u0"])]:
        axes[1].hist(means[:, 3:].ravel(), bins=80, alpha=.6, label=label)
    axes[1].set_title("raw proximal upper action"); axes[1].set_xlabel("normalized action"); axes[1].legend(); fig.tight_layout(); fig.savefig(out / "FIXED_RESET_ACTION_DISTRIBUTION.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5)); ax.scatter(random_meta["object_x"], random_meta["object_y"], s=5, alpha=.35, label="object reset"); ax.scatter(random_meta["goal_x"], random_meta["goal_y"], s=5, alpha=.35, label="goal"); ax.scatter([0], [0], marker="x", c="k", s=50, label="robot"); ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_title("VOFA paper-level reset reconstruction"); ax.legend(); fig.tight_layout(); fig.savefig(out / "VOFA_RESET_SCATTER.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5)); rng = np.random.default_rng(SEED + 19)
    for label, means in [("fixed reset", fixed_by_ckpt["u0"]), ("paper randomized reset", random_by_ckpt["u0"])]:
        std = np.exp(fixed["logstd_by_checkpoint"]["u0"])[0]; draws = (PHYSICAL_VX_SCALE * means[:, 0])[None, :] + PHYSICAL_VX_SCALE * std * rng.standard_normal((32, means.shape[0])); ax.hist(draws.ravel(), bins=100, density=True, alpha=.45, label=label)
    ax.set_xlabel("physical vx (m/s)"); ax.set_title("VOFA randomized vs fixed reset action distribution"); ax.legend(); fig.tight_layout(); fig.savefig(out / "VOFA_RANDOMIZED_RESET_ACTION_DISTRIBUTION.png", dpi=160); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--run-root", type=Path, default=DEFAULT_RUN); ap.add_argument("--out-root", type=Path, default=None); ap.add_argument("--n-states", type=int, default=1024); args = ap.parse_args()
    run = args.run_root.resolve(); out = (args.out_root or (run / "learning_root_cause_gate_20260824" / "exploration_audit")).resolve(); out.mkdir(parents=True, exist_ok=True)
    ckpts = {f"u{x}": run / f"checkpoint_update_{x:04d}.pt" for x in (0, 5, 10)}
    fixed_obs = fixed_observation(); random_obs, random_meta = randomized_observations(args.n_states)
    fixed_by_ckpt: dict[str, np.ndarray] = {}; random_by_ckpt: dict[str, np.ndarray] = {}; logstd_by_checkpoint: dict[str, np.ndarray] = {}
    rows = []; rng = np.random.default_rng(SEED + 101); samples_per_scope = 5 * 1024 * 32
    for label, path in ckpts.items():
        actor, payload = load_actor(path)
        with torch.no_grad():
            fm = actor(fixed_obs).numpy(); rm = actor(random_obs).numpy()
        ls = actor.log_std.detach().numpy(); fixed_by_ckpt[label] = fm; random_by_ckpt[label] = rm; logstd_by_checkpoint[label] = ls
        for scope, means, samples in (("fixed_reset", fm, samples_per_scope), ("paper_randomized_reset", rm, args.n_states * 32)):
            t = tails(means, ls, samples=samples, rng=rng)
            rows.append({"checkpoint": label, "scope": scope, "states": means.shape[0], "equivalent_sample_count": samples, **t, "upper_raw_rms_mean": float(np.sqrt(np.mean(means[:, 3:] ** 2))), "upper_physical_rms_mean": float(.25 * np.sqrt(np.mean(means[:, 3:] ** 2))), "mean_raw_wz": float(np.mean(means[:, 2])), "mean_physical_wz": float(np.mean(np.clip(PHYSICAL_WZ_SCALE * means[:, 2], -1, 1)))})
        if label == "u0":
            per_state_csv(out / "VOFA_RANDOMIZED_RESET_ACTIONS.csv", rm, random_meta)

    with (out / "V8_EXPLORATION_COVERAGE.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # Update-level fixed-reset equivalent replay (same u0 mean; no historical
    # action stream was serialized).  This makes expected/seeded counts clear.
    per_update = []
    u0 = fixed_by_ckpt["u0"]; ls0 = logstd_by_checkpoint["u0"]
    for update in range(1, 6):
        t = tails(u0, ls0, samples=1024 * 32, rng=np.random.default_rng(SEED + update))
        per_update.append({"equivalent_update": update, **t, "historical_actions_available": False, "replay_kind": "seeded_normal_from_u0_fixed_reset_mean"})
    with (out / "V8_EXPLORATION_PER_UPDATE.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_update[0])); w.writeheader(); w.writerows(per_update)

    init = {
        "V8_ACTOR_INIT_MODE": "FRAMEWORK_DEFAULT_NN_LINEAR",
        "FRAMEWORK_REFERENCE_ACTOR_INIT": "V6TeacherActor uses torch.nn.Linear defaults; no custom weight/bias init in source; log_std filled -2.9",
        "checkpoint_u0_weight_stats": {k: {"mean": float(v.float().mean()), "std": float(v.float().std()), "min": float(v.float().min()), "max": float(v.float().max())} for k, v in load_actor(ckpts["u0"])[0].state_dict().items() if k != "log_std"},
        "logstd": {k: logstd_by_checkpoint[k].tolist() for k in logstd_by_checkpoint},
        "raw_std_default": STD_RAW_DEFAULT,
        "physical_vx_std_default": PHYSICAL_VX_SCALE * STD_RAW_DEFAULT,
        "historical_action_stream_saved": False,
        "fixed_reset_observation_source": str(RESET_STATE),
        "random_reset_distribution": {"object_distance_m": [1.8, 2.2], "object_angle_deg": [-60, 60], "goal_radius_m": [2.5, 3.5], "goal_angle_deg": [-180, 180]},
    }
    (out / "V8_ACTOR_INIT_AUDIT.json").write_text(json.dumps(clean(init), indent=2) + "\n")
    fixed = {"logstd_by_checkpoint": logstd_by_checkpoint}
    make_plots(out, fixed, random_by_ckpt, fixed_by_ckpt, random_meta)
    summary = {
        "schema": "S2X_VOFA_G1_V8_LEARNING_ROOT_CAUSE_EXPLORATION_AUDIT",
        "no_training": True, "optimizer_created": False, "physics_stepped": False,
        "checkpoints": {k: str(v) for k, v in ckpts.items()}, "fixed_reset_mean_u0": fixed_by_ckpt["u0"][0].tolist(),
        "fixed_reset_physical_vx_mean_u0": float(PHYSICAL_VX_SCALE * fixed_by_ckpt["u0"][0, 0]),
        "fixed_reset_physical_vx_std_u0": PHYSICAL_VX_SCALE * float(np.exp(logstd_by_checkpoint["u0"][0])),
        "fixed_forward_exploration": "COLLAPSED" if rows[0]["p_physical_vx_gt_0.15"] < 1e-4 else "PASS",
        "randomized_state_count": args.n_states,
        "randomized_state_forward_tail_gt_0.15": float(rows[1]["p_physical_vx_gt_0.15"]),
        "randomized_state_forward_tail_gt_0.10": float(rows[1]["p_physical_vx_gt_0.10"]),
        "artifacts": {"coverage_csv": str(out / "V8_EXPLORATION_COVERAGE.csv"), "per_update_csv": str(out / "V8_EXPLORATION_PER_UPDATE.csv"), "random_actions_csv": str(out / "VOFA_RANDOMIZED_RESET_ACTIONS.csv"), "plots": [str(out / x) for x in ("V8_VX_DISTRIBUTION.png", "FIXED_RESET_ACTION_DISTRIBUTION.png", "VOFA_RANDOMIZED_RESET_ACTION_DISTRIBUTION.png", "VOFA_RESET_SCATTER.png")]},
        "V8_ACTOR_INIT_FIDELITY": "FRAMEWORK_DEFAULT_NN_LINEAR",
    }
    (out / "V8_EXPLORATION_AUDIT.json").write_text(json.dumps(clean(summary), indent=2) + "\n")
    md = ["# V8 exploration coverage audit", "", "Read-only actor inference; no physics, optimizer, or PPO update.", "", f"Fixed reset u0 actor mean raw action: `{fixed_by_ckpt['u0'][0].tolist()}`", f"Physical vx mean/std: `{summary['fixed_reset_physical_vx_mean_u0']:.8f} / {summary['fixed_reset_physical_vx_std_u0']:.8f} m/s`", "", "The historical PPO rollout did not serialize per-sample actions. `sampled_count_*` is therefore a seeded equivalent Normal replay, while `expected_count_*` is the analytic tail count.", "", f"Fixed-front verdict: **{summary['fixed_forward_exploration']}**", f"Randomized-reset p(vx>0.15): `{summary['randomized_state_forward_tail_gt_0.15']:.6g}`", "", "## Artifacts", ""]
    md += [f"- `{p}`" for p in summary["artifacts"].values() if isinstance(p, str)]
    (out / "V8_EXPLORATION_AUDIT.md").write_text("\n".join(md) + "\n")
    print(json.dumps(clean(summary), indent=2))


if __name__ == "__main__":
    main()
