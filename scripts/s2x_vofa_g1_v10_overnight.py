#!/usr/bin/env python3
"""Isolated S2X V10A/B/C overnight-campaign wrapper.

This file intentionally does *not* edit or import-run the V9 entry point's
``main``.  It reuses the already audited V9 contract and V6 simulator
lifecycle only when ``--mode train``/``eval`` is explicitly requested.  The
default ``--mode config`` is simulator-free and writes candidate manifests;
there is no implicit training, checkpoint restore, or background process.

Candidates are deliberately small, explicit deltas from V9:

``v10a``  restore the VOFA head/fixed-forward tracking term and calibrated
          locomotion log-std (upper log-std remains -2.9);
``v10b``  V10A plus a temporary pre-contact approach-velocity term (0.5);
``v10c``  same, approach term weight 1.0.
``v10d``  V10C plus the single Phase-3A reach-weight change (1.25 -> 2.0).

The wrapper keeps the official G1 FALCON ONNX, sphere asset, history,
command adapter, reset distribution, PPO architecture and hyperparameters
unchanged.  It is intentionally separate from
``scripts/s2x_vofa_g1_v9_paper_teacher.py`` so a candidate can be discarded
without contaminating V9 artifacts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
V9_PATH = REPO / "scripts/s2x_vofa_g1_v9_paper_teacher.py"
V9_CONTRACT_PATH = REPO / "src/falcon_g1/vofa_v9_contract.py"
RUN_DEFAULT = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_overnight_campaign_20260825")
ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")
ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
SPHERE_USD = REPO / ".cache/s2x_v6_sphere_attached/g1_usd/g1_29dof_sphere_pusher_attached.usda"
V9_RUN = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v9_paper_teacher_reproduction_20260824")
CONTROL_DT = 0.02
FALCON_COMMAND_SCALE = (0.7, 0.0, 1.6)
LOGSTD_QUANTILE = 1.2815515655446004  # Phi^{-1}(0.90)


def clean(value: Any):
    try:
        import torch
        if isinstance(value, torch.Tensor):
            return clean(value.detach().cpu().tolist())
    except Exception:
        pass
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (int, bool, np.integer)) or value is None or isinstance(value, str):
        return value
    return str(value)


def write_json(path: Path, payload: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def candidate_spec(name: str, approach_weight: float = 0.0) -> dict:
    name = name.lower()
    if name not in {"v10a", "v10b", "v10c", "v10d"}:
        raise ValueError(f"unknown candidate {name!r}")
    if name == "v10b":
        approach_weight = 0.5
    elif name in {"v10c", "v10d"}:
        approach_weight = 1.0
    else:
        approach_weight = 0.0
    return {
        "candidate": name.upper(),
        "base": "S2X_VOFA_G1_V9_PAPER_TEACHER_REPRODUCTION",
        "fresh_initialization": True,
        "old_checkpoint_restore": False,
        "changes_from_v9": {
            "head_track": {"enabled": True, "weight": 1.0, "sigma_rad": 0.5,
                           "fov_cutoff": "paper_cutoff_if_available",
                           "adaptation": "G1_FIXED_HEAD_TRACK_ADAPTATION"},
            "locomotion_logstd": "calibrated_from_V_EFFECTIVE/W_EFFECTIVE",
            "approach_velocity": {"enabled": approach_weight > 0.0,
                                   "weight": approach_weight,
                                   "sigma_mps": 0.25,
                                   "gate": "no_real_object_contact AND robot_object_distance>1.15m",
                                   "anneal": "to_zero_at_contact_rate>0_or_update50"},
            "reach_weight": "1.25->2.0 (V10D only)",
        },
        "frozen_contract": {
            "low_level": "official G1 FALCON ONNX",
            "onnx": str(ONNX),
            "onnx_sha256": ONNX_SHA,
            "sphere_asset": str(SPHERE_USD),
            "physics_hz": 200,
            "falcon_hz": 50,
            "history": 5,
            "walking_flag": 1,
            "root_height_m": 0.75,
            "waist": 0.0,
            "actor": [53, 256, 128, 128, 11],
            "critic": [67, 256, 256, 128, 1],
            "ppo": {"lr": 2e-5, "gamma": 0.995, "gae_lambda": 0.95,
                    "entropy": 0.0, "initial_logstd": -2.9, "horizon": 32,
                    "epochs": 10, "minibatches": 4, "bound_coef": 1.0},
            "object_distribution": "V9 paper distribution",
            "box": {"mass_kg": [1.0, 8.0], "friction": [0.1, 1.0]},
        },
        "reward": {
            "reach": {"sigma_m": 2.0, "weight": 2.0 if name == "v10d" else 1.25, "canonical_weight": 1.25},
            "push": {"sigma_m": 10.0, "weight": 2.5},
            "alignment": {"sigma": 0.25, "weight": 2.0},
            "track": {"sigma_rad": 0.5, "weight": 1.0},
            "reach_weight": 2.0 if name == "v10d" else 1.25,
            "approach_velocity": {"weight": approach_weight, "sigma_mps": 0.25},
            "auxiliary": {"action_rate": -1.0, "object_balance": -0.5,
                           "upper_action": -0.5, "penalty_coef": 0.2},
        },
    }


def calibrate_logstd(v_effective: float, w_effective: float | None = None) -> dict:
    """Return raw-space log-stds for 10% tails at effective physical rates.

    FALCON's released adapter maps raw vx by 0.7 and wz by 1.6.  For a fresh
    zero-mean Gaussian, ``sigma_phys = V/phi^-1(.9)`` gives approximately 10%
    probability above +V and below -V.  This is metadata/calibration only;
    callers must explicitly pass the result to a fresh actor.
    """
    v = max(0.30, float(v_effective))
    sigma_v_phys = v / LOGSTD_QUANTILE
    sigma_v_raw = sigma_v_phys / FALCON_COMMAND_SCALE[0]
    out = {
        "v_effective_mps": float(v_effective),
        "v_min_mps": float(v),
        "sigma_phys_vx_mps": sigma_v_phys,
        "sigma_raw_vx": sigma_v_raw,
        "logstd_vx": float(math.log(max(sigma_v_raw, 1e-8))),
        "tail_target": 0.10,
        "quantile": LOGSTD_QUANTILE,
        "mapping": "physical_vx=0.7*raw_a0 then normalized command clip",
    }
    if w_effective is not None:
        w = max(abs(float(w_effective)), 1e-6)
        sigma_w_phys = w / LOGSTD_QUANTILE
        sigma_w_raw = sigma_w_phys / FALCON_COMMAND_SCALE[2]
        out.update({"w_effective_rps": float(w_effective),
                    "sigma_phys_wz_rps": sigma_w_phys,
                    "sigma_raw_wz": sigma_w_raw,
                    "logstd_wz": float(math.log(max(sigma_w_raw, 1e-8))),
                    "mapping_wz": "physical_wz=1.6*raw_a2 then normalized command clip"})
    return out


def load_v9_module():
    """Load V9 definitions without invoking its CLI or V6/AppLauncher."""
    spec = importlib.util.spec_from_file_location("s2x_vofa_v9_overnight_base", V9_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("V10_V9_IMPORT_SPEC_FAILED")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    # V9 runner closures receive the simulator-independent contract module as
    # their ``v9`` argument.  Expose those symbols on this isolated runner
    # alias so the wrapper cannot accidentally bind the runner itself.
    contract = module.load_v9()
    for name in dir(contract):
        if not name.startswith("_"):
            setattr(module, name, getattr(contract, name))
    module._contract_module = contract
    return module


def write_config_manifest(root: Path, *, v_effective: float | None = None,
                          w_effective: float | None = None):
    root.mkdir(parents=True, exist_ok=True)
    calibration = None
    if v_effective is not None:
        calibration = calibrate_logstd(v_effective, w_effective)
        write_json(root / "G1_LOCOMOTION_LOGSTD_ADAPTATION.json", calibration)
    specs = {k: candidate_spec(k) for k in ("v10a", "v10b", "v10c", "v10d")}
    payload = {
        "campaign": "S2X_VOFA_G1_OVERNIGHT_HIGH_LEVEL_CAMPAIGN",
        "v9_status": "STOPPED_BEFORE_UPDATE51",
        "training_started": False,
        "official_low_level": {"path": str(ONNX), "sha256": ONNX_SHA,
                                "role": "frozen official G1 FALCON ONNX"},
        "calibration": calibration,
        "candidates": specs,
        "decision_policy": {
            "max_updates_per_candidate": 50,
            "early_stop": "20-30 updates with no directional trend",
            "total_single_route_cap": 500,
            "leaderboard_priority": ["goal_success", "contact_rate", "box_goal_progress", "approach", "stability_jitter"],
        },
        "no_checkpoint_restore": True,
    }
    write_json(root / "V10_OVERNIGHT_CANDIDATE_CONFIGS.json", payload)
    (root / "V10_OVERNIGHT_CANDIDATE_CONFIGS.md").write_text(
        "# V10 overnight candidate lock\n\n"
        "This manifest is simulator-free. Training is only entered with explicit `--mode train`.\n\n"
        + json.dumps(clean(payload), indent=2) + "\n"
    )
    return payload


def install_candidate_reward(env, v9, candidate: str, v_min: float = 0.30):
    """Wrap V9 reward with track and optional pre-contact approach terms.

    The original bound method is captured before replacement, so all V9
    reward terms and contact semantics remain exactly as implemented.  The
    extra terms are stored in ``latest_terms``/``latest_metrics`` for audit.
    """
    import torch
    candidate = candidate.lower()
    spec = candidate_spec(candidate)
    approach_weight = float(spec["reward"]["approach_velocity"]["weight"])
    reach_weight = float(spec["reward"].get("reach_weight", 1.25))
    # The scale is changed only by the outer training loop after a rollout;
    # before any real contact it remains exactly one.  A linear ten-update
    # fade is explicit metadata rather than a hidden success gate.
    env.v10_approach_scale = 1.0
    base_get_rewards = env._get_rewards

    def head_forward_world():
        names = list(getattr(env.robot, "body_names", []))
        # Prefer a real fixed head/camera rigid body when present.  The stock
        # G1 asset often has no head frame; in that case root +x is explicitly
        # labeled as a fixed-head embodiment adaptation.
        candidates = [i for i, n in enumerate(names)
                      if any(tok in n.lower() for tok in ("head", "camera", "d435"))]
        if candidates:
            q = env.robot.data.body_quat_w[:, candidates[0]]
        else:
            q = env.robot.data.root_quat_w
        # scalar-first quaternion rotate +x
        w, x, y, z = q.unbind(-1)
        return torch.stack((1 - 2 * (y*y + z*z), 2 * (x*y + z*w),
                            2 * (x*z - y*w)), dim=-1)

    def candidate_rewards(self):
        base_reward = base_get_rewards()
        root = self.robot.data.root_pos_w
        box = self.box.data.root_pos_w
        dxy = box[:, :2] - root[:, :2]
        dist = torch.linalg.vector_norm(dxy, dim=-1).clamp_min(1e-8)
        direction = dxy / dist.unsqueeze(-1)
        head = head_forward_world()[:, :2]
        head = head / torch.linalg.vector_norm(head, dim=-1, keepdim=True).clamp_min(1e-8)
        cos = (head * direction).sum(-1).clamp(-1.0, 1.0)
        angle = torch.acos(cos)
        track = torch.exp(-(angle.square()) / (0.5 ** 2))
        # A paper-style forward-FOV cutoff is kept explicit; zero outside the
        # forward half-plane rather than silently rewarding a backward head.
        track = torch.where(cos >= 0.0, track, torch.zeros_like(track))
        no_contact = ~self.latest_metrics["left_contact"] & ~self.latest_metrics["right_contact"]
        root_v = self.robot.data.root_lin_vel_w[:, :2]
        target_v = float(max(v_min, 0.30)) * direction
        approach = torch.exp(-torch.sum((root_v - target_v) ** 2, dim=-1) / (0.25 ** 2))
        approach = torch.where(no_contact & (dist > 1.15), approach, torch.zeros_like(approach))
        track_contrib = track
        # V10D is the single Phase-3A reach-weight intervention. V9's
        # canonical 1.25 reach term remains in base_get_rewards(); add only
        # the delta so all other V9 terms and semantics stay unchanged.
        reach_raw = self.latest_terms.get("reach_raw")
        if reach_raw is None:
            reach_raw = torch.zeros_like(track)
        reach_delta = (reach_weight - 1.25) * reach_raw
        approach_contrib = approach * approach_weight * float(self.v10_approach_scale)
        # Base reward is already multiplied by CONTROL_DT in V9.  Add terms in
        # the same integration convention, retaining raw terms separately.
        self.latest_terms["track_raw"] = track
        self.latest_terms["track_weighted"] = track_contrib
        self.latest_terms["approach_velocity_raw"] = approach
        self.latest_terms["approach_velocity_weighted"] = approach_contrib
        self.latest_terms["reach_weighted_v10"] = reach_weight * reach_raw
        self.latest_terms["reach_delta_weighted"] = reach_delta
        self.latest_terms["candidate_base_reward"] = base_reward / CONTROL_DT
        self.latest_terms["candidate_total"] = base_reward / CONTROL_DT + track_contrib + approach_contrib + reach_delta
        self.latest_metrics["track_raw"] = track
        self.latest_metrics["approach_velocity_raw"] = approach
        self.latest_metrics["robot_object_distance"] = dist
        self.latest_metrics["head_track_angle_rad"] = angle
        self.latest_metrics["approach_scale"] = torch.full_like(approach, float(self.v10_approach_scale))
        return base_reward + CONTROL_DT * (track_contrib + approach_contrib + reach_delta)

    env._get_rewards = types.MethodType(candidate_rewards, env)
    env.v10_candidate = candidate.upper()
    env.v10_v_min = float(v_min)
    return env


def apply_logstd(actor, calibration: dict | None):
    if calibration is None:
        return {"logstd_vx": -2.9, "logstd_wz": -2.9, "source": "V9_DEFAULT_UNCALIBRATED"}
    with __import__("torch").no_grad():
        actor.log_std[0] = float(calibration["logstd_vx"])
        if "logstd_wz" in calibration:
            actor.log_std[2] = float(calibration["logstd_wz"])
        # vy is ignored by the released adapter; leave its official value.
        actor.log_std[1] = -2.9
        actor.log_std[3:] = -2.9
    return {"logstd_vx": float(actor.log_std[0].detach()),
            "logstd_wz": float(actor.log_std[2].detach()),
            "logstd_vy": float(actor.log_std[1].detach()),
            "logstd_upper8": actor.log_std[3:].detach().cpu().tolist(),
            "source": "V_EFFECTIVE_W_EFFECTIVE_QUANTILE_CALIBRATION"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("config", "train", "eval"), default="config")
    p.add_argument("--candidate", choices=("v10a", "v10b", "v10c", "v10d"), default="v10a")
    p.add_argument("--run-root", type=Path, default=RUN_DEFAULT)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--updates", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--v-effective", type=float, default=None)
    p.add_argument("--w-effective", type=float, default=None)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--checkpoint-dir", type=Path, default=None,
                   help="directory containing checkpoint_update_0000/0010/0020.pt")
    p.add_argument("--eval-updates", type=str, default="0,10,20",
                   help="comma-separated update numbers when --checkpoint-dir is used")
    p.add_argument("--eval-seconds", type=float, default=10.0)
    return p.parse_args()


def eval_candidate(args):
    """Deterministic evaluation of one or several fresh candidate checkpoints."""
    import torch
    v9 = load_v9_module()
    v9_args = types.SimpleNamespace(num_envs=1, seed=args.seed)
    root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    v6 = v9.import_v6_for_sim(v9_args, root, "eval")
    env = v9.install_v9_env(v6.build_env(1, "eval"), v6, v9_args, v9)
    env = install_candidate_reward(env, v9, args.candidate, max(.30, args.v_effective or .30))
    actor = v9.V9Actor().to(env.device); actor.eval()
    if args.checkpoint_dir is not None:
        d = args.checkpoint_dir.resolve()
        nums = [int(x.strip()) for x in args.eval_updates.split(",") if x.strip()]
        checkpoint_items = [(f"u{num}", d / f"checkpoint_update_{num:04d}.pt")
                            for num in nums]
    elif args.checkpoint is not None:
        checkpoint_items = [(args.checkpoint.stem, args.checkpoint.resolve())]
    else:
        raise SystemExit("--checkpoint or --checkpoint-dir is required for --mode eval")
    for label, path in checkpoint_items:
        if not path.is_file():
            raise FileNotFoundError(path)
    cases = {
        "FRONT": ((1.8, 0.0), (3.0, 0.0)),
        "LEFT45": ((1.8, 0.0), (3.0*math.cos(math.pi/4), 3.0*math.sin(math.pi/4))),
        "RIGHT45": ((1.8, 0.0), (3.0*math.cos(-math.pi/4), 3.0*math.sin(-math.pi/4))),
    }
    rng = np.random.default_rng(1000 + int(args.seed))
    for j in range(10):
        d = float(rng.uniform(1.8, 2.2)); a = float(rng.uniform(-math.pi/3, math.pi/3))
        gr = float(rng.uniform(2.5, 3.5)); ga = float(rng.uniform(-math.pi, math.pi))
        cases[f"RANDOM{j:02d}"] = ((d*math.cos(a), d*math.sin(a)),
                                    (gr*math.cos(ga), gr*math.sin(ga)))
    all_summary = {}
    try:
        for ck_label, path in checkpoint_items:
            payload = torch.load(path, map_location=env.device, weights_only=False)
            actor.load_state_dict(payload["actor"], strict=True); actor.eval()
            ck_summary = {}
            for i, (case_label, (obj, goal)) in enumerate(cases.items()):
                out = root / "evaluation" / ck_label / case_label
                ck_summary[case_label] = v9._eval_case(
                    env, v6, actor, f"{ck_label}_{case_label}", obj, goal,
                    out, args.seed + i, args.eval_seconds, True)
            all_summary[ck_label] = ck_summary
            write_json(root / f"{ck_label}_EVALUATION_SUMMARY.json", {
                "deterministic_mean": True, "candidate": args.candidate.upper(),
                "checkpoint": str(path), "cases": ck_summary,
            })
        write_json(root / "V10_EVALUATION_SUMMARY.json", {
            "deterministic_mean": True, "candidate": args.candidate.upper(),
            "checkpoints": {k: str(v) for k, v in checkpoint_items},
            "cases": all_summary,
        })
    finally:
        env.close(); v6.simulation_app.close()
    return all_summary


def train_candidate(args):
    """Fresh PPO candidate; invoked only with explicit ``--mode train``."""
    import torch
    from torch import optim
    v9 = load_v9_module()
    # Reuse V9's simulator import/lifecycle without importing its main.
    v9_args = types.SimpleNamespace(num_envs=args.num_envs, seed=args.seed)
    root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    v6 = v9.import_v6_for_sim(v9_args, root, "train")
    env = v9.install_v9_env(v6.build_env(args.num_envs, "train"), v6, v9_args, v9)
    calibration = calibrate_logstd(args.v_effective, args.w_effective) if args.v_effective is not None else None
    env = install_candidate_reward(env, v9, args.candidate, max(.30, args.v_effective or .30))
    actor = v9.V9Actor().to(env.device)  # fresh; never load a checkpoint
    critic = v9.V9Critic().to(env.device)
    logstd_info = apply_logstd(actor, calibration)
    cfg = v9.V9PPOConfig()
    oa = optim.Adam(actor.parameters(), lr=cfg.actor_lr)
    oc = optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    obs, _ = env.reset(seed=args.seed)
    contract = candidate_spec(args.candidate)
    contract.update({"calibration": calibration, "applied_logstd": logstd_info,
                     "num_envs": args.num_envs, "updates": args.updates,
                     "run_root": str(root), "no_old_checkpoint_loaded": True,
                     "v9_source_run": str(V9_RUN)})
    write_json(root / "V10_CANDIDATE_CONTRACT.json", contract)
    torch.save({"update": 0, "actor": actor.state_dict(), "critic": critic.state_dict(),
                "contract": contract}, root / "checkpoint_update_0000.pt")
    metrics = root / "training_metrics.csv"
    env.v10_approach_anneal_start = None

    def gae(rewards, dones, values, next_value):
        adv = torch.zeros_like(rewards); carry = torch.zeros_like(next_value)
        for t in reversed(range(rewards.shape[0])):
            mask = 1.0 - dones[t]
            nxt = next_value if t == rewards.shape[0] - 1 else values[t + 1]
            carry = rewards[t] + cfg.gamma * nxt * mask - values[t] + cfg.gamma * cfg.gae_lambda * mask * carry
            adv[t] = carry
        return adv, adv + values

    for update in range(1, args.updates + 1):
        st = {k: [] for k in ("oa", "oc", "a", "lp", "v", "r", "d")}; sums = {}
        with torch.no_grad():
            for _ in range(cfg.horizon):
                dist = actor.distribution(obs["policy"]); action = dist.sample(); lp = dist.log_prob(action).sum(-1)
                value = critic(obs["critic"]); nxt, reward, term, trunc, _ = env.step(action); done = (term | trunc).float()
                for key, val in (("oa", obs["policy"]), ("oc", obs["critic"]), ("a", action), ("lp", lp), ("v", value), ("r", reward), ("d", done)):
                    st[key].append(val.detach().clone())
                for key, val in env.latest_terms.items():
                    if isinstance(val, torch.Tensor) and val.ndim == 1:
                        sums.setdefault(key, []).append(float(val.mean()))
                if "bilateral_contact" in env.latest_metrics:
                    sums.setdefault("bilateral_contact", []).append(float(env.latest_metrics["bilateral_contact"].float().mean()))
                obs = nxt
        with torch.no_grad(): next_value = critic(obs["critic"])
        stack = {k: torch.stack(vals) for k, vals in st.items()}; adv, ret = gae(stack["r"], stack["d"], stack["v"], next_value)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        flat = {k: x.reshape((-1,) + x.shape[2:]) for k, x in stack.items()}; af = adv.reshape(-1); rf = ret.reshape(-1); n = af.numel(); last = {}
        for _ in range(cfg.mini_epochs):
            for idx in torch.randperm(n, device=env.device).chunk(cfg.mini_batches):
                dist = actor.distribution(flat["oa"][idx]); ratio = (dist.log_prob(flat["a"][idx]).sum(-1) - flat["lp"][idx]).exp()
                surr = torch.minimum(ratio * af[idx], ratio.clamp(1 - cfg.clip_param, 1 + cfg.clip_param) * af[idx])
                bound = torch.relu(actor(flat["oa"][idx]).abs() - 1).square().mean(); actor_loss = -surr.mean() + cfg.bound_coef * bound
                critic_loss = .5 * (critic(flat["oc"][idx]) - rf[idx]).square().mean()
                oa.zero_grad(set_to_none=True); actor_loss.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0); oa.step()
                oc.zero_grad(set_to_none=True); critic_loss.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0); oc.step()
                last = {"actor_loss": float(actor_loss.detach()), "critic_loss": float(critic_loss.detach()),
                        "bound_loss": float(bound.detach()),
                        "actor_grad_finite": all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in actor.parameters()),
                        "critic_grad_finite": all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in critic.parameters())}
        rollout_contact_rate = float(np.mean(sums.get("bilateral_contact", [0.0])))
        if float(candidate_spec(args.candidate)["reward"]["approach_velocity"]["weight"]) > 0.0:
            if env.v10_approach_anneal_start is None and (rollout_contact_rate > 0.10 or update >= 50):
                env.v10_approach_anneal_start = update
            if env.v10_approach_anneal_start is not None:
                env.v10_approach_scale = max(0.0, 1.0 - (update - env.v10_approach_anneal_start + 1) / 10.0)
        metric = {"update": update, "mean_reward": float(stack["r"].mean()),
                  "reach_raw": float(np.mean(sums.get("reach_raw", [0]))),
                  "push_raw": float(np.mean(sums.get("push_raw", [0]))),
                  "alignment_raw": float(np.mean(sums.get("alignment_raw", [0]))),
                  "track_raw": float(np.mean(sums.get("track_raw", [0]))),
                  "approach_velocity_raw": float(np.mean(sums.get("approach_velocity_raw", [0]))),
                  "ee_distance": float((env.latest_metrics["left_distance"].mean() + env.latest_metrics["right_distance"].mean()) / 2),
                  "root_vx": float(env.latest_metrics["root_vx"].mean()),
                  "box_vx": float(env.latest_metrics["box_vx"].mean()),
                  "goal_distance": float(env.latest_metrics["goal_distance"].mean()),
                  "bilateral_fraction": float(env.latest_metrics["bilateral_contact"].float().mean()),
                  "illegal_rate": float((env.latest_metrics["illegal_force"] > v6.ILLEGAL_TERMINATION_FORCE_N).float().mean()),
                  "rollout_bilateral_contact_rate": rollout_contact_rate,
                  "approach_scale": float(env.v10_approach_scale),
                  "sampled_raw_vx_mean": float(stack["a"][..., 0].mean()),
                  "sampled_raw_vx_std": float(stack["a"][..., 0].std()), **last}
        with metrics.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(metric));
            if f.tell() == 0: writer.writeheader()
            writer.writerow(clean(metric))
        if update % 10 == 0 or update == args.updates:
            torch.save({"update": update, "actor": actor.state_dict(), "critic": critic.state_dict(),
                        "optimizer_actor": oa.state_dict(), "optimizer_critic": oc.state_dict(),
                        "contract": contract}, root / f"checkpoint_update_{update:04d}.pt")
        print(json.dumps(clean(metric)), flush=True)
    write_json(root / "V10_TRAIN_RESULT.json", {"status": "PASS", "candidate": args.candidate.upper(),
                                                  "updates": args.updates, "fresh_initialization": True,
                                                  "metrics": str(metrics)})
    env.close(); v6.simulation_app.close()


def main():
    args = parse_args(); root = args.run_root.resolve()
    if args.mode == "config":
        payload = write_config_manifest(root, v_effective=args.v_effective, w_effective=args.w_effective)
        print(json.dumps(clean({"mode": "config", "run_root": str(root), "training_started": False,
                                "candidate": args.candidate.upper(), "calibration": payload["calibration"]}), indent=2))
        return 0
    if args.mode == "train":
        if args.v_effective is None:
            raise SystemExit("--v-effective is required for a calibrated fresh candidate")
        train_candidate(args)
        return 0
    if args.mode == "eval":
        if args.checkpoint is None and args.checkpoint_dir is None:
            raise SystemExit("--checkpoint or --checkpoint-dir is required for --mode eval")
        eval_candidate(args)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
