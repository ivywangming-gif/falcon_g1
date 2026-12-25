#!/usr/bin/env python3
"""Read-only S1X lower-policy drift audit on pre-reset physical states."""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import torch


REPO = Path(__file__).resolve().parents[1]


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("H1", "H2"), required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--s1x-root", type=Path, required=True)
    parser.add_argument("--contact-mode", choices=("M0", "M2"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20260815)
    return parser.parse_args()


ARGS = args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)


def clean(value):
    if isinstance(value, torch.Tensor):
        return clean(value.detach().cpu().tolist())
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    return value


def dump(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")


def stats(values: list[torch.Tensor], device: torch.device) -> dict:
    data = torch.cat(values) if values else torch.zeros(1, device=device)
    return {"mean": float(data.mean()), "p95": float(data.quantile(.95)), "max": float(data.max()), "min": float(data.min())}


def main() -> int:
    old_argv = list(sys.argv)
    sys.argv = [
        str(REPO / "scripts/push_falcon_s1x_worker.py"),
        "--phase", ARGS.phase, "--mode", "eval", "--run-root", str(ARGS.run_root),
        "--s1x-root", str(ARGS.s1x_root.resolve()), "--contact-mode", ARGS.contact_mode,
        "--checkpoint", str(ARGS.checkpoint.resolve()), "--num-envs", str(ARGS.num_envs),
        "--eval-steps", str(ARGS.steps), "--seed", str(ARGS.seed),
    ]
    try:
        import push_falcon_s1x_worker as worker
    finally:
        sys.argv = old_argv
    env = None
    try:
        env, adapter, algo = worker.make()
        observation = adapter.reset_all()
        active = torch.ones(adapter.num_envs, dtype=torch.bool, device=env.device)
        action_l2, action_max = [], []
        physical: dict[str, list[torch.Tensor]] = {}
        with torch.no_grad():
            for _ in range(ARGS.steps):
                trained = algo.actors["lower_body"].actor(observation["actor_obs_lower"])
                official = algo.frozen_lower_reference(observation["actor_obs_lower"][:, :575])
                delta = trained - official
                action_l2.append(torch.linalg.vector_norm(delta, dim=-1)[active].detach())
                action_max.append(delta.abs().amax(dim=-1)[active].detach())
                actions = algo.deterministic_actions(observation)
                observation, _reward, dones, infos = adapter.step({"actions": actions})
                pre = active.clone()
                for name in ("feet_slip", "left_normal_force", "right_normal_force", "minimum_wrist_joint_margin_rad", "lower_torque_ratio", "both_legal_contact", "illegal"):
                    value = infos["pre_reset_telemetry"].get(name)
                    if isinstance(value, torch.Tensor):
                        physical.setdefault(name, []).append(value[pre].detach())
                active &= ~dones.bool()
                if not bool(active.any()):
                    break
        result = {
            "status": "PASS", "phase": ARGS.phase, "contact_mode": ARGS.contact_mode,
            "candidate_id": worker.CANDIDATE["candidate_id"], "checkpoint": str(ARGS.checkpoint.resolve()),
            "definition": "pre-reset lower action-mean L2: trainable lower actor vs frozen official recovered lower on the identical official 575-D observation prefix",
            "LOWER_COUPLING_AFTER_TRAIN": stats(action_l2, env.device),
            "lower_output_max_abs_delta": stats(action_max, env.device),
            "physical_pre_reset": {name: stats(values, env.device) for name, values in physical.items()},
        }
        dump(ARGS.run_root / "s1x_lower_drift.json", result)
        print("S1X_LOWER_DRIFT_AUDIT=PASS", flush=True)
        return 0
    except BaseException as error:
        dump(ARGS.run_root / "s1x_lower_drift_failure.json", {"exception_type": type(error).__name__, "exception": repr(error), "traceback": traceback.format_exc()})
        raise
    finally:
        if env is not None:
            env.close()
        if "worker" in locals():
            worker.base.s1.simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
