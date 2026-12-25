#!/usr/bin/env python3
"""Repaired deterministic census for CP1.10G iteration 5 or 10."""

from __future__ import annotations

import torch

import cp1_10_worker as base
import cp1_10f_census_worker as census
from falcon_g1.cp1_10d_residual import build_candidate_a_residual_repair


def load_model(env):
    if base.ARGS.checkpoint is None or base.ARGS.residual_checkpoint is None:
        raise ValueError("CP1.10G census requires A0 and a residual checkpoint")
    probe_command = torch.zeros(env.num_envs, 3, device=env.device)
    probe_mode = torch.full(
        (env.num_envs,),
        base.MOVEMENT_MODES["STAND"],
        dtype=torch.long,
        device=env.device,
    )
    env.set_fixed_commands(probe_command, probe_mode)
    observations, _ = env.reset(seed=base.ARGS.seed)
    model, provenance = build_candidate_a_residual_repair(
        observations["critic"].shape[-1],
        base.ARGS.checkpoint,
        base.ARGS.onnx or base.DEFAULT_OFFICIAL_ONNX,
    )
    payload = torch.load(
        base.ARGS.residual_checkpoint, map_location="cpu", weights_only=False
    )
    source_iteration = int(payload.get("iteration", -1))
    if source_iteration not in {2, 5, 10}:
        raise ValueError("CP1.10G census permits only iteration 2, 5, or 10")
    if payload.get("architecture") != model.architecture_name:
        raise ValueError("residual architecture mismatch")
    if payload.get("base_checkpoint_provenance") != provenance:
        raise ValueError("base checkpoint provenance mismatch")
    model.actor.residual_adapter.load_state_dict(
        payload["residual_adapter"], strict=True
    )
    model.critic.load_state_dict(payload["critic"], strict=True)
    return model.to(env.device).eval(), {
        "policy": f"CP1_10G_ITERATION_{source_iteration:04d}",
        "source_iteration": source_iteration,
        "candidate_A0_checkpoint": str(base.ARGS.checkpoint.resolve()),
        "candidate_A0_sha256": base.sha256(base.ARGS.checkpoint),
        "residual_checkpoint": str(base.ARGS.residual_checkpoint.resolve()),
        "residual_checkpoint_sha256": base.sha256(base.ARGS.residual_checkpoint),
        "base_checkpoint_provenance": provenance,
    }


def main() -> int:
    census.load_model = load_model
    return census.main()


if __name__ == "__main__":
    raise SystemExit(main())
