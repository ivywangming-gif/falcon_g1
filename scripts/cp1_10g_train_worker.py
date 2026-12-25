#!/usr/bin/env python3
"""Controlled CP1.10G entry point around the frozen CP1.10D PPO loop."""

from __future__ import annotations

import json
import subprocess

import torch

import cp1_10_worker as base
import cp1_10d_train_worker as d_worker
from falcon_g1.cp1_10d_residual import (
    build_candidate_a_residual_repair,
    make_residual_optimizer,
)


ORIGINAL_TORCH_SAVE = torch.save


def replication_profile() -> str:
    args = base.ARGS
    if (
        args.seed != 1710
        or args.actor_lr != 5.0e-6
        or args.critic_lr != 3.0e-4
        or args.desired_kl != 0.01
    ):
        raise ValueError("CP1.10G must use the resolved CP1.10D R0 optimizer config")
    if (
        args.num_envs == 64
        and args.iterations == 2
        and args.checkpoint_interval == 1
        and args.residual_checkpoint is None
    ):
        return "SMOKE_64X2"
    if (
        args.num_envs == 512
        and args.iterations == 5
        and args.checkpoint_interval == 5
    ):
        return "MICRO_512X5_CONTINUATION" if args.residual_checkpoint else "MICRO_512X5_INITIAL"
    raise ValueError("CP1.10G permits only 64x2 smoke or 512x5 micro chunks")


def load_model(env):
    profile = replication_profile()
    if not base.ARGS.cp1_10d or not base.ARGS.cp1_10b:
        raise ValueError("CP1.10G requires the CP1.10D R0 configuration")
    if base.ARGS.cp1_10d_stage != "R0":
        raise ValueError("CP1.10G is restricted to R0")
    if base.ARGS.candidate != "A" or base.ARGS.upper_actor_lr != 0.0:
        raise ValueError("only frozen-upper Candidate A is permitted")
    if base.ARGS.push_probability != 0.0 or base.ARGS.force_probability != 0.0:
        raise ValueError("R0 replication forbids pushes and external forces")
    if base.ARGS.checkpoint is None:
        raise ValueError("repaired Candidate A iteration 0000 is required")

    observations, _ = env.reset(seed=base.ARGS.seed)
    model, provenance = build_candidate_a_residual_repair(
        observations["critic"].shape[-1],
        base.ARGS.checkpoint,
        base.ARGS.onnx or base.DEFAULT_OFFICIAL_ONNX,
    )
    model = model.to(env.device)
    optimizer = make_residual_optimizer(
        model, base.ARGS.actor_lr, base.ARGS.critic_lr
    )
    start_iteration = 0
    if base.ARGS.residual_checkpoint is not None:
        if profile != "MICRO_512X5_CONTINUATION":
            raise ValueError("only the same micro run may continue from iteration 5")
        resume = torch.load(
            base.ARGS.residual_checkpoint, map_location="cpu", weights_only=False
        )
        if int(resume.get("iteration", -1)) != 5:
            raise ValueError("micro continuation requires its own iteration 5")
        if resume.get("architecture") != model.architecture_name:
            raise ValueError("residual resume architecture mismatch")
        if resume.get("base_checkpoint_provenance") != provenance:
            raise ValueError("residual resume base provenance mismatch")
        model.actor.residual_adapter.load_state_dict(
            resume["residual_adapter"], strict=True
        )
        model.critic.load_state_dict(resume["critic"], strict=True)
        if not torch.equal(
            resume["log_std_frozen"], model.log_std.detach().cpu()
        ):
            raise ValueError("frozen policy std changed in residual checkpoint")
        optimizer.load_state_dict(resume["optimizer"])
        start_iteration = 5
    return observations, model, optimizer, provenance, start_iteration


def checkpoint_interval_save(payload, path) -> None:
    iteration = int(payload.get("iteration", -1)) if isinstance(payload, dict) else -1
    if iteration % base.ARGS.checkpoint_interval == 0:
        ORIGINAL_TORCH_SAVE(payload, path)


def main() -> int:
    profile = replication_profile()
    d_worker.load_model = load_model
    d_worker.torch.save = checkpoint_interval_save
    return_code = d_worker.main()
    status_path = base.ARGS.run_root / "worker_status.json"
    status = json.loads(status_path.read_text())
    status.update(
        normal_close=True,
        replication_profile=profile,
        checkpoint_interval=base.ARGS.checkpoint_interval,
        training_code_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=base.REPO, text=True
        ).strip(),
    )
    base.atomic_json(status_path, status)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
