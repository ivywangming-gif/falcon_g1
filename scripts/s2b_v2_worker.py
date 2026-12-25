#!/usr/bin/env python3
"""S2B wrapper around the audited Stage-A FALCON PPO worker.

Only the env target, ERG_B full-SE3 target reference, and native force/rho
configuration are changed; PPO/storage/action composition remain upstream.
"""
from __future__ import annotations
import json
import os
import sys
from pathlib import Path

REPO=Path(__file__).resolve().parents[1]
TARGETS=Path("/root/autodl-tmp/robotics/runs/s2b_autonomous_push_workspace_to_straight_push_20260821/phase0/ERGONOMIC_PUSH_TARGETS.json")

import importlib.util
_spec=importlib.util.spec_from_file_location("s2b_base_worker", REPO / "scripts/stage_a_isaaclab_train_worker.py")
worker=importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(worker)
_original_compose=worker.compose_stage_a_config

def compose(*args, **kwargs):
    from omegaconf import OmegaConf
    config=_original_compose(*args, **kwargs)
    OmegaConf.update(config, "env._target_", "falcon_g1.s2b_v2_backend.S2BPushWorkspaceTask", force_add=True)
    # StageANoBoxTask keeps its no-force guard; S2B subclass applies the same
    # trusted force tensor explicitly after its PD torque calculation.
    OmegaConf.update(config, "env.config.apply_force_in_physics_step", False, force_add=True)
    OmegaConf.update(config, "env.config.max_force_estimation", True, force_add=True)
    OmegaConf.update(config, "env.config.update_apply_force_phase", True, force_add=True)
    OmegaConf.update(config, "rewards.force_scale_curriculum", True, force_add=True)
    OmegaConf.update(config, "env.config.stage_a.s2b_native_force_enabled", True, force_add=True)
    cap = float(os.environ.get("S2B_RHO_CAP", "1.0"))
    horizon = float(os.environ.get("S2B_RHO_HORIZON", "200.0"))
    OmegaConf.update(config, "env.config.stage_a.s2b_rho_cap", cap, force_add=True)
    OmegaConf.update(config, "env.config.stage_a.s2b_rho_horizon", horizon, force_add=True)
    OmegaConf.update(config, "env.config.stage_a.s2b_force_mode", os.environ.get("S2B_FORCE_MODE", "native"), force_add=True)
    target_payload=json.loads(TARGETS.read_text())
    candidate_id = os.environ.get("S2B_TARGET_CANDIDATE", "ERG_B")
    target_row=next(row for row in target_payload["candidates"] if row["candidate_id"]==candidate_id)
    OmegaConf.update(config, "env.config.stage_a.adapter_upper14", [float(x) for x in target_row["q_upper_14"]], force_add=True)
    OmegaConf.update(config, "env.config.stage_a.adapter_waist_pitch_rad", float(target_row["waist_pitch_rad"]), force_add=True)
    OmegaConf.update(config, "env.config.stage_a.command_relative_torso_orientation", True, force_add=True)
    OmegaConf.update(config, "env.config.stage_a.waist_tracking_scale", 0.50, force_add=True)
    return config

worker.compose_stage_a_config=compose
worker.main()
