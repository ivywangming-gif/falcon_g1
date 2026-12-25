#!/usr/bin/env python3
"""Deterministic evaluation helper for the isolated S2X V12 C0 policy.

This module intentionally contains no optimizer or training loop.  It builds
the audited V12 environment around the official frozen G1 FALCON lifecycle,
loads only a V12 checkpoint (or a fresh V12 actor when explicitly requested),
and reuses the V9 camera/event evaluator for the fixed FRONT/LEFT30/RIGHT30
tasks.  All policy actions are actor means; no Gaussian samples are used.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
V12_PATH = REPO / "scripts" / "s2x_vofa_g1_v12_acquisition_rebuild.py"
RUN_DEFAULT = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v12_acquisition_rebuild_20260825")


def _load_v12():
    spec = importlib.util.spec_from_file_location("s2x_v12_eval_base", V12_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("V12_EVAL_BASE_IMPORT_FAILED")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")


def _build_eval(v12, root: Path, seed: int):
    """Build the exact V11/V9 eval lifecycle, then install V12 hooks.

    Calling the V11 builder directly is deliberate: it retains its eval-only
    no-auto-reset terminal handling and camera setup.  No V11 checkpoint is
    loaded; the returned V9 module is used only for its actor shape and event
    video utility.
    """
    v11 = v12.load_v11()
    v10 = v11.load_v10()
    args = types.SimpleNamespace(num_envs=1, seed=int(seed), candidate="v11a")
    v9, v6, env = v11.build_env(args, "eval", root, v10)
    v12.install_v12_adapter(env, v11)
    # Keep explicit handles so callers can close the Isaac app reliably.
    env._v12_eval_v9 = v9
    env._v12_eval_v6 = v6
    return v9, v6, env


def _checkpoint_actor(v12, v9, env, checkpoint: Path | None, fresh: bool):
    import torch

    actor = v12.make_v12_actor(v9).to(env.device)
    actor.eval()
    if checkpoint is None:
        if not fresh:
            raise FileNotFoundError("--checkpoint is required unless --fresh is set")
        return actor, {"fresh_initialization": True, "checkpoint": None}
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    payload = torch.load(checkpoint, map_location=env.device, weights_only=False)
    contract = payload.get("contract", {})
    campaign = str(contract.get("campaign", ""))
    if "S2X_VOFA_G1_V12_ACQUISITION_REBUILD" not in campaign:
        raise RuntimeError(f"V12_EVAL_REFUSED_NON_V12_CHECKPOINT:{checkpoint}")
    if contract.get("old_checkpoint_restore", False):
        raise RuntimeError(f"V12_EVAL_REFUSED_OLD_RESTORE_CHECKPOINT:{checkpoint}")
    actor.load_state_dict(payload["actor"], strict=True)
    return actor, {"fresh_initialization": False, "checkpoint": str(checkpoint), "update": payload.get("update")}


def evaluate(args):
    import torch

    v12 = _load_v12()
    root = args.run_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    v9, v6, env = _build_eval(v12, root, args.seed)
    actor, ck_info = _checkpoint_actor(v12, v9, env, args.checkpoint, args.fresh)
    # V9's fixed-task helper moves the box/goal after env.reset().  Re-seed the
    # V12 finite-difference state after that move so the first reward row is
    # not an artificial progress spike (the actor itself is unaffected).
    _set_fixed_eval_task_orig = v9._set_fixed_eval_task
    def _set_fixed_eval_task_v12(e, obj_xy, goal_xy, mass=5.0, friction=0.15):
        out = _set_fixed_eval_task_orig(e, obj_xy, goal_xy, mass, friction)
        d, yaw = v12._v12_geometry(e)
        e.v12_prev_d[:] = d.detach()
        e.v12_prev_abs_yaw[:] = yaw.detach()
        e.v12_prev_no_contact[:] = True
        return out
    v9._set_fixed_eval_task = _set_fixed_eval_task_v12
    cases_all = {
        "FRONT": ((1.8, 0.0), (3.0, 0.0)),
        "LEFT30": ((1.8, 0.0), (3.0 * math.cos(math.radians(30.0)), 3.0 * math.sin(math.radians(30.0)))),
        "RIGHT30": ((1.8, 0.0), (3.0 * math.cos(math.radians(-30.0)), 3.0 * math.sin(math.radians(-30.0)))),
    }
    requested = [x.strip().upper() for x in args.cases.split(",") if x.strip()]
    unknown = [x for x in requested if x not in cases_all]
    if unknown:
        raise ValueError(f"UNKNOWN_V12_EVAL_CASES:{unknown}")
    summary = {"deterministic_mean": True, "eval_seconds_cap": float(args.seconds), "checkpoint": ck_info,
               "cases": {}}
    try:
        with torch.no_grad():
            for i, label in enumerate(requested):
                obj, goal = cases_all[label]
                out = root / "evaluation" / (ck_info.get("update") is not None and f"u{int(ck_info['update'])}" or "fresh") / label
                # V9 _eval_case invokes actor(obs) directly; V12Actor.forward is
                # deterministic and has the Stage-1 vy/upper mask baked in.
                result = v9._eval_case(env, v6, actor, f"V12_{label}", obj, goal, out,
                                       int(args.seed) + i, float(args.seconds), True)
                summary["cases"][label] = result
        _write_json(root / "V12_DETERMINISTIC_EVALUATION_SUMMARY.json", summary)
        print(json.dumps(summary, indent=2, default=str), flush=True)
    finally:
        try:
            env.close()
        finally:
            app = getattr(env, "_v12_eval_v6", v6).simulation_app
            app.close()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-root", type=Path, default=RUN_DEFAULT)
    p.add_argument("--checkpoint", type=Path, default=None,
                   help="V12 checkpoint only; omit with --fresh for random/fresh actor")
    p.add_argument("--fresh", action="store_true",
                   help="evaluate a freshly initialized V12 actor when no checkpoint is supplied")
    p.add_argument("--cases", default="FRONT,LEFT30,RIGHT30")
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
