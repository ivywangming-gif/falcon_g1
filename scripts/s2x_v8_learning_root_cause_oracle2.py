#!/usr/bin/env python3
"""Corrected launcher for the read-only V8 oracle gate.

The implementation reuses the already written ``s2x_v8_learning_root_cause_oracle``
case runner; this wrapper fixes only its module/lifecycle dispatch and does not
alter any simulator, policy, or reward code.
"""
from __future__ import annotations
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OLD = REPO / "scripts/s2x_v8_learning_root_cause_oracle.py"
RUN = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v8_front_goal_reproduction_20260824_retry1").resolve()
OUT = RUN / "learning_root_cause_gate_20260824"
SEED = 20260824


def load_old():
    sys.argv = ["oracle.py"]
    spec = importlib.util.spec_from_file_location("s2x_v8_oracle_old", str(OLD))
    if spec is None or spec.loader is None:
        raise RuntimeError("ORACLE_OLD_IMPORT_FAILED")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    old = load_old()
    base = old.load_base()
    m = base.load_v6()
    import torch
    torch.manual_seed(SEED); np.random.seed(SEED)
    env = m.build_env(1, "eval")
    base.install_v8_adapter(m, env)
    base.add_goal_marker(m)
    env.reset(seed=SEED)
    actor = base.load_actor(m, env, RUN / "checkpoint_update_0000.pt")[0]
    zero = torch.zeros((1, 11), device=env.device)

    def oracle(_obs, _env):
        a = zero.clone(); a[:, 0] = .30 / .70; return a

    def no_command(_obs, _env):
        return zero.clone()

    def u0_mean(obs, _env):
        return actor(obs["policy"])

    cases = {
        "ORACLE_FORWARD": (oracle, "oracle_forward"),
        "ZERO": (no_command, "zero"),
        "V8_U0_MEAN": (u0_mean, "u0_mean"),
    }
    summaries = {}
    for label, (fn, folder) in cases.items():
        summaries[label] = old.run_case(base, env, None, label, fn, OUT / folder)
    fwd, z, u0 = (summaries[x] for x in ("ORACLE_FORWARD", "ZERO", "V8_U0_MEAN"))
    verdict = {
        "oracle_full_task_push": "PASS" if (fwd["first_contact_s"] is not None and fwd["box_displacement_m"] > .05 and fwd["discounted_return_full"] > z["discounted_return_full"] and fwd["discounted_return_full"] > u0["discounted_return_full"]) else "FAIL",
        "return_forward_gt_zero": fwd["discounted_return_full"] > z["discounted_return_full"],
        "return_forward_gt_u0": fwd["discounted_return_full"] > u0["discounted_return_full"],
    }
    result = {"cases": summaries, "verdict": verdict, "oracle_command": [0.3, 0.0, 0.0], "upper_residual": 0.0, "no_training": True}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ORACLE_GATE_SUMMARY.json").write_text(json.dumps(result, indent=2) + "\n")
    env.close(); m.simulation_app.close()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
