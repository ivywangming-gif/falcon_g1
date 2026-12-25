#!/usr/bin/env python3
"""Final dispatch wrapper for the read-only V8 oracle gate."""
from __future__ import annotations
import importlib.util, json, sys, types
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
OLD = REPO / "scripts/s2x_v8_learning_root_cause_oracle.py"
RUN = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v8_front_goal_reproduction_20260824_retry1")
OUT = RUN / "learning_root_cause_gate_20260824"
SEED = 20260824

def import_old():
    sys.argv = ["oracle.py"]
    spec = importlib.util.spec_from_file_location("s2x_v8_oracle_old3", str(OLD))
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod
    assert spec.loader is not None; spec.loader.exec_module(mod); return mod

def main():
    old = import_old(); base = old.load_base(); m = base.load_v6()
    import torch
    torch.manual_seed(SEED); np.random.seed(SEED)
    env = m.build_env(1, "eval"); base.install_v8_adapter(m, env); base.add_goal_marker(m); env.reset(seed=SEED)
    actor = base.load_actor(m, env, RUN / "checkpoint_update_0000.pt")[0]
    zero = torch.zeros((1, 11), device=env.device)
    def fwd(_o, _e):
        a=zero.clone(); a[:,0]=.30/.70; return a
    def zer(_o, _e): return zero.clone()
    def mean(o, _e): return actor(o["policy"])
    # old.run_case expects a module that owns render_frames/map_frame and the
    # constants; bridge these to the separately loaded V8 base and V6 module.
    class Bridge:
        CONTROL_DT = m.CONTROL_DT
        ILLEGAL_TERMINATION_FORCE_N = m.ILLEGAL_TERMINATION_FORCE_N
        def render_frames(self, _self, e, label): return base.render_frames(m, e, label)
        def map_frame(self, rows, label): return base.map_frame(rows, label)
    bridge = Bridge()
    cases = [("ORACLE_FORWARD", fwd, "oracle_forward"), ("ZERO", zer, "zero"), ("V8_U0_MEAN", mean, "u0_mean")]
    sums={}
    for label, fn, folder in cases: sums[label]=old.run_case(bridge, env, None, label, fn, OUT/folder)
    a,b,c=(sums[x] for x in ("ORACLE_FORWARD","ZERO","V8_U0_MEAN"))
    verdict={"oracle_full_task_push":"PASS" if a["first_contact_s"] is not None and a["box_displacement_m"]>.05 and a["discounted_return_full"]>b["discounted_return_full"] and a["discounted_return_full"]>c["discounted_return_full"] else "FAIL", "return_forward_gt_zero":a["discounted_return_full"]>b["discounted_return_full"], "return_forward_gt_u0":a["discounted_return_full"]>c["discounted_return_full"]}
    OUT.mkdir(parents=True,exist_ok=True); (OUT/"ORACLE_GATE_SUMMARY.json").write_text(json.dumps({"cases":sums,"verdict":verdict,"no_training":True},indent=2)+"\n")
    env.close(); m.simulation_app.close(); print(json.dumps({"cases":sums,"verdict":verdict},indent=2))
if __name__ == "__main__": main()
