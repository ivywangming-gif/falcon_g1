#!/usr/bin/env python3
"""Read back the actual V13 actor tensor from the verified Isaac lifecycle."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"IMPORT_FAILED:{path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    repo = Path(__file__).resolve().parents[1]
    v13 = load(repo / "scripts/s2x_vofa_g1_v13_contact_transition.py", "v13_runtime_probe")
    v12 = v13.load_v12(); v11 = v12.load_v11(); v10 = v11.load_v10()
    ns = types.SimpleNamespace(num_envs=args.num_envs, seed=args.seed, candidate="v13-runtime")
    v9, v6, env = v11.build_env(ns, "train", args.run_root.resolve(), v10)
    env._v12_v9 = v9
    env._v12_simulation_app = v6.simulation_app
    env = v13.install_v13(env, v12)
    obs = env._get_observations()
    actor = obs["policy"].detach().float().cpu()
    fields = [
        ("base_linear_velocity_b", 0, 3, "robot_base", "0.1 current + 0.9 previous", 1.0),
        ("base_angular_velocity_b", 3, 6, "robot_base", "0.1 current + 0.9 previous", 1.0),
        ("projected_gravity_b", 6, 9, "robot_base", "none", 1.0),
        ("previous_raw_high_level_action", 9, 20, "raw_action", "none", 1.0),
        ("proximal_arm_q", 20, 28, "joint_native", "none", 1.0),
        ("proximal_arm_dq", 28, 36, "joint_native", "none", 0.1),
        ("left_right_ee_object_relative_position_b", 36, 42, "robot_base", "none", 1.0),
        ("object_rotation_matrix_b", 42, 51, "robot_base", "none", 1.0),
        ("relative_goal_xy_b", 51, 53, "robot_base", "none", 0.2),
    ]
    out = {
        "campaign": "S2X_VOFA_G1_V13_FACE_CAPTURE_AND_CLOSED_LOOP_PUSH",
        "actual_runtime_tensor": True,
        "actor_shape": list(actor.shape),
        "critic_shape": list(obs["critic"].shape),
        "fields": [],
        "source_runtime": "scripts/s2x_vofa_g1_v13_contact_transition.py:obs_v13",
        "official_config_sha256": "0fe4b6f39802e66b9011ac0aa4c5f6686934713be69603cf0da86c38bcc4fcc7",
    }
    for name, lo, hi, frame, filt, scale in fields:
        x = actor[:, lo:hi]
        out["fields"].append({
            "name": name, "offset": [lo, hi], "frame": frame,
            "runtime_filter": filt, "runtime_scale": scale,
            "runtime_batch_stats": {"shape": list(x.shape), "min": float(x.min()), "max": float(x.max()), "mean": float(x.mean()), "std": float(x.std(unbiased=False))},
        })
    out["v12_checkpoint_fidelity"] = "INVALID"  # V12 used the pre-V13 tensor path.
    out["upper_q_semantics"] = "UNRESOLVED_ABSOLUTE_FIELD_PRESERVED"
    root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    (root / "V13_RUNTIME_OBS_PARITY.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    (root / "V13_RUNTIME_OBS_PARITY.md").write_text("# V13 runtime observation parity\n\n" + json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    try:
        env.close()
    finally:
        v6.simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
