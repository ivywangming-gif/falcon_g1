#!/usr/bin/env python3
"""Render a single S1ZD Case-E failed candidate in the current Isaac stack.

This intentionally creates no policy, storage, optimization, contact test, or
simulation step.  It merely proves what the candidate looks like using the
same current G1 USD / camera route as S1P.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
for entry in (REPO / "src", REPO / "scripts", FALCON):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--s1zd-root", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--failed-label", required=True, choices=("F1", "F2", "F3"))
    return parser.parse_args()


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> int:
    args = arguments()
    args.s1zd_root = args.s1zd_root.resolve()
    args.run_root = args.run_root.resolve()
    args.run_root.mkdir(parents=True, exist_ok=False)
    candidates = json.loads((args.s1zd_root / "s1zd_local_candidates.json").read_text())
    item = next(x for x in candidates["top3"] if x["candidate_label"] == args.failed_label)
    from push_falcon_s1zc_preflight import matrix_to_wxyz

    q29 = np.concatenate((np.asarray(item["q_lower_15d_fixed_s1x_reset"], dtype=np.float64), np.asarray(item["q_upper_14d"], dtype=np.float64)))
    seed = {
        "label": args.failed_label,
        "q_full_29d": q29.tolist(),
        "settled": {
            "root_position_w_m": item["root_position_world_m"],
            "root_quaternion_wxyz": matrix_to_wxyz(np.asarray(item["root_rotation_world"], dtype=np.float64)).tolist(),
            "box_state_w": [*item["box_center_world_m"], 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "actual_d_m": item["standoff_m"],
        },
    }
    seed_file = args.run_root / "_seed.json"
    recipe_file = args.run_root / "_recipe.json"
    dump(seed_file, {"status": "PASS", "seeds": [seed]})
    dump(recipe_file, {"status": "FROZEN", "common": {"ppo": {"critic_lr": 3.e-4, "rollout_steps": 24, "epochs": 3, "minibatches": 8}}, "recipes": {"A": {"lower_actor_lr": 2.e-7, "upper_actor_lr": 1.e-5, "lower_behavior_anchor_weight": 1.0}}})

    saved_argv = list(sys.argv)
    sys.argv = [str(REPO / "scripts/push_falcon_s1p_worker.py"), "--mode", "video", "--run-root", str(args.run_root / "_bootstrap"), "--seed-config", str(seed_file), "--recipe-config", str(recipe_file), "--posture", "P1", "--recipe", "A", "--num-envs", "1", "--seed", "20260817"]
    try:
        import push_falcon_s1p_worker as base
    finally:
        sys.argv = saved_argv
    import cv2
    import torch

    env = None
    try:
        cfg = base.S1PEnvCfg()
        cfg.scene.num_envs = 1
        cfg.seed = 20260817
        cfg.s1p_seed_record = seed
        env = base.S1PPushEnv(cfg)
        env.reset(seed=20260817)
        center = (env.robot.data.root_pos_w[0, :3] + env.box.data.root_pos_w[0, :3]) * .5
        text = [
            f"S1ZD Case-E {args.failed_label}: {item['candidate_id']} (DATA_INIT)",
            f"d={item['standoff_m']:.3f} m; palm gaps L/R={item['selected_palmar_front_gap_m']['left']*1000:.1f}/{item['selected_palmar_front_gap_m']['right']*1000:.1f} mm",
            "FAIL: full rubber-hand reaches rear face before canonical PALMAR_FACE",
            "No PhysX step, no contact test, no PPO",
        ]
        def capture(name: str, offset: tuple[float, float, float]) -> None:
            eye = center + torch.tensor(offset, device=env.device)
            target = center + torch.tensor((0., 0., .5), device=env.device)
            env.camera.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0))
            env.sim.render()
            env.camera.update(base.CONTROL_DT)
            rgb = env.camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
            image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            for line, y in zip(text, range(24, 24 + 20 * len(text), 20)):
                cv2.putText(image, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .47, (245, 245, 245), 1, cv2.LINE_AA)
            cv2.imwrite(str(args.run_root / name), image)
        capture(f"{args.failed_label}_front.png", (2.8, -2.8, 1.65))
        capture(f"{args.failed_label}_side.png", (-2.7, 2.5, 1.55))
        dump(args.run_root / "render_manifest.json", {"status": "PASS", "candidate_label": args.failed_label, "candidate_id": item["candidate_id"], "source": "DATA_INIT", "hard_pass": False, "hard_reasons": item["hard_reasons"], "simulated_steps": 0, "asset": str(Path(env.cfg.robot.spawn.usd_path).resolve())})
        print("S1ZD_FAILED_CANDIDATE_RENDER=PASS")
        return 0
    finally:
        if env is not None:
            env.close()
        base.s1.simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
