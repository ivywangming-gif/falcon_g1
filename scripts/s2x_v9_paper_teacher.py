#!/usr/bin/env python3
"""S2X VOFA-G1 V9 paper-teacher preflight/launch contract.

This entry point intentionally separates the simulator-independent V9 checks
from the Isaac Lab training backend.  ``--mode preflight`` is safe to run on
any host: it performs the four local alignment tests, emits the frozen V9
contract and samples the paper task distribution, but never imports Isaac,
steps physics, creates an optimizer, or writes a checkpoint.  The training
mode is guarded until a V9-specific Isaac environment is attached; this keeps
an accidental invocation from silently falling back to the fixed-front V8
runner.

The actual low-level FALCON ONNX controller remains an opaque downstream
component.  The contract is defined in ``falcon_g1.vofa_v9_contract``.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = Path("/root/autodl-tmp/robotics/runs")
sys.path.insert(0, str(REPO / "src"))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("preflight", "reset_preview", "train", "throughput"), default="preflight")
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--updates", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--allow-train", action="store_true", help="required only when a V9 Isaac backend is explicitly attached")
    return p.parse_args()


def clean(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (np.integer, int, bool)) or x is None or isinstance(x, str):
        return x
    return str(x)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n")


def _unit(angle: float) -> np.ndarray:
    return np.asarray((math.cos(angle), math.sin(angle)), dtype=np.float64)


def sample_paper_distribution(seed: int, count: int = 4) -> list[dict[str, Any]]:
    """Sample the exact V9 reset ranges (no simulator side effects)."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for i in range(count):
        d_obj = float(rng.uniform(1.8, 2.2))
        obj_ang = float(rng.uniform(math.radians(-60), math.radians(60)))
        r_goal = float(rng.uniform(2.5, 3.5))
        goal_ang = float(rng.uniform(-math.pi, math.pi))
        box_mass = float(rng.uniform(1.0, 8.0))
        box_friction = float(rng.uniform(0.1, 1.0))
        obj = d_obj * _unit(obj_ang)
        goal = r_goal * _unit(goal_ang)
        # Box yaw is deliberately fixed in V9.  The G1 runner should rotate
        # the box only through its approved fixed-yaw convention.
        rows.append({
            "sample": i,
            "seed": seed,
            "object_distance_m": d_obj,
            "object_angle_rad": obj_ang,
            "object_angle_deg": math.degrees(obj_ang),
            "goal_radius_m": r_goal,
            "goal_angle_rad": goal_ang,
            "goal_angle_deg": math.degrees(goal_ang),
            "box_mass_kg": box_mass,
            "box_friction": box_friction,
            "object_xy": obj.tolist(),
            "goal_xy": goal.tolist(),
            "box_yaw_rad": 0.0,
        })
    return rows


def _reward_case(contract, name: str, robot: np.ndarray, obj: np.ndarray, goal: np.ndarray, d_ee: float) -> dict[str, Any]:
    z = np.zeros(3, dtype=np.float64)
    out = contract.v9_reward_terms_numpy(
        ee_distances=np.asarray((d_ee, d_ee)),
        robot_xy=robot,
        object_xy=obj,
        goal_xy=goal,
        lower_command=z,
        previous_lower_command=z,
        upper_delta=np.zeros(8),
        previous_upper_delta=np.zeros(8),
        object_tilt=np.zeros(2),
    )
    return {"case": name, **{k: float(np.asarray(v).reshape(-1)[0]) for k, v in out.items()}}


def run_reward_local_semantics(run: Path) -> dict[str, Any]:
    """Execute V9's four states and finite-difference reward checks."""
    # Import is simulator-free and does not initialize Isaac.
    from falcon_g1 import vofa_v9_contract as c

    obj = np.zeros(2, dtype=np.float64)
    goal = np.asarray((1.0, 0.0), dtype=np.float64)
    # object->robot angle pi is the correct pushing side (robot behind box).
    states = {
        "FAR_ALIGNED": (-1.8 * _unit(0.0), 1.8),
        "FAR_WRONG_SIDE": (1.8 * _unit(0.0), 1.8),
        "CLOSE_ALIGNED": (0.8 * _unit(math.radians(162.0)), 0.8),
        "CLOSE_MISALIGNED": (0.8 * _unit(math.radians(126.0)), 0.8),
    }
    rows = [_reward_case(c, name, robot, obj, goal, d) for name, (robot, d) in states.items()]
    by_name = {r["case"]: r for r in rows}
    checks = {
        "far_aligned_gt_far_wrong": by_name["FAR_ALIGNED"]["alignment_raw"] > by_name["FAR_WRONG_SIDE"]["alignment_raw"],
        "close_aligned_is_one": abs(by_name["CLOSE_ALIGNED"]["alignment_raw"] - 1.0) < 1e-9,
        "close_misaligned_below_close_aligned": by_name["CLOSE_MISALIGNED"]["alignment_raw"] < by_name["CLOSE_ALIGNED"]["alignment_raw"],
    }

    # 1) far/aligned robot toward object by 5 cm: EE distance improves and
    # reward must not decrease.
    far0 = _reward_case(c, "far_fd_base", states["FAR_ALIGNED"][0], obj, goal, 1.8)
    far1 = _reward_case(c, "far_fd_toward", states["FAR_ALIGNED"][0] + np.asarray((0.05, 0.0)), obj, goal, 1.75)
    checks["far_toward_total_non_decreasing"] = far1["total"] >= far0["total"] - 1e-9

    # 2) contact-like aligned state: move object 5 cm toward goal while
    # translating robot with it to preserve relative geometry.
    robot0 = states["CLOSE_ALIGNED"][0]
    obj0 = np.asarray((0.0, 0.0))
    goal0 = np.asarray((1.0, 0.0))
    robot1 = robot0 + np.asarray((0.05, 0.0)); obj1 = obj0 + np.asarray((0.05, 0.0))
    push0 = _reward_case(c, "push_fd_base", robot0, obj0, goal0, .8)
    push1 = _reward_case(c, "push_fd_toward_goal", robot1, obj1, goal0, .8)
    checks["object_toward_goal_total_increases"] = push1["total"] > push0["total"]

    # 3) object lateral offset misaligns; 4) robot lateral correction restores.
    # Use an exactly aligned base-side reference so the offset cannot be
    # hidden by the 0.2 alignment-error deadband.
    base_side_robot = np.asarray((-0.8, 0.0))
    obj_lat = np.asarray((0.0, 0.50))
    base_side = _reward_case(c, "lateral_base", base_side_robot, obj0, goal0, .8)
    mis = _reward_case(c, "lateral_misaligned", base_side_robot, obj_lat, goal0, .8)
    corr_robot = base_side_robot + np.asarray((0.0, 0.50))
    corr = _reward_case(c, "lateral_corrected", corr_robot, obj_lat, goal0, .8)
    checks["lateral_offset_alignment_decreases"] = mis["alignment_raw"] < base_side["alignment_raw"]
    checks["lateral_correction_alignment_recovers"] = corr["alignment_raw"] > mis["alignment_raw"]
    passed = bool(all(checks.values()))

    with (run / "REWARD_LOCAL_SEMANTICS.csv").open("w", newline="") as f:
        fields = sorted({k for row in rows for k in row})
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    write_json(run / "REWARD_LOCAL_SEMANTICS.json", {
        "status": "PASS" if passed else "FAIL", "checks": checks,
        "states": rows,
        "finite_difference_rows": [far0, far1, push0, push1, mis, corr],
        "alignment_semantics": "PAPER_INTENT_PLUS_CONFIG_RECONSTRUCTION",
        "official_source": "not released; do not claim exact source semantics",
    })
    return {"status": "PASS" if passed else "FAIL", "checks": checks, "states": rows}


def write_contract(run: Path, args: argparse.Namespace) -> dict[str, Any]:
    from falcon_g1 import vofa_v9_contract as c
    snap = c.v9_contract_snapshot()
    snap.update({
        "seed": int(args.seed), "num_envs": int(args.num_envs), "updates": int(args.updates),
        "fresh_initialization": True, "checkpoint_loaded": False,
        "paper_distribution_active": True,
        "randomization": {
            "object_distance_m": [1.8, 2.2], "object_angle_deg": [-60.0, 60.0],
            "goal_radius_m": [2.5, 3.5], "goal_angle_deg": [-180.0, 180.0],
            "box_mass_kg": [1.0, 8.0], "box_friction": [0.1, 1.0], "box_yaw": "fixed",
            "non_visual_classification": "PAPER_CONFIG_ONLY; G1_INAPPLICABLE items must be logged",
        },
        "low_level": {"role": "FORCE_ADAPTIVE_WBC_NOT_GOAL_CONTROLLER", "checkpoint": "VERIFIED_OFFICIAL_G1_FALCON_ONNX", "history_length": 5, "walking_flag": 1, "root_height_m": .75, "waist": [0., 0., 0.]},
        "head_tracking": "REMOVED_AS_VISION_COUPLED_COMPONENT",
    })
    write_json(run / "V9_CONTRACT.json", snap)
    return snap


def main() -> int:
    args = parse_args(); run = args.run_root.resolve(); run.mkdir(parents=True, exist_ok=True)
    # Never allow a V9 run to overwrite/resume a previous V8/V7/V6 root.
    lowered = str(run).lower()
    if any(token in lowered for token in ("v8", "v7", "v6")):
        raise SystemExit("V9_RUN_ROOT_MUST_BE_NEW_AND_MUST_NOT_CONTAIN_V6_V7_V8")
    contract = write_contract(run, args)
    if args.mode in ("preflight", "reset_preview"):
        result = run_reward_local_semantics(run)
        samples = sample_paper_distribution(args.seed, count=4)
        write_json(run / "PAPER_RESET_SAMPLES.json", {"seed": args.seed, "samples": samples, "visual_topdown": "PENDING_ISAAC_PREVIEW"})
        write_json(run / "PREPARE_STATUS.json", {"mode": args.mode, "reward_local_semantics": result["status"], "training_started": False, "physics_steps": 0, "optimizer_created": False, "contract": str(run / "V9_CONTRACT.json")})
        print(json.dumps({"REWARD_LOCAL_SEMANTICS": result["status"], "PAPER_RESET_SAMPLES": str(run / "PAPER_RESET_SAMPLES.json"), "TRAINING_STARTED": False}, indent=2))
        return 0 if result["status"] == "PASS" else 2
    if args.mode == "throughput":
        write_json(run / "PREPARE_STATUS.json", {"mode": "throughput", "training_started": False, "physics_steps": 0, "status": "NOT_RUN_V9_BACKEND_PENDING"})
        print("V9_THROUGHPUT_PROBE_NOT_RUN_NO_ISAAC_BACKEND")
        return 2
    if not args.allow_train:
        raise SystemExit("V9_TRAIN_REQUIRES_EXPLICIT_ALLOW_TRAIN_AND_ATTACHED_V9_ISAAC_BACKEND")
    # Deliberately fail closed until a V9-specific Isaac environment is wired.
    # Falling back to V8 here would violate the distribution/reward contract.
    write_json(run / "V9_TRAIN_FAILURE.json", {"status": "NOT_STARTED", "reason": "V9_ISAAC_BACKEND_NOT_ATTACHED; V8_FALLBACK_FORBIDDEN"})
    raise SystemExit("V9_ISAAC_BACKEND_NOT_ATTACHED_V8_FALLBACK_FORBIDDEN")


if __name__ == "__main__":
    raise SystemExit(main())
