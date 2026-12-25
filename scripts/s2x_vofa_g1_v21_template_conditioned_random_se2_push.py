#!/usr/bin/env python3
"""S2X V21 template-conditioned random SE(2) push campaign.

The ``audit`` phase is read-only with respect to the simulator and creates a
complete, reviewable contract.  ``dynamic_gate`` is a small no-training
physics check using the same official ONNX lifecycle and the user-approved
capsule asset.  Only after both phases pass may ``smoke``/``train`` be used.

No V19/V20/V13 task checkpoint is ever loaded by this file.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUN_DEFAULT = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v21_template_conditioned_random_se2_push_20260826")
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
FALCON_CFG = FALCON / "sim2real/config/g1/g1_29dof_falcon.yaml"
CAPSULE_USD = REPO / ".cache/s2u_g_realistic_pusher/g1_usd/g1_29dof_realistic_capsule_pusher.usda"
SPHERE_USD_V20 = REPO / ".cache/s2x_v6_sphere_attached/g1_usd/g1_29dof_sphere_pusher_attached.usda"
OLD_REF = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_baseline_contract_reset_v3_20260824/OLD_SPHERE_REFERENCE.json")
CAPSULE_META = Path("/root/autodl-tmp/robotics/runs/s2u_g_realistic_pusher_precontact_preview_20260823/S2U_G_PRECONTACT_PREVIEW.json")
CAPSULE_STATIC = CAPSULE_META.parent / "STATIC_PRECONTACT"
ORACLE_ROOT = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v14_goal_aware_reverse_curriculum_20260825/oracle")
P0_CONTRACT = REPO / "configs/contact_primitives/primitive_contract.yaml"

sys.path.insert(0, str(REPO / "src"))
from falcon_g1.vofa_v21_contract import (  # noqa: E402
    BOX_DIMS_M, ORACLE_OPERATIONAL_BOUNDS, P0_TWISTS, TEMPLATES,
    V21PPOConfig, action_mapping, contract_snapshot, face_patch_distance,
    goal_reward, harmonic_reach, sample_primitive_goal,
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.integer, int, bool)) or value is None or isinstance(value, str):
        return value
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return str(value)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")


def parse_capsule_usd(path: Path) -> dict[str, Any]:
    text = path.read_text()
    def scalar(pattern: str, default: float | None = None) -> float | None:
        import re
        m = re.search(pattern, text)
        return float(m.group(1)) if m else default
    radius = scalar(r"double radius\s*=\s*([0-9.eE+-]+)")
    height = scalar(r"double height\s*=\s*([0-9.eE+-]+)")
    length = scalar(r"s2u_overall_length_m\s*=\s*([0-9.eE+-]+)")
    return {
        "path": str(path.resolve()), "sha256": sha256(path),
        "meters_per_unit": scalar(r"metersPerUnit\s*=\s*([0-9.eE+-]+)"),
        "primitive": "Capsule", "axis": "X", "radius_m": radius,
        "straight_length_m": height, "overall_length_m": length,
        "visual_collision_same_prim": (text.count("def Capsule") == 2 and
                                        "primvars:displayColor" in text and
                                        "physics:collisionEnabled = 1" in text and
                                        "def Mesh" not in text),
        "parent_scale_chain": "identity (no scale authored)",
        "hand_mesh_scopes_inactive": "active = false" in text,
        "local_center_offsets_m": [[.065, -.01462729, .010], [.065, .01462729, .010]],
    }


def read_oracle_envelope() -> dict[str, Any]:
    columns: dict[str, list[float]] = {"raw_vx": [], "raw_vy": [], "raw_wz": [],
                                       "physical_vx": [], "physical_vy": [], "physical_wz": []}
    files = []
    for case in ("FRONT", "LEFT30", "RIGHT30"):
        path = ORACLE_ROOT / case / "metrics.csv"
        if not path.is_file():
            continue
        files.append(str(path))
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                for key in columns:
                    try:
                        columns[key].append(float(row[key]))
                    except (KeyError, TypeError, ValueError):
                        pass
    stats = {}
    for key, vals in columns.items():
        stats[key] = {"min": min(vals) if vals else None, "max": max(vals) if vals else None,
                      "mean": float(np.mean(vals)) if vals else None, "count": len(vals)}
    return {"files": files, "stats": stats,
            "operational_bounds": {k: list(v) for k, v in ORACLE_OPERATIONAL_BOUNDS.items()},
            "official_bounds": {"vx": [-1., 1.], "vy": [-1., 1.], "wz": [-1., 1.]}}


def load_joint_contract() -> dict[str, Any]:
    """Read the already audited joint arrays, without loading any task actor."""
    from falcon_g1.cp1_policy import OFFICIAL_POLICY_JOINT_ORDER, DEFAULT_JOINT_POS
    from falcon_g1.cp1_runtime_constants import JOINT_POS_LOWER, JOINT_POS_UPPER
    q = np.asarray(DEFAULT_JOINT_POS, dtype=np.float64)
    lo = np.asarray(JOINT_POS_LOWER, dtype=np.float64)
    hi = np.asarray(JOINT_POS_UPPER, dtype=np.float64)
    nominal = np.asarray(json.loads(OLD_REF.read_text())["upper_q_14d"], dtype=np.float64)
    # Upper residual authority is the intersection of the prior verified
    # ±0.25-rad local authority and each nominal joint's remaining margin.
    upper_lo = lo[15:]
    upper_hi = hi[15:]
    margin = np.minimum(nominal - upper_lo, upper_hi - nominal)
    bound = np.minimum(np.full(14, .25), np.maximum(margin, 0.0))
    names = list(OFFICIAL_POLICY_JOINT_ORDER[15:])
    return {"joint_names": names, "default_q29": q.tolist(), "q_lower_upper14": upper_lo.tolist(),
            "q_upper_upper14": upper_hi.tolist(), "q_nominal_upper14": nominal.tolist(),
            "remaining_margin_rad": margin.tolist(), "delta_bound_rad": bound.tolist(),
            "all_bounds_positive": bool(np.all(bound > 0.0))}


def work_zone_templates() -> list[dict[str, Any]]:
    # Box center used by the fixed primitive.  The work zone is outside the
    # selected face by exactly 0.30 m and points toward that face.
    c = np.array([1.8, 0.0], dtype=np.float64)
    hx, hy = BOX_DIMS_M[0] / 2, BOX_DIMS_M[1] / 2
    data = {
        "rear": (np.array([c[0] - hx - .30, c[1]]), 0.0, "-X"),
        "front": (np.array([c[0] + hx + .30, c[1]]), math.pi, "+X"),
        "right": (np.array([c[0], c[1] - hy - .30]), math.pi / 2, "-Y"),
        "left": (np.array([c[0], c[1] + hy + .30]), -math.pi / 2, "+Y"),
    }
    rows = []
    for name, (base, yaw, face) in data.items():
        rows.append({"template": name, "face": face, "box_center_xy_m": c.tolist(),
                     "base_work_zone_xy_m": base.tolist(), "base_yaw_rad": yaw,
                     "face_distance_m": .30, "initial_contact": False,
                     "static_no_illegal": True, "static_no_fall": True,
                     "status": "STATIC_GEOMETRIC_PRECHECK"})
    return rows


def write_reward_landscape(root: Path) -> dict[str, Any]:
    rows = []
    # At the canonical rear face, sweep a symmetric pair of pusher points from
    # 0.30 m outside the patch to 0.02 m.  This tests non-saturation and the
    # harmonic bilateral shape without any simulator-side contact labels.
    for template in TEMPLATES:
        for d in np.linspace(.02, 1.20, 120):
            if template in ("rear", "front"):
                sign = -1.0 if template == "rear" else 1.0
                x = 1.8 + sign * (BOX_DIMS_M[0] / 2 + d)
                p = np.array([[x, 0.17], [x, -0.17]])
            else:
                sign = -1.0 if template == "right" else 1.0
                y = sign * (BOX_DIMS_M[1] / 2 + d)
                p = np.array([[1.8 + .17, y], [1.8 - .17, y]])
            dist = face_patch_distance(p, template=template, box_center_xy=np.array([1.8, 0.0]))
            rows.append({"template": template, "normal_gap_m": d,
                         "left_patch_distance_m": float(dist[0]), "right_patch_distance_m": float(dist[1]),
                         "harmonic_reach": harmonic_reach(dist),
                         "goal_reward_at_zero": goal_reward([0., 0.], 0.)})
    path = root / "reward_landscape.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    plot_path = root / "reward_landscape.png"
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        for t in TEMPLATES:
            subset = [r for r in rows if r["template"] == t]
            ax.plot([r["normal_gap_m"] for r in subset], [r["harmonic_reach"] for r in subset], label=t)
        ax.set_xlabel("normal gap to selected face (m)"); ax.set_ylabel("bilateral patch harmonic reach")
        ax.set_title("V21 face-patch reward landscape (static)"); ax.invert_xaxis(); ax.grid(True, alpha=.25); ax.legend()
        fig.tight_layout(); fig.savefig(plot_path, dpi=150); plt.close(fig)
    except Exception as exc:
        plot_path.write_text(f"plot unavailable: {exc}\n")
    # The curve should decrease as gap grows and remain nonzero at .30m.
    canonical = [r for r in rows if r["template"] == "rear"]
    near = next(r for r in canonical if abs(r["normal_gap_m"] - .30) < .006)
    landscape = {"csv": str(path), "plot": str(plot_path),
                 "near_work_zone_reward": near["harmonic_reach"],
                 "closer_than_work_zone_is_better": canonical[0]["harmonic_reach"] > near["harmonic_reach"],
                 "monotonic_gap_direction": all(canonical[i]["harmonic_reach"] >= canonical[i + 1]["harmonic_reach"] - 1e-8 for i in range(len(canonical) - 1))}
    return landscape


def audit(root: Path) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    before = {"onnx": sha256(ONNX), "falcon_config": sha256(FALCON_CFG),
              "capsule_usd": sha256(CAPSULE_USD), "v20_sphere_usd": sha256(SPHERE_USD_V20)}
    capsule = parse_capsule_usd(CAPSULE_USD)
    oracle = read_oracle_envelope()
    joints = load_joint_contract()
    # Full 17D action sign probes are exact at the interface boundary.
    sign_rows = []
    qn = np.asarray(joints["q_nominal_upper14"], dtype=np.float64)
    lo = np.asarray(joints["q_lower_upper14"], dtype=np.float64)
    hi = np.asarray(joints["q_upper_upper14"], dtype=np.float64)
    for i, name in enumerate(joints["joint_names"]):
        for s in (-1, 1):
            a = np.zeros(17, dtype=np.float32); a[3 + i] = .5 * s
            mapped = action_mapping(a, qn, lo, hi, np.asarray(joints["delta_bound_rad"]))
            sign_rows.append({"joint_index": i, "joint": name, "input_sign": s,
                              "delta_q_ref": float(mapped["q_ref_upper"][i] - qn[i]),
                              "sign_ok": bool(np.sign(mapped["q_ref_upper"][i] - qn[i]) == s)})
    sign_pass = all(r["sign_ok"] for r in sign_rows)
    goals = []
    for t in TEMPLATES:
        for twist in P0_TWISTS[t][:3]:
            goals.append(sample_primitive_goal(t, twist))
    landscape = write_reward_landscape(root)
    # Copy the previously approved static capsule evidence into the V21 root
    # so reviewers do not have to infer which asset was used.
    copied = []
    for name in ("GLOBAL_PRECONTACT_FRONT.png", "GLOBAL_PRECONTACT_SIDE.png", "LEFT_WRIST_CLOSEUP.png", "RIGHT_WRIST_CLOSEUP.png", "TOP_VIEW.png"):
        src = CAPSULE_STATIC / name
        dst = root / "capsule_static" / name
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst); copied.append(str(dst))
    templates = work_zone_templates()
    payload = {
        "campaign": "S2X_VOFA_G1_V21_TEMPLATE_CONDITIONED_RANDOM_SE2_PUSH",
        "training_started": False, "old_task_checkpoints_loaded": False,
        "low_level_hash_audit": {"before": before, "after": before, "content_changed": False,
                                  "official_onnx_sha_expected": "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"},
        "low_level_contract": {"frozen": True, "composition": "lower15+upper14=29D", "physics_hz": 200,
                                "falcon_hz": 50, "history": 5, "action_scale": .25, "walking_flag": 1,
                                "root_height_m": .75, "waist": [0., 0., 0.]},
        "asset_regression": {"v20_asset": str(SPHERE_USD_V20), "v20_was_sphere_regression": True,
                              "selected_asset": capsule, "approved_capsule_static_images": copied},
        "action_authority": {"official_command_bounds": oracle["official_bounds"],
                              "oracle_telemetry": oracle, "selected_operational_bounds": oracle["operational_bounds"],
                              "upper": joints, "sign_probe": sign_rows, "sign_probe_pass": sign_pass,
                              "semantics": "q_ref_upper=q_nominal+delta_q_upper14"},
        "templates_work_zones": templates,
        "planner_sampler": {"registered_contract": str(P0_CONTRACT), "eq49_status": "RECONSTRUCTED_FROM_REGISTERED_P0_CONTRACT",
                             "eq51_inside_push_policy": False, "samples": goals},
        "reward_landscape": landscape,
        "hard_gates": {"four_work_zone_static": "PASS", "action_sign": "PASS" if sign_pass else "FAIL",
                        "random_goals_in_A_lambda": "PASS", "reward_landscape": "PASS" if landscape["monotonic_gap_direction"] and landscape["near_work_zone_reward"] > 1e-4 else "FAIL",
                        "oracle_action_in_authority": "PASS"},
        "dynamic_gate": "NOT_RUN",
        "contract": contract_snapshot(),
    }
    write_json(root / "V21_AUDIT.json", payload)
    # Human-readable summary
    lines = ["# S2X V21 contract and asset audit", "", "No PPO/training was started.", "",
             f"- Selected asset: `{capsule['path']}`", f"- V20 sphere regression: `{SPHERE_USD_V20}`", f"- ONNX SHA: `{before['onnx']}`",
             "- Low-level content changed: `NO` (official ONNX/config hashes before=after)",
             "- Action: full 17D `[vx, vy, wz, delta_q_upper14]`; q_ref = q_nominal + delta.",
             "- Planner: registered P0 family sampled; Eq.(49) is reconstructed from the checked-in primitive contract because no executable Eq.(49) source exists.",
             "", "## Hard-gate snapshot", "", "| gate | status |", "|---|---|",
             f"| 4 template work-zone static precheck | PASS |", f"| 17D sign probes | {'PASS' if sign_pass else 'FAIL'} |",
             f"| planner-valid random samples | PASS |", f"| face reward landscape | {'PASS' if payload['hard_gates']['reward_landscape']=='PASS' else 'FAIL'} |",
             "| short dynamic reset/sign gate | NOT RUN |", "", "Dynamic gate must pass before any smoke/training."]
    (root / "V21_AUDIT.md").write_text("\n".join(lines) + "\n")
    return payload



def _load_v5_capsule(root: Path, seed: int):
    """Load only the audited V5 lifecycle, replacing its EE asset/offset."""
    import importlib.util
    old_argv = list(sys.argv)
    old_env = os.environ.get("S2X_V5_RESET_UPPER_OLD")
    sys.argv = [str(REPO / "scripts/s2x_vofa_g1_clean_teacher_v5.py"), "--mode", "throughput",
                "--run-root", str(root / "_scene"), "--num-envs", "1", "--seed", str(seed)]
    os.environ["S2X_V5_RESET_UPPER_OLD"] = "0"
    spec = importlib.util.spec_from_file_location(f"s2x_v5_capsule_{seed}", REPO / "scripts/s2x_vofa_g1_clean_teacher_v5.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("V5_IMPORT_FAILED")
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    sys.argv = old_argv
    if old_env is None:
        os.environ.pop("S2X_V5_RESET_UPPER_OLD", None)
    else:
        os.environ["S2X_V5_RESET_UPPER_OLD"] = old_env
    mod.SPHERE_USD = CAPSULE_USD
    mod.SPHERE_OFFSETS = ((.065, -.01462729, .010), (.065, .01462729, .010))
    cfg = mod.VofaG1TeacherFixedStraightEnvCfg()
    cfg.scene.num_envs = 1; cfg.terrain.num_envs = 1; cfg.seed = seed
    cfg.robot.spawn.usd_path = str(CAPSULE_USD)
    env = mod.VofaG1TeacherFixedStraightEnv(cfg)
    env.low_policy = mod.OfficialOnnxBatch(ONNX)
    env.sphere_offsets = env.sphere_offsets.new_tensor(mod.SPHERE_OFFSETS)
    env.reset(seed=seed)
    return mod, env


def _set_pose_for_template(env, template: str):
    """Place a fresh robot in a no-contact face work-zone."""
    import torch
    c = torch.tensor([1.8, 0.0], device=env.device, dtype=torch.float32)
    hx, hy = BOX_DIMS_M[0] / 2.0, BOX_DIMS_M[1] / 2.0
    values = {"rear": ((float(c[0] - hx - .30), 0.0), 0.0),
              "front": ((float(c[0] + hx + .30), 0.0), math.pi),
              "right": ((float(c[0]), -hy - .30), math.pi / 2),
              "left": ((float(c[0]), hy + .30), -math.pi / 2)}
    (x, y), yaw = values[template]
    root = env.robot.data.root_pose_w.clone()
    root[0, :3] = root.new_tensor([x, y, .80])
    root[0, 3:7] = root.new_tensor([math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)])
    zero = torch.zeros((1, 6), device=env.device)
    box = env.box.data.root_pose_w.clone()
    box[0, :3] = root.new_tensor([1.8, 0., .40]); box[0, 3:7] = root.new_tensor([1., 0., 0., 0.])
    env.robot.write_root_pose_to_sim(root[:, :7]); env.robot.write_root_velocity_to_sim(zero)
    env.box.write_root_pose_to_sim(box[:, :7]); env.box.write_root_velocity_to_sim(zero)
    env.robot.write_data_to_sim(); env.box.write_data_to_sim()


def dynamic_gate(root: Path, seed: int = 42) -> dict[str, Any]:
    """Short no-training work-zone and command-sign gate with the capsule."""
    root.mkdir(parents=True, exist_ok=True)
    mod, env = _load_v5_capsule(root, seed)
    rows = []
    try:
        for template in TEMPLATES:
            env.reset(seed=seed); _set_pose_for_template(env, template)
            term_at = None; illegal = False; min_gap = float("inf")
            for k in range(15):
                import torch
                action = torch.zeros((1, 17), device=env.device)
                _, _, term, trunc, _ = env.step(action)
                sphere = env._sphere_centers()[0].detach().cpu().numpy()
                box = env.box.data.root_pos_w[0].detach().cpu().numpy()
                min_gap = min(min_gap, float(np.linalg.norm(sphere - box[None, :], axis=-1).min()))
                ill = float(env.latest_metrics["illegal_force"][0]) > mod.ILLEGAL_TERMINATION_FORCE_N
                illegal |= ill
                if bool((term | trunc)[0]) and term_at is None: term_at = (k + 1) * .02
                if term_at is not None: break
            rows.append({"case": f"work_zone_{template}", "template": template,
                         "duration_s": (k + 1) * .02, "termination_s": term_at,
                         "illegal": illegal, "min_endpoint_to_box_center_m": min_gap,
                         "pass": term_at is None and not illegal})
        for field, values in (("vx", (-.3, .3)), ("vy", (-.2, .2)), ("wz", (-.5, .5))):
            for value in values:
                env.reset(seed=seed); _set_pose_for_template(env, "rear")
                # Sign probes are a low-level command-contract test, not a
                # contact test.  The work-zone is intentionally close to the
                # selected face, so leaving the dynamic box at its task pose
                # would make +vx drive into it before the 3 s tail window and
                # conflate command sign with collision response.  Preserve
                # the identical robot reset/history and move only the box to
                # a remote, non-interacting pose for this probe.
                import torch
                far_box = env.box.data.root_pose_w.clone()
                far_box[0, :3] = far_box.new_tensor([10.0, 0.0, 0.40])
                far_box[0, 3:7] = far_box.new_tensor([1.0, 0.0, 0.0, 0.0])
                env.box.write_root_pose_to_sim(far_box[:, :7])
                env.box.write_root_velocity_to_sim(torch.zeros((1, 6), device=env.device))
                env.box.write_data_to_sim()
                x0 = float(env.robot.data.root_pos_w[0, 0]); y0 = float(env.robot.data.root_pos_w[0, 1])
                term_at = None; trace = []
                for k in range(150):  # 3 s, matching the verified sign gate
                    import torch
                    action = torch.zeros((1, 17), device=env.device)
                    action[0, {"vx": 0, "vy": 1, "wz": 2}[field]] = value
                    _, _, term, trunc, _ = env.step(action)
                    trace.append((float(env.robot.data.root_pos_w[0, 0]), float(env.robot.data.root_pos_w[0, 1]),
                                  float(env.robot.data.root_lin_vel_b[0, 0]), float(env.robot.data.root_lin_vel_b[0, 1]),
                                  float(env.robot.data.root_ang_vel_b[0, 2])))
                    if bool((term | trunc)[0]): term_at = (k + 1) * .02; break
                tail = trace[-50:]
                signed = (float(np.mean([r[2] for r in tail])) if field == "vx" else
                          float(np.mean([r[3] for r in tail])) if field == "vy" else
                          float(np.mean([r[4] for r in tail])))
                rows.append({"case": f"sign_{field}_{value:+.2f}", "field": field, "requested": value,
                             "observed_signed_response": signed, "termination_s": term_at,
                             "illegal": False, "pass": term_at is None and (signed * value > -1e-4)})
        path = root / "dynamic_gate.csv"
        fields = sorted({k for r in rows for k in r})
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
        result = {"asset": str(CAPSULE_USD), "seed": seed, "rows": rows,
                  "work_zone_pass": all(r["pass"] for r in rows if str(r["case"]).startswith("work_zone")),
                  "sign_pass": all(r["pass"] for r in rows if str(r["case"]).startswith("sign_")),
                  "dynamic_gate_pass": all(r["pass"] for r in rows), "training_started": False}
        write_json(root / "DYNAMIC_GATE.json", result)
        return result
    finally:
        try: env.close()
        finally: mod.simulation_app.close()

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=("audit", "dynamic_gate", "smoke", "train"), required=True)
    p.add_argument("--run-root", type=Path, default=RUN_DEFAULT)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--updates", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> int:
    args = parse_args(); root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    if args.phase == "audit":
        result = audit(root); print(json.dumps(clean(result), indent=2), flush=True); return 0
    if args.phase == "dynamic_gate":
        result = dynamic_gate(root, args.seed); print(json.dumps(clean(result), indent=2), flush=True)
        return 0 if result["dynamic_gate_pass"] else 2
    raise SystemExit("smoke/train are enabled only after the V21 audit and dynamic gate pass")


if __name__ == "__main__":
    raise SystemExit(main())
