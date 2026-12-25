#!/usr/bin/env python3
"""Freeze S1P's three natural-stance seeds and two training recipes."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
S1N_DEFAULT = Path("/root/autodl-tmp/robotics/runs/s1n_natural_stance_20260814_030730")
OFFICIAL_ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")
OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
SEED_IDS = {
    "P1": "S1N_D0p365_Z0p78",
    "P2": "S1N_D0p365_Z0p75",
    "P3": "S1N_D0p405_Z0p78",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--s1n-run", type=Path, default=S1N_DEFAULT)
    args = parser.parse_args()
    run_root = args.run_root.resolve(); run_root.mkdir(parents=True, exist_ok=True)
    s1n_run = args.s1n_run.resolve()
    if sha256(OFFICIAL_ONNX) != OFFICIAL_SHA:
        raise RuntimeError("S1P_OFFICIAL_ONNX_SHA_MISMATCH")
    payload = json.loads((s1n_run / "s1n_static_qualification.json").read_text())
    if payload.get("S1N_STATUS") != "NO_NATURAL_STANCE_TRUE_PALM_POSE":
        raise RuntimeError("S1P_EXPECTED_S1N_AUTHORITATIVE_STATUS_MISMATCH")
    rows = {row["candidate"]["candidate_id"]: row for row in payload["candidates"]}
    selected = []
    for label, candidate_id in SEED_IDS.items():
        row = rows[candidate_id]
        static = row["static"]
        if not row["settle"]["settle_pass"] or not static:
            raise RuntimeError(f"S1P_SEED_NOT_SETTLED:{candidate_id}")
        wrist = static["collision"]["per_group_box_clearance"]["wrist_forearm"]["signed_distance_m"]
        knee = static["collision"]["per_group_box_clearance"]["knee"]["signed_distance_m"]
        gaps = [static["support_gap_min_m"], static["support_gap_max_m"]]
        gap_mean = sum(gaps) / 2.0
        failures = []
        if static["palm_normal_max_error_deg"] > 15.0: failures.append("PALM_NORMAL_ERROR")
        if wrist < .020: failures.append("WRIST_FOREARM_CLEARANCE")
        if knee < .080: failures.append("KNEE_BODY_CLEARANCE")
        # The seed rule uses the bilateral mean normal gap.  The individual
        # left/right gaps are retained verbatim for later safety evaluation.
        if not (.020 <= gap_mean <= .080): failures.append("MEAN_PALM_NORMAL_GAP")
        if not static["joint_limits_pass"] or static["collision"]["self_collision"]: failures.append("JOINT_OR_SELF_COLLISION")
        if failures:
            raise RuntimeError(f"S1P_SEED_SAFETY_GATE_FAIL:{candidate_id}:{','.join(failures)}")
        selected.append({
            "label": label, "candidate_id": candidate_id, "family": row["candidate"]["stance_id"],
            "d_init_m": row["candidate"]["d_init_m"], "z_contact_m": row["candidate"]["z_contact_m"],
            "settled": row["settle"]["settled"], "q_full_29d": static["q_full_29d"],
            "q_lower_15d": static["q_lower_15d"], "q_upper_14d": static["q_upper_14d"],
            "palm_normal_max_error_deg": static["palm_normal_max_error_deg"],
            "palm_gap_min_m": gaps[0], "palm_gap_max_m": gaps[1], "palm_gap_mean_m": gap_mean,
            "wrist_forearm_clearance_m": wrist, "knee_body_clearance_m": knee,
            "joint_limits_pass": bool(static["joint_limits_pass"]), "self_collision": bool(static["collision"]["self_collision"]),
            "selection_rationale": {
                "P1": "close/high S1N rank-1 safe seed",
                "P2": "same close stance with higher elbow flexion at z=0.75 m",
                "P3": "far/safe stance at the best high-contact-height far candidate",
            }[label],
            "static_row": row,
        })

    # Use S1N's calibrated-PALMAR_FACE renderer.  It is a geometry view of
    # the real G1 links and exact settled foot locations, not a new IK solve.
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]
    import s1n_natural_stance_true_palm_qualification as s1n
    components = s1n.load_components()
    images = {}
    for seed in selected:
        render_root = run_root / "_seed_render" / seed["label"]
        rendered = s1n.render_static_images([seed["static_row"]], render_root, components)
        source = rendered[seed["candidate_id"]]
        images[seed["label"]] = {}
        for view, path in source.items():
            destination = run_root / f"{seed['label']}_{view}.png"
            shutil.copyfile(path, destination)
            images[seed["label"]][view] = str(destination.resolve())
        seed.pop("static_row")
        seed["images"] = images[seed["label"]]

    recipes = {
        "A": {
            "name": "CONSERVATIVE", "upper_actor_lr": 1.0e-5, "lower_actor_lr": 2.0e-7,
            "lower_to_upper_lr_ratio": 0.02, "lower_behavior_anchor_weight": 1.0,
            "description": "strong official lower behavior anchor",
        },
        "B": {
            "name": "WHOLE_BODY_FLEXIBLE", "upper_actor_lr": 1.0e-5, "lower_actor_lr": 1.0e-6,
            "lower_to_upper_lr_ratio": 0.10, "lower_behavior_anchor_weight": 0.5,
            "description": "half-strength lower anchor with controlled whole-body adaptation",
        },
    }
    common = {
        "box": {"dimensions_m": [1.4, .7, .8], "mass_kg": 5.0, "friction": .15, "dynamic": True, "collision": True, "attach": False, "ghost": False},
        "target_box_twist_B": [.3, 0.0, 0.0],
        "episode_schedule": {"0.0_to_0.5_s": [0.0, 0.0, 0.0], "0.5_to_1.5_s": "smoothstep vx 0.0 to 0.3", "after_1.5_s": [.3, 0.0, 0.0]},
        "ppo": {"critic_lr": 3.0e-4, "rollout_steps": 24, "epochs": 3, "minibatches": 8, "gamma": .99, "gae_lambda": .95, "clip": .2, "entropy_coef": .002},
        "architecture": "one Push-FALCON actor system emits native 29-D action; lower/upper are internal parameter blocks only",
    }
    seed_payload = {
        "stage": "S1P_SEED_SELECTION", "status": "PASS", "authoritative_s1n_run": str(s1n_run),
        "official_onnx": str(OFFICIAL_ONNX), "official_onnx_sha256": OFFICIAL_SHA,
        "selection_space_frozen": {"d_init_m": [.365, .405], "heights_m": [.72, .75, .78], "no_new_search": True},
        "seed_safety_gate": {"palm_normal_max_deg": 15.0, "wrist_forearm_clearance_min_m": .020, "knee_body_clearance_min_m": .080, "mean_palm_normal_gap_range_m": [.020, .080]},
        "seeds": selected, "images": images,
    }
    write_json(run_root / "s1p_seed_selection.json", seed_payload)
    write_json(run_root / "s1p_policy_recipes.json", {"stage": "S1P_POLICY_RECIPES", "status": "FROZEN", "common": common, "recipes": recipes})
    plan = [{"run_id": f"{seed['label']}{recipe}", "seed": seed["label"], "recipe": recipe, "wall_seconds": 600, "initialization": "verified official recovered actor"} for seed in selected for recipe in recipes]
    write_json(run_root / "s1p_six_run_plan.json", {"status": "FROZEN", "num_envs": None, "runs": plan, "common": common})
    print("S1P_SEED_SELECTION=PASS")
    print("S1P_SEED_CONFIG=" + str((run_root / "s1p_seed_selection.json").resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
