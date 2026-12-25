#!/usr/bin/env python3
"""S1Q Phases 1--4: construct six ergonomic, no-contact seed references.

Only S1N's already-settled, official-FALCON lower-body families are used.
The solve is upper-only and deliberately targets a 30--60 mm outside-rear-face
gap and a real geometric elbow bend; it never solves lower IK or acquires
contact.  Images are geometry audit views, not a new learned controller.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
S1N_ROOT = RUNS / "s1n_natural_stance_20260814_030730"
S1N_STATIC = S1N_ROOT / "s1n_static_qualification.json"
BOX_HALF = np.asarray((0.70, 0.35, 0.40), dtype=np.float64)
FAMILIES = (0.365, 0.405)
HEIGHTS = (0.68, 0.72, 0.75)
TARGET_GAP_BY_FAMILY = {0.365: 0.045, 0.405: 0.050}
ELBOW_TARGET_DEG = 110.0

for path in (REPO / "src", REPO / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    return parser.parse_args()


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, int, bool)) or value is None or isinstance(value, str):
        return value
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    cosine = np.dot(first, second) / max(np.linalg.norm(first) * np.linalg.norm(second), 1.0e-12)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def elbow_angles(model, data, q_full: np.ndarray, root_pos: np.ndarray, root_R: np.ndarray) -> dict[str, float]:
    import pinocchio as pin

    pin.forwardKinematics(model, data, q_full)
    pin.updateFramePlacements(model, data)

    def position(name: str) -> np.ndarray:
        return root_pos + root_R @ data.oMf[model.getFrameId(name)].translation

    result = {}
    for side in ("left", "right"):
        shoulder = position(f"{side}_shoulder_pitch_link")
        elbow = position(f"{side}_elbow_link")
        wrist = position(f"{side}_wrist_yaw_link")
        result[side] = angle_deg(shoulder - elbow, wrist - elbow)
    return result


def link_positions(model, data, q_full: np.ndarray, root_pos: np.ndarray, root_R: np.ndarray) -> dict[str, np.ndarray]:
    import pinocchio as pin

    pin.forwardKinematics(model, data, q_full)
    pin.updateFramePlacements(model, data)
    names = (
        "left_shoulder_pitch_link", "right_shoulder_pitch_link", "left_elbow_link", "right_elbow_link",
        "left_wrist_yaw_link", "right_wrist_yaw_link", "left_knee_link", "right_knee_link",
        "pelvis", "torso_link",
    )
    return {
        name: root_pos + root_R @ data.oMf[model.getFrameId(name)].translation
        for name in names if model.existFrame(name)
    }


def clearance(collision: dict, predicate) -> float:
    values = [float(item["signed_distance_m"]) for name, item in collision["per_link_box_clearance"].items() if predicate(name)]
    return min(values) if values else float("inf")


def solve_upper(s1m, model, q_lower: np.ndarray, q_start: np.ndarray, q_prior: np.ndarray,
                root_pos: np.ndarray, root_R: np.ndarray, box_center: np.ndarray, z_ref: float,
                gap: float, palms: dict, support_local: dict, upper_names: tuple[str, ...],
                policy_q_indices: tuple[int, ...]) -> tuple[np.ndarray, dict]:
    """Least-squares upper solve with a direct 110 degree geometric elbow term."""
    from scipy.optimize import least_squares
    import pinocchio as pin

    upper_indices = [model.joints[model.getJointId(name)].idx_q for name in upper_names]
    lower_limits = np.asarray([model.lowerPositionLimit[index] for index in upper_indices])
    upper_limits = np.asarray([model.upperPositionLimit[index] for index in upper_indices])
    # In the real G1 kinematic convention these two positive elbow joints
    # approach a straight arm near ~1.34 rad.  A 0.55-rad cap keeps the
    # geometric interior angle within the 85--125 degree ergonomic band.
    upper_limits[[3, 10]] = np.minimum(upper_limits[[3, 10]], 0.55)
    targets = {
        "left": box_center + np.asarray([-BOX_HALF[0] - gap, +0.18, 0.0]),
        "right": box_center + np.asarray([-BOX_HALF[0] - gap, -0.18, 0.0]),
    }
    # ``z_ref`` is an absolute world height; box centre is already at 0.40 m.
    targets["left"][2] = z_ref
    targets["right"][2] = z_ref

    def state(q_upper: np.ndarray):
        q_full = s1m.compose_model_q(model, policy_q_indices, q_lower, q_upper)
        pin.forwardKinematics(model, data, q_full)
        pin.updateFramePlacements(model, data)
        result = {}
        for side in ("left", "right"):
            hand = data.oMf[model.getFrameId(f"{side}_rubber_hand")]
            hand_R = root_R @ hand.rotation
            support = root_pos + root_R @ (hand.translation + hand.rotation @ support_local[side])
            normal = hand_R @ np.asarray(palms[side]["frame_from_link"], dtype=np.float64)[:, 0]
            distal = hand_R @ np.asarray(palms[side]["frame_from_link"], dtype=np.float64)[:, 2]
            shoulder = root_pos + root_R @ data.oMf[model.getFrameId(f"{side}_shoulder_pitch_link")].translation
            elbow = root_pos + root_R @ data.oMf[model.getFrameId(f"{side}_elbow_link")].translation
            wrist = root_pos + root_R @ data.oMf[model.getFrameId(f"{side}_wrist_yaw_link")].translation
            result[side] = {"support": support, "normal": normal, "distal": distal, "elbow_deg": angle_deg(shoulder - elbow, wrist - elbow)}
        return result

    def residual(q_upper: np.ndarray) -> np.ndarray:
        values: list[float] = []
        states = state(q_upper)
        for side in ("left", "right"):
            item = states[side]
            values.extend((item["support"] - targets[side]) / 0.010)
            values.extend((item["normal"] - np.asarray([1.0, 0.0, 0.0])) / 0.10)
            values.extend((item["distal"] - np.asarray([0.0, 0.0, -1.0])) / 0.55)
            values.append((item["elbow_deg"] - ELBOW_TARGET_DEG) / 7.5)
        values.extend((q_upper - q_prior) / 1.0)
        return np.asarray(values, dtype=np.float64)

    data = model.createData()
    result = least_squares(
        residual, np.clip(q_start, lower_limits + 1.0e-6, upper_limits - 1.0e-6),
        bounds=(lower_limits, upper_limits), max_nfev=1200, ftol=1.0e-11, xtol=1.0e-11, gtol=1.0e-11,
    )
    solved = result.x
    final = state(solved)
    return solved, {
        "success": bool(result.success), "cost": float(result.cost), "nfev": int(result.nfev),
        "target_support_world_m": targets, "target_gap_m": gap, "target_height_m": z_ref,
        "target_elbow_angle_deg": ELBOW_TARGET_DEG,
        "final_elbow_angle_deg": {side: float(final[side]["elbow_deg"]) for side in final},
    }


def evaluate(s1m, s1l, components: dict, candidate: dict, q_upper: np.ndarray, solve_meta: dict) -> dict:
    model = components["model"]
    q_full = s1m.compose_model_q(model, components["policy_q_indices"], candidate["q_lower"], q_upper)
    fk = s1m.palm_state(
        model, model.createData(), q_full, candidate["root_pos"], candidate["root_R"],
        components["palms"], components["surface_vertices"], components["dorsal_vertices"],
        components["support_local"], candidate["box_center"],
    )
    collision = s1l.collision_audit(
        model, components["geom"], components["geom_data"], q_full, components["body_names"],
        candidate["root_pos"], candidate["root_R"], candidate["box_center"],
    )
    elbows = elbow_angles(model, model.createData(), q_full, candidate["root_pos"], candidate["root_R"])
    links = link_positions(model, model.createData(), q_full, candidate["root_pos"], candidate["root_R"])
    gaps = {side: float(fk[side]["support_gap_m"]) for side in ("left", "right")}
    normals = {side: float(fk[side]["palm_normal_error_deg"]) for side in ("left", "right")}
    wrist = clearance(collision, lambda name: "wrist" in name or "elbow" in name)
    knee = clearance(collision, lambda name: any(token in name for token in ("knee", "pelvis", "torso", "shoulder")))
    any_robot_penetration = min(float(item["signed_distance_m"]) for item in collision["per_link_box_clearance"].values()) < 0.0
    top_crossing = max(float(fk[side]["support_bounds_B_m"]["max"][2]) for side in ("left", "right")) > 0.385
    reasons = []
    if any_robot_penetration: reasons.append("INITIAL_ROBOT_BOX_PENETRATION")
    if collision["self_collision"]: reasons.append("SELF_COLLISION")
    if wrist < 0.020: reasons.append("WRIST_FOREARM_CLEARANCE_LT_20MM")
    if knee < 0.080: reasons.append("KNEE_BODY_CLEARANCE_LT_80MM")
    if max(normals.values()) > 15.0: reasons.append("PALM_NORMAL_OVER_15DEG")
    if min(gaps.values()) < 0.030 or max(gaps.values()) > 0.060: reasons.append("PALM_GAP_OUTSIDE_30_TO_60MM")
    if max(elbows.values()) > 150.0: reasons.append("ELBOW_STRAIGHT_OVER_150DEG")
    if top_crossing: reasons.append("HAND_NEAR_OR_ABOVE_BOX_TOP")
    if not np.all(np.isfinite(q_upper)): reasons.append("NONFINITE_UPPER_Q")
    return {
        "candidate_id": candidate["candidate_id"], "family_d_init_m": candidate["family_d_init_m"],
        "z_ref_m": candidate["z_ref_m"], "target_gap_m": candidate["target_gap_m"],
        "q_lower_15d": candidate["q_lower"], "q_upper_14d": q_upper, "q_full_29d": q_full,
        "root_position_w_m": candidate["root_pos"], "root_quaternion_wxyz": candidate["root_quaternion_wxyz"],
        "box_state_w": candidate["box_state"], "fk": fk, "collision": collision, "link_positions_w": links,
        "palm_normal_error_deg": normals, "palm_gap_m": gaps, "elbow_geometric_angle_deg": elbows,
        "wrist_forearm_clearance_m": wrist, "knee_body_clearance_m": knee,
        "top_crossing": top_crossing, "solve": solve_meta, "seed_safety_gate_pass": not reasons,
        "hard_gate_reasons": reasons,
    }


def rank_key(item: dict) -> tuple:
    return (
        not item["seed_safety_gate_pass"],
        max(abs(value - ELBOW_TARGET_DEG) for value in item["elbow_geometric_angle_deg"].values()),
        max(item["palm_normal_error_deg"].values()),
        -min(item["wrist_forearm_clearance_m"], item["knee_body_clearance_m"]),
        abs(np.mean(list(item["palm_gap_m"].values())) - 0.045),
    )


def render_candidate(item: dict, output: Path) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    output.mkdir(parents=True, exist_ok=True)
    box = np.asarray(item["box_state_w"][:3], dtype=np.float64)
    fk = item["fk"]
    links = item["link_positions_w"]
    projections = {
        "front": (lambda value: (value[1], value[2]), "box B y (m)", "box B z (m)"),
        "side": (lambda value: (value[0], value[2]), "box B x (m)", "box B z (m)"),
        "overview": (lambda value: (value[0], value[1]), "world x (m)", "world y (m)"),
    }
    result = {}
    for view, (project, xlabel, ylabel) in projections.items():
        figure, axis = plt.subplots(figsize=(10, 7), dpi=140)
        if view == "front":
            axis.add_patch(Rectangle((-.35, -.4), .70, .80, facecolor="#d9902f", alpha=.25, edgecolor="#8a4f00", linewidth=2))
        elif view == "side":
            axis.axvline(-.70, color="#8a4f00", linewidth=3, label="rear face")
            axis.axvspan(-.70, .70, color="#d9902f", alpha=.10, label="box")
        else:
            axis.add_patch(Rectangle((box[0] - .70, box[1] - .35), 1.40, .70, facecolor="#d9902f", alpha=.25, edgecolor="#8a4f00", linewidth=2))
        for side, color in (("left", "#d62728"), ("right", "#2ca02c")):
            state = fk[side]
            support = np.asarray(state["support_world_m"] if view == "overview" else state["support_B"], dtype=np.float64)
            normal = np.asarray(state["palm_normal_world"], dtype=np.float64)
            x, y = project(support)
            axis.scatter(x, y, s=55, color=color, label=f"{side} palmar support")
            if view == "side":
                axis.arrow(x, y, normal[0] * .12, normal[2] * .12, color=color, width=.003, head_width=.02)
                axis.arrow(x, y, .12, 0.0, color="#1555d6", width=.0025, head_width=.018, label="rear normal +X")
            for chain in ((f"{side}_shoulder_pitch_link", f"{side}_elbow_link"), (f"{side}_elbow_link", f"{side}_wrist_yaw_link")):
                start = np.asarray(links[chain[0]], dtype=np.float64)
                end = np.asarray(links[chain[1]], dtype=np.float64)
                if view != "overview": start, end = start - box, end - box
                sx, sy = project(start); ex, ey = project(end)
                axis.plot((sx, ex), (sy, ey), color=color, linewidth=2.5, alpha=.8)
        if view == "side":
            text = (
                f"gap L/R={item['palm_gap_m']['left']*1000:.1f}/{item['palm_gap_m']['right']*1000:.1f} mm\n"
                f"normal L/R={item['palm_normal_error_deg']['left']:.1f}/{item['palm_normal_error_deg']['right']:.1f} deg\n"
                f"height={item['z_ref_m']:.2f} m | elbow L/R={item['elbow_geometric_angle_deg']['left']:.1f}/{item['elbow_geometric_angle_deg']['right']:.1f} deg\n"
                f"wrist clearance={item['wrist_forearm_clearance_m']*1000:.1f} mm | knee clearance={item['knee_body_clearance_m']*1000:.1f} mm"
            )
            axis.text(.01, .99, text, transform=axis.transAxes, va="top", fontsize=8, bbox={"facecolor": "white", "alpha": .9, "edgecolor": "#555"})
        axis.set_xlabel(xlabel); axis.set_ylabel(ylabel); axis.set_aspect("equal", adjustable="box"); axis.grid(alpha=.25)
        axis.set_title(f"{item['candidate_id']} | gate={'PASS' if item['seed_safety_gate_pass'] else 'FAIL'} | {','.join(item['hard_gate_reasons']) or 'natural palmar near-box'}")
        handles, labels = axis.get_legend_handles_labels(); unique = dict(zip(labels, handles)); axis.legend(unique.values(), unique.keys(), fontsize=7, loc="lower right")
        path = output / f"{view}.png"; figure.savefig(path, bbox_inches="tight"); plt.close(figure)
        result[view] = str(path.resolve())
    return result


def make_montage(items: list[dict], output: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    tile_w, tile_h = 640, 410
    canvas = Image.new("RGB", (tile_w * 2, tile_h * 3), "#10151d")
    draw = ImageDraw.Draw(canvas); font = ImageFont.load_default()
    for index, item in enumerate(items):
        row, col = divmod(index, 2); x0, y0 = col * tile_w, row * tile_h
        image = Image.open(item["images"]["side"]).convert("RGB")
        image.thumbnail((tile_w - 10, tile_h - 40))
        canvas.paste(image, (x0 + 5, y0 + 35))
        draw.text((x0 + 8, y0 + 8), f"{item['candidate_id']} | {'PASS' if item['seed_safety_gate_pass'] else 'FAIL'} | elbow {max(item['elbow_geometric_angle_deg'].values()):.1f} deg", fill="#f0f4f8", font=font)
        draw.text((x0 + 8, y0 + 21), f"normal {max(item['palm_normal_error_deg'].values()):.1f} deg | gap {np.mean(list(item['palm_gap_m'].values()))*1000:.1f} mm", fill="#d1d9e6", font=font)
    canvas.save(output)


def main() -> int:
    args = parse_args(); root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    import s1l_true_palmar_posture_qualification as s1l
    import s1m_command_space_wholebody_qualification as s1m
    import s1n_natural_stance_true_palm_qualification as s1n

    raw = json.loads(S1N_STATIC.read_text())["candidates"]
    components = s1n.load_components()
    upper_names = components["upper_names"]
    all_items: list[dict] = []
    for family in FAMILIES:
        family_rows = [row for row in raw if float(row["candidate"]["d_init_m"]) == family]
        if not family_rows:
            raise RuntimeError(f"S1Q_FAMILY_MISSING:{family}")
        stance = family_rows[0]["stance"]
        root_pos = np.asarray(stance["root_position_w_m"], dtype=np.float64)
        root_quat = np.asarray(stance["root_quaternion_wxyz"], dtype=np.float64)
        root_R = s1n.rotation_wxyz(root_quat)
        box_state = np.asarray(stance["box_state_w"], dtype=np.float64)
        q_lower = np.asarray(stance["q_lower_15d"], dtype=np.float64)
        static_by_z = {float(row["candidate"]["z_contact_m"]): row["static"] for row in family_rows}
        for z_ref in HEIGHTS:
            source_z = min(static_by_z, key=lambda value: abs(value - z_ref))
            prior = np.asarray(static_by_z[source_z]["q_upper_14d"], dtype=np.float64)
            bent_start = prior.copy(); bent_start[[3, 10]] -= 0.95
            candidate = {
                "candidate_id": f"S1Q_D{family:.3f}_Z{z_ref:.2f}".replace(".", "p"),
                "family_d_init_m": family, "z_ref_m": z_ref, "target_gap_m": TARGET_GAP_BY_FAMILY[family],
                "q_lower": q_lower, "root_pos": root_pos, "root_quaternion_wxyz": root_quat, "root_R": root_R,
                "box_state": box_state, "box_center": box_state[:3],
            }
            options = []
            for name, start in (("nearest_S1N_static", prior), ("elbow_bent_seed", bent_start)):
                q_upper, meta = solve_upper(
                    s1m, components["model"], q_lower, start, prior, root_pos, root_R, box_state[:3], z_ref,
                    TARGET_GAP_BY_FAMILY[family], components["palms"], components["support_local"], upper_names,
                    components["policy_q_indices"],
                )
                item = evaluate(s1m, s1l, components, candidate, q_upper, {"start": name, **meta})
                options.append(item)
            item = sorted(options, key=rank_key)[0]
            item["solve_options"] = [{"start": option["solve"]["start"], "gate": option["seed_safety_gate_pass"], "reasons": option["hard_gate_reasons"], "elbow": option["elbow_geometric_angle_deg"], "normal": option["palm_normal_error_deg"]} for option in options]
            item["images"] = render_candidate(item, root / "seed_images" / item["candidate_id"])
            all_items.append(item)
    ranked = sorted(all_items, key=rank_key)
    top3 = [item for item in ranked if item["seed_safety_gate_pass"]][:3]
    payload = {
        "stage": "S1Q_PHASE1_TO_4_ERGONOMIC_SEED_SELECTION", "status": "PASS" if top3 else "FAIL",
        "ppo_updates": 0, "lower_weights_modified": False, "physics_modified": False,
        "source": {"natural_settled_families": str(S1N_STATIC), "families_d_init_m": list(FAMILIES), "heights_m": list(HEIGHTS)},
        "engineering_gate": {"palm_normal_max_deg": 15.0, "palm_gap_m": [0.030, 0.060], "elbow_preferred_deg": [85.0, 125.0], "elbow_hard_reject_deg": 150.0, "wrist_forearm_clearance_min_m": .020, "knee_body_clearance_min_m": .080},
        "candidates": all_items, "ranked_candidate_ids": [item["candidate_id"] for item in ranked],
        "top3_candidate_ids": [item["candidate_id"] for item in top3],
        "selection_order": ["natural pushing appearance", "palm orientation", "elbow bend", "safety clearance", "palm gap"],
    }
    write_json(root / "s1q_seed_candidates.json", payload)
    make_montage(ranked, root / "S1Q_SEED_MONTAGE.png")
    print("S1Q_SEEDS=" + ("PASS" if top3 else "FAIL"), flush=True)
    print("S1Q_TOP3=" + ",".join(payload["top3_candidate_ids"]), flush=True)
    return 0 if top3 else 2


if __name__ == "__main__":
    raise SystemExit(main())
