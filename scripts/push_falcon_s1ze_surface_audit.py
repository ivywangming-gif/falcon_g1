#!/usr/bin/env python3
"""S1ZE: classify the exact rubber-hand facets that lead the S1T patch.

No simulator and no optimizer are constructed here.  The script replays the
three S1ZD failed static states against the *same collision mesh arrays* that
produced their first-contact audit, partitions their triangles in the frozen
S1T palm frame, and emits visual geometry evidence before any classifier
repair is considered.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
S1ZD = RUNS / "s1zd_runtime_contact_reference_20260817_011934"
for entry in (REPO / "src", REPO / "scripts", FALCON):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    return parser.parse_args()


def clean(value):
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, (np.floating, float)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool): return int(value)
    return value if isinstance(value, (str, bool)) or value is None else str(value)


def dump(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n")


def unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    return vector / max(float(np.linalg.norm(vector)), 1.e-12)


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(float(unit(first) @ unit(second)), -1., 1.))))


def triangle_components(triangles: np.ndarray, eligible: np.ndarray, normals: np.ndarray) -> tuple[list[list[int]], dict[int, list[int]]]:
    """Components share a full edge and do not cross a >=35-degree ridge."""
    edge_map: dict[tuple[int, int], list[int]] = defaultdict(list)
    for tid in np.flatnonzero(eligible):
        tri = triangles[tid]
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edge_map[tuple(sorted((int(a), int(b))))].append(int(tid))
    adjacent: dict[int, list[int]] = defaultdict(list)
    for faces in edge_map.values():
        for i, first in enumerate(faces):
            for second in faces[i + 1:]:
                if angle_deg(normals[first], normals[second]) <= 35.0:
                    adjacent[first].append(second); adjacent[second].append(first)
    components, owner, unseen = [], {}, set(map(int, np.flatnonzero(eligible)))
    while unseen:
        start = min(unseen); queue, component = deque((start,)), []
        unseen.remove(start)
        while queue:
            face = queue.popleft(); component.append(face)
            for other in adjacent[face]:
                if other in unseen:
                    unseen.remove(other); queue.append(other)
        ci = len(components)
        for face in component: owner[face] = ci
        components.append(component)
    return components, adjacent


def mesh_partition(palm: dict, frame: dict) -> dict:
    points = np.asarray(palm["points"], dtype=np.float64)
    triangles = np.asarray(palm["triangles"], dtype=np.int64)
    normals = np.asarray(palm["face_normals_outward"], dtype=np.float64)
    R = np.asarray(frame["rotation"], dtype=np.float64)
    offset = np.asarray(frame["offset"], dtype=np.float64)
    local_points = (points - offset[None, :]) @ R
    local_centers = (points[triangles].mean(axis=1) - offset[None, :]) @ R
    normal_dot = normals @ R[:, 0]
    seed = np.asarray(palm["surface_triangle_indices"], dtype=np.int64)
    # An extension may traverse only co-oriented collision facets.  The 35deg
    # bound is deliberately stricter than the original 20deg normal check at
    # a face; it prevents crossing a genuine palm-side edge/ridge.
    aligned = normal_dot >= math.cos(math.radians(35.0))
    if not np.any(aligned[seed]):
        # Existing calibration has an explicit winding-tolerant fallback.
        aligned = normal_dot <= -math.cos(math.radians(35.0))
        polarity = "opposite_winding_fallback"
    else:
        polarity = "outward_normal"
    components, adjacent = triangle_components(triangles, aligned, normals)
    seed_components = sorted({owner for face, owner in {face: owner for owner, faces in enumerate(components) for face in faces}.items() if face in set(map(int, seed))})
    if not seed_components:
        raise RuntimeError("S1ZE_SELECTED_PATCH_HAS_NO_CONTINUOUS_NORMAL_COMPONENT")
    extension = sorted({face for ci in seed_components for face in components[ci]})
    return {"points": points, "triangles": triangles, "normals": normals, "frame": R, "offset": offset, "local_points": local_points, "local_centers": local_centers, "normal_dot": normal_dot, "seed": seed, "aligned": aligned, "components": components, "seed_components": seed_components, "extension": np.asarray(extension, dtype=np.int64), "polarity": polarity}


def leading_record(candidate: dict, side: str, partition: dict, context: dict) -> dict:
    import b2r_contact_geometry_closure as b2r
    from push_falcon_s1zc_preflight import matrix_to_wxyz
    q = np.concatenate((np.asarray(candidate["q_lower_15d_fixed_s1x_reset"], dtype=np.float64), np.asarray(candidate["q_upper_14d"], dtype=np.float64)))
    root = np.asarray(candidate["root_position_world_m"], dtype=np.float64)
    root_R = np.asarray(candidate["root_rotation_world"], dtype=np.float64)
    box = np.asarray(candidate["box_center_world_m"], dtype=np.float64)
    import pinocchio as pin
    model, data = context["model"], context["data"]
    pin.forwardKinematics(model, data, q); pin.updateFramePlacements(model, data)
    link = f"{side}_rubber_hand"
    world = b2r.transform_link_points(pin, model, data, q, root, root_R, link, partition["points"])
    rear_x = float(candidate["box_rear_plane_world_x"])
    face = (world[:, 1] >= -.35 - 1.e-8) & (world[:, 1] <= .35 + 1.e-8) & (world[:, 2] >= -1.e-8) & (world[:, 2] <= .80 + 1.e-8)
    if not np.any(face):
        raise RuntimeError(f"S1ZE_LEADING_POINT_NOT_ON_BOX_REAR_FACE:{candidate['candidate_label']}:{side}")
    eligible = np.flatnonzero(face)
    vid = int(eligible[np.argmax(world[eligible, 0])])
    incident = np.flatnonzero(np.any(partition["triangles"] == vid, axis=1))
    seed_set, extension_set = set(map(int, partition["seed"])), set(map(int, partition["extension"]))
    score = partition["normal_dot"].copy()
    if partition["polarity"] == "opposite_winding_fallback": score *= -1.
    facet = int(incident[np.argmax(score[incident])])
    normal = partition["normals"][facet]
    direct_angle = angle_deg(normal, partition["frame"][:, 0])
    effective_angle = min(direct_angle, 180.0-direct_angle)
    seed_faces = set(map(int, partition["seed"]))
    local = partition["local_points"][vid]
    seed_vertices = np.unique(partition["triangles"][partition["seed"]].reshape(-1))
    seed_bounds = {"min_m": partition["local_points"][seed_vertices].min(axis=0), "max_m": partition["local_points"][seed_vertices].max(axis=0)}
    connected = facet in extension_set
    if facet in seed_set:
        region = "SAME_PALMAR_SUPPORT_SURFACE"
        detail = "already_in_existing_selected_S1T_patch"
    elif connected and effective_angle <= 35.0:
        region = "SAME_PALMAR_SUPPORT_SURFACE"
        detail = "mesh_connected_to_seed_without_crossing_a_35deg_ridge"
    elif direct_angle >= 145.0:
        region = "HAND_BACK"; detail = "facet outward normal opposes canonical palmar normal"
    elif local[2] > seed_bounds["max_m"][2] + .008:
        region = "FINGER_DISTAL"; detail = "leading facet is distal to calibrated palm support bounds"
    else:
        region = "HAND_EDGE"; detail = "leading facet is outside the connected co-oriented palmar component"
    return {"candidate": candidate["candidate_label"], "candidate_id": candidate["candidate_id"], "side": side, "link": link, "collision_shape": next(x["shape_id"] for x in context["shapes"] if x["link_name"] == link), "source_prim": next(x["source_prim"] for x in context["shapes"] if x["link_name"] == link), "leading_vertex_index": vid, "leading_world_m": world[vid], "leading_link_local_m": partition["points"][vid], "leading_s1t_palm_frame_m": local, "leading_triangle_index": facet, "leading_triangle_vertex_indices": partition["triangles"][facet], "leading_triangle_center_s1t_palm_frame_m": partition["local_centers"][facet], "leading_facet_outward_normal_link": normal, "canonical_palmar_outward_normal_link": partition["frame"][:, 0], "facet_normal_angle_to_canonical_deg": direct_angle, "facet_normal_angle_mod_winding_deg": effective_angle, "normal_winding_polarity": partition["polarity"], "mesh_connected_to_seed_component": connected, "crosses_sharp_ridge": not connected, "existing_selected_patch": facet in seed_set, "proposed_region_membership": facet in extension_set, "classification": region, "classification_reason": detail, "seed_patch_local_bounds": seed_bounds, "rear_plane_world_x": rear_x, "leading_gap_to_rear_mm": 1000. * (rear_x - world[vid, 0]), "selected_patch_gap_to_rear_mm": 1000. * candidate["selected_palmar_front_gap_m"][side], "full_hand_ahead_of_selected_mm": 1000. * candidate["first_contact"][side]["full_hand_ahead_of_selected_m"], "hand_position_world": root + root_R @ data.oMf[model.getFrameId(link)].translation, "hand_rotation_world": root_R @ data.oMf[model.getFrameId(link)].rotation, "box_center_world": box}


def render_surface(root: Path, label: str, side: str, record: dict, partition: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    points = partition["local_points"]; tri = partition["triangles"]
    centers = partition["local_centers"]
    colors = np.full(len(centers), "#6c757d", dtype=object)
    colors[partition["extension"]] = "#2a9d8f"
    colors[partition["seed"]] = "#ffbe0b"
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, dims, names in ((axes[0], (1, 2), ("lateral", "distal")), (axes[1], (0, 2), ("palmar normal", "distal"))):
        axis.scatter(centers[:, dims[0]], centers[:, dims[1]], c=colors, s=7, alpha=.75, linewidths=0)
        lead = record["leading_s1t_palm_frame_m"]
        axis.scatter([lead[dims[0]]], [lead[dims[1]]], c="#e63946", s=90, marker="X", label="actual full-hand leading vertex")
        axis.set(xlabel=f"S1T {names[0]} [m]", ylabel=f"S1T {names[1]} [m]", title=f"{label} {side}: gold=selected patch, green=connected palmar support")
        axis.grid(alpha=.25); axis.legend(loc="best", fontsize=8); axis.set_aspect("equal", adjustable="box")
    figure.suptitle(f"{record['classification']} | full-hand lead {record['full_hand_ahead_of_selected_mm']:.1f} mm | ridge crossed={record['crosses_sharp_ridge']}")
    figure.savefig(root / f"{label}_{side}_surface_label.png", dpi=180)
    plt.close(figure)


def render_world(root: Path, label: str, records: dict[str, dict], partitions: dict[str, dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure = plt.figure(figsize=(12, 5.5), constrained_layout=True)
    axes = [figure.add_subplot(1, 2, i + 1, projection="3d") for i in range(2)]
    for ax, elev, azim, title in ((axes[0], 16, -65, "front-oblique"), (axes[1], 12, 7, "side")):
        for side, record in records.items():
            p = partitions[side]
            R, pos = record["hand_rotation_world"], record["hand_position_world"]
            world = p["points"] @ R.T + pos
            seed = np.unique(p["triangles"][p["seed"]].reshape(-1)); ext = np.unique(p["triangles"][p["extension"]].reshape(-1))
            ax.scatter(world[ext,0], world[ext,1], world[ext,2], s=1, c="#2a9d8f", alpha=.16)
            ax.scatter(world[seed,0], world[seed,1], world[seed,2], s=2, c="#ffbe0b", alpha=.55)
            lead = record["leading_world_m"]; ax.scatter([lead[0]],[lead[1]],[lead[2]],s=70,c="#e63946",marker="X")
        rear = next(iter(records.values()))["rear_plane_world_x"]
        y = np.asarray((-.35,.35)); z=np.asarray((0.,.8)); yy,zz=np.meshgrid(y,z); ax.plot_surface(np.full_like(yy,rear),yy,zz,color="#8ac926",alpha=.15)
        ax.set(title=f"{label} {title}", xlabel="world x", ylabel="world y", zlabel="world z", xlim=(rear-.75,rear+.08), ylim=(-.55,.55), zlim=(0.,1.25)); ax.view_init(elev=elev,azim=azim)
    figure.suptitle("gold=existing S1T selected patch; green=connected proposed support; red X=actual leading vertex; green plane=box rear")
    figure.savefig(root / f"{label}_front_surface_label.png", dpi=180); figure.savefig(root / f"{label}_side_surface_label.png", dpi=180)
    plt.close(figure)


def main() -> int:
    args = parse_args(); root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=False)
    import b2r_contact_geometry_closure as b2r
    context = b2r.load_sources()
    candidates = json.loads((S1ZD / "s1zd_local_candidates.json").read_text())["top3"]
    raw, physical, provenance = __import__("falcon_g1.physical_palmar_frame", fromlist=["physical_palmar_frame_payload"]).physical_palmar_frame_payload()
    partitions = {side: mesh_partition(context["palms"][side], physical[side]) for side in ("left", "right")}
    records: list[dict] = []
    per_label: dict[str, dict[str, dict]] = {}
    for candidate in candidates:
        label = candidate["candidate_label"]; per_label[label] = {}
        for side in ("left", "right"):
            item = leading_record(candidate, side, partitions[side], context)
            records.append(item); per_label[label][side] = item
            render_surface(root, label, side, item, partitions[side])
        render_world(root, label, per_label[label], partitions)
    classifications = [item["classification"] for item in records]
    all_same = all(value == "SAME_PALMAR_SUPPORT_SURFACE" for value in classifications)
    repair = "APPLIED" if all_same else "NOT_APPLICABLE"
    region = {side: {"existing_selected_triangle_count": int(len(partitions[side]["seed"])), "proposed_palmar_support_triangle_indices": partitions[side]["extension"], "proposed_triangle_count": int(len(partitions[side]["extension"])), "selection": "connected to existing S1T selected patch by shared edges; no >35deg normal discontinuity; co-oriented with canonical physical palmar normal", "excluded": ["all non-connected hand facets", "hand edge/ridge", "dorsal/back", "finger/distal component", "wrist", "forearm"]} for side in ("left", "right")}
    payload = {"status": "PASS", "PALMAR_REGION_REPAIR": repair, "physical_frame_provenance": provenance, "contract": {"frame_axes_and_origin_changed": False, "collision_mesh_source": "same B2R/S1ZD current physics payload collision arrays", "repair_allowed_only_if_all_six_leading_facets_same_continuous_palmar_surface": all_same, "ridge_discontinuity_deg": 35.0}, "LEADING_REGION_CLASSIFICATION": records, "PALMAR_SUPPORT_REGION": region if repair == "APPLIED" else None, "surface_evidence": {label: {"front": str(root / f"{label}_front_surface_label.png"), "side": str(root / f"{label}_side_surface_label.png"), "left": str(root / f"{label}_left_surface_label.png"), "right": str(root / f"{label}_right_surface_label.png")} for label in per_label}}
    dump(root / "s1ze_leading_surface_audit.json", payload)
    dump(root / "palmar_support_region_proposal.json", {"PALMAR_REGION_REPAIR": repair, "physical_frame_provenance": provenance, "regions": region if repair == "APPLIED" else None, "regression": "All six S1ZD leading facets must remain in the proposed connected region and every non-region leading facet remains illegal."})
    print("RUN_ROOT=" + str(root)); print("PALMAR_REGION_REPAIR=" + repair)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
