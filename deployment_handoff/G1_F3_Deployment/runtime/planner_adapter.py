"""Small adapter from JSON experiment maps to the copied P1 planner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from planner.access_aware_planner import AccessAwarePlanner, BoxGeometry, BoxPose, Obstacle, PushPrimitive, RepositionCertificate


def load_map(path: str | Path) -> dict:
    payload = json.loads(Path(path).read_text())
    if payload.get("schema") != "STATIC_EXPERIMENT_MAP.v1": raise ValueError("unsupported static map schema")
    return payload


def make_p1_planner(map_payload: dict, *, dry_run: bool = False) -> AccessAwarePlanner:
    geometry = BoxGeometry(float(map_payload.get("box_dimensions_m", {}).get("length", 1.40)), float(map_payload.get("box_dimensions_m", {}).get("width", 0.70)), float(map_payload.get("box_dimensions_m", {}).get("height", 0.80)))
    obstacles = tuple(Obstacle(str(item["name"]), tuple(item["center_xy_m"]), tuple(item["size_xy_m"])) for item in [*map_payload.get("walls", []), *map_payload.get("obstacles", [])])
    templates = json.loads((Path(__file__).resolve().parents[1] / "config/interaction_templates.json").read_text())["templates"]
    normal_gap = {face: float(item["normal_gap_m"]) for face, item in templates.items()}; tangent_offset = {face: float(item["tangent_offset_m"]) for face, item in templates.items()}; relative_yaw = {face: float(item["relative_yaw_rad"]) for face, item in templates.items()}
    if not dry_run:
        def stance_validator(_box, _stance): return False
        def full_replay(_box, _stance, _path): return RepositionCertificate(False, source="MISSING_FULL_G1_REPLAY", reason="hardware/Isaac certificate not supplied")
    else:
        def stance_validator(_box, _stance): return True
        def full_replay(_box, _stance, _path): return RepositionCertificate(True, 0.0, 1.0, source="DRY_RUN_GEOMETRIC_ONLY")
    bounds = tuple(float(v) for v in map_payload["workspace_bounds_xy_m"])
    return AccessAwarePlanner(geometry, obstacles, robot_radius_m=0.30503462028254147, tracking_margin_m=0.08920371532440174, stance_validator=stance_validator, full_g1_replay=full_replay, normal_gap_by_face=normal_gap, tangent_offset_by_face=tangent_offset, relative_yaw_by_face=relative_yaw, template_source="measured_Z_Figure3_template", astar_resolution_m=0.05, astar_weight=1.25, astar_bounds=(bounds[0], bounds[1], bounds[2], bounds[3]))


def static_map_audit(path: str | Path) -> dict:
    payload = load_map(path); planner = make_p1_planner(payload, dry_run=True)
    primitives = [PushPrimitive(f"{face}_{length:g}", face, length, 0.0, samples=max(3, int(length / 0.05) + 1), direction_local={"rear": (1, 0), "front": (-1, 0), "right": (0, 1), "left": (0, -1)}[face]) for face in ("rear", "front", "right", "left") for length in (0.35, 0.70)]
    start = BoxPose(*payload["start_box_se2"]); goal = BoxPose(*payload["goal_box_se2"])
    plan, report = planner.search(start_box=start, start_face="rear", initial_template_mode="FIXED_INITIAL_TEMPLATE", primitives=primitives, goal_pose=goal, max_expansions=64, lazy_reposition_validation=True)
    return {"schema": "P1_STATIC_MAP_AUDIT.v1", "map_id": payload["map_id"], "planner": "P1", "spatial_primitive_lengths_m": [0.35, 0.70], "map_consumed": True, "search_report": report, "edge_count": len(plan)}

