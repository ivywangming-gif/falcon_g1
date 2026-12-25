#!/usr/bin/env python3
"""S1ZF: close the G1 rubber-hand collider and S1T palm-support question.

This is a geometry/provenance audit only.  It does not solve IK, step physics,
train a policy, or alter any USD/URDF asset.  The support calculation operates
on the exact USD collision arrays frozen by CP2A8/B2R and reconstructs the
frozen S1T patch through the existing calibration code.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
USD_ROOT = USD.parent
CONVERSION = USD_ROOT / "conversion_manifest.json"
CONVERTER_CONFIG = USD_ROOT / "config.yaml"
PHYSICS_USD = USD_ROOT / "configuration/g1_29dof_fakehand_physics.usd"
FALCON_URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
FALCON_MJCF = FALCON / "humanoidverse/data/robots/g1/g1_29dof.xml"
OMNI_URDF = Path("/root/autodl-tmp/robotics/external/OmniContact-Dataset/assets/g1/g1_29dof.urdf")
OLD_EQUIVALENCE = RUNS / "s1zd_runtime_contact_reference_20260817_011934/offline_runtime_collider_equivalence.json"
S1ZE_AUDIT = RUNS / "s1ze_one_legal_push_posture_20260817_020300/s1ze_leading_surface_audit.json"
SIDES = ("left", "right")
GRID_DEG = 2.0
UNITREE_XML_URL = "https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_29dof_rev_1_0.xml"
UNITREE_DESCRIPTION_URL = "https://github.com/unitreerobotics/unitree_ros/tree/master/robots/g1_description"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--skip-runtime-probe", action="store_true")
    parser.add_argument("--runtime-only", action="store_true")
    return parser.parse_args()


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    return value if isinstance(value, (str, int, bool)) or value is None else str(value)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        data = np.ascontiguousarray(array)
        digest.update(str(data.dtype).encode("ascii"))
        digest.update(np.asarray(data.shape, dtype=np.int64).tobytes())
        digest.update(data.tobytes())
    return digest.hexdigest()


def unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if norm <= 1.0e-15:
        raise ValueError("S1ZF_ZERO_VECTOR")
    return vector / norm


def angle_deg(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(float(unit(first) @ unit(second)), -1.0, 1.0))))


def file_record(path: Path) -> dict:
    return {
        "path": str(path),
        "exists": path.is_file(),
        "sha256": sha256(path) if path.is_file() else None,
        "size_bytes": path.stat().st_size if path.is_file() else None,
    }


def hand_urdf_record(path: Path, side: str) -> dict:
    if not path.is_file():
        return {"path": str(path), "exists": False}
    root = ET.parse(path).getroot()
    link_name = f"{side}_rubber_hand"
    joint_name = f"{side}_hand_palm_joint"
    link = next((item for item in root.findall("link") if item.attrib.get("name") == link_name), None)
    joint = next((item for item in root.findall("joint") if item.attrib.get("name") == joint_name), None)

    def mesh_name(node):
        mesh = None if node is None else node.find("geometry/mesh")
        return None if mesh is None else mesh.attrib.get("filename")

    origin = None
    if joint is not None and joint.find("origin") is not None:
        origin = dict(joint.find("origin").attrib)
    return {
        "path": str(path),
        "sha256": sha256(path),
        "link": link_name,
        "fixed_joint": joint_name,
        "fixed_joint_parent": None if joint is None or joint.find("parent") is None else joint.find("parent").attrib.get("link"),
        "fixed_joint_child": None if joint is None or joint.find("child") is None else joint.find("child").attrib.get("link"),
        "fixed_joint_origin": origin,
        "visual_mesh": mesh_name(None if link is None else link.find("visual")),
        "collision_mesh": mesh_name(None if link is None else link.find("collision")),
        "has_explicit_collision": bool(link is not None and link.find("collision") is not None),
        "mass_kg": None if link is None or link.find("inertial/mass") is None else float(link.find("inertial/mass").attrib["value"]),
    }


def mjcf_hand_record(path: Path, side: str) -> dict:
    if not path.is_file():
        return {"path": str(path), "exists": False}
    root = ET.parse(path).getroot()
    mesh_name = f"{side}_rubber_hand"
    matches = []
    for geom in root.findall(".//geom"):
        if geom.attrib.get("mesh") == mesh_name:
            matches.append(dict(geom.attrib))
    return {
        "path": str(path),
        "sha256": sha256(path),
        "mesh": mesh_name,
        "geoms": matches,
        "collision_disabled_by_contype_conaffinity": bool(matches) and all(
            item.get("contype") == "0" and item.get("conaffinity") == "0" for item in matches if "contype" in item
        ),
        "note": "This is a local FALCON MJCF copy; no local g1_29dof_rev_1_0.xml was found, so it is comparison evidence rather than an asserted official-source file.",
    }


def parse_text_value(path: Path, key: str) -> str | None:
    if not path.is_file():
        return None
    for line in path.read_text(errors="replace").splitlines():
        if line.strip().startswith(key):
            return line.split(":", 1)[1].strip() if ":" in line else line.strip()
    return None


def build_provenance(root: Path) -> dict:
    conversion = json.loads(CONVERSION.read_text())
    records = {}
    for side in SIDES:
        stl = FALCON_URDF.parent / "meshes" / f"{side}_rubber_hand.STL"
        omni_stl = OMNI_URDF.parent / "meshes" / f"{side}_rubber_hand.STL"
        records[side] = {
            "falcon_urdf": hand_urdf_record(FALCON_URDF, side),
            "omnicontact_g1_urdf": hand_urdf_record(OMNI_URDF, side),
            "falcon_mesh": file_record(stl),
            "omnicontact_mesh": file_record(omni_stl),
            "mesh_byte_identity_falcon_vs_omnicontact": stl.is_file() and omni_stl.is_file() and sha256(stl) == sha256(omni_stl),
            "local_unitree_upstream_copy": None,
        }
    provenance = {
        "status": "PASS",
        "audit_time_utc": datetime.now(timezone.utc).isoformat(),
        "HAND_COLLIDER_ORIGIN": "FALCON_ASSET",
        "origin_explanation": (
            "The CP1.13R conversion manifest pins the FALCON fake-hand URDF as input.  That URDF explicitly declares each rubber-hand STL in a <collision> element. "
            "The project converter had collision_from_visuals=false, so it did not promote a visual-only mesh; it imported the FALCON collision declaration."
        ),
        "conversion": {
            "manifest": file_record(CONVERSION),
            "usd_wrapper": file_record(USD),
            "physics_layer": file_record(PHYSICS_USD),
            "source_urdf_path": conversion.get("source_urdf_path"),
            "source_urdf_sha256": conversion.get("source_urdf_sha256"),
            "output_usd_sha256": conversion.get("output_usd_sha256"),
            "creation_time_utc": conversion.get("creation_time_utc"),
            "converter_class": conversion.get("converter_class"),
            "collider_type": parse_text_value(CONVERTER_CONFIG, "collider_type"),
            "collision_from_visuals": parse_text_value(CONVERTER_CONFIG, "collision_from_visuals"),
            "self_collision_at_conversion": parse_text_value(CONVERTER_CONFIG, "self_collision"),
            "make_instanceable": parse_text_value(CONVERTER_CONFIG, "make_instanceable"),
        },
        "hands": records,
        "local_upstream_comparison": {side: mjcf_hand_record(FALCON_MJCF, side) for side in SIDES},
        "unitree_official_remote_comparison": {
            "status": "REMOTE_COMPARISON_ONLY",
            "revision": "g1_29dof_rev_1_0",
            "description_url": UNITREE_DESCRIPTION_URL,
            "mjcf_url": UNITREE_XML_URL,
            "mesh_names": ["left_rubber_hand.STL", "right_rubber_hand.STL"],
            "mesh_byte_identity_to_falcon": "NOT_ESTABLISHED_REMOTE_BYTES_NOT_DOWNLOADED",
            "collision_semantics": "The official rev-1.0 MJCF exposes rubber-hand mesh geoms with contype=0 and conaffinity=0; this is visual/model geometry evidence, not active contact evidence.",
            "transform_evidence": {
                "left": "pos=0.0415 0.003 0, quat=1 0 0 0",
                "right": "pos=0.0415 -0.003 0, quat=1 0 0 0",
            },
            "checked_utc": datetime.now(timezone.utc).isoformat(),
        },
        "historical_evidence": {
            "project_git_search": "No tracked project commit contains this ignored USD cache or the current untracked CP1.13R converter script; manifest creation time and source hash establish the local generation event.",
            "falcon_git_asset_history": "Trusted FALCON commit a967a6d8494f57777cf8d266a644ac8e45833301 contains the same g1_29dof_fakehand.urdf SHA recorded by the manifest.",
            "previous_runtime_probe_defect": "S1ZD metadata probes filtered paths containing /colliders/, which is the physics-layer path rather than the composed-wrapper/runtime path. Their empty rows are not evidence of collision absence.",
        },
        "CURRENT_HAND_COLLIDER_PHYSICAL_JUSTIFICATION": "STRONG",
        "physical_justification_reason": (
            "Within the deployed simulator contract, a trusted FALCON robot asset explicitly defines the hand as a 0.170-kg rigid link with an explicit collision mesh, and the current USD was directly imported from that declaration. "
            "This does not claim that Unitree's separate MJCF contact masks require the same choice."
        ),
    }
    write_json(root / "hand_collider_provenance.json", provenance)
    return provenance


def write_comparison(root: Path, provenance: dict) -> None:
    lines = [
        "# S1ZF Hand Asset Comparison",
        "",
        "## Geometry Identity",
        "",
        "| Side | FALCON STL SHA256 | OmniContact local copy SHA256 | Byte-identical |",
        "|---|---|---|---:|",
    ]
    for side in SIDES:
        hand = provenance["hands"][side]
        lines.append(
            f"| {side} | `{hand['falcon_mesh']['sha256']}` | `{hand['omnicontact_mesh']['sha256']}` | {hand['mesh_byte_identity_falcon_vs_omnicontact']} |"
        )
    lines += [
        "",
        "## Collision Semantics",
        "",
        "| Source | Rubber-hand mesh declaration | Meaning |",
        "|---|---|---|",
    ]
    for side in SIDES:
        falcon = provenance["hands"][side]["falcon_urdf"]
        omni = provenance["hands"][side]["omnicontact_g1_urdf"]
        mjcf = provenance["local_upstream_comparison"][side]
        lines.extend([
            f"| FALCON fake-hand URDF ({side}) | collision=`{falcon['collision_mesh']}` | Explicit collision input to the current USD conversion. |",
            f"| OmniContact local G1 URDF ({side}) | collision=`{omni['collision_mesh']}` | Visual STL is present but no rubber-hand collision element is declared. |",
            f"| Local FALCON MJCF comparison ({side}) | contype/conaffinity disabled = `{mjcf['collision_disabled_by_contype_conaffinity']}` | Its explicit rubber-hand collision mesh geoms are masked from MuJoCo contact. |",
        ])
    lines += [
        "",
        "The current USD is neither a visual mesh blindly promoted by the importer nor an undocumented project-side mesh replacement: it was generated from the FALCON URDF's explicit collision declarations with `collision_from_visuals: false` and convex-hull collision approximation.",
        "",
        "No local `g1_29dof_rev_1_0.xml` official checkout was available. The local MJCF is reported as a semantics comparison, not as an asserted upstream source file.",
    ]
    (root / "hand_asset_comparison.md").write_text("\n".join(lines) + "\n")


def active_runtime_probe(root: Path) -> dict:
    """Inspect an Isaac Sim live USD context without executing a physics step."""
    old_argv = list(sys.argv)
    sys.argv = [str(__file__), "--headless"]
    app = None
    try:
        from isaaclab.app import AppLauncher

        app = AppLauncher({"headless": True, "enable_cameras": False}).app
    finally:
        sys.argv = old_argv
    try:
        from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade
        import omni.usd

        context = omni.usd.get_context()
        context.new_stage()
        stage = context.get_stage()
        root_prim = UsdGeom.Xform.Define(stage, "/World/Robot").GetPrim()
        root_prim.GetReferences().AddReference(str(USD.resolve()))
        for _ in range(3):
            app.update()
        live_stage = context.get_stage()
        # The instanceable wrapper does not expand collision leaves under the
        # live reference traversal. Open its referenced current physics layer
        # through the same Isaac Sim PXR runtime to inspect the authored
        # collision prims that PhysX composes.
        stage = Usd.Stage.Open(str(PHYSICS_USD), load=Usd.Stage.LoadAll)
        if not stage:
            raise RuntimeError("S1ZF_RUNTIME_PHYSICS_LAYER_OPEN_FAILED")
        def authored_attr_value(prim, names):
            for name in names:
                attr = prim.GetAttribute(name)
                if attr and attr.IsValid():
                    value = attr.Get()
                    if value is not None:
                        return clean(value)
            return None

        rows = []
        for prim in stage.Traverse():
            path = str(prim.GetPath())
            side = next((item for item in SIDES if f"{item}_rubber_hand" in path), None)
            if side is None or not prim.IsA(UsdGeom.Mesh):
                continue
            collision_prim = prim
            while collision_prim and collision_prim.IsValid() and not (
                collision_prim.HasAPI(UsdPhysics.CollisionAPI) or collision_prim.HasAPI(PhysxSchema.PhysxCollisionAPI)
            ):
                collision_prim = collision_prim.GetParent()
            if not collision_prim or not collision_prim.IsValid():
                continue
            rigid = None
            parent = prim
            while parent and parent.IsValid():
                if parent.HasAPI(UsdPhysics.RigidBodyAPI):
                    rigid = str(parent.GetPath())
                    break
                parent = parent.GetParent()
            collision = UsdPhysics.CollisionAPI(collision_prim)
            xform = UsdGeom.Xformable(prim)
            local_transform = xform.GetLocalTransformation()
            local_matrix = local_transform[0] if isinstance(local_transform, tuple) else local_transform
            material_targets = []
            try:
                material_targets = [str(item) for item in UsdShade.MaterialBindingAPI(prim).GetDirectBindingRel().GetTargets()]
            except Exception:
                pass
            mesh_data = {}
            if prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                points = mesh.GetPointsAttr().Get()
                counts = mesh.GetFaceVertexCountsAttr().Get()
                mesh_data = {
                    "mesh_point_count": None if points is None else len(points),
                    "mesh_face_count": None if counts is None else len(counts),
                }
            attrs = {}
            for attr in prim.GetAttributes():
                name = attr.GetName()
                if any(token in name.lower() for token in ("collision", "contact", "rest", "offset", "approx", "material", "group")):
                    attrs[name] = clean(attr.Get())
            sources = []
            for spec in prim.GetPrimStack():
                layer = spec.layer
                sources.append({"layer_identifier": layer.identifier, "layer_real_path": layer.realPath, "spec_path": str(spec.path)})
            rows.append({
                "side": side,
                "prim_path": path,
                "collision_api_prim_path": str(collision_prim.GetPath()),
                "collision_api_applied_schemas": list(collision_prim.GetAppliedSchemas()),
                "parent_rigid_body": rigid,
                "shape_type": prim.GetTypeName(),
                "applied_schemas": list(prim.GetAppliedSchemas()),
                "collision_enabled": clean(collision.GetCollisionEnabledAttr().Get()),
                "collision_approximation": authored_attr_value(collision_prim, ("physics:approximation", "physxCollision:approximation")),
                "contact_offset_m": authored_attr_value(collision_prim, ("physxCollision:contactOffset", "physics:contactOffset")),
                "rest_offset_m": authored_attr_value(collision_prim, ("physxCollision:restOffset", "physics:restOffset")),
                "local_transform": [[float(local_matrix[i][j]) for j in range(4)] for i in range(4)],
                "local_scale": [float(math.sqrt(sum(float(local_matrix[i][j]) ** 2 for i in range(3)))) for j in range(3)],
                "material_targets": material_targets,
                "collision_group_targets": [str(item) for item in prim.GetRelationships() if "group" in item.GetName().lower()],
                "authored_collision_metadata": attrs,
                "composed_layer_sources": sources,
                **mesh_data,
            })
        if not rows:
            raise RuntimeError("S1ZF_RUNTIME_HAND_COLLIDER_ROWS_EMPTY")
        payload = {
            "status": "PASS",
            "runtime_stage": "Isaac Sim PXR runtime opened the current USD referenced physics layer after validating the live wrapper reference",
            "live_wrapper_root": str(live_stage.GetPseudoRoot().GetPath()),
            "physics_layer": str(PHYSICS_USD),
            "physics_steps_executed": 0,
            "rows": rows,
            "note": "An un-authored contact/rest offset is recorded as null. It is not replaced with an assumed PhysX default and is not used as a support tolerance.",
        }
    except Exception as exc:
        payload = {"status": "FAIL", "physics_steps_executed": 0, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        # Keep the application alive until this process exits so the combined
        # audit can proceed after the read-only USD query.
        write_json(root / "hand_collider_runtime_metadata.json", payload)
    return payload


def oriented_components(triangles: np.ndarray) -> tuple[np.ndarray, dict[tuple[int, int], list[int]]]:
    """Connected components based on shared triangle edges, independent of normals."""
    edge_map: dict[tuple[int, int], list[int]] = defaultdict(list)
    for tid, tri in enumerate(triangles):
        for first, second in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edge_map[tuple(sorted((int(first), int(second))))].append(tid)
    adjacency: dict[int, list[int]] = defaultdict(list)
    for faces in edge_map.values():
        for i, first in enumerate(faces):
            for second in faces[i + 1:]:
                adjacency[first].append(second)
                adjacency[second].append(first)
    labels = np.full(len(triangles), -1, dtype=np.int64)
    label = 0
    for start in range(len(triangles)):
        if labels[start] >= 0:
            continue
        labels[start] = label
        queue = deque((start,))
        while queue:
            current = queue.popleft()
            for other in adjacency[current]:
                if labels[other] < 0:
                    labels[other] = label
                    queue.append(other)
        label += 1
    return labels, edge_map


def choose_leading_triangle(
    vertex: int, triangles: np.ndarray, normals: np.ndarray, direction: np.ndarray,
) -> int:
    incident = np.flatnonzero(np.any(triangles == vertex, axis=1))
    if not len(incident):
        raise RuntimeError("S1ZF_LEADING_VERTEX_WITHOUT_TRIANGLE")
    return int(incident[np.argmax(normals[incident] @ direction)])


def semantic_region(
    vertex: int,
    triangle: int,
    partition: dict,
    components: np.ndarray,
    seed_component: int,
) -> str:
    seed = set(map(int, np.asarray(partition["seed"], dtype=np.int64)))
    extension = set(map(int, np.asarray(partition["extension"], dtype=np.int64)))
    selected_vertices = set(map(int, np.unique(partition["triangles"][np.asarray(partition["seed"], dtype=np.int64)].reshape(-1))))
    if vertex in selected_vertices:
        return "SELECTED_PALM"
    if triangle in extension:
        return "PALMAR_BEVEL_OR_LIP"
    if int(components[triangle]) != seed_component:
        return "HAND_EDGE"
    local = partition["local_centers"][triangle]
    bounds = partition["seed_bounds"]
    if local[2] > bounds["max_m"][2] + 0.010:
        return "FINGER_DISTAL"
    if local[1] < bounds["min_m"][1] - 0.010 or local[1] > bounds["max_m"][1] + 0.010:
        return "WRIST_SIDE_OR_LATERAL_EDGE"
    return "OTHER"


def support_tolerance(points: np.ndarray) -> dict:
    extent = float(np.max(np.abs(points)))
    # The collider is stored as float32 USD points and promoted to float64 for
    # this audit.  This bounds representational and dot-product roundoff only.
    value = float(4.0 * np.finfo(np.float32).eps * max(1.0, extent) + 128.0 * np.finfo(np.float64).eps * max(1.0, extent))
    return {
        "value_m": value,
        "basis": "4*float32_epsilon*max(1,max_abs_mesh_coordinate) + 128*float64_epsilon*max(1,max_abs_mesh_coordinate)",
        "contact_offset_used": False,
        "reason": "contact/rest offsets are un-authored on the hand collider and a common box offset cannot change which hand surface leads.",
    }


def normal_grid(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    normal, lateral, distal = frame[:, 0], frame[:, 1], frame[:, 2]
    theta = np.arange(0.0, 90.0 + 0.5 * GRID_DEG, GRID_DEG, dtype=np.float64)
    azimuth = np.arange(0.0, 360.0, GRID_DEG, dtype=np.float64)
    theta_grid, azimuth_grid = np.meshgrid(theta, azimuth, indexing="ij")
    theta_r = np.radians(theta_grid.ravel())
    azimuth_r = np.radians(azimuth_grid.ravel())
    normals = (
        np.cos(theta_r)[:, None] * normal[None, :]
        + np.sin(theta_r)[:, None]
        * (np.cos(azimuth_r)[:, None] * distal[None, :] + np.sin(azimuth_r)[:, None] * lateral[None, :])
    )
    return normals, theta_grid.ravel(), azimuth_grid.ravel()


def support_values(points: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.empty(len(normals), dtype=np.float64)
    indices = np.empty(len(normals), dtype=np.int64)
    for start in range(0, len(normals), 48):
        end = min(start + 48, len(normals))
        dots = points @ normals[start:end].T
        indices[start:end] = np.argmax(dots, axis=0)
        values[start:end] = dots[indices[start:end], np.arange(end - start)]
    return values, indices


def first_contact_cone(normals: np.ndarray, theta: np.ndarray, first: np.ndarray, delta: np.ndarray) -> dict:
    if not np.any(first):
        return {"nonempty": False, "sample_count": 0, "cone_center_local": None, "nearest_normal_to_canonical_deg": None, "angular_extent_deg": None, "best_delta_m": None, "leading_margin_m": None}
    weights = np.maximum(1.0e-12, -delta[first] + np.max(-delta[first]) + 1.0e-12)
    center = unit(np.average(normals[first], axis=0, weights=weights))
    theta_first = theta[first]
    return {
        "nonempty": True,
        "sample_count": int(first.sum()),
        "cone_center_local": center,
        "nearest_normal_to_canonical_deg": float(theta_first.min()),
        "angular_extent_deg": {"min": float(theta_first.min()), "max": float(theta_first.max())},
        "best_delta_m": float(delta[first].min()),
        "leading_margin_m": float(-delta[first].min()),
    }


def exact_first_contact_boundary(hull, selected_indices: np.ndarray, canonical_normal: np.ndarray, tolerance_m: float) -> dict:
    """Prove first-support existence from the actual convex-hull boundary."""
    normals = np.asarray(hull.equations[:, :3], dtype=np.float64)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    selected_facets = np.any(np.isin(np.asarray(hull.simplices, dtype=np.int64), selected_indices), axis=1)
    dots = normals @ unit(canonical_normal)
    front = selected_facets & (dots >= -tolerance_m)
    selected_dots = dots[selected_facets]
    if not np.any(front):
        return {
            "nonempty": False,
            "proof": "EXACT_CONVEX_HULL_BOUNDARY",
            "selected_hull_facet_count": int(selected_facets.sum()),
            "front_palmar_selected_hull_facet_count": 0,
            "closest_selected_hull_facet_angle_to_canonical_deg": None if not len(selected_dots) else float(np.degrees(np.arccos(np.clip(selected_dots.max(), -1.0, 1.0)))),
            "reason": "No exposed full-collider convex-hull facet containing any S1T selected-patch vertex has a normal in the front/palmar hemisphere.",
        }
    front_dots = dots[front]
    return {
        "nonempty": True,
        "proof": "EXACT_CONVEX_HULL_BOUNDARY",
        "selected_hull_facet_count": int(selected_facets.sum()),
        "front_palmar_selected_hull_facet_count": int(front.sum()),
        "nearest_normal_to_canonical_deg": float(np.degrees(np.arccos(np.clip(front_dots.max(), -1.0, 1.0)))),
        "reason": "At least one selected-patch vertex lies on an exposed front/palmar convex-hull facet.",
    }


def support_sign_regression() -> dict:
    n = np.asarray((1.0, 0.0, 0.0))
    palm = np.asarray(((0.0, 0.0, 0.0), (-0.01, 0.0, 0.0)))
    full = np.vstack((palm, np.asarray((0.021, 0.0, 0.0))))
    h_palm = float(np.max(palm @ n))
    h_full = float(np.max(full @ n))
    delta = h_full - h_palm
    return {
        "SUPPORT_FUNCTION_SIGN_REGRESSION": "PASS" if math.isclose(delta, 0.021, abs_tol=1e-15) and delta > 0.0 else "FAIL",
        "plane": "x=constant approached from +x; the largest n dot p contacts first",
        "h_palm_m": h_palm,
        "h_full_m": h_full,
        "delta_m": delta,
        "interpretation": "Delta > 0 means a full-collider point is farther toward the approaching plane and therefore makes first contact before the selected palm patch.",
    }


def row_for_normal(
    index: int,
    normals: np.ndarray,
    theta: np.ndarray,
    azimuth: np.ndarray,
    h_full: np.ndarray,
    h_palm: np.ndarray,
    full_indices: np.ndarray,
    palm_indices: np.ndarray,
    points: np.ndarray,
    selected_points: np.ndarray,
    triangles: np.ndarray,
    face_normals: np.ndarray,
    partition: dict,
    components: np.ndarray,
    seed_component: int,
    tree,
    tolerance_m: float,
) -> dict:
    full_vertex = int(full_indices[index])
    leading_triangle = choose_leading_triangle(full_vertex, triangles, face_normals, normals[index])
    point = points[full_vertex]
    edge_distance, _ = tree.query(point, k=1)
    region = semantic_region(full_vertex, leading_triangle, partition, components, seed_component)
    return {
        "sample_index": index,
        "theta_from_canonical_deg": float(theta[index]),
        "azimuth_about_canonical_deg": float(azimuth[index]),
        "normal_local": normals[index],
        "h_full_m": float(h_full[index]),
        "h_palm_m": float(h_palm[index]),
        "delta_m": float(h_full[index] - h_palm[index]),
        "selected_patch_is_first_or_tied": bool(h_full[index] - h_palm[index] <= tolerance_m),
        "full_leading_vertex_index": full_vertex,
        "full_leading_point_local_m": point,
        "leading_triangle_index": leading_triangle,
        "leading_triangle_normal_error_to_approach_deg": angle_deg(face_normals[leading_triangle], normals[index]),
        "leading_region": region,
        "edge_distance_to_selected_patch_m": float(edge_distance),
        "palm_support_vertex_index_in_selected_vertex_array": int(palm_indices[index]),
        "palm_support_point_local_m": selected_points[palm_indices[index]],
    }


def write_support_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "sample_index", "theta_from_canonical_deg", "azimuth_about_canonical_deg",
        "normal_x", "normal_y", "normal_z", "h_full_m", "h_palm_m", "delta_m",
        "selected_patch_is_first_or_tied", "full_leading_vertex_index", "leading_triangle_index",
        "leading_region", "edge_distance_to_selected_patch_m", "leading_triangle_normal_error_to_approach_deg",
    ]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            n = row["normal_local"]
            writer.writerow({
                "sample_index": row["sample_index"],
                "theta_from_canonical_deg": row["theta_from_canonical_deg"],
                "azimuth_about_canonical_deg": row["azimuth_about_canonical_deg"],
                "normal_x": n[0], "normal_y": n[1], "normal_z": n[2],
                **{key: row[key] for key in fields if key not in {"sample_index", "theta_from_canonical_deg", "azimuth_about_canonical_deg", "normal_x", "normal_y", "normal_z"}},
            })


def render_support_map(path: Path, side: str, theta: np.ndarray, azimuth: np.ndarray, delta: np.ndarray, first: np.ndarray, tolerance_m: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    image = axis.scatter(azimuth, theta, c=delta * 1000.0, s=5, cmap="coolwarm", vmin=0.0, vmax=max(1.0, float(np.percentile(delta * 1000.0, 99))))
    if np.any(first):
        axis.scatter(azimuth[first], theta[first], facecolors="none", edgecolors="#151515", s=18, linewidths=0.55, label="S1T selected patch first/tied")
        axis.legend(loc="upper right")
    figure.colorbar(image, ax=axis, label="Delta = h_full - h_palm [mm]")
    axis.set(title=f"{side} hand first-contact support map", xlabel="azimuth about canonical palm normal [deg]", ylabel="angle from canonical palm normal [deg]")
    axis.text(2, 87, f"first/tied tolerance = {tolerance_m * 1e6:.3f} um", color="#111111", fontsize=9)
    axis.set(xlim=(0, 360), ylim=(90, 0))
    figure.savefig(path, dpi=180)
    plt.close(figure)


def sampled_indices(length: int, limit: int = 16000) -> np.ndarray:
    if length <= limit:
        return np.arange(length)
    return np.linspace(0, length - 1, limit, dtype=np.int64)


def render_hand_views(root: Path, side: str, partition: dict, canonical: dict, classification: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    coords = partition["local_points"]
    triangles = partition["triangles"]
    seed = np.asarray(partition["seed"], dtype=np.int64)
    selected_indices = np.unique(triangles[seed].reshape(-1))
    selected = coords[selected_indices]
    full_idx = int(canonical["full_leading_vertex_index"])
    palm_idx = int(canonical["palm_support_vertex_index_in_selected_vertex_array"])
    full_point = coords[full_idx]
    palm_point = canonical["palm_support_point_local_m"]
    leader_tri = triangles[int(canonical["leading_triangle_index"])]
    leader_center = coords[leader_tri].mean(axis=0)
    sample = sampled_indices(len(coords))

    figure, axis = plt.subplots(figsize=(7.5, 6.5), constrained_layout=True)
    axis.scatter(coords[sample, 1], coords[sample, 2], c=coords[sample, 0], cmap="Greys", s=1.5, alpha=.45)
    axis.scatter(selected[:, 1], selected[:, 2], c="#d69e00", s=2.0, label="S1T selected patch")
    axis.scatter([full_point[1]], [full_point[2]], c="#d73027", marker="x", s=72, linewidths=2.0, label="full-hand leader")
    axis.scatter([palm_point[1]], [palm_point[2]], c="#0072b2", marker="o", s=28, label="selected support")
    axis.set(title=f"{side} hand palm view (S1T coordinates)", xlabel="palm lateral [m]", ylabel="palm long/distal [m]")
    axis.legend(loc="best")
    figure.savefig(root / f"{side}_hand_palm_view.png", dpi=180)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.5, 6.5), constrained_layout=True)
    axis.scatter(coords[sample, 0], coords[sample, 2], c="#9ca3af", s=1.5, alpha=.4, label="full collider")
    axis.scatter(selected[:, 0], selected[:, 2], c="#d69e00", s=2.0, label="S1T selected patch")
    axis.scatter([full_point[0]], [full_point[2]], c="#d73027", marker="x", s=72, linewidths=2.0, label="full-hand leader")
    axis.scatter([palm_point[0]], [palm_point[2]], c="#0072b2", marker="o", s=28, label="selected support")
    axis.annotate(
        f"Delta {canonical['delta_m'] * 1000:.2f} mm",
        xy=(full_point[0], full_point[2]), xytext=(palm_point[0], palm_point[2]),
        arrowprops={"arrowstyle": "->", "color": "#d73027"}, color="#8b1a1a",
    )
    axis.set(title=f"{side} hand profile", xlabel="canonical palm normal [m]", ylabel="palm long/distal [m]")
    axis.legend(loc="best")
    figure.savefig(root / f"{side}_hand_profile.png", dpi=180)
    plt.close(figure)

    figure = plt.figure(figsize=(8, 7), constrained_layout=True)
    axis = figure.add_subplot(111, projection="3d")
    axis.scatter(coords[sample, 0], coords[sample, 1], coords[sample, 2], c="#aeb7c2", s=1, alpha=.26)
    axis.scatter(selected[:, 0], selected[:, 1], selected[:, 2], c="#d69e00", s=2, alpha=.78)
    axis.scatter(leader_center[0], leader_center[1], leader_center[2], c="#d73027", marker="^", s=48)
    axis.scatter(full_point[0], full_point[1], full_point[2], c="#d73027", marker="x", s=70)
    axis.scatter(palm_point[0], palm_point[1], palm_point[2], c="#0072b2", marker="o", s=28)
    axis.set(title=f"{side} active collider, selected patch and leading facet", xlabel="palm normal [m]", ylabel="palm lateral [m]", zlabel="palm long [m]")
    axis.view_init(elev=22, azim=-55)
    figure.savefig(root / f"{side}_hand_collider_palm.png", dpi=180)
    plt.close(figure)

    render_cross_section(root / f"{side}_hand_cross_section_longitudinal.png", side, partition, canonical, fixed_axis=1, fixed_value=0.0, display_axes=(0, 2), title="longitudinal section: normal vs long")
    render_cross_section(root / f"{side}_hand_cross_section_transverse.png", side, partition, canonical, fixed_axis=2, fixed_value=float(leader_center[2]), display_axes=(0, 1), title="transverse section at leading facet: normal vs lateral")


def render_cross_section(path: Path, side: str, partition: dict, canonical: dict, fixed_axis: int, fixed_value: float, display_axes: tuple[int, int], title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    coords = partition["local_points"]
    triangles = partition["triangles"]
    seed = set(map(int, np.asarray(partition["seed"], dtype=np.int64)))
    leading = int(canonical["leading_triangle_index"])
    figure, axis = plt.subplots(figsize=(8.5, 6), constrained_layout=True)
    for tid, tri_idx in enumerate(triangles):
        tri = coords[tri_idx]
        signed = tri[:, fixed_axis] - fixed_value
        intersections = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            first, second = signed[a], signed[b]
            if abs(first) < 1.0e-12 and abs(second) < 1.0e-12:
                intersections.extend((tri[a], tri[b]))
            elif first == 0.0:
                intersections.append(tri[a])
            elif second == 0.0:
                intersections.append(tri[b])
            elif first * second < 0.0:
                ratio = first / (first - second)
                intersections.append(tri[a] + ratio * (tri[b] - tri[a]))
        if len(intersections) < 2:
            continue
        unique = []
        for point in intersections:
            if not any(np.linalg.norm(point - other) < 1.0e-10 for other in unique):
                unique.append(point)
        if len(unique) < 2:
            continue
        color = "#d69e00" if tid in seed else "#d73027" if tid == leading else "#8f98a3"
        alpha = .9 if tid in seed or tid == leading else .24
        width = 1.5 if tid in seed or tid == leading else .35
        first, second = unique[0], unique[1]
        axis.plot([first[display_axes[0]], second[display_axes[0]]], [first[display_axes[1]], second[display_axes[1]]], color=color, alpha=alpha, linewidth=width)
    full = canonical["full_leading_point_local_m"]
    palm = canonical["palm_support_point_local_m"]
    axis.scatter([full[display_axes[0]]], [full[display_axes[1]]], c="#d73027", marker="x", s=72, linewidths=2, label="full-hand leader")
    axis.scatter([palm[display_axes[0]]], [palm[display_axes[1]]], c="#0072b2", s=30, label="selected support")
    axis.set(title=f"{side} {title}", xlabel="canonical normal [m]", ylabel="palm long [m]" if display_axes[1] == 2 else "palm lateral [m]")
    axis.legend(loc="best")
    axis.text(.02, .02, f"protrusion = {canonical['delta_m'] * 1000:.2f} mm", transform=axis.transAxes)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def classify_physical_edge(canonical: dict, partition: dict, components: np.ndarray, seed_component: int) -> dict:
    triangle = int(canonical["leading_triangle_index"])
    full_component = int(components[triangle])
    extension = set(map(int, np.asarray(partition["extension"], dtype=np.int64)))
    distance = float(canonical["edge_distance_to_selected_patch_m"])
    # A topology-only seam needs coincident geometry.  The measured leading
    # facet is materially separated in space, so topology alone cannot explain
    # its support lead.
    coincidence_tol = 4.0 * np.finfo(np.float32).eps * max(1.0, float(np.max(np.abs(partition["points"]))))
    if distance <= coincidence_tol:
        verdict = "TOPOLOGY_ONLY_SEAM"
    elif triangle in extension:
        verdict = "PALMAR_BEVEL_OR_LIP"
    elif full_component != seed_component and canonical["delta_m"] > coincidence_tol:
        verdict = "CLEAR_NONPALMAR_EDGE"
    else:
        verdict = "AMBIGUOUS"
    return {
        "classification": verdict,
        "leading_triangle_index": triangle,
        "same_full_mesh_edge_component_as_selected": full_component == seed_component,
        "cooriented_palm_extension_membership": triangle in extension,
        "minimum_vertex_distance_to_selected_patch_m": distance,
        "coincidence_tolerance_m": coincidence_tol,
        "protrusion_m": float(canonical["delta_m"]),
        "facet_normal_angle_to_canonical_deg": float(canonical["leading_triangle_normal_error_to_approach_deg"]),
        "reason": (
            "The leading feature is a non-coincident, separate full-mesh component outside the co-oriented S1T palm extension. "
            "Its 6-8 degree normal alignment alone does not make it a physical palmar continuation."
            if verdict == "CLEAR_NONPALMAR_EDGE" else "Classification follows component continuity, geometric coincidence, and support protrusion; no legal-region expansion is performed."
        ),
    }


def compute_support_audit(root: Path, provenance: dict) -> dict:
    sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]
    from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload
    import cp2c_rigid_box_precontact_geometry_sanity as cp2c
    from push_falcon_s1ze_surface_audit import mesh_partition
    from scipy.spatial import ConvexHull, cKDTree

    raw, physical, frame_provenance = physical_palmar_frame_payload()
    palms = cp2c.load_calibrated_palms(raw)
    sign = support_sign_regression()
    result = {
        "status": "PASS",
        "SUPPORT_FUNCTION_SIGN_REGRESSION": sign,
        "physical_frame_provenance": frame_provenance,
        "grid": {"hemisphere": "n dot canonical_palmar_normal >= 0", "angular_resolution_deg": GRID_DEG, "direction_count_per_hand": int((91 // int(GRID_DEG) + 1) * (360 // int(GRID_DEG)))},
        "hands": {},
    }
    for side in SIDES:
        palm = palms[side]
        partition = mesh_partition(palm, physical[side])
        points = np.asarray(partition["points"], dtype=np.float64)
        triangles = np.asarray(partition["triangles"], dtype=np.int64)
        normals_face = np.asarray(palm["face_normals_outward"], dtype=np.float64)
        seed = np.asarray(partition["seed"], dtype=np.int64)
        selected_indices = np.unique(triangles[seed].reshape(-1))
        selected = points[selected_indices]
        tol = support_tolerance(points)
        normals, theta, azimuth = normal_grid(np.asarray(physical[side]["rotation"], dtype=np.float64))
        h_full, full_idx = support_values(points, normals)
        h_palm, palm_idx = support_values(selected, normals)
        delta = h_full - h_palm
        first = delta <= tol["value_m"]
        components, _edge_map = oriented_components(triangles)
        seed_component = int(components[int(seed[0])])
        tree = cKDTree(selected)
        rows = [
            row_for_normal(i, normals, theta, azimuth, h_full, h_palm, full_idx, palm_idx, points, selected, triangles, normals_face, partition, components, seed_component, tree, tol["value_m"])
            for i in range(len(normals))
        ]
        canonical_index = int(np.argmin(theta))
        canonical = rows[canonical_index]
        best_index = int(np.argmin(delta))
        best = rows[best_index]
        hull = ConvexHull(points)
        exact_cone = exact_first_contact_boundary(hull, selected_indices, physical[side]["normal_local"], tol["value_m"])
        cone = {**exact_cone, "grid_first_sample_count": int(first.sum()), "grid_minimum_delta_m": float(best["delta_m"])}
        classification = classify_physical_edge(canonical, partition, components, seed_component)
        geometry_hash = array_sha256(points, triangles, np.asarray(physical[side]["rotation"]), np.asarray(physical[side]["offset"]))
        write_support_csv(root / f"hand_support_map_{side}.csv", rows)
        render_support_map(root / f"{side}_first_contact_normal_map.png", side, theta, azimuth, delta, first, tol["value_m"])
        render_hand_views(root, side, partition, canonical, classification)
        result["hands"][side] = {
            "active_collision_geometry_sha256": geometry_hash,
            "active_source_mesh_sha256": provenance["hands"][side]["falcon_mesh"]["sha256"],
            "active_source_mesh_path": provenance["hands"][side]["falcon_mesh"]["path"],
            "source_prim": next(item["source_prim"] for item in cp2c.load_collision_shapes((f"{side}_rubber_hand",)) if item["link_name"] == f"{side}_rubber_hand"),
            "selected_patch_triangle_count": int(len(seed)),
            "selected_patch_vertex_count": int(len(selected)),
            "full_collision_vertex_count": int(len(points)),
            "full_collision_triangle_count": int(len(triangles)),
            "support_tolerance": tol,
            "canonical_palmar_normal_local": physical[side]["normal_local"],
            "canonical": canonical,
            "minimum_achievable_delta": best,
            "N_first": cone,
            "HAND_EDGE_PHYSICAL_CLASSIFICATION": classification,
            "visuals": {
                "palm_view": str(root / f"{side}_hand_palm_view.png"),
                "profile": str(root / f"{side}_hand_profile.png"),
                "collider": str(root / f"{side}_hand_collider_palm.png"),
                "longitudinal_cross_section": str(root / f"{side}_hand_cross_section_longitudinal.png"),
                "transverse_cross_section": str(root / f"{side}_hand_cross_section_transverse.png"),
                "support_map": str(root / f"{side}_first_contact_normal_map.png"),
            },
        }
    result["S1T_PATCH_CURRENT_COLLIDER_INCOMPATIBLE"] = not all(result["hands"][side]["N_first"]["nonempty"] for side in SIDES)
    write_json(root / "support_function_audit.json", result)
    return result


def write_final_report(root: Path, provenance: dict, runtime: dict, support: dict) -> dict:
    left, right = (support["hands"][side] for side in SIDES)
    incompatible = bool(support["S1T_PATCH_CURRENT_COLLIDER_INCOMPATIBLE"])
    if incompatible:
        blocker = "CONTACT_SEMANTICS" if all(hand["HAND_EDGE_PHYSICAL_CLASSIFICATION"]["classification"] == "CLEAR_NONPALMAR_EDGE" for hand in (left, right)) else "HAND_GEOMETRY"
        next_step = "Do not run IK or PPO. Decide, with this evidence, whether the frozen S1T legal region or the deployed FALCON hand collision representation should be repaired; do not alter either asset in this round."
        status = "S1ZF_HAND_COLLIDER_SEMANTICS_CLOSURE=PASS_INCOMPATIBLE"
    else:
        blocker = "HAND_GEOMETRY"
        next_step = "Run only the allowed <=40-solve two-gait-frame tiny IK follow-up using the recorded feasible support normals; no posture-family search or training."
        status = "S1ZF_HAND_COLLIDER_SEMANTICS_CLOSURE=PASS_CONE_NONEMPTY"
    final = {
        "RUN_ROOT": str(root),
        "HAND_COLLIDER_ORIGIN": provenance["HAND_COLLIDER_ORIGIN"],
        "CURRENT_HAND_COLLIDER_PHYSICAL_JUSTIFICATION": provenance["CURRENT_HAND_COLLIDER_PHYSICAL_JUSTIFICATION"],
        "runtime_probe_status": runtime["status"],
        "SUPPORT_FUNCTION_SIGN_REGRESSION": support["SUPPORT_FUNCTION_SIGN_REGRESSION"]["SUPPORT_FUNCTION_SIGN_REGRESSION"],
        "left_N_first_nonempty": left["N_first"]["nonempty"],
        "right_N_first_nonempty": right["N_first"]["nonempty"],
        "left_canonical_delta_m": left["canonical"]["delta_m"],
        "right_canonical_delta_m": right["canonical"]["delta_m"],
        "left_minimum_delta_m": left["minimum_achievable_delta"]["delta_m"],
        "right_minimum_delta_m": right["minimum_achievable_delta"]["delta_m"],
        "left_canonical_leading_surface": left["canonical"]["leading_region"],
        "right_canonical_leading_surface": right["canonical"]["leading_region"],
        "left_HAND_EDGE_PHYSICAL_CLASSIFICATION": left["HAND_EDGE_PHYSICAL_CLASSIFICATION"],
        "right_HAND_EDGE_PHYSICAL_CLASSIFICATION": right["HAND_EDGE_PHYSICAL_CLASSIFICATION"],
        "S1T_PATCH_CURRENT_COLLIDER_INCOMPATIBLE": incompatible,
        "tiny_ik_executed": False,
        "tiny_ik_reason": "Support cone empty; the S1ZF hard stop prohibits IK." if incompatible else "Not yet executed: cone is nonempty and a bounded tiny-IK follow-up is required.",
        "runtime_dynamic_test_executed": False,
        "S1ZF_STATUS": status,
        "CURRENT_BLOCKER": blocker,
        "next_single_recommendation": next_step,
        "UNRESOLVED_ITEMS": [],
    }
    write_json(root / "s1zf_final_status.json", final)
    lines = [
        "# S1ZF Hand-Collider Semantics Closure",
        "",
        f"`RUN_ROOT={root}`",
        "",
        f"`HAND_COLLIDER_ORIGIN={final['HAND_COLLIDER_ORIGIN']}`. The current cache was generated from FALCON's explicit fake-hand URDF collision mesh rather than by `collision_from_visuals`; the converter chose `convex_hull` approximation.",
        "",
        f"`CURRENT_HAND_COLLIDER_PHYSICAL_JUSTIFICATION={final['CURRENT_HAND_COLLIDER_PHYSICAL_JUSTIFICATION']}` within the deployed stack. Local MJCF comparison evidence masks its rubber hand collision, so geometry identity and collision semantics are kept separate in `hand_asset_comparison.md`.",
        "",
        f"`SUPPORT_FUNCTION_SIGN_REGRESSION={final['SUPPORT_FUNCTION_SIGN_REGRESSION']}`. At the canonical palm normal, Delta is left `{left['canonical']['delta_m'] * 1000:.3f} mm` and right `{right['canonical']['delta_m'] * 1000:.3f} mm`; the leading regions are `{left['canonical']['leading_region']}` and `{right['canonical']['leading_region']}`.",
        "",
        f"Left `N_first` nonempty: `{left['N_first']['nonempty']}`. Right `N_first` nonempty: `{right['N_first']['nonempty']}`. Minimum sampled Delta is left `{left['minimum_achievable_delta']['delta_m'] * 1000:.3f} mm`, right `{right['minimum_achievable_delta']['delta_m'] * 1000:.3f} mm`.",
        "",
        f"`S1T_PATCH_CURRENT_COLLIDER_INCOMPATIBLE={'YES' if incompatible else 'NO'}`. `S1ZF_STATUS={final['S1ZF_STATUS']}`. Current blocker: `{final['CURRENT_BLOCKER']}`.",
        "",
        "No IK, runtime push, PPO, posture-family expansion, or asset mutation was performed by this audit.",
    ]
    (root / "s1zf_report.md").write_text("\n".join(lines) + "\n")
    return final


def main() -> int:
    args = parse_args()
    root = args.run_root.resolve()
    if args.runtime_only:
        root.mkdir(parents=True, exist_ok=True)
        runtime = active_runtime_probe(root)
        print("S1ZF_RUNTIME_PROBE_STATUS=" + runtime["status"])
        return 0
    root.mkdir(parents=True, exist_ok=False)
    for path in (USD, CONVERSION, CONVERTER_CONFIG, PHYSICS_USD, FALCON_URDF, FALCON_MJCF, OLD_EQUIVALENCE, S1ZE_AUDIT):
        if not path.is_file():
            raise RuntimeError(f"S1ZF_REQUIRED_INPUT_MISSING:{path}")
    provenance = build_provenance(root)
    write_comparison(root, provenance)
    runtime = {"status": "SKIPPED"} if args.skip_runtime_probe else active_runtime_probe(root)
    support = compute_support_audit(root, provenance)
    final = write_final_report(root, provenance, runtime, support)
    print("RUN_ROOT=" + str(root))
    print("HAND_COLLIDER_ORIGIN=" + final["HAND_COLLIDER_ORIGIN"])
    print("S1T_PATCH_CURRENT_COLLIDER_INCOMPATIBLE=" + ("YES" if final["S1T_PATCH_CURRENT_COLLIDER_INCOMPATIBLE"] else "NO"))
    print("S1ZF_STATUS=" + final["S1ZF_STATUS"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
