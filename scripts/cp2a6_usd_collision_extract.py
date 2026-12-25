#!/usr/bin/env python3
"""Extract the current G1 PhysX USD collision shapes for offline checking.

This uses the USD PhysX layer referenced by the current G1 USD wrapper.  It
does not start Isaac Sim or create a simulation stage.  Mesh data is stored in
NPZ and shape/link metadata in JSON so the offline IK scanner can use the
actual asset collision geometry without importing USD in the IK environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


PHYSICS_LAYER = Path(
    "/root/autodl-tmp/robotics/falcon-g1-access-push/.cache/cp1_13r/g1_usd/"
    "configuration/g1_29dof_fakehand_physics.usd"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def matrix_array(matrix: object) -> np.ndarray:
    return np.asarray([[float(matrix[i][j]) for j in range(4)] for i in range(4)], dtype=np.float64)


def xform_matrix(prim: object, time_code: object) -> np.ndarray:
    from pxr import UsdGeom

    xformable = UsdGeom.Xformable(prim)
    if not xformable:
        return np.eye(4, dtype=np.float64)
    return matrix_array(xformable.ComputeLocalToWorldTransform(time_code))


def extract(output_dir: Path) -> dict[str, object]:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(PHYSICS_LAYER), load=Usd.Stage.LoadAll)
    if not stage:
        raise RuntimeError(f"USD_OPEN_FAILED:{PHYSICS_LAYER}")
    time_code = Usd.TimeCode.Default()
    shapes: list[dict[str, object]] = []
    arrays: dict[str, np.ndarray] = {}
    unsupported: list[str] = []

    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not path.startswith("/colliders/"):
            continue
        type_name = prim.GetTypeName()
        if type_name not in {"Mesh", "Sphere", "Cylinder"}:
            continue
        parts = path.split("/")
        if len(parts) < 4:
            unsupported.append(path)
            continue
        # Most shapes are /colliders/<link>/<link>/..., while the torso
        # asset also contains nested fixed links such as head_link and
        # pelvis_contour_link.  Use the deepest explicit *_link scope so its
        # shape is composed with the matching Pinocchio frame.
        base_link_name = parts[2]
        nested_link_name = parts[3] if len(parts) > 3 else ""
        if nested_link_name.endswith("_link"):
            link_name = nested_link_name
            link_path = f"/colliders/{base_link_name}/{nested_link_name}"
        else:
            link_name = base_link_name
            link_path = f"/colliders/{base_link_name}"
        link_prim = stage.GetPrimAtPath(link_path)
        link_world = xform_matrix(link_prim, time_code)
        shape_world = xform_matrix(prim, time_code)
        # USD stores the translation in the final row in this asset.  The
        # rotation block is the active link-local axis basis used by the
        # exported mesh, which is also the convention consumed below.
        local_world = np.linalg.inv(link_world) @ shape_world
        local_rotation = local_world[:3, :3]
        local_translation = local_world[3, :3]
        shape_id = f"shape_{len(shapes):04d}"
        item: dict[str, object] = {
            "shape_id": shape_id,
            "source_prim": path,
            "link_name": link_name,
            "type": type_name,
            "local_rotation": local_rotation.tolist(),
            "local_translation": local_translation.tolist(),
        }
        if type_name == "Mesh":
            mesh = UsdGeom.Mesh(prim)
            points = mesh.GetPointsAttr().Get(time_code)
            counts = mesh.GetFaceVertexCountsAttr().Get(time_code)
            indices = mesh.GetFaceVertexIndicesAttr().Get(time_code)
            if points is None or counts is None or indices is None:
                raise RuntimeError(f"USD_MESH_ATTRIBUTES_MISSING:{path}")
            counts = np.asarray(counts, dtype=np.int64)
            if not np.all(counts == 3):
                raise RuntimeError(f"USD_NON_TRIANGULATED_COLLISION_MESH:{path}")
            points_array = np.asarray([[float(point[0]), float(point[1]), float(point[2])] for point in points], dtype=np.float64)
            triangles = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
            points_key = f"{shape_id}_points"
            triangles_key = f"{shape_id}_triangles"
            arrays[points_key] = points_array
            arrays[triangles_key] = triangles
            item.update({
                "points_key": points_key,
                "triangles_key": triangles_key,
                "point_count": int(len(points_array)),
                "triangle_count": int(len(triangles)),
            })
        elif type_name == "Sphere":
            item["radius_m"] = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get(time_code))
        elif type_name == "Cylinder":
            cylinder = UsdGeom.Cylinder(prim)
            item["radius_m"] = float(cylinder.GetRadiusAttr().Get(time_code))
            item["height_m"] = float(cylinder.GetHeightAttr().Get(time_code))
        shapes.append(item)

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "usd_collision_geometry.npz", **arrays)
    metadata = {
        "source_usd_collision_layer": str(PHYSICS_LAYER),
        "source_usd_collision_layer_sha256": sha256(PHYSICS_LAYER),
        "shape_count": len(shapes),
        "mesh_count": sum(item["type"] == "Mesh" for item in shapes),
        "sphere_count": sum(item["type"] == "Sphere" for item in shapes),
        "cylinder_count": sum(item["type"] == "Cylinder" for item in shapes),
        "unsupported_under_colliders": unsupported,
        "shapes": shapes,
        "transform_convention": "local shape active rotation and translation in link frame; Pinocchio world transform composed as R_link @ R_local, p_link + R_link @ t_local",
    }
    (output_dir / "usd_collision_geometry.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    metadata = extract(args.output_dir.resolve())
    print(f"USD_COLLISION_EXTRACT_STATUS=PASS")
    print(f"USD_COLLISION_SHAPE_COUNT={metadata['shape_count']}")
    print(f"USD_COLLISION_MESH_COUNT={metadata['mesh_count']}")
    print(f"USD_COLLISION_SPHERE_COUNT={metadata['sphere_count']}")
    print(f"USD_COLLISION_CYLINDER_COUNT={metadata['cylinder_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
