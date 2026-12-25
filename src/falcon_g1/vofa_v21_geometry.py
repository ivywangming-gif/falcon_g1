"""Authoritative geometry and planner contract for the S2X V21B audit.

The V21A implementation had several copies of a two-dimensional, one-sided
distance calculation.  This module is deliberately small and simulator
independent: all train/eval/telemetry/overlay code can use the same functions,
while the frozen FALCON controller and robot asset remain untouched.

Coordinates
-----------
``point_box`` and all face quantities are expressed in the box frame unless a
box centre/quaternion is supplied to :func:`finite_face_metrics`.  Quaternions
are scalar-first ``[w, x, y, z]``.  The face normal points out of the box.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

try:  # Optional: the static contract remains usable without torch/Isaac.
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore


BOX_FULL_DIMS_M = np.asarray((1.40, 0.70, 0.80), dtype=np.float64)
BOX_HALF_EXTENTS_M = BOX_FULL_DIMS_M / 2.0
PLANNER_REFERENCE_BOX_XY_M = np.asarray((1.20, 0.60), dtype=np.float64)
RUNTIME_PHYSICS_BOX_XYZ_M = BOX_FULL_DIMS_M.copy()
GEOMETRY_DIFFERENCE_EXPLICIT = True
CAPSULE_RADIUS_M = 0.032
# An inset is part of the contract, rather than a hidden constant in reward
# code.  It is deliberately smaller than every physical half extent.
LEGAL_EDGE_MARGIN_M = 0.05
PENETRATION_TOLERANCE_M = 1.0e-4
PATCH_REWARD_SIGMA_M = 0.30
# Classification band used only when Isaac does not expose a reliable contact
# point.  It is deliberately explicit and separate from the sensor force
# threshold; the filtered force remains the sole source of *true* contact.
CONTACT_FACE_BAND_M = 0.01
# The nominal q_ref has a capsule support point roughly 0.31 m in front of
# the base at the rear-face reset.  A 0.30 m base-to-face placement therefore
# puts the actual composed gprim inside the PhysX contact envelope on the
# first step.  This explicit reset margin is part of the V21B reset contract;
# it does not alter the asset, controller, or task geometry.
RESET_BASE_FACE_STANDOFF_M = 0.42
EPS = 1.0e-12


@dataclass(frozen=True)
class FaceSpec:
    name: str
    center: tuple[float, float, float]
    outward_normal: tuple[float, float, float]
    tangent: tuple[float, float, float]
    vertical: tuple[float, float, float]
    tangent_half_extent_m: float
    vertical_half_extent_m: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _face_specs() -> dict[str, FaceSpec]:
    hx, hy, hz = map(float, BOX_HALF_EXTENTS_M)
    return {
        "rear": FaceSpec("rear", (-hx, 0.0, 0.0), (-1.0, 0.0, 0.0),
                         (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), hy, hz),
        "front": FaceSpec("front", (hx, 0.0, 0.0), (1.0, 0.0, 0.0),
                          (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), hy, hz),
        "right": FaceSpec("right", (0.0, -hy, 0.0), (0.0, -1.0, 0.0),
                          (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), hx, hz),
        "left": FaceSpec("left", (0.0, hy, 0.0), (0.0, 1.0, 0.0),
                         (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), hx, hz),
    }


FACES = _face_specs()
assert all(f.tangent_half_extent_m - LEGAL_EDGE_MARGIN_M > 0 for f in FACES.values())
assert all(f.vertical_half_extent_m - LEGAL_EDGE_MARGIN_M > 0 for f in FACES.values())


def _arr(value: Any, last: int | None = None) -> np.ndarray:
    a = np.asarray(value, dtype=np.float64)
    if last is not None and a.shape[-1] != last:
        raise ValueError(f"expected last dimension {last}, got {a.shape}")
    return a


def quat_normalize(q: Any) -> np.ndarray:
    q = _arr(q, 4)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(n < EPS):
        raise ValueError("zero quaternion")
    return q / n


def quat_to_matrix(q: Any) -> np.ndarray:
    """Return scalar-first quaternion rotation matrix, supporting batches."""
    q = quat_normalize(q)
    w, x, y, z = np.moveaxis(q, -1, 0)
    out = np.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ), axis=-1)
    return out.reshape(q.shape[:-1] + (3, 3))


def rotate(q: Any, v: Any) -> np.ndarray:
    r = quat_to_matrix(q)
    return np.einsum("...ij,...j->...i", r, _arr(v, 3))


def rotate_inverse(q: Any, v: Any) -> np.ndarray:
    r = quat_to_matrix(q)
    return np.einsum("...ji,...j->...i", r, _arr(v, 3))


def _unit(v: Any) -> np.ndarray:
    v = _arr(v, 3)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(n < EPS):
        raise ValueError("zero vector cannot be normalized")
    return v / n


def face_basis(face: str, box_quat: Any | None = None) -> dict[str, np.ndarray]:
    if face not in FACES:
        raise ValueError(f"unknown face {face}")
    f = FACES[face]
    vals = {k: np.asarray(getattr(f, k), dtype=np.float64)
            for k in ("center", "outward_normal", "tangent", "vertical")}
    if box_quat is not None:
        vals = {k: rotate(box_quat, v) if k != "center" else rotate(box_quat, v)
                for k, v in vals.items()}
    return vals


def finite_face_metrics(
    point_box: Any,
    face: str,
    *,
    legal_margin_m: float = LEGAL_EDGE_MARGIN_M,
    penetration_tolerance_m: float = PENETRATION_TOLERANCE_M,
    box_center_w: Any | None = None,
    box_quat_w: Any | None = None,
) -> dict[str, np.ndarray | float | str]:
    """Compute two-sided distance to physical and inset finite face rectangles.

    ``point_box`` can be a single ``(3,)`` point or an ``(...,3)`` batch.  If
    world box pose is supplied, points are transformed into box coordinates and
    returned closest points are transformed back to world coordinates as well.
    ``normal_gap`` is signed positive outwards; it is never ReLU'd.
    """
    if not (0.0 <= legal_margin_m < min(FACES[face].tangent_half_extent_m,
                                        FACES[face].vertical_half_extent_m)):
        raise ValueError("legal margin produces an empty patch")
    p_in = _arr(point_box, 3)
    scalar = p_in.ndim == 1
    p = p_in.reshape(-1, 3)
    # Convert world points to box-local coordinates if requested.
    if box_center_w is not None:
        if box_quat_w is None:
            raise ValueError("box_quat_w required with box_center_w")
        c_w = _arr(box_center_w, 3).reshape(-1, 3)
        q_w = _arr(box_quat_w, 4).reshape(-1, 4)
        if c_w.shape[0] not in (1, p.shape[0]) or q_w.shape[0] not in (1, p.shape[0]):
            raise ValueError("box pose batch does not match points")
        c_w = np.broadcast_to(c_w, (p.shape[0], 3))
        q_w = np.broadcast_to(q_w, (p.shape[0], 4))
        p_local = rotate_inverse(q_w, p - c_w)
    else:
        p_local = p
        c_w = q_w = None
    fs = FACES[face]
    c = np.asarray(fs.center, dtype=np.float64)
    n = np.asarray(fs.outward_normal, dtype=np.float64)
    t = np.asarray(fs.tangent, dtype=np.float64)
    z = np.asarray(fs.vertical, dtype=np.float64)
    rel = p_local - c
    normal_gap = rel @ n
    tangent_coordinate = rel @ t
    vertical_coordinate = rel @ z
    tangent_overflow = np.maximum(np.abs(tangent_coordinate) - fs.tangent_half_extent_m, 0.0)
    vertical_overflow = np.maximum(np.abs(vertical_coordinate) - fs.vertical_half_extent_m, 0.0)
    tu = np.clip(tangent_coordinate, -fs.tangent_half_extent_m, fs.tangent_half_extent_m)
    vz = np.clip(vertical_coordinate, -fs.vertical_half_extent_m, fs.vertical_half_extent_m)
    closest_local = c + tu[:, None] * t + vz[:, None] * z
    legal_t = fs.tangent_half_extent_m - float(legal_margin_m)
    legal_z = fs.vertical_half_extent_m - float(legal_margin_m)
    ltu = np.clip(tangent_coordinate, -legal_t, legal_t)
    lvz = np.clip(vertical_coordinate, -legal_z, legal_z)
    closest_legal_local = c + ltu[:, None] * t + lvz[:, None] * z
    physical_distance = np.linalg.norm(p_local - closest_local, axis=-1)
    legal_distance = np.linalg.norm(p_local - closest_legal_local, axis=-1)
    penetration = np.maximum(-normal_gap - float(penetration_tolerance_m), 0.0)
    if c_w is not None:
        closest_w = c_w + rotate(q_w, closest_local)
        closest_legal_w = c_w + rotate(q_w, closest_legal_local)
    else:
        closest_w = closest_local
        closest_legal_w = closest_legal_local
    result: dict[str, Any] = {
        "face": face,
        "point_box": p_local,
        "normal_gap": normal_gap,
        "dn": np.abs(normal_gap),
        "tangent_coordinate": tangent_coordinate,
        "vertical_coordinate": vertical_coordinate,
        "tangent_overflow": tangent_overflow,
        "vertical_overflow": vertical_overflow,
        "physical_face_distance": physical_distance,
        "legal_patch_distance": legal_distance,
        "closest_physical_point_box": closest_local,
        "closest_legal_point_box": closest_legal_local,
        "closest_physical_point_w": closest_w,
        "closest_legal_point_w": closest_legal_w,
        "penetration": penetration,
        "legal_tangent_half_extent_m": legal_t,
        "legal_vertical_half_extent_m": legal_z,
        "physical_face_inside": (np.abs(tangent_coordinate) <= fs.tangent_half_extent_m + 1e-12)
        & (np.abs(vertical_coordinate) <= fs.vertical_half_extent_m + 1e-12),
        "legal_patch_inside": (np.abs(tangent_coordinate) <= legal_t + 1e-12)
        & (np.abs(vertical_coordinate) <= legal_z + 1e-12),
    }
    if scalar:
        # Keep vector values as one-dimensional arrays for predictable JSON/CSV
        # conversion, while retaining a convenient scalar face field.
        result = {k: (v[0] if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[0] == 1 else
                      v[0] if isinstance(v, np.ndarray) and v.ndim == 1 and v.shape[0] == 1 else v)
                  for k, v in result.items()}
    return result


def finite_face_metrics_torch(
    point_box: "torch.Tensor",
    face: str | "torch.Tensor",
    *,
    legal_margin_m: float = LEGAL_EDGE_MARGIN_M,
    penetration_tolerance_m: float = PENETRATION_TOLERANCE_M,
) -> dict[str, "torch.Tensor"]:
    """Vectorized torch counterpart used by the Isaac runtime.

    ``point_box`` is ``(N,3)`` or ``(N,H,3)``. ``face`` is a name or an
    integer ``(N,)`` tensor in canonical rear/front/right/left order.
    """
    if torch is None:  # pragma: no cover
        raise RuntimeError("torch is not available")
    if not (0.0 <= legal_margin_m < min(f.tangent_half_extent_m for f in FACES.values())):
        raise ValueError("legal margin produces an empty patch")
    p = point_box
    if p.shape[-1] != 3:
        raise ValueError(f"expected (...,3), got {tuple(p.shape)}")
    device, dtype = p.device, p.dtype
    names = ("rear", "front", "right", "left")
    if isinstance(face, str):
        if face not in FACES:
            raise ValueError(face)
        idx = torch.zeros(p.shape[0], dtype=torch.long, device=device)
        idx.fill_(names.index(face))
    else:
        idx = face.to(device=device, dtype=torch.long).reshape(-1)
        if idx.numel() != p.shape[0]:
            raise ValueError("face index batch mismatch")
    centers = torch.tensor([FACES[n].center for n in names], dtype=dtype, device=device)[idx]
    normals = torch.tensor([FACES[n].outward_normal for n in names], dtype=dtype, device=device)[idx]
    tangents = torch.tensor([FACES[n].tangent for n in names], dtype=dtype, device=device)[idx]
    vertical = torch.tensor([FACES[n].vertical for n in names], dtype=dtype, device=device)[idx]
    t_half = torch.tensor([FACES[n].tangent_half_extent_m for n in names], dtype=dtype, device=device)[idx]
    z_half = torch.tensor([FACES[n].vertical_half_extent_m for n in names], dtype=dtype, device=device)[idx]
    while centers.ndim < p.ndim:
        centers, normals, tangents, vertical = (x.unsqueeze(-2) for x in (centers, normals, tangents, vertical))
        t_half, z_half = t_half.unsqueeze(-1), z_half.unsqueeze(-1)
    rel = p - centers
    normal_gap = (rel * normals).sum(-1)
    tangent_coordinate = (rel * tangents).sum(-1)
    vertical_coordinate = (rel * vertical).sum(-1)
    tangent_overflow = (tangent_coordinate.abs() - t_half).clamp_min(0.0)
    vertical_overflow = (vertical_coordinate.abs() - z_half).clamp_min(0.0)
    physical_closest = centers + tangent_coordinate.clamp(-t_half, t_half).unsqueeze(-1) * tangents + vertical_coordinate.clamp(-z_half, z_half).unsqueeze(-1) * vertical
    lt = t_half - float(legal_margin_m)
    lz = z_half - float(legal_margin_m)
    legal_closest = centers + tangent_coordinate.clamp(-lt, lt).unsqueeze(-1) * tangents + vertical_coordinate.clamp(-lz, lz).unsqueeze(-1) * vertical
    return {
        "normal_gap": normal_gap, "dn": normal_gap.abs(),
        "tangent_coordinate": tangent_coordinate, "vertical_coordinate": vertical_coordinate,
        "tangent_overflow": tangent_overflow, "vertical_overflow": vertical_overflow,
        "physical_face_distance": torch.linalg.vector_norm(p - physical_closest, dim=-1),
        "legal_patch_distance": torch.linalg.vector_norm(p - legal_closest, dim=-1),
        "closest_physical_point": physical_closest, "closest_legal_point": legal_closest,
        "penetration": (-normal_gap - float(penetration_tolerance_m)).clamp_min(0.0),
        "physical_face_inside": (tangent_coordinate.abs() <= t_half) & (vertical_coordinate.abs() <= z_half),
        "legal_patch_inside": (tangent_coordinate.abs() <= lt) & (vertical_coordinate.abs() <= lz),
    }


def support_point(
    capsule_center_w: Any,
    capsule_axis_w: Any,
    spine_height_m: float,
    radius_m: float,
    face_outward_normal_w: Any,
    *,
    degeneracy_epsilon: float = 1.0e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Return selected capsule support point and a degeneracy mask.

    The direction toward the face is ``d=-n_out``.  USD capsule ``height`` is
    the straight spine length and therefore contributes half at either end.
    """
    c = _arr(capsule_center_w, 3)
    a = _unit(capsule_axis_w)
    n = _unit(face_outward_normal_w)
    d = -n
    dot = np.sum(a * d, axis=-1)
    deg = np.abs(dot) < degeneracy_epsilon
    # A deterministic fallback is recorded rather than silently selecting an
    # arbitrary nose.  For a near-orthogonal capsule, the radial point is the
    # only well-defined first-order support; choose sign +1 for reproducibility.
    sgn = np.where(dot < 0.0, -1.0, 1.0)
    p = c + (0.5 * float(spine_height_m) * sgn)[..., None] * a + float(radius_m) * d
    return p, deg


@dataclass(frozen=True)
class CapsuleGeometry:
    prim_path: str
    local_translate: tuple[float, float, float]
    composed_world_center: tuple[float, float, float]
    world_axis: tuple[float, float, float]
    spine_height_m: float
    radius_m: float
    world_scale: tuple[float, float, float]
    overall_length_m: float
    visual_collision_identity: bool
    source: str
    meters_per_unit: float = 1.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


_NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
_VEC3_RE = re.compile(r"\(\s*(%s)\s*,\s*(%s)\s*,\s*(%s)\s*\)" % (_NUM, _NUM, _NUM))


def _find_vec(text: str, field: str, start: int = 0) -> tuple[float, float, float]:
    m = re.search(re.escape(field) + r"\s*=\s*" + _VEC3_RE.pattern, text[start:])
    if not m:
        raise ValueError(f"missing {field}")
    return tuple(float(x) for x in m.groups())


def parse_capsule_usd(path: str | Path, side: str = "left") -> CapsuleGeometry:
    """Read the authored capsule gprim and its explicit transform.

    The approved overlay USD contains a textual capsule over a binary composed
    physics layer.  The parser reads the capsule gprim itself (not the link
    origin), validates both visual/collision fields, and records the source.
    If a future composed layer is available through USD Python, callers can
    replace ``source`` and composed transform while preserving this schema.
    """
    path = Path(path)
    text = path.read_text(errors="replace")
    token = "left_rubber_hand" if side.lower().startswith("l") else "right_rubber_hand"
    block_start = text.find(f'over "{token}"')
    if block_start < 0:
        raise ValueError(f"missing {token} gprim")
    block_end = text.find("\n    }", block_start)
    block = text[block_start:block_end if block_end > block_start else len(text)]
    prim_match = re.search(r'def Capsule "([^"]+)"', block)
    if not prim_match:
        raise ValueError("missing capsule gprim")
    radius_m = float(re.search(r"\bdouble radius\s*=\s*(%s)" % _NUM, block).group(1))
    spine = float(re.search(r"\bdouble height\s*=\s*(%s)" % _NUM, block).group(1))
    axis_name = re.search(r'uniform token axis\s*=\s*"([XYZ])"', block).group(1)
    trans = _find_vec(block, "double3 xformOp:translate")
    scale = (1.0, 1.0, 1.0)
    sm = re.search(r"(?:double3|float3) xformOp:scale\s*=\s*" + _VEC3_RE.pattern, block)
    if sm:
        scale = tuple(float(x) for x in sm.groups())
    axis = np.zeros(3, dtype=np.float64)
    axis["XYZ".index(axis_name)] = 1.0
    # This approved asset has no parent transform authored in the overlay; the
    # composed gprim transform is therefore its translate and unit scale.
    center = np.asarray(trans, dtype=np.float64)
    world_axis = axis * np.asarray(scale)
    world_axis /= np.linalg.norm(world_axis)
    collision = bool(re.search(r"physics:collisionEnabled\s*=\s*1", block))
    visual = bool(re.search(r"primvars:displayColor", block))
    return CapsuleGeometry(
        prim_path=f"/g1_29dof/{token}/{prim_match.group(1)}",
        local_translate=trans,
        composed_world_center=tuple(center.tolist()),
        world_axis=tuple(world_axis.tolist()),
        spine_height_m=spine,
        radius_m=radius_m,
        world_scale=scale,
        overall_length_m=spine + 2.0 * radius_m,
        visual_collision_identity=bool(collision and visual),
        source="approved_overlay_usda_authored_composed_equivalent",
    )


def capsule_contract(path: str | Path) -> dict[str, Any]:
    out = {side: parse_capsule_usd(path, side).as_dict() for side in ("left", "right")}
    out["asset_path"] = str(Path(path))
    return out


def harmonic_reach_from_legal_distances(distances_m: Any, sigma_m: float = PATCH_REWARD_SIGMA_M) -> np.ndarray:
    d = _arr(distances_m)
    if d.shape[-1] != 2:
        raise ValueError("expected two hand distances")
    scores = np.exp(-np.square(d / float(sigma_m)))
    return 2.0 * scores[..., 0] * scores[..., 1] / np.maximum(scores.sum(axis=-1), EPS)


def patch_reward_profile(distances: Iterable[float], sigma_m: float = PATCH_REWARD_SIGMA_M) -> list[dict[str, float]]:
    rows = []
    for d in distances:
        score = float(np.exp(-(float(d) / sigma_m) ** 2))
        rows.append({"distance_m": float(d), "left_reach": score, "right_reach": score,
                     "geometric_bilateral_reach": score})
    return rows


# Canonical planner successor contract.  These are box-frame body twists and
# are intentionally separate from runtime physics dimensions.
CANONICAL_V_MPS = 0.5
CANONICAL_OMEGA_RADPS = 0.5
CANONICAL_DT_S = 0.5
EDGE_POSITION_TOLERANCE_M = 0.04
EDGE_YAW_TOLERANCE_RAD = 0.04
CANONICAL_TWISTS = {
    "rear_straight": (0.5, 0.0, 0.0),
    "rear_left_arc": (0.5, 0.0, 0.5),
    "rear_right_arc": (0.5, 0.0, -0.5),
    "front": (-0.5, 0.0, 0.0),
    "right": (0.0, 0.5, 0.0),
    "left": (0.0, -0.5, 0.0),
}


def se2_exp_twist(twist_b: Sequence[float], duration_s: float = CANONICAL_DT_S) -> np.ndarray:
    vx, vy, wz = map(float, twist_b)
    theta = wz * duration_s
    if abs(wz) < 1e-12:
        return np.asarray((vx * duration_s, vy * duration_s, theta), dtype=np.float64)
    s, c = math.sin(theta), math.cos(theta)
    return np.asarray(((s * vx + (c - 1.0) * vy) / wz,
                       ((1.0 - c) * vx + s * vy) / wz, theta), dtype=np.float64)


def canonical_success(position_error_m: float, yaw_error_rad: float) -> bool:
    return (float(position_error_m) <= EDGE_POSITION_TOLERANCE_M
            and abs(float(yaw_error_rad)) <= EDGE_YAW_TOLERANCE_RAD)


def canonical_successor(name: str) -> dict[str, Any]:
    if name not in CANONICAL_TWISTS:
        raise ValueError(name)
    twist = CANONICAL_TWISTS[name]
    delta = se2_exp_twist(twist)
    return {"primitive": name, "twist_b": list(twist), "v_mps": CANONICAL_V_MPS,
            "omega_radps": CANONICAL_OMEGA_RADPS, "duration_s": CANONICAL_DT_S,
            "delta_se2_box_body": delta.tolist(), "edge_position_tolerance_m": EDGE_POSITION_TOLERANCE_M,
            "edge_yaw_tolerance_rad": EDGE_YAW_TOLERANCE_RAD, "reset_success": False,
            "executor_timeout_s": 30.0}


def contract_dict() -> dict[str, Any]:
    return {
        "runtime_physics_box_xyz_m": BOX_FULL_DIMS_M.tolist(),
        "runtime_half_extents_m": BOX_HALF_EXTENTS_M.tolist(),
        "planner_reference_box_xy_m": PLANNER_REFERENCE_BOX_XY_M.tolist(),
        "geometry_difference_explicit": GEOMETRY_DIFFERENCE_EXPLICIT,
        "legal_edge_margin_m": LEGAL_EDGE_MARGIN_M,
        "penetration_tolerance_m": PENETRATION_TOLERANCE_M,
        "patch_reward_sigma_m": PATCH_REWARD_SIGMA_M,
        "reset_base_face_standoff_m": RESET_BASE_FACE_STANDOFF_M,
        "faces": {k: v.as_dict() for k, v in FACES.items()},
        "canonical_successors": {k: canonical_successor(k) for k in CANONICAL_TWISTS},
        "success_contract": {"position_tolerance_m": EDGE_POSITION_TOLERANCE_M,
                             "yaw_tolerance_rad": EDGE_YAW_TOLERANCE_RAD,
                             "executor_timeout_s": 30.0, "reset_success": False},
    }


__all__ = [
    "BOX_FULL_DIMS_M", "BOX_HALF_EXTENTS_M", "PLANNER_REFERENCE_BOX_XY_M",
    "RUNTIME_PHYSICS_BOX_XYZ_M", "LEGAL_EDGE_MARGIN_M", "PENETRATION_TOLERANCE_M",
    "PATCH_REWARD_SIGMA_M", "CONTACT_FACE_BAND_M", "RESET_BASE_FACE_STANDOFF_M", "FaceSpec", "FACES", "finite_face_metrics", "finite_face_metrics_torch",
    "support_point", "CapsuleGeometry", "parse_capsule_usd", "capsule_contract",
    "harmonic_reach_from_legal_distances", "patch_reward_profile", "se2_exp_twist",
    "canonical_successor", "canonical_success", "CANONICAL_TWISTS", "contract_dict",
    "quat_to_matrix", "rotate", "rotate_inverse",
]
