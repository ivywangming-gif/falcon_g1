#!/usr/bin/env python3
"""Pure geometry helpers for S2X V13 face-capture shaping.

This module deliberately has no Isaac/PhysX imports and does not mutate an
environment.  It is an isolated implementation of the geometry contract in
``S2X_VOFA_G1_V13_FACE_CAPTURE_AND_CLOSED_LOOP_PUSH``:

* select one of the four *vertical* box faces from the goal direction;
* build a rectangular, edge-safe face patch;
* derive body-relative contact/pre-contact points from measured pusher reach;
* compute bilateral patch proximity and finite-difference progress terms.

Callers should pass the already audited edge/vertical safety margins.  No
margin is silently invented here.  Box quaternions use Isaac's scalar-first
``[w, x, y, z]`` convention.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np


EPS = 1.0e-9


def _vec3(x: Sequence[float], name: str = "vector") -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.shape != (3,):
        raise ValueError(f"{name} must have shape (3,), got {a.shape}")
    return a


def _quat4(x: Sequence[float]) -> np.ndarray:
    q = np.asarray(x, dtype=np.float64)
    if q.shape != (4,):
        raise ValueError(f"box_quat_w must have shape (4,), got {q.shape}")
    n = np.linalg.norm(q)
    if not np.isfinite(n) or n < EPS:
        raise ValueError("box_quat_w is not a finite non-zero quaternion")
    return q / n


def quat_to_matrix_wxyz(quat_wxyz: Sequence[float]) -> np.ndarray:
    """Return a proper rotation matrix for a scalar-first quaternion."""
    w, x, y, z = _quat4(quat_wxyz)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class FaceSelection:
    """Goal-conditioned selected vertical face and its safe rectangular patch."""

    selected_face: str
    axis: int
    sign: int
    box_center_w: tuple[float, float, float]
    box_quat_w: tuple[float, float, float, float]
    goal_xy_w: tuple[float, float]
    goal_direction_xy_w: tuple[float, float]
    normal_world: tuple[float, float, float]
    tangent_world: tuple[float, float, float]
    vertical_world: tuple[float, float, float]
    face_center_world: tuple[float, float, float]
    face_half_extent_tangent_m: float
    face_half_extent_vertical_m: float
    patch_half_extent_tangent_m: float
    patch_half_extent_vertical_m: float
    margin_tangent_m: float
    margin_vertical_m: float

    def as_dict(self) -> dict:
        return asdict(self)


def select_push_face(
    box_center_w: Sequence[float],
    box_quat_w: Sequence[float],
    goal_xy_w: Sequence[float],
    box_dims_m: Sequence[float] = (1.40, 0.70, 0.80),
    margin_tangent_m: float = 0.0,
    margin_vertical_m: float = 0.0,
) -> FaceSelection:
    """Select the vertical face whose outward normal is closest to ``-g``.

    ``g`` is the world XY direction from box to goal.  For a goal in +X this
    returns the -X (rear) face; for +Y it returns -Y.  Ties are deterministic
    in the order ``-x,+x,-y,+y``.  The margins are explicit inputs and are
    checked rather than guessed.
    """
    center = _vec3(box_center_w, "box_center_w")
    goal = np.asarray(goal_xy_w, dtype=np.float64)
    if goal.shape != (2,):
        raise ValueError(f"goal_xy_w must have shape (2,), got {goal.shape}")
    dims = np.asarray(box_dims_m, dtype=np.float64)
    if dims.shape != (3,) or np.any(dims <= 0) or not np.all(np.isfinite(dims)):
        raise ValueError("box_dims_m must be three positive finite values")
    if margin_tangent_m < 0 or margin_vertical_m < 0:
        raise ValueError("patch margins must be non-negative")

    gxy = goal - center[:2]
    gn = float(np.linalg.norm(gxy))
    if gn < EPS:
        raise ValueError("goal and box center coincide; face direction is undefined")
    gxy = gxy / gn
    g_world = np.array([gxy[0], gxy[1], 0.0], dtype=np.float64)
    rot = quat_to_matrix_wxyz(box_quat_w)

    # Deterministic tie order is useful for exact replay and metadata diffs.
    candidates = ((0, -1, "-X"), (0, 1, "+X"), (1, -1, "-Y"), (1, 1, "+Y"))
    scored = []
    for order, (axis, sign, name) in enumerate(candidates):
        n_local = np.zeros(3, dtype=np.float64)
        n_local[axis] = float(sign)
        n_world = rot @ n_local
        scored.append((float(np.dot(n_world, -g_world)), order, axis, sign, name, n_local, n_world))
    # Treat floating-point differences below this tolerance as a true tie so
    # the documented candidate order remains deterministic under box yaw.
    best = scored[0]
    for candidate in scored[1:]:
        if candidate[0] > best[0] + 1.0e-12:
            best = candidate
    _, _, axis, sign, name, n_local, n_world = best

    tangent_axis = 1 if axis == 0 else 0
    tangent_local = np.zeros(3, dtype=np.float64)
    tangent_local[tangent_axis] = 1.0
    vertical_local = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    half_face = dims / 2.0
    face_center = center + rot @ (n_local * half_face[axis])
    patch_t = half_face[tangent_axis] - float(margin_tangent_m)
    patch_z = half_face[2] - float(margin_vertical_m)
    if patch_t <= 0 or patch_z <= 0:
        raise ValueError(
            f"margins remove the entire patch: tangent={patch_t}, vertical={patch_z}"
        )

    return FaceSelection(
        selected_face=name,
        axis=axis,
        sign=sign,
        box_center_w=tuple(float(v) for v in center),
        box_quat_w=tuple(float(v) for v in _quat4(box_quat_w)),
        goal_xy_w=tuple(float(v) for v in goal),
        goal_direction_xy_w=tuple(float(v) for v in gxy),
        normal_world=tuple(float(v) for v in n_world),
        tangent_world=tuple(float(v) for v in (rot @ tangent_local)),
        vertical_world=tuple(float(v) for v in (rot @ vertical_local)),
        face_center_world=tuple(float(v) for v in face_center),
        face_half_extent_tangent_m=float(half_face[tangent_axis]),
        face_half_extent_vertical_m=float(half_face[2]),
        patch_half_extent_tangent_m=float(patch_t),
        patch_half_extent_vertical_m=float(patch_z),
        margin_tangent_m=float(margin_tangent_m),
        margin_vertical_m=float(margin_vertical_m),
    )


def contact_and_precontact_points(
    selection: FaceSelection,
    base_to_pusher_normal_reach_m: float,
    pre_offset_m: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``p_contact`` and ``p_pre`` from measured pusher reach.

    The reach is along the selected face's outward normal, as required by the
    contract.  This avoids the old box-center ``D_contact`` shortcut.
    """
    if base_to_pusher_normal_reach_m <= 0 or not np.isfinite(base_to_pusher_normal_reach_m):
        raise ValueError("base_to_pusher_normal_reach_m must be positive and finite")
    if pre_offset_m < 0 or not np.isfinite(pre_offset_m):
        raise ValueError("pre_offset_m must be non-negative and finite")
    c = np.asarray(selection.face_center_world, dtype=np.float64)
    n = np.asarray(selection.normal_world, dtype=np.float64)
    p_contact = c + n * float(base_to_pusher_normal_reach_m)
    p_pre = p_contact + n * float(pre_offset_m)
    return p_contact, p_pre


def _local_sphere_points(
    sphere_centers_w: np.ndarray, selection: FaceSelection
) -> tuple[np.ndarray, np.ndarray]:
    pts = np.asarray(sphere_centers_w, dtype=np.float64)
    if pts.shape[-1] != 3:
        raise ValueError(f"sphere_centers_w last dimension must be 3, got {pts.shape}")
    rot = quat_to_matrix_wxyz(selection.box_quat_w)
    center = np.asarray(selection.box_center_w, dtype=np.float64)
    # (...,3), box-local coordinates.
    local = np.einsum("ij,...j->...i", rot.T, pts - center)
    return local, rot


def sphere_patch_metrics(
    sphere_centers_w: Sequence[Sequence[float]] | np.ndarray,
    selection: FaceSelection,
    sphere_radius_m: float = 0.032,
) -> Mapping[str, np.ndarray | bool]:
    """Compute per-pusher distance/gap to the selected safe face patch.

    Distances are to the *nearest point on the rectangular patch*, not to a
    fixed point.  ``surface_gap_m`` subtracts the spherical pusher radius;
    positive means a free-space gap, near zero means contact, and negative
    means geometric penetration.  ``normal_gap_m`` is signed outward from the
    face and is independent of tangential/vertical patch distance.
    """
    if sphere_radius_m <= 0 or not np.isfinite(sphere_radius_m):
        raise ValueError("sphere_radius_m must be positive and finite")
    pts = np.asarray(sphere_centers_w, dtype=np.float64)
    if pts.ndim < 2 or pts.shape[-1] != 3:
        raise ValueError("sphere_centers_w must have shape (...,N,3)")
    local, _ = _local_sphere_points(pts, selection)
    axis, sign = selection.axis, selection.sign
    tangent = 1 if axis == 0 else 0
    # ``face_coord`` is recovered from the stored world face center, avoiding a
    # second copy of the box dimensions in the immutable selection object.
    rot = quat_to_matrix_wxyz(selection.box_quat_w)
    face_center_local = rot.T @ (
        np.asarray(selection.face_center_world, dtype=np.float64)
        - np.asarray(selection.box_center_w, dtype=np.float64)
    )
    face_coord = float(face_center_local[axis])
    # The patch bounds are centered around the face center in tangent/z axes.
    tangent_coord = local[..., tangent]
    vertical_coord = local[..., 2]
    nearest = local.copy()
    nearest[..., axis] = face_coord
    nearest[..., tangent] = np.clip(
        tangent_coord,
        -selection.patch_half_extent_tangent_m,
        selection.patch_half_extent_tangent_m,
    )
    nearest[..., 2] = np.clip(
        vertical_coord,
        -selection.patch_half_extent_vertical_m,
        selection.patch_half_extent_vertical_m,
    )
    center_distance = np.linalg.norm(local - nearest, axis=-1)
    normal_gap = float(sign) * (local[..., axis] - face_coord)
    surface_gap = normal_gap - float(sphere_radius_m)
    tangent_inside = np.abs(tangent_coord) <= selection.patch_half_extent_tangent_m
    vertical_inside = np.abs(vertical_coord) <= selection.patch_half_extent_vertical_m
    return {
        "center_distance_m": center_distance,
        "surface_gap_m": surface_gap,
        "normal_gap_m": normal_gap,
        "tangent_offset_m": np.abs(tangent_coord),
        "vertical_offset_m": np.abs(vertical_coord),
        "inside_patch": tangent_inside & vertical_inside,
        "nearest_patch_point_local": nearest,
        "selected_face": selection.selected_face,
    }


def harmonic_mean(left: np.ndarray, right: np.ndarray, eps: float = 1.0e-8) -> np.ndarray:
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    return 2.0 * left * right / (left + right + float(eps))


def bilateral_patch_potential(
    left_distance_m: np.ndarray,
    right_distance_m: np.ndarray,
    sigma_m: float = 0.30,
) -> np.ndarray:
    """Harmonic bilateral proximity potential used by Stage-A shaping."""
    if sigma_m <= 0:
        raise ValueError("sigma_m must be positive")
    l = np.exp(-np.square(np.asarray(left_distance_m, dtype=np.float64) / sigma_m))
    r = np.exp(-np.square(np.asarray(right_distance_m, dtype=np.float64) / sigma_m))
    return harmonic_mean(l, r)


def progress_rate(
    previous_distance_m: np.ndarray,
    current_distance_m: np.ndarray,
    dt_s: float,
    scale_m: float = 0.30,
) -> np.ndarray:
    """Finite-difference progress, clipped to [-1,1]."""
    if dt_s <= 0 or scale_m <= 0:
        raise ValueError("dt_s and scale_m must be positive")
    raw = (np.asarray(previous_distance_m, dtype=np.float64) - np.asarray(current_distance_m, dtype=np.float64)) / (scale_m * dt_s)
    return np.clip(raw, -1.0, 1.0)


def face_capture_progress(
    previous_left_distance_m: np.ndarray,
    previous_right_distance_m: np.ndarray,
    current_left_distance_m: np.ndarray,
    current_right_distance_m: np.ndarray,
    dt_s: float,
    weight: float = 0.25,
    sigma_m: float = 0.30,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (raw finite-difference bilateral potential progress, weighted)."""
    prev = bilateral_patch_potential(previous_left_distance_m, previous_right_distance_m, sigma_m)
    curr = bilateral_patch_potential(current_left_distance_m, current_right_distance_m, sigma_m)
    raw = np.clip((curr - prev) / max(float(dt_s), EPS), -1.0, 1.0)
    return raw, float(weight) * raw


def _self_test() -> None:
    # Identity box, goal +X: select the -X rear face.
    sel = select_push_face((1.8, 0.0, 0.4), (1.0, 0.0, 0.0, 0.0), (3.0, 0.0), margin_tangent_m=0.05, margin_vertical_m=0.05)
    assert sel.selected_face == "-X", sel
    assert np.allclose(sel.normal_world, (-1.0, 0.0, 0.0))
    p = np.array([[0.3, 0.0, 0.4], [0.3, 0.2, 0.4]])
    m = sphere_patch_metrics(p, sel)
    assert np.all(np.isfinite(m["surface_gap_m"]))
    p_contact, p_pre = contact_and_precontact_points(sel, 1.0)
    assert np.allclose(p_contact - p_pre, np.asarray(sel.normal_world) * -0.15)
    # +Y goal selects the -Y face.
    sel_y = select_push_face((0.0, 0.0, 0.4), (1.0, 0.0, 0.0, 0.0), (0.0, 3.0), margin_tangent_m=0.05, margin_vertical_m=0.05)
    assert sel_y.selected_face == "-Y", sel_y


if __name__ == "__main__":
    _self_test()
    print("S2X_V13_FACE_GEOMETRY_SELF_TEST=PASS")
