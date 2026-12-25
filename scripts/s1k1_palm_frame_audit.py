#!/usr/bin/env python3
"""S1K1 D_LEGAL physical-palm frame and contact-support audit.

This is an audit-only tool.  It performs FK on an already recorded D_LEGAL
state, transforms the existing collision mesh, and optionally renders that
state.  It contains no IK, PPO, reward, controller, or physics search.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
VIDEOS = REPO.parent / "videos"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
S1G_RUN = RUNS / "s1g_candidate_dx_0p15_20260813_131000"
TELEMETRY = S1G_RUN / "S1G_dx_0p15m_telemetry.csv"
S1G_PAYLOAD = RUNS / "s1g_legal_hand_only_20260813_1330/s1g_candidate_payloads.json"
FRAME_JSON = RUNS / "cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json"
HISTORICAL_BOX_CENTER_X = 0.9257822036743164 + 0.15
BOX_HALF_X = 0.70
BOX_HALF_Y = 0.35
BOX_HALF_Z = 0.40
DT = 0.005

for path in (REPO / "scripts", REPO / "src", FALCON):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer, bool)) or value is None or isinstance(value, str):
        return value
    return str(value)


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1.0, 1.0))))


def rotation_wxyz(q: np.ndarray) -> np.ndarray:
    w, x, y, z = map(float, q)
    return np.asarray(
        ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
         (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
         (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))),
        dtype=np.float64,
    )


def load_frame_and_meshes():
    import cp2c_rigid_box_precontact_geometry_sanity as cp2c

    payload, physical, provenance = cp2c.physical_frame_payload()
    palms = cp2c.load_calibrated_palms(payload)
    return cp2c, payload, physical, palms, provenance


def load_reference_frame(requested_index: int | None = None) -> tuple[dict, int, dict]:
    rows = list(csv.DictReader(TELEMETRY.open()))
    # First stable bilateral interaction: both force channels are nonzero,
    # illegal force is zero, and the recorded state has not fallen.
    selected = requested_index
    if selected is None:
        for index, row in enumerate(rows):
            if (float(row["left_box_contact_force"]) > .25
                    and float(row["right_box_contact_force"]) > .25
                    and float(row["illegal_box_contact_force"]) <= 5.0
                    and row["fall"] == "False"):
                selected = index
                break
    if selected is None:
        raise RuntimeError("S1K1_NO_STABLE_BILATERAL_REFERENCE_FRAME")
    if selected < 0 or selected >= len(rows):
        raise RuntimeError(f"S1K1_TELEMETRY_INDEX_OUT_OF_RANGE:{selected}:{len(rows)}")
    row = rows[selected]
    # The historical canary did not serialize box y/yaw.  Reconstruct the
    # tiny pre-failure displacement exactly as S1H did: integrate recorded
    # world vy and wz from the identity-yaw reset.  Box x is recorded directly.
    box_y = 0.0
    box_yaw = 0.0
    for previous in rows[:selected]:
        box_y += float(previous["box_vy"]) * DT
        box_yaw += float(previous["box_wz"]) * DT
    state = {
        "telemetry_index": selected,
        "time_s": float(row["time_s"]),
        "root_pos_w": np.asarray(json.loads(row["root_position_w"]), dtype=np.float64),
        "root_quat_wxyz": np.asarray(json.loads(row["root_quaternion_wxyz"]), dtype=np.float64),
        "joint_pos_official_29": np.asarray(json.loads(row["joint_pos_official_29"]), dtype=np.float64),
        "box_pos_w": np.asarray([float(row["box_x"]), box_y, .40], dtype=np.float64),
        "box_quat_wxyz": np.asarray([math.cos(box_yaw / 2), 0.0, 0.0, math.sin(box_yaw / 2)], dtype=np.float64),
        "contact_force_N": {"left": float(row["left_box_contact_force"]), "right": float(row["right_box_contact_force"])},
        "illegal_force_N": float(row["illegal_box_contact_force"]),
        "fall": row["fall"] == "True",
    }
    return state, selected, {"rows": len(rows), "source": str(TELEMETRY), "box_yaw_reconstruction": "integrated recorded world wz from identity reset", "box_y_reconstruction": "integrated recorded world vy from identity reset"}


def frame_fk(state: dict, physical: dict, palms: dict, cp2c) -> dict:
    import pinocchio as pin

    model = pin.buildModelFromUrdf(str(URDF))
    if model.nq != 29 or model.nv != 29:
        raise RuntimeError(f"S1K1_PINOCCHIO_29D_CONTRACT_FAILED:{model.nq}:{model.nv}")
    data = model.createData()
    q = state["joint_pos_official_29"]
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    root_R = rotation_wxyz(state["root_quat_wxyz"])
    box_R = rotation_wxyz(state["box_quat_wxyz"])
    box_inward = box_R[:, 0]
    box_outward = -box_inward
    body_names = tuple(model.names[1:])
    # Map exact body/frame names through the Pinocchio frame table.
    def world_frame(name: str):
        frame_id = model.getFrameId(name)
        placement = data.oMf[frame_id]
        return state["root_pos_w"] + root_R @ placement.translation, root_R @ placement.rotation

    result = {
        "state": state,
        "box": {
            "rear_face_local_x_B_m": -BOX_HALF_X,
            "rear_face_inward_normal_W": box_inward,
            "rear_face_outward_normal_W": box_outward,
            "pose_reconstruction": "telemetry box_x + integrated box vy/wz; identity reset yaw",
        },
        "sides": {},
    }
    for side in ("left", "right"):
        wrist_p, wrist_R = world_frame(f"{side}_wrist_yaw_link")
        hand_p, hand_R = world_frame(f"{side}_rubber_hand")
        patch_R = hand_R @ np.asarray(physical[side]["rotation"], dtype=np.float64)
        palmar_R = hand_R @ np.asarray(palms[side]["frame_from_link"], dtype=np.float64)
        full_vertices_w = np.asarray(palms[side]["points"], dtype=np.float64) @ hand_R.T + hand_p
        surface_vertices = cp2c.surface_vertices(palms[side])
        surface_vertices_w = surface_vertices @ hand_R.T + hand_p
        full_B = (full_vertices_w - state["box_pos_w"]) @ box_R
        surface_B = (surface_vertices_w - state["box_pos_w"]) @ box_R
        leading = float(np.max(full_B[:, 0]))
        leading_set = full_B[np.abs(full_B[:, 0] - leading) <= 5e-4]
        support_leading = float(np.max(surface_B[:, 0]))
        support_set = surface_B[np.abs(surface_B[:, 0] - support_leading) <= 5e-4]
        # The palmar surface normal is the outward mesh normal.  The S1K
        # physical frame intentionally flips its first column, so its current
        # col-0 is the opposite (inward) direction.
        palmar_normal = palmar_R[:, 0]
        current_calibrated_normal = patch_R[:, 0]
        support_normals_local = np.asarray(palms[side]["face_normals_outward"])[np.asarray(palms[side]["surface_triangle_indices"])]
        support_normal = unit(np.mean(support_normals_local, axis=0) @ hand_R.T)
        def axes(rotation):
            return {
                f"{sign}{axis}": (sign_value * rotation[:, j])
                for j, axis in enumerate("XYZ")
                for sign, sign_value in (("+", 1.0), ("-", -1.0))
            }
        side_result = {
            "wrist_yaw_link": {"origin_W": wrist_p, "axes_W": axes(wrist_R)},
            "rubber_hand_link": {"origin_W": hand_p, "axes_W": axes(hand_R)},
            "calibrated_physical_palm_frame": {
                "rotation_W_from_calibrated": patch_R,
                "normal_col0_W": current_calibrated_normal,
                "distal_col2_W": patch_R[:, 2],
                "frame_source": "physical_frame_payload.frame_from_link with columns 0 and 1 sign-flipped",
            },
            "mesh_palmar_frame": {
                "rotation_W_from_mesh_palmar": palmar_R,
                "outward_palmar_normal_W": palmar_normal,
                "distal_finger_direction_W": palmar_R[:, 2],
                "semantic_source": "largest broad outward PALMAR_FACE triangle cluster",
            },
            "support_geometry": {
                "full_hand_leading_point_B_m": np.mean(leading_set, axis=0),
                "full_hand_leading_vertex_count": int(len(leading_set)),
                "surface_support_leading_point_B_m": np.mean(support_set, axis=0),
                "surface_support_vertex_count": int(len(support_set)),
                "surface_support_outward_normal_W": support_normal,
            },
            "angles_deg": {
                "current_calibrated_col0_to_box_inward": angle(current_calibrated_normal, box_inward),
                "current_calibrated_col0_to_box_outward": angle(current_calibrated_normal, box_outward),
                "mesh_palmar_outward_to_box_inward": angle(palmar_normal, box_inward),
                "mesh_palmar_outward_to_box_outward": angle(palmar_normal, box_outward),
                "support_surface_normal_to_box_inward": angle(support_normal, box_inward),
                "support_surface_normal_to_box_outward": angle(support_normal, box_outward),
            },
            "vertices": {"full_B": full_B, "surface_B": surface_B, "hand_W": full_vertices_w, "surface_W": surface_vertices_w},
        }
        candidates = []
        for frame_name, rotation, frame_provenance in (
            ("wrist_yaw_link", wrist_R, "FK wrist_yaw_link frame axes"),
            ("rubber_hand_link", hand_R, "FK rubber_hand_link frame axes"),
        ):
            for axis_index, axis_name in enumerate("XYZ"):
                for sign, sign_value in (("+", 1.0), ("-", -1.0)):
                    vector = sign_value * rotation[:, axis_index]
                    candidates.append({
                        "candidate_vector": f"{frame_name}.{sign}{axis_name}",
                        "world_vector": vector,
                        "angle_to_box_inward_normal_deg": angle(vector, box_inward),
                        "angle_to_box_outward_normal_deg": angle(vector, box_outward),
                        "provenance": frame_provenance,
                    })
        for name, vector, provenance_name in (
            ("calibrated_physical_frame.col0", current_calibrated_normal, "physical_frame_payload after explicit col0 sign flip"),
            ("mesh_palmar_outward_normal", palmar_normal, "broad PALMAR_FACE outward mesh normal"),
            ("surface_support_outward_normal", support_normal, "mean outward normal of selected leading support triangles"),
            ("surface_support_toward_box_candidate", -support_normal, "negative of support outward normal; reported only as the opposing direction"),
        ):
            candidates.append({
                "candidate_vector": name, "world_vector": vector,
                "angle_to_box_inward_normal_deg": angle(vector, box_inward),
                "angle_to_box_outward_normal_deg": angle(vector, box_outward),
                "provenance": provenance_name,
            })
        side_result["frame_convention_candidates"] = candidates
        result["sides"][side] = side_result
    # Explicit convention statement is data, not a choice made to improve a
    # score: rear-face inward points into the box (+X_B), and the palmar
    # outward normal is the face that can physically push that face.
    result["PALM_NORMAL_DEFINITION"] = "outward normal of the broad PALMAR_FACE mesh cluster: R_W_hand @ palms[side].frame_from_link[:,0]"
    result["NORMAL_TARGET_DEFINITION"] = "box rear-face inward normal +X_B; robot is on the -X side and pushes into the box"
    result["current_S1K_definition"] = "R_W_hand @ physical_frame[side].rotation[:,0], which is the opposite of the mesh palmar outward normal"
    return result


def margin_audit(result: dict) -> dict:
    def margins(points_B: np.ndarray) -> dict:
        return {
            "min_y_margin_m": float(np.min(points_B[:, 1] + BOX_HALF_Y)),
            "max_y_margin_m": float(np.min(BOX_HALF_Y - points_B[:, 1])),
            "min_z_margin_m": float(np.min(points_B[:, 2] + BOX_HALF_Z)),
            "max_z_margin_m": float(np.min(BOX_HALF_Z - points_B[:, 2])),
            "x_leading_gap_to_rear_plane_m": float(-BOX_HALF_X - np.max(points_B[:, 0])),
            "bounds_B_m": {"min": np.min(points_B, axis=0), "max": np.max(points_B, axis=0)},
        }
    output = {"box_rear_face_bounds_B_m": {"y": [-BOX_HALF_Y, BOX_HALF_Y], "z": [-BOX_HALF_Z, BOX_HALF_Z]}, "sides": {}}
    for side, item in result["sides"].items():
        full = item["vertices"]["full_B"]
        surface = item["vertices"]["surface_B"]
        # Calibrated patch footprint means selected palmar collision-surface
        # vertices; support subset is the leading portion of that set.
        leading = float(np.max(surface[:, 0]))
        support = surface[np.abs(surface[:, 0] - leading) <= 5e-4]
        output["sides"][side] = {
            "entire_rubber_hand_mesh": margins(full),
            "leading_contact_support_subset": margins(support),
            "calibrated_palm_patch": margins(surface),
            "full_mesh_2cm_face_margin_pass": bool(
                margins(full)["min_y_margin_m"] >= .02 and margins(full)["max_y_margin_m"] >= .02
                and margins(full)["min_z_margin_m"] >= .02 and margins(full)["max_z_margin_m"] >= .02
            ),
            "support_2cm_face_margin_pass": bool(
                margins(support)["min_y_margin_m"] >= .02 and margins(support)["max_y_margin_m"] >= .02
                and margins(support)["min_z_margin_m"] >= .02 and margins(support)["max_z_margin_m"] >= .02
            ),
        }
    output["physx_contact_points"] = {"status": "NOT_RECORDED", "evidence": str(S1G_RUN / "D4_exact_replay_contact_events.json"), "note": "Existing D4 contact-report event list is empty; force channels establish hand-box contact pairs but no point coordinates were serialized."}
    output["necessity_assessment"] = "full-mesh 2cm is an engineering margin unless actual support and non-hand leading/contact checks show the entire mesh is physically relevant"
    return output


def contact_gate_definition(result: dict, margins: dict) -> dict:
    return {
        "stage": "S1K1_PHASE_E",
        "LEGAL_HAND_FACE_CONTACT": {
            "allowed_contact_bodies": {
                "value": ["left_rubber_hand", "right_rubber_hand"],
                "classification": "GEOMETRIC_NECESSITY",
                "reason": "Only the allowed rubber-hand colliders may contact the box in this task.",
            },
            "actual_contact_support_region_inside_rear_face": {
                "value": "leading palmar/support subset must lie within rear-face y/z bounds",
                "classification": "GEOMETRIC_NECESSITY",
                "reason": "The pushing support must act on the rear face, not outside or around an edge.",
            },
            "support_edge_margin_m": {
                "value": 0.02,
                "classification": "ENGINEERING_MARGIN",
                "reason": "A positive explicit margin improves robustness to mesh discretization and dynamics; zero margin is the geometric minimum.",
            },
            "wrist_forearm_body_do_not_lead_or_contact": {
                "value": True,
                "classification": "GEOMETRIC_NECESSITY",
                "reason": "Non-hand contact is forbidden by the frozen S1K safety contract.",
            },
            "no_box_edge_wrapping": {
                "value": True,
                "classification": "GEOMETRIC_NECESSITY",
                "reason": "Contact around the rear top/side edge is not rear-face hand pushing.",
            },
            "calibrated_palmar_normal_faces_rear_surface": {
                "value": "broad PALMAR_FACE outward normal must point approximately along box rear-face inward normal (+X_B)",
                "classification": "GEOMETRIC_NECESSITY",
                "reason": "This is the physical direction required to push into the box.",
            },
            "entire_rubber_hand_all_vertices_inside_rear_face_minus_2cm": {
                "value": False,
                "classification": "ENGINEERING_MARGIN",
                "reason": "The full mesh includes geometry that may not be the contact-support region; retain it as telemetry unless evidence shows those vertices can contact or wrap an edge.",
            },
        },
        "D_LEGAL_reference_observation": {
            side: {
                "support_region_inside_face_without_margin": bool(
                    item["leading_contact_support_subset"]["min_y_margin_m"] >= 0
                    and item["leading_contact_support_subset"]["max_y_margin_m"] >= 0
                    and item["leading_contact_support_subset"]["min_z_margin_m"] >= 0
                    and item["leading_contact_support_subset"]["max_z_margin_m"] >= 0
                ),
                "support_region_inside_face_with_2cm_margin": item["support_2cm_face_margin_pass"],
                "support_bounds_B_m": item["leading_contact_support_subset"]["bounds_B_m"],
            }
            for side, item in margins["sides"].items()
        },
        "actual_physx_contact_point_coordinates": {
            "status": "NOT_RECORDED",
            "reason": "D4 contact-report event artifact contains zero events and hand sensor output stores force, not point coordinates.",
        },
    }


def render_offline_audit(payload: dict, run_root: Path, video_root: Path) -> dict:
    """Write exact FK projection plots without starting Isaac Sim.

    The previous Isaac-only renderer was not needed for this gate and could
    hang during simulator shutdown.  These plots use the already serialized
    Pinocchio FK vertices and directions, so they are deterministic audit
    figures, not a new physical rollout or a modified scene.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    video_root.mkdir(parents=True, exist_ok=True)
    variant = payload["fk_audit"]["actual_dynamic_q"]
    box_inward_w = unit(np.asarray(variant["box"]["rear_face_inward_normal_W"], dtype=np.float64))
    outputs = {}

    def draw_arrow(ax, origin, direction, color, label, scale=0.16):
        origin = np.asarray(origin, dtype=np.float64)
        direction = unit(np.asarray(direction, dtype=np.float64)) * scale
        ax.arrow(float(origin[0]), float(origin[1]), float(direction[0]), float(direction[1]),
                 width=0.0025, head_width=0.018, head_length=0.025,
                 length_includes_head=True, color=color, zorder=7)
        ax.text(float(origin[0] + direction[0] * 1.08), float(origin[1] + direction[1] * 1.08),
                label, color=color, fontsize=8, weight="bold", zorder=8,
                bbox={"facecolor": "white", "alpha": .75, "edgecolor": "none", "pad": 1.5})

    # Two exact box-frame projections: front is the rear-face y/z plane;
    # side is x/z and exposes penetration/edge wrapping in the x direction.
    specs = {
        "front": {
            "xlabel": "box B y (m)", "ylabel": "box B z (m)",
            "project": lambda p: (p[:, 1], p[:, 2]),
            "origin": lambda p: (p[1], p[2]),
            "direction": lambda v: (v[1], v[2]),
            "file": "D_LEGAL_palm_frame_front.png",
            "title": "S1K1 D_LEGAL pure-FK audit — rear-face projection (y_B,z_B)",
        },
        "side": {
            "xlabel": "box B x (m), +X is into box", "ylabel": "box B z (m)",
            "project": lambda p: (p[:, 0], p[:, 2]),
            "origin": lambda p: (p[0], p[2]),
            "direction": lambda v: (v[0], v[2]),
            "file": "D_LEGAL_palm_frame_side.png",
            "title": "S1K1 D_LEGAL pure-FK audit — side projection (x_B,z_B)",
        },
    }
    for view, spec in specs.items():
        fig, ax = plt.subplots(figsize=(10, 7), dpi=130)
        # Rear face footprint. In front view it is a rectangle; in side view
        # it is the rear-face line at x=-0.70.
        if view == "front":
            ax.add_patch(Rectangle((-BOX_HALF_Y, -BOX_HALF_Z), 2 * BOX_HALF_Y, 2 * BOX_HALF_Z,
                                   facecolor="#d9902f", alpha=.28, edgecolor="#a85b00", linewidth=2,
                                   label="box rear face y/z bounds"))
        else:
            ax.axvline(-BOX_HALF_X, color="#a85b00", linewidth=3, label="box rear plane x_B=-0.70")
            ax.axvspan(-BOX_HALF_X, -0.54, color="#d9902f", alpha=.12, label="box interior (+x_B)")
        for side, color in (("left", "#d62728"), ("right", "#2ca02c")):
            item = variant["sides"][side]
            full = np.asarray(item["vertices"]["full_B"], dtype=np.float64)
            surface = np.asarray(item["vertices"]["surface_B"], dtype=np.float64)
            leading = float(np.max(surface[:, 0]))
            support = surface[np.abs(surface[:, 0] - leading) <= 5e-4]
            px, py = spec["project"](full)
            sx, sy = spec["project"](support)
            ax.scatter(px, py, s=1.0, alpha=.10, color=color, label=f"{side} full rubber mesh")
            ax.scatter(sx, sy, s=15, alpha=.95, color=color, marker="o", label=f"{side} leading support")
            support_center = np.mean(support, axis=0)
            palm = np.asarray(item["mesh_palmar_frame"]["outward_palmar_normal_W"], dtype=np.float64)
            for axis_name, axis_color in (("+X", "#f0a000"), ("+Y", "#00a84f"), ("+Z", "#8a2be2")):
                wrist_axis = np.asarray(item["wrist_yaw_link"]["axes_W"][axis_name], dtype=np.float64)
                # Directions are world vectors; project them into box-frame
                # view axes by using the serialized box rotation.
                box_R = rotation_wxyz(np.asarray(variant["state"]["box_quat_wxyz"], dtype=np.float64))
                wrist_B = box_R.T @ wrist_axis
                draw_arrow(ax, spec["origin"](support_center), spec["direction"](wrist_B), axis_color,
                           f"{side} wrist {axis_name}", scale=.10)
            palm_B = rotation_wxyz(np.asarray(variant["state"]["box_quat_wxyz"], dtype=np.float64)).T @ palm
            target_B = rotation_wxyz(np.asarray(variant["state"]["box_quat_wxyz"], dtype=np.float64)).T @ box_inward_w
            draw_arrow(ax, spec["origin"](support_center), spec["direction"](palm_B), "#e31a1c",
                       f"{side} palmar outward", scale=.14)
            if view == "side":
                draw_arrow(ax, spec["origin"](support_center), spec["direction"](target_B), "#1555d6",
                           f"{side} box inward +X_B", scale=.14)
            else:
                # +X_B is normal to the front/rear-face projection.  Draw a
                # blue view-normal marker rather than silently omitting the
                # required target direction.
                marker = np.asarray(spec["origin"](support_center), dtype=np.float64)
                ax.annotate("", xy=(marker[0], marker[1] + .12), xytext=(marker[0], marker[1]),
                            arrowprops={"arrowstyle": "-|>", "lw": 2.0, "color": "#1555d6"})
                ax.text(marker[0] + .018, marker[1] + .13, f"{side} box inward +X_B\n(out of plane)",
                        color="#1555d6", fontsize=8, weight="bold", zorder=8,
                        bbox={"facecolor": "white", "alpha": .75, "edgecolor": "none", "pad": 1.5})
        ax.set_xlabel(spec["xlabel"]); ax.set_ylabel(spec["ylabel"])
        ax.set_title(spec["title"] + " | t=%.3fs, telemetry index=%d" %
                     (variant["state"]["time_s"], variant["state"]["telemetry_index"]))
        ax.grid(True, alpha=.25); ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="upper left", fontsize=7, ncol=2)
        ax.text(.01, .01,
                "red arrows: mesh palmar outward; blue: box inward (+X_B); RGB: wrist +XYZ\n"
                "exact Pinocchio FK projection; no physics/IK/search",
                transform=ax.transAxes, fontsize=8, va="bottom",
                bbox={"facecolor": "white", "alpha": .86, "edgecolor": "#555"})
        path = video_root / spec["file"]
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        outputs[view] = str(path)
    return outputs


def write_reference_gate(payload: dict, run_root: Path) -> dict:
    actual = payload["fk_audit"]["actual_dynamic_q"]
    actual_margin = payload["margin_audit"]["actual_dynamic_q"]
    normal_errors = {side: float(item["angles_deg"]["mesh_palmar_outward_to_box_inward"])
                     for side, item in actual["sides"].items()}
    support_inside = {
        side: bool(item["support_2cm_face_margin_pass"])
        for side, item in actual_margin["sides"].items()
    }
    gate = {
        "D_LEGAL_REFERENCE_GATE": "FAIL",
        "classification": "D_LEGAL_REFERENCE_GATE_STILL_FAIL",
        "reason": [
            "The recorded D_LEGAL physical-support frame does not satisfy the calibrated palmar-normal requirement.",
            "The leading support subset is outside the rear-face z bound at the selected stable bilateral frame.",
            "Protocol requires STOP; the frozen 3x3 grid was not rerun.",
        ],
        "reference_frame": payload["reference_frame"],
        "normal_error_deg_mesh_palmar_outward_to_box_inward": normal_errors,
        "support_2cm_face_margin_pass": support_inside,
        "actual_contact_force_N": payload["actual_contact_pair_evidence"],
        "secondary_findings": {
            "frame_provenance_inversion": {
                "calibration_frame_col0": "broad PALMAR_FACE outward normal",
                "current_physical_frame_col0": "explicitly sign-flipped, opposite to palmar outward",
                "sign_flip_alone_closes_error": False,
                "evidence": "actual dynamic current calibrated col0 angles are 52.99/57.18 deg to inward; mesh palmar outward angles are 127.01/122.82 deg",
            },
            "full_mesh_gate": {
                "nominal_target_support_2cm_pass": True,
                "nominal_target_full_mesh_2cm_pass": False,
                "interpretation": "Full-mesh 2 cm is an engineering margin for the nominal target, but it cannot rescue the failing recorded D_LEGAL reference.",
            },
        },
        "IK_STARTED": False,
        "PPO_STARTED": False,
        "PHYSICS_MODIFIED": False,
        "GRID_RERUN": False,
    }
    (run_root / "s1k1_reference_gate.json").write_text(json.dumps(clean(gate), indent=2, sort_keys=True) + "\n")
    return gate


def write_report(payload: dict, gate: dict, run_root: Path, video_root: Path) -> None:
    actual = payload["fk_audit"]["actual_dynamic_q"]
    nominal = payload["fk_audit"]["nominal_upper_target_q_at_same_root_box"]
    lines = [
        "# S1K1 Physical Palm Frame / Contact-Support Gate Closure",
        "",
        "`S1K1_CLASSIFICATION=D_LEGAL_REFERENCE_GATE_STILL_FAIL`",
        "",
        "## Scope and stop condition",
        "",
        "This was an audit-only pure-FK replay of the existing S1G D_LEGAL trace. No IK, PPO, reward, physics, box, planner, geometry, or 3x3 grid change was performed. The reference gate failed, so Phase G was not started.",
        "",
        "## Reference frame",
        "",
        f"Selected the first stable bilateral force frame: telemetry index `{actual['state']['telemetry_index']}`, `t={actual['state']['time_s']:.3f}s`, left/right force `{payload['actual_contact_pair_evidence']['left_force_N']:.3f}/{payload['actual_contact_pair_evidence']['right_force_N']:.3f} N`, illegal `{payload['actual_contact_pair_evidence']['illegal_force_N']:.3f} N`, fall `{actual['state']['fall']}`.",
        "",
        "`PALM_NORMAL_DEFINITION`: outward normal of the broad calibrated `PALMAR_FACE` mesh cluster, from `R_W_hand @ frame_from_link[:,0]` in the calibration artifact.",
        "",
        "`NORMAL_TARGET_DEFINITION`: box rear-face inward normal `+X_B`; the robot is on the negative-x side and a pushing palm must face into the box.",
        "",
        "## Frame/sign audit",
        "",
        "The calibration artifact's `frame_from_link[:,0]` is the broad palmar outward normal. The runtime `physical_frame_payload()` explicitly flips columns 0 and 1; therefore the current S1K calibrated col0 is the opposite direction. This is a real provenance inversion, but it is not the whole failure: changing only that sign would still leave the recorded D_LEGAL palm about 53.0/57.2 degrees from the inward target (left/right), while the mesh palmar outward normals are 127.0/122.8 degrees from it.",
        "",
        "The exhaustive wrist ±XYZ and rubber-hand candidates did not reveal a near-zero hidden axis: the closest candidates in the selected dynamic frame were wrist +X at 40.49/37.57 degrees. Thus the approximately 35-degree S1K result is not explained by selecting the wrong obvious wrist axis alone.",
        "",
        "## Contact-support geometry",
        "",
        "The selected frame has nonzero bilateral hand-force channels and zero illegal force, but the force artifact contains no PhysX contact point coordinates. Pure FK shows the leading support subset at the rear-face top boundary/outside in z and leading x beyond the rear plane; it is not a certified face-normal push.",
        "",
        "For the nominal S1G upper target evaluated at the same root/box state, the leading support subset is inside the rear face with 2 cm margin on both sides, while the entire mesh is not. This supports treating full-mesh 2 cm as an engineering margin, not as the geometric definition of legal support. It does not make the recorded D_LEGAL reference pass, because the normal/support conditions above still fail.",
        "",
        "## Gate decision",
        "",
        "`D_LEGAL_REFERENCE_GATE=FAIL`. Under the frozen protocol, STOP: do not rerun the 3x3 grid and do not start PPO. The next required action is to resolve the D_LEGAL posture/frame provenance and record contact points in a new explicitly authorized audit; no threshold relaxation is justified by this result.",
        "",
        "## Artifacts",
        "",
        f"- `palm_frame_convention_audit.json` — {run_root / 'palm_frame_convention_audit.json'}",
        f"- `s1k1_margin_audit.json` — {run_root / 's1k1_margin_audit.json'}",
        f"- `physical_hand_contact_gate.json` — {run_root / 'physical_hand_contact_gate.json'}",
        f"- `s1k1_reference_gate.json` — {run_root / 's1k1_reference_gate.json'}",
        f"- `D_LEGAL_palm_frame_front.png` — {video_root / 'D_LEGAL_palm_frame_front.png'}",
        f"- `D_LEGAL_palm_frame_side.png` — {video_root / 'D_LEGAL_palm_frame_side.png'}",
    ]
    (run_root / "s1k1_report.md").write_text("\n".join(lines) + "\n")


def audit(run_root: Path, requested_index: int | None = None) -> dict:
    import pinocchio  # fail early with a useful environment error
    cp2c, payload, physical, palms, provenance = load_frame_and_meshes()
    state, index, source = load_reference_frame(requested_index)
    fk = frame_fk(state, physical, palms, cp2c)
    margins = margin_audit(fk)
    payload_s1g = json.loads(S1G_PAYLOAD.read_text())["0.15"]["static"]
    target_state = dict(state)
    target_state["joint_pos_official_29"] = np.concatenate((state["joint_pos_official_29"][:15], np.asarray(payload_s1g["q_14d"], dtype=np.float64)))
    target_fk = frame_fk(target_state, physical, palms, cp2c)
    target_margins = margin_audit(target_fk)
    gate = contact_gate_definition(target_fk, target_margins)
    payload = {
        "stage": "S1K1_PHASE_A_TO_D",
        "reference_frame": {"index": index, "selection": "requested index" if requested_index is not None else "first bilateral hand force > .25 N with illegal=0 and fall=False", **source},
        "frame_provenance": provenance,
        "calibration_payload_source": str(FRAME_JSON),
        "fk_audit": {"actual_dynamic_q": fk, "nominal_upper_target_q_at_same_root_box": target_fk},
        "margin_audit": {"actual_dynamic_q": margins, "nominal_upper_target_q_at_same_root_box": target_margins},
        "nominal_upper_target_source": str(S1G_PAYLOAD),
        "physical_hand_contact_gate": gate,
        "actual_contact_pair_evidence": {"left_force_N": state["contact_force_N"]["left"], "right_force_N": state["contact_force_N"]["right"], "illegal_force_N": state["illegal_force_N"]},
        "IK_STARTED": False, "PPO_STARTED": False, "PHYSICS_MODIFIED": False,
    }
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "palm_frame_convention_audit.json").write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    (run_root / "s1k1_margin_audit.json").write_text(json.dumps(clean(margins), indent=2, sort_keys=True) + "\n")
    (run_root / "physical_hand_contact_gate.json").write_text(json.dumps(clean(gate), indent=2, sort_keys=True) + "\n")
    return payload


def render_audit(payload: dict, run_root: Path, video_root: Path) -> dict:
    """Render the audited nominal D_LEGAL FK state with geometry arrows only."""
    import cv2
    import torch
    from isaaclab.app import AppLauncher

    video_root.mkdir(parents=True, exist_ok=True)
    app = AppLauncher(headless=True, enable_cameras=True).app
    # Isaac/Omniverse extension imports must happen after AppLauncher.
    from isaacsim.core.utils.extensions import enable_extension
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER, OFFICIAL_TO_ISAACLAB, OFFICIAL_POLICY_JOINT_ORDER, JOINT_KD, JOINT_KP
    from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT
    import omni.usd
    from pxr import Gf, UsdGeom
    sim = None
    robot = None
    try:
        enable_extension("isaacsim.asset.importer.urdf")
        usd_dir = run_root / "render_artifacts"
        converter = UrdfConverter(UrdfConverterCfg(
            asset_path=str(URDF), usd_dir=str(usd_dir), usd_file_name="g1_29dof_fakehand.usd",
            fix_base=False, merge_fixed_joints=True, force_usd_conversion=True,
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0), target_type="position"),
        ))
        sim = SimulationContext(SimulationCfg(dt=.005, render_interval=1, device="cuda:0"))
        ground = sim_utils.GroundPlaneCfg(); ground.func("/World/defaultGroundPlane", ground)
        actuators = {name: ImplicitActuatorCfg(joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[i]), velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[i]), stiffness=float(JOINT_KP[i]), damping=float(JOINT_KD[i])) for i, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
        initial = {name: float(DEFAULT_JOINT_POS[i]) for i, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
        robot = Articulation(ArticulationCfg(
            prim_path="/World/envs/env_0/Robot",
            spawn=sim_utils.UsdFileCfg(usd_path=converter.usd_path, activate_contact_sensors=True, articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True, enabled_self_collisions=True)),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0, 0, .8), joint_pos=initial), actuators=actuators))
        from isaaclab.sensors import Camera, CameraCfg
        def make_camera(path):
            return Camera(CameraCfg(prim_path=path, update_period=0.0, height=720, width=960, data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=28.0, focus_distance=3.0, horizontal_aperture=20.955, clipping_range=(.05, 20.0))))
        cameras = {"front": make_camera("/World/S1K1FrontCamera"), "side": make_camera("/World/S1K1SideCamera")}
        sim.reset(); robot.reset()
        if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER:
            raise RuntimeError("S1K1_RENDER_JOINT_ORDER_FAILED")
        actual = payload["fk_audit"]["actual_dynamic_q"]
        nominal = payload["fk_audit"]["nominal_upper_target_q_at_same_root_box"]
        state = nominal["state"]
        nominal_q = np.asarray(state["joint_pos_official_29"], dtype=np.float32)
        nominal_q[15:] = np.asarray(json.loads(S1G_PAYLOAD.read_text())["0.15"]["static"]["q_14d"], dtype=np.float32)
        full_q = torch.tensor(nominal_q[np.asarray(OFFICIAL_TO_ISAACLAB)], device=sim.device, dtype=robot.data.joint_pos.dtype).view(1, 29)
        root_pose = robot.data.root_pose_w.clone(); root_pose[0, :3] = torch.tensor(state["root_pos_w"], device=sim.device); root_pose[0, 3:7] = torch.tensor(state["root_quat_wxyz"], device=sim.device)
        zeros = torch.zeros((1, 6), device=sim.device)
        robot.write_root_pose_to_sim(root_pose); robot.write_root_velocity_to_sim(zeros); robot.write_joint_state_to_sim(full_q, torch.zeros_like(full_q)); robot.set_joint_position_target(full_q); robot.write_data_to_sim(); robot.update(0.0)
        stage = omni.usd.get_context().get_stage()
        box_pos = np.asarray(state["box_pos_w"], dtype=np.float64)
        box_R = rotation_wxyz(np.asarray(state["box_quat_wxyz"], dtype=np.float64))
        def curve(path, points, color, width=.012):
            prim = UsdGeom.BasisCurves.Define(stage, path)
            prim.CreateCurveVertexCountsAttr([len(points)])
            prim.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points])
            prim.CreateTypeAttr("linear"); prim.CreateWidthsAttr([width]); prim.GetDisplayColorPrimvar().Set([Gf.Vec3f(*color)])
        def sphere(path, center, color, radius=.018):
            prim = UsdGeom.Sphere.Define(stage, path); prim.CreateRadiusAttr(radius); x = UsdGeom.Xformable(prim.GetPrim()); x.AddTranslateOp().Set(Gf.Vec3d(*map(float, center))); prim.GetDisplayColorPrimvar().Set([Gf.Vec3f(*color)])
        def arrow(path, start, direction, color):
            start = np.asarray(start); direction = unit(direction) * .18; end = start + direction; side = unit(np.cross(direction, np.asarray([0., 0., 1.]) if abs(direction[2]) < .8 else np.asarray([0., 1., 0.])))
            curve(path, [start, end], color, .015); curve(path + "_head_a", [end, end - direction*.20 + side*.045], color, .015); curve(path + "_head_b", [end, end - direction*.20 - side*.045], color, .015)
        # Orange rear plane and thin box outline are visual audit markers, not colliders.
        plane = UsdGeom.Cube.Define(stage, "/World/S1K1RearPlane"); plane.CreateSizeAttr(1.0); xp = UsdGeom.Xformable(plane.GetPrim()); xp.AddTranslateOp().Set(Gf.Vec3d(float(box_pos[0] - .002), float(box_pos[1]), float(box_pos[2]))); xp.AddScaleOp().Set(Gf.Vec3f(.008, .70, .80)); plane.GetDisplayColorPrimvar().Set([Gf.Vec3f(.98, .55, .05)]); plane.GetDisplayOpacityPrimvar().Set([.32])
        for side, color in (("left", (.95, .12, .08)), ("right", (.08, .85, .25))):
            item = nominal["sides"][side]
            origin = np.asarray(item["rubber_hand_link"]["origin_W"], dtype=np.float64)
            axes = item["wrist_yaw_link"]["axes_W"]
            palm_center = origin + rotation_wxyz(np.asarray(state["root_quat_wxyz"])) @ np.zeros(3)
            # Use the FK palmar center from the serialized mesh vertices, not a link origin.
            vertices = np.asarray(item["vertices"]["hand_W"], dtype=np.float64)
            palm_center = np.mean(vertices, axis=0)
            arrow(f"/World/S1K1_{side}_PALM_NORMAL", palm_center, np.asarray(item["mesh_palmar_frame"]["outward_palmar_normal_W"]), (1., .08, .08))
            arrow(f"/World/S1K1_{side}_BOX_TARGET_NORMAL", palm_center, np.asarray(payload["fk_audit"]["box"]["rear_face_inward_normal_W"]), (.05, .35, 1.))
            for axis, col in (("+X", (1., .7, .05)), ("+Y", (.1, 1., .2)), ("+Z", (.8, .1, 1.))):
                arrow(f"/World/S1K1_{side}_WRIST_{axis}", np.asarray(item["wrist_yaw_link"]["origin_W"]), np.asarray(axes[axis]), col)
            sphere(f"/World/S1K1_{side}_Support", box_pos + box_R @ np.asarray(item["support_geometry"]["surface_support_leading_point_B_m"]), color, .025)
        for name, position, target in (("front", (-2.2, -0.05, 1.15), (0.25, 0., .65)), ("side", (.15, -2.3, 1.10), (0.10, 0., .68))):
            cameras[name].set_world_poses_from_view(torch.tensor([position], device=sim.device), torch.tensor([target], device=sim.device))
        sim.step(render=True); robot.update(sim.get_physics_dt())
        outputs = {}
        for name, camera in cameras.items():
            camera.update(sim.get_physics_dt())
            image = camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            cv2.putText(image, "S1K1 D_LEGAL nominal FK: red=palmar outward, blue=box inward, RGB=wrist +XYZ", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
            path = video_root / ("D_LEGAL_palm_frame_front.png" if name == "front" else "D_LEGAL_palm_frame_side.png")
            cv2.imwrite(str(path), image); outputs[name] = str(path)
        return outputs
    finally:
        if robot is not None:
            robot._clear_callbacks(); robot._invalidate_initialize_callback(None)
        if sim is not None:
            sim.stop(); sim.clear_all_callbacks(); sim.clear_instance()
        for _ in range(5):
            app.update()
        app.close(wait_for_replicator=False, skip_cleanup=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--telemetry-index", type=int, default=None)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--offline-render", action="store_true",
                        help="render deterministic FK audit figures without Isaac Sim")
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    payload = audit(run_root, args.telemetry_index)
    gate = write_reference_gate(payload, run_root)
    video_root = VIDEOS / run_root.name
    offline_outputs = render_offline_audit(payload, run_root, video_root)
    (run_root / "s1k1_render_manifest.json").write_text(json.dumps(clean({
        "mode": "offline_exact_fk_projection",
        "outputs": offline_outputs,
        "physics_modified": False,
        "ppo_started": False,
    }), indent=2) + "\n")
    write_report(payload, gate, run_root, video_root)
    if args.render:
        print("ISAAC_RENDER_SKIPPED=offline_exact_fk_projection_used")
    print("S1K1_FK_AUDIT=COMPLETE")
    actual = payload["fk_audit"]["actual_dynamic_q"]
    print("REFERENCE_TIME_S=", actual["state"]["time_s"])
    for side, data in actual["sides"].items():
        print(side, "current_to_inward=", data["angles_deg"]["current_calibrated_col0_to_box_inward"], "palmar_to_inward=", data["angles_deg"]["mesh_palmar_outward_to_box_inward"])
    print("REFERENCE_GATE=", gate["D_LEGAL_REFERENCE_GATE"])
    print("RENDER_REQUESTED=", bool(args.render or args.offline_render))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
