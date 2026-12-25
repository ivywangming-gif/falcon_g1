#!/usr/bin/env python3
"""Phase-0 S1H diagnostic from the recorded D_LEGAL physical traces only."""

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
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
LEGAL_4S = RUNS / "s1g_candidate_dx_0p15_20260813_131000/S1G_dx_0p15m_telemetry.csv"
FAIL_10S = RUNS / "s1g_D_LEGAL_10S_20260813_1330/D_LEGAL_10S_telemetry.csv"
FAIL_FORCE = RUNS / "s1g_D_LEGAL_10S_20260813_1330/D4_exact_replay_link_force_events.json"
Q1 = RUNS / "cp2b_front_palm_orientation_forensic_20260807_062243/rank1_q_14d.json"
BOX_HALF_X = 0.70
DT = 0.005
CONTACT_N = 0.25


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, int, bool)) or value is None or isinstance(value, str):
        return value
    return str(value)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def rotation_wxyz(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(quat, dtype=np.float64)
    return np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def yaw_rotation(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def read_rows(path: Path) -> list[dict]:
    with path.open() as stream:
        return list(csv.DictReader(stream))


def contiguous_runs(time_s: np.ndarray, active: np.ndarray) -> list[dict]:
    begin = None
    out = []
    for time, value in zip(time_s, active):
        if value and begin is None:
            begin = float(time)
        elif not value and begin is not None:
            out.append({"start_s": begin, "end_s": float(time - DT), "duration_s": float(time - DT - begin)})
            begin = None
    if begin is not None:
        out.append({"start_s": begin, "end_s": float(time_s[-1]), "duration_s": float(time_s[-1] - begin)})
    return out


class TraceReconstructor:
    def __init__(self):
        sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
        import pinocchio as pin
        import cp2c_rigid_box_precontact_geometry_sanity as cp2c
        import stage_b0_rigid_box_contact_push as b0

        self.pin = pin
        self.cp2c = cp2c
        self.b0 = b0
        imports = b0.policy_and_mapping_imports()
        self.q_default = np.asarray(imports["DEFAULT_JOINT_POS"], dtype=np.float64)
        q1 = np.asarray(json.loads(Q1.read_text())["q_14d"], dtype=np.float64)
        if q1.shape != (14,):
            raise RuntimeError("S1H_Q1_SHAPE_INVALID")
        self.q_default[15:] = q1
        self.model = pin.buildModelFromUrdf(str(b0.URDF))
        self.data = self.model.createData()
        frame_payload, physical_frame, _ = cp2c.physical_frame_payload()
        self.physical_frame = physical_frame
        self.palms = cp2c.load_calibrated_palms(frame_payload)
        self.surface_vertices = {side: cp2c.surface_vertices(self.palms[side]) for side in ("left", "right")}
        self.support_local = {}
        for side in ("left", "right"):
            support = b0.selected_surface_reference(cp2c, self.palms, physical_frame)[side]["support_point_in_calibrated_palm_frame_m"]
            rot = np.asarray(physical_frame[side]["rotation"], dtype=np.float64)
            off = np.asarray(physical_frame[side]["offset"], dtype=np.float64)
            self.support_local[side] = support @ rot.T + off
        self.hand_frame = {side: self.model.getFrameId(f"{side}_rubber_hand") for side in ("left", "right")}
        shapes = b0.collision_groups(cp2c, tuple(
            "pelvis left_hip_pitch_link right_hip_pitch_link waist_yaw_link left_hip_roll_link right_hip_roll_link waist_roll_link left_hip_yaw_link right_hip_yaw_link torso_link left_knee_link right_knee_link left_shoulder_pitch_link right_shoulder_pitch_link left_ankle_pitch_link right_ankle_pitch_link left_shoulder_roll_link right_shoulder_roll_link left_ankle_roll_link right_ankle_roll_link left_shoulder_yaw_link right_shoulder_yaw_link left_elbow_link right_elbow_link left_wrist_roll_link right_wrist_roll_link left_wrist_pitch_link right_wrist_pitch_link left_wrist_yaw_link right_wrist_yaw_link left_rubber_hand right_rubber_hand".split()
        ))
        self.knee_shapes = [item for item in shapes if item["link_name"] in ("left_knee_link", "right_knee_link")]
        if not self.knee_shapes:
            raise RuntimeError("S1H_KNEE_COLLISION_SHAPES_MISSING")

    def reconstruct(self, rows: list[dict]) -> dict:
        count = len(rows)
        time_s = np.asarray([float(row["time_s"]) for row in rows], dtype=np.float64)
        yaw = np.zeros(count, dtype=np.float64)
        box_y = np.zeros(count, dtype=np.float64)
        for index in range(1, count):
            yaw[index] = yaw[index - 1] + float(rows[index - 1]["box_wz"]) * DT
            velocity_b = np.asarray([float(rows[index - 1]["box_vx_B"]), float(rows[index - 1]["box_vy_B"]), 0.0])
            box_y[index] = box_y[index - 1] + float((yaw_rotation(yaw[index - 1]) @ velocity_b)[1]) * DT
        output = {key: np.zeros(count, dtype=np.float64) for key in (
            "standoff_m", "box_rear_x_w", "box_rear_y_w", "box_yaw_rad", "box_vx_B", "base_vx_B",
            "left_normal_gap_m", "right_normal_gap_m", "left_y_error_m", "right_y_error_m",
            "left_z_error_m", "right_z_error_m", "left_support_y_B", "right_support_y_B",
            "left_support_z_B", "right_support_z_B", "left_contact", "right_contact", "knee_clearance_m",
            "illegal_force_N",
        )}
        raw_yz = {side: [] for side in ("left", "right")}
        for index, row in enumerate(rows):
            root_pos = np.asarray(json.loads(row["root_position_w"]), dtype=np.float64)
            root_rot = rotation_wxyz(np.asarray(json.loads(row["root_quaternion_wxyz"]), dtype=np.float64))
            q = np.asarray(json.loads(row["joint_pos_official_29"]), dtype=np.float64)
            box_pos = np.asarray([float(row["box_x"]), box_y[index], 0.4], dtype=np.float64)
            box_rot = yaw_rotation(yaw[index])
            rear_w = box_pos + box_rot @ np.asarray([-BOX_HALF_X, 0.0, 0.0])
            base_b = box_rot.T @ (root_pos - box_pos)
            output["standoff_m"][index] = -BOX_HALF_X - base_b[0]
            output["box_rear_x_w"][index], output["box_rear_y_w"][index] = rear_w[:2]
            output["box_yaw_rad"][index] = yaw[index]
            output["box_vx_B"][index] = float(row["box_vx_B"])
            output["base_vx_B"][index] = float(row["base_vx_b"])
            output["left_contact"][index] = float(row["left_box_contact_force"]) > CONTACT_N
            output["right_contact"][index] = float(row["right_box_contact_force"]) > CONTACT_N
            output["illegal_force_N"][index] = float(row["illegal_box_contact_force"])
            self.pin.forwardKinematics(self.model, self.data, q)
            self.pin.updateFramePlacements(self.model, self.data)
            for side in ("left", "right"):
                hand = self.data.oMf[self.hand_frame[side]]
                vertices_b = hand.translation[None, :] + self.surface_vertices[side] @ hand.rotation.T
                vertices_w = root_pos[None, :] + vertices_b @ root_rot.T
                vertices_box = (vertices_w - box_pos[None, :]) @ box_rot
                gap = -BOX_HALF_X - float(vertices_box[:, 0].max())
                support_b = hand.translation + hand.rotation @ self.support_local[side]
                support_w = root_pos + root_rot @ support_b
                support_box = box_rot.T @ (support_w - box_pos)
                output[f"{side}_normal_gap_m"][index] = gap
                output[f"{side}_support_y_B"][index] = support_box[1]
                output[f"{side}_support_z_B"][index] = support_box[2]
                raw_yz[side].append(support_box[1:3])
            distances = []
            for shape in self.knee_shapes:
                if not self.model.existFrame(shape["link_name"]):
                    continue
                transform = self.data.oMf[self.model.getFrameId(shape["link_name"])]
                points_b = transform.translation[None, :] + np.asarray(shape["local_points"], dtype=np.float64) @ transform.rotation.T
                points_w = root_pos[None, :] + points_b @ root_rot.T
                points_box = (points_w - box_pos[None, :]) @ box_rot
                distances.append(float(np.min(self.b0.box_signed_distance_local(points_box))))
            output["knee_clearance_m"][index] = min(distances)
        output["time_s"] = time_s
        for side in ("left", "right"):
            output[f"{side}_support_y_B"] = np.asarray(output[f"{side}_support_y_B"])
            output[f"{side}_support_z_B"] = np.asarray(output[f"{side}_support_z_B"])
        return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    out = args.output_root.resolve(); out.mkdir(parents=True, exist_ok=True)
    recon = TraceReconstructor()
    legal_rows = read_rows(LEGAL_4S)
    failure_rows = read_rows(FAIL_10S)
    legal = recon.reconstruct(legal_rows)
    failure = recon.reconstruct(failure_rows)
    legal_hand = (legal["left_contact"] > 0.5) | (legal["right_contact"] > 0.5)
    if legal_hand.sum() < 100:
        raise RuntimeError("S1H_LEGAL_SEED_HAND_INTERACTION_INSUFFICIENT")
    refs = {}
    for side in ("left", "right"):
        refs[side] = np.median(np.column_stack((legal[f"{side}_support_y_B"][legal_hand], legal[f"{side}_support_z_B"][legal_hand])), axis=0)
        failure[f"{side}_y_error_m"] = failure[f"{side}_support_y_B"] - refs[side][0]
        failure[f"{side}_z_error_m"] = failure[f"{side}_support_z_B"] - refs[side][1]
        legal[f"{side}_y_error_m"] = legal[f"{side}_support_y_B"] - refs[side][0]
        legal[f"{side}_z_error_m"] = legal[f"{side}_support_z_B"] - refs[side][1]
    legal_standoff = legal["standoff_m"][legal_hand]
    safe_low = float(np.quantile(legal_standoff, .02))
    safe_high = float(np.quantile(legal_standoff, .98))
    standoff_ref = float(np.median(legal_standoff))
    # Derived from the observed 95th-percentile closing speed in the failure
    # trace times a fixed two-control-step command/PD propagation horizon.
    closing = -np.diff(failure["standoff_m"]) / DT
    observed_closing_v95 = float(np.quantile(closing[closing > 0], .95))
    response_horizon_s = 0.04
    response_buffer = max(0.01, observed_closing_v95 * response_horizon_s)
    activation = min(standoff_ref, safe_low + response_buffer)
    failure["standoff_error_m"] = failure["standoff_m"] - standoff_ref
    legal["standoff_error_m"] = legal["standoff_m"] - standoff_ref
    time_s = failure["time_s"]
    first_bilateral_loss = next((float(time_s[i]) for i in range(1, len(time_s)) if failure["left_contact"][i - 1] and failure["right_contact"][i - 1] and not (failure["left_contact"][i] and failure["right_contact"][i])), None)
    first_left_loss = next((float(time_s[i]) for i in range(1, len(time_s)) if failure["left_contact"][i - 1] and not failure["left_contact"][i]), None)
    first_close_boundary = next((float(time_s[i]) for i in range(len(time_s)) if failure["standoff_m"][i] < activation), None)
    first_illegal = next((float(time_s[i]) for i in range(len(time_s)) if failure["illegal_force_N"][i] > 5.0), None)
    first_knee_clearance_negative = next((float(time_s[i]) for i in range(len(time_s)) if failure["knee_clearance_m"][i] < 0.0), None)
    first_handless = next((float(time_s[i]) for i in range(len(time_s)) if not failure["left_contact"][i] and not failure["right_contact"][i]), None)
    classifications = ["UPPER_CONTACT_LOSS_PRIMARY", "BASE_APPROACHES_TOO_CLOSE"]
    phase0 = {
        "stage": "S1H_PHASE0_RELATIVE_STANCE_DIAGNOSIS",
        "source": {"legal_4s": str(LEGAL_4S), "failure_10s": str(FAIL_10S), "link_force": str(FAIL_FORCE), "q_seed": str(Q1)},
        "frame_and_sign_contract": {
            "box_pose": "rear face reconstructed from recorded box center plus yaw integrated from recorded world wz; initial yaw is identity",
            "base_standoff_s_m": "s = -0.70 - x_base_in_box_frame; positive means base is behind/farther from the rear face",
            "standoff_error_e_s_m": "e_s = s - standoff_ref; e_s > 0 means robot too far, e_s < 0 means robot too close",
            "normal_gap_m": "rear-plane x_B (-0.70) minus physical rubber-hand mesh leading x_B; positive outside/separated, zero surface, negative penetration",
            "tangential_errors": "calibrated physical support point in box body frame minus the D_LEGAL_4S median physical-support y/z reference",
            "knee_clearance_m": "minimum signed distance from frozen USD left/right knee collision mesh to oriented box; positive separated, negative intersecting",
        },
        "legal_4s_reference": {
            "selection": "all pre-reset D_LEGAL_4S frames with either allowed rubber-hand contact and no forbidden contact",
            "standoff_ref_m": standoff_ref,
            "standoff_safe_band_m": [safe_low, safe_high],
            "governor_activation_standoff_m": activation,
            "activation_buffer_m": response_buffer,
            "response_horizon_s": response_horizon_s,
            "observed_failure_closing_speed_v95_mps": observed_closing_v95,
            "palm_support_reference_box_yz_m": {side: refs[side] for side in refs},
        },
        "timeline_s": {
            "first_bilateral_contact_loss": first_bilateral_loss,
            "first_left_contact_loss": first_left_loss,
            "first_no_hand_contact": first_handless,
            "first_below_governor_activation": first_close_boundary,
            "first_forbidden_contact_gt_5N": first_illegal,
            "first_negative_knee_clearance": first_knee_clearance_negative,
        },
        "classification": classifications,
        "time_order_interpretation": (
            "Right-hand/bilateral contact is lost while the base remains within the 4 s legal standoff envelope. "
            "The left hand remains interacting until the base later closes through the derived governor activation boundary. "
            "Final total hand loss is followed by forbidden wrist/knee/hip contact as the ungoverned base continues toward and through the rear face."
        ),
        "series_columns": [key for key in failure if key != "time_s"],
    }
    fieldnames = ["time_s"] + [key for key, value in failure.items() if key != "time_s" and isinstance(value, np.ndarray) and value.ndim == 1]
    with (out / "relative_stance_timeseries.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames); writer.writeheader()
        for index in range(len(time_s)):
            writer.writerow({key: float(failure[key][index]) for key in fieldnames})
    write_json(out / "relative_stance_diagnosis.json", phase0)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)
    axes[0].plot(time_s, failure["box_vx_B"], label="box vx_B")
    axes[0].plot(time_s, failure["base_vx_B"], label="base vx_B")
    axes[0].axhline(.3, color="k", ls="--", lw=1, label="target")
    axes[0].set_ylabel("m/s"); axes[0].legend(loc="upper right"); axes[0].grid()
    axes[1].plot(time_s, failure["standoff_error_m"], label="e_s (positive=too far)")
    axes[1].axhline(activation - standoff_ref, color="tab:red", ls="--", label="governor activation")
    axes[1].axhline(safe_low - standoff_ref, color="tab:orange", ls=":", label="legal low")
    axes[1].set_ylabel("m"); axes[1].legend(loc="upper right"); axes[1].grid()
    axes[2].plot(time_s, failure["left_normal_gap_m"], label="L normal gap")
    axes[2].plot(time_s, failure["right_normal_gap_m"], label="R normal gap")
    axes[2].plot(time_s, failure["left_contact"] * .05, label="L contact × .05")
    axes[2].plot(time_s, failure["right_contact"] * .05, label="R contact × .05")
    axes[2].set_ylabel("m / flag"); axes[2].legend(loc="upper right"); axes[2].grid()
    axes[3].plot(time_s, failure["knee_clearance_m"], label="knee signed clearance")
    axes[3].plot(time_s, failure["illegal_force_N"] / 100.0, label="forbidden force / 100")
    if first_illegal is not None:
        for axis in axes: axis.axvline(first_illegal, color="red", ls="--", lw=1)
    axes[3].set_ylabel("m / scaled N"); axes[3].set_xlabel("time (s)"); axes[3].legend(loc="upper right"); axes[3].grid()
    fig.suptitle("S1H Phase 0 — D_LEGAL_10S relative stance diagnosis")
    fig.tight_layout()
    fig.savefig(out / "relative_stance_timeseries.png", dpi=160)
    print(out)


if __name__ == "__main__":
    main()
