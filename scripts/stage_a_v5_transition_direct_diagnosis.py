#!/usr/bin/env python3
"""Stage-A V5 transition-versus-steady-pushing-gait diagnosis.

This is intentionally a no-training, no-box, no-force program.  It launches
two isolated instances of the trusted IsaacLab evaluator, each driven by the
frozen official FALCON ONNX and the accepted Z072_BETA06 direct references:

* ``existing_transition``: q0 -> 2.5 s smooth upper/waist reference shift;
* ``direct_final_reset``: the accepted full static q is written at reset.

Both command vx=.3 from their first physics step.  The actor observes the
real custom 575-D reference channels; upper/waist residual actuation is held
at zero so that the diagnosis is about lower-gait compatibility rather than
the already-known OOD upper-residual path.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
OFFICIAL_ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
POSTURE = RUNS / "stage_a0_final_pushing_posture_selection_20260809_063251" / "stage_a0_final_pushing_posture_selection.json"
OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
JOINT_NAMES = (
    "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee", "right_ankle_pitch", "right_ankle_roll",
    "waist_yaw", "waist_roll", "waist_pitch",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow", "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
)
DEFAULT_Q29 = np.asarray(
    [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0, 0.0, 0.0, 0.0] + [0.0] * 14,
    dtype=np.float64,
)
DT = 0.005
TRANSITION_S = 2.5
ROOT_HEIGHT_M = 0.75


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def parse_cell(value: str) -> Any:
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="") as stream:
        return [{key: parse_cell(value) for key, value in row.items()} for row in csv.DictReader(stream)]


def quat_wxyz_to_xyzw(value: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(value, dtype=np.float64)
    return np.asarray((x, y, z, w), dtype=np.float64)


def smoothstep_derivative(time_s: float, duration_s: float) -> float:
    u = min(1.0, max(0.0, time_s / duration_s))
    return 6.0 * u * (1.0 - u) / duration_s


def hull(points: np.ndarray) -> np.ndarray:
    points = np.unique(np.asarray(points, dtype=np.float64), axis=0)
    if len(points) < 3:
        return points
    return points[ConvexHull(points).vertices]


def polygon_margin(point: np.ndarray, polygon: np.ndarray) -> float:
    if len(polygon) < 3:
        return float("nan")
    distances, signed = [], []
    for index in range(len(polygon)):
        a, b = polygon[index], polygon[(index + 1) % len(polygon)]
        edge = b - a
        length = max(float(np.linalg.norm(edge)), 1.0e-12)
        cross = edge[0] * (point[1] - a[1]) - edge[1] * (point[0] - a[0])
        signed.append(cross / length)
        distances.append(abs(cross) / length)
    return float(min(distances) if min(signed) >= -1.0e-9 else -min(distances))


@dataclass
class DynamicsModel:
    pin: Any
    model: Any
    data: Any
    geometry: Any
    geometry_data: Any
    joint_q: np.ndarray
    joint_v: np.ndarray
    foot_frame: dict[str, int]

    @classmethod
    def build(cls) -> "DynamicsModel":
        import pinocchio as pin

        model = pin.buildModelFromUrdf(str(URDF), pin.JointModelFreeFlyer())
        geometry = pin.buildGeomFromUrdf(model, str(URDF), pin.GeometryType.COLLISION, [str(URDF.parent)])
        joint_q, joint_v = [], []
        for name in JOINT_NAMES:
            joint_id = model.getJointId(f"{name}_joint")
            joint_q.append(model.joints[joint_id].idx_q)
            joint_v.append(model.joints[joint_id].idx_v)
        return cls(
            pin=pin, model=model, data=model.createData(), geometry=geometry,
            geometry_data=pin.GeometryData(geometry),
            joint_q=np.asarray(joint_q, dtype=np.int64), joint_v=np.asarray(joint_v, dtype=np.int64),
            foot_frame={side: model.getFrameId(f"{side}_ankle_roll_link") for side in ("left", "right")},
        )

    def qv(self, row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        q = self.pin.neutral(self.model)
        q[:3] = np.asarray(row["root_pos_w_m"], dtype=np.float64)
        q[3:7] = quat_wxyz_to_xyzw(np.asarray(row["root_quat_wxyz"], dtype=np.float64))
        q[self.joint_q] = np.asarray(row["q29_official_rad"], dtype=np.float64)
        v = np.zeros(self.model.nv, dtype=np.float64)
        v[:3] = np.asarray(row["root_lin_vel_b_mps"], dtype=np.float64)
        v[3:6] = np.asarray(row["root_ang_vel_b_rps"], dtype=np.float64)
        v[self.joint_v] = np.asarray(row["dq29_official_rps"], dtype=np.float64)
        return q, v

    def q_static(self, q29: np.ndarray) -> np.ndarray:
        q = self.pin.neutral(self.model)
        q[:3] = (0.0, 0.0, ROOT_HEIGHT_M)
        q[3:7] = (0.0, 0.0, 0.0, 1.0)
        q[self.joint_q] = np.asarray(q29, dtype=np.float64)
        return q

    def support_points(self, q: np.ndarray, active_sides: tuple[str, ...]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        self.pin.forwardKinematics(self.model, self.data, q)
        self.pin.updateFramePlacements(self.model, self.data)
        self.pin.updateGeometryPlacements(self.model, self.data, self.geometry, self.geometry_data, q)
        points, origins = [], {}
        for side in active_sides:
            origins[side] = self.data.oMf[self.foot_frame[side]].translation.copy()
            prefix = f"{side}_ankle_roll_link_"
            for index, geometry in enumerate(self.geometry.geometryObjects):
                if not geometry.name.startswith(prefix) or not hasattr(geometry.geometry, "radius"):
                    continue
                placement = self.geometry_data.oMg[index]
                radius = float(geometry.geometry.radius)
                bottom = placement.translation + placement.rotation @ np.asarray((0.0, 0.0, -radius))
                points.append(bottom[:2])
        return (np.asarray(points, dtype=np.float64), origins)

    def centroidal(self, q: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        com = np.asarray(self.pin.centerOfMass(self.model, self.data, q, v), dtype=np.float64).copy()
        dcom = np.asarray(self.data.vcom[0], dtype=np.float64).copy()
        h = self.pin.computeCentroidalMomentum(self.model, self.data, q, v)
        return com, dcom, np.asarray(h.angular, dtype=np.float64).copy()


def posture_candidate() -> dict[str, Any]:
    payload = json.loads(POSTURE.read_text())
    for entry in payload.get("ranked_candidates", []):
        candidate = entry.get("candidate", entry)
        if candidate.get("candidate_id") == "Z072_BETA06":
            full = np.asarray(candidate["full_q_29d"], dtype=np.float64)
            if full.shape != (29,):
                raise RuntimeError("Z072_BETA06_FULL_Q_INVALID")
            return candidate
    raise RuntimeError("Z072_BETA06_NOT_FOUND")


def run_rollout(run_root: Path, mode: str, *, duration_s: float, seed: int) -> dict[str, Any]:
    label = f"v5_{mode}"
    target = run_root / "raw_rollouts" / mode
    command = [
        sys.executable, str(REPO / "scripts/stage_a_no_box_evaluator.py"),
        "--run-root", str(target), "--label", label,
        "--policy-onnx", str(OFFICIAL_ONNX), "--posture-id", "Z072_BETA06",
        "--v5-diagnostic-mode", mode, "--v5-transition-s", str(TRANSITION_S),
        "--v5-duration-s", str(duration_s), "--vx", "0.3", "--vy", "0", "--wz", "0",
        "--views", "side,overview", "--seed", str(seed), "--allow-partial-report",
    ]
    log = run_root / "logs" / f"{mode}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as stream:
        outcome = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
    report = target / f"{label}.json"
    if not report.is_file():
        raise RuntimeError(f"V5_ROLLOUT_REPORT_MISSING:{mode}:exit={outcome.returncode}:{log}")
    payload = json.loads(report.read_text())
    return {
        "mode": mode, "exit_code": int(outcome.returncode), "log": str(log),
        "report": payload, "telemetry_csv": str(target / f"{label}_telemetry.csv"),
        "videos": payload.get("videos", {}),
    }


def analyze(rows: list[dict[str, Any]], dynamics: DynamicsModel, candidate: dict[str, Any], mode: str) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, Any]]]:
    if not rows:
        raise RuntimeError(f"EMPTY_TELEMETRY:{mode}")
    indices = np.arange(0, len(rows), 5, dtype=np.int64)  # 40 Hz is sufficient for the diagnostic plots.
    samples: dict[str, list[Any]] = {key: [] for key in (
        "time_s", "com", "dcom", "cam", "capture", "support_margin", "capture_margin", "root", "root_vx", "foot_left", "foot_right", "slip", "contact_left", "contact_right", "href_cam",
    )}
    q_target = np.asarray(candidate["full_q_29d"], dtype=np.float64)
    for index in indices:
        row = rows[int(index)]
        q, v = dynamics.qv(row)
        com, dcom, cam = dynamics.centroidal(q, v)
        omega = math.sqrt(9.81 / max(float(com[2]), 0.05))
        capture = com[:2] + dcom[:2] / omega
        contacts = row["foot_contact_state"]
        active = tuple(side for side in ("left", "right") if bool(contacts[side])) or ("left", "right")
        points, origins = dynamics.support_points(q, active)
        polygon = hull(points)
        support_margin = polygon_margin(com[:2], polygon)
        capture_margin = polygon_margin(capture, polygon)
        href_cam = np.full(3, np.nan, dtype=np.float64)
        if mode == "existing_transition":
            t = float(row["time_s"])
            alpha = 3.0 * min(1.0, t / TRANSITION_S) ** 2 - 2.0 * min(1.0, t / TRANSITION_S) ** 3
            ref_q = np.asarray(row["q29_official_rad"], dtype=np.float64).copy()
            ref_q[14:] = alpha * q_target[14:]
            ref_v = v.copy()
            ref_v[dynamics.joint_v[14:]] = smoothstep_derivative(t, TRANSITION_S) * q_target[14:]
            ref_q_free = q.copy()
            ref_q_free[dynamics.joint_q] = ref_q
            _, _, href_cam = dynamics.centroidal(ref_q_free, ref_v)
        samples["time_s"].append(float(row["time_s"]))
        samples["com"].append(com)
        samples["dcom"].append(dcom)
        samples["cam"].append(cam)
        samples["capture"].append(capture)
        samples["support_margin"].append(support_margin)
        samples["capture_margin"].append(capture_margin)
        samples["root"].append(np.asarray(row["root_pos_w_m"], dtype=np.float64))
        samples["root_vx"].append(float(row["vx_mps"]))
        samples["foot_left"].append(np.asarray(row["foot_position_w_m"]["left"], dtype=np.float64))
        samples["foot_right"].append(np.asarray(row["foot_position_w_m"]["right"], dtype=np.float64))
        samples["slip"].append(float(row["foot_slip_mps"]))
        samples["contact_left"].append(bool(contacts["left"]))
        samples["contact_right"].append(bool(contacts["right"]))
        samples["href_cam"].append(href_cam)
    trace = {key: np.asarray(value) for key, value in samples.items()}
    # ``existing_transition`` has a meaningful post-transition steady window
    # starting at 2.5 s.  A direct reset has no transition by construction.
    # If it falls before 2.5 s, keep the evidence over its actual available
    # trace rather than labelling a reversed [2.5, end] interval as steady.
    if mode == "existing_transition":
        comparison = trace["time_s"] >= TRANSITION_S
        comparison_label = "post_transition_steady"
        requested_window_start = TRANSITION_S
    else:
        comparison = np.ones(len(trace["time_s"]), dtype=bool)
        comparison_label = "direct_final_from_reset"
        requested_window_start = 0.0
    if not np.any(comparison):
        comparison = np.ones(len(trace["time_s"]), dtype=bool)
        comparison_label += "_trace_fallback"
    comparison_root = trace["root"][comparison]
    finite_margin = trace["support_margin"][np.isfinite(trace["support_margin"])]
    finite_cp_margin = trace["capture_margin"][np.isfinite(trace["capture_margin"])]
    href = trace["href_cam"]
    static_q0 = dynamics.q_static(DEFAULT_Q29)
    static_final = dynamics.q_static(q_target)
    static_delta_com = np.asarray(
        dynamics.pin.centerOfMass(dynamics.model, dynamics.data, static_final)
        - dynamics.pin.centerOfMass(dynamics.model, dynamics.data, static_q0), dtype=np.float64
    )
    summary = {
        "samples": int(len(trace["time_s"])),
        "comparison_window_label": comparison_label,
        "requested_window_start_s": float(requested_window_start),
        "window_for_direct_comparison_s": [
            float(trace["time_s"][comparison][0]), float(trace["time_s"][comparison][-1])
        ],
        "delta_x_steady_m": float(comparison_root[-1, 0] - comparison_root[0, 0]),
        "mean_vx_steady_mps": float(np.mean(trace["root_vx"][comparison])),
        "min_root_z_m": float(np.min(trace["root"][:, 2])),
        "max_abs_cam_Nms": [float(np.max(np.abs(trace["cam"][:, axis]))) for axis in range(3)],
        "min_com_support_margin_m": float(np.min(finite_margin)) if finite_margin.size else None,
        "min_capture_support_margin_m": float(np.min(finite_cp_margin)) if finite_cp_margin.size else None,
        "max_foot_slip_mps": float(np.max(trace["slip"])),
        "static_delta_com_final_minus_q0_m": static_delta_com,
        "static_com_provenance": "Pinocchio free-flyer G1 URDF at root z=.75; q0 default and accepted Z072_BETA06 full q",
        "H_ref_transition_definition": "q_ref uses actual lower/root state, target upper+waist smoothstep reference, and analytic upper/waist reference velocity; H_ref=A_G(q_ref) qdot_ref",
        "H_ref_peak_roll_CAM_Nms": float(np.nanmax(np.abs(href[:, 0]))) if np.isfinite(href).any() else None,
        "H_ref_peak_pitch_CAM_Nms": float(np.nanmax(np.abs(href[:, 1]))) if np.isfinite(href).any() else None,
    }
    foot_events: list[dict[str, Any]] = []
    for side, key in (("left", "contact_left"), ("right", "contact_right")):
        state = trace[key].astype(bool)
        touchdown = np.flatnonzero(state & ~np.r_[False, state[:-1]])
        for index in touchdown:
            foot = trace[f"foot_{side}"][index]
            cp = trace["capture"][index]
            foot_events.append({
                "mode": mode, "side": side, "event": "touchdown", "time_s": float(trace["time_s"][index]),
                "capture_x_m": float(cp[0]), "capture_y_m": float(cp[1]),
                "foot_x_m": float(foot[0]), "foot_y_m": float(foot[1]),
                "foot_minus_capture_xy_m": float(np.linalg.norm(foot[:2] - cp)),
                "capture_support_margin_m": float(trace["capture_margin"][index]),
            })
    return summary, trace, foot_events


def plot(run_root: Path, traces: dict[str, dict[str, np.ndarray]]) -> list[Path]:
    plots = run_root / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    colors = {"existing_transition": "#d95f02", "direct_final_reset": "#1b9e77"}
    fig, axes = plt.subplots(3, 2, figsize=(14, 11), sharex=True)
    for mode, trace in traces.items():
        color = colors[mode]
        t = trace["time_s"]
        axes[0, 0].plot(t, trace["com"][:, 0], label=mode, color=color)
        axes[0, 1].plot(t, trace["com"][:, 1], label=mode, color=color)
        axes[1, 0].plot(t, trace["cam"][:, 0], label=f"{mode} Lx roll", color=color, linestyle="-")
        axes[1, 0].plot(t, trace["cam"][:, 1], label=f"{mode} Ly pitch", color=color, linestyle="--")
        axes[1, 1].plot(t, trace["capture_margin"], label=mode, color=color)
        axes[2, 0].plot(t, trace["root_vx"], label=mode, color=color)
        axes[2, 1].plot(t, trace["support_margin"], label=mode, color=color)
    for axis in axes.flat:
        axis.axvline(TRANSITION_S, color="0.4", linewidth=0.8, linestyle=":")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    axes[0, 0].set_ylabel("CoM x [m]")
    axes[0, 1].set_ylabel("CoM y [m]")
    axes[1, 0].set_ylabel("centroidal angular momentum [N m s]")
    axes[1, 1].set_ylabel("capture-point support margin [m]")
    axes[2, 0].set_ylabel("base vx [m/s]")
    axes[2, 1].set_ylabel("CoM support margin [m]")
    axes[2, 0].set_xlabel("time [s]"); axes[2, 1].set_xlabel("time [s]")
    fig.suptitle("V5 transition-versus-direct-final-reset diagnostic (vertical line = 2.5 s)")
    fig.tight_layout()
    first = plots / "transition_direct_com_cam_capture.png"
    fig.savefig(first, dpi=160); plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    for mode, trace in traces.items():
        color = colors[mode]
        t = trace["time_s"]
        axes[0].plot(t, trace["capture"][:, 0], color=color, label=f"{mode} capture x")
        axes[0].plot(t, trace["foot_left"][:, 0], color=color, linestyle="--", label=f"{mode} L foot x")
        axes[0].plot(t, trace["foot_right"][:, 0], color=color, linestyle=":", label=f"{mode} R foot x")
        axes[1].plot(t, trace["slip"], color=color, label=f"{mode} foot slip")
    for axis in axes:
        axis.axvline(TRANSITION_S, color="0.4", linewidth=0.8, linestyle=":")
        axis.grid(alpha=0.25); axis.legend(fontsize=8)
    axes[0].set_ylabel("world x [m]"); axes[1].set_ylabel("slip proxy [m/s]"); axes[1].set_xlabel("time [s]")
    fig.tight_layout()
    second = plots / "transition_direct_foot_capture.png"
    fig.savefig(second, dpi=160); plt.close(fig)
    return [first, second]


def classify(existing: dict[str, Any], direct: dict[str, Any], reports: dict[str, dict[str, Any]]) -> str:
    def bad(item: dict[str, Any], report: dict[str, Any]) -> bool:
        return bool(report.get("fall")) or float(item["delta_x_steady_m"]) <= 0.0 or float(item["mean_vx_steady_mps"]) <= 0.0

    transition_bad = bad(existing, reports["existing_transition"])
    direct_bad = bad(direct, reports["direct_final_reset"])
    direct_positive = not direct_bad and float(direct["delta_x_steady_m"]) > 0.05 and float(direct["mean_vx_steady_mps"]) > 0.03
    if direct_positive and transition_bad:
        return "TRANSITION_DOMINANT"
    if direct_bad:
        return "STEADY_PUSH_GAIT_DOMINANT"
    return "BOTH"


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    existing = payload["analysis"]["existing_transition"]
    direct = payload["analysis"]["direct_final_reset"]
    lines = [
        "# Stage-A V5 transition versus steady pushing-gait diagnosis",
        "",
        f"`RUN_ROOT={payload['run_root']}`",
        "",
        "Both runs used the frozen official ONNX, genuine custom 575-D reference observations, direct upper/waist PD references, no box, and no force. `existing_transition` changes only the upper/waist reference with the prescribed 2.5 s smoothstep; `direct_final_reset` writes the previously accepted full static q at reset.",
        "",
        "| run | comparison window | Δx (m) | mean vx (m/s) | min root z (m) | min CP margin (m) | max |CAM| (Nms) | fall |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for name, item in (("existing_transition", existing), ("direct_final_reset", direct)):
        report = payload["rollouts"][name]["report"]
        lines.append(
            f"| {name} | {item['comparison_window_label']} {item['window_for_direct_comparison_s']} | {item['delta_x_steady_m']:.4f} | {item['mean_vx_steady_mps']:.4f} | {item['min_root_z_m']:.4f} | {item['min_capture_support_margin_m'] if item['min_capture_support_margin_m'] is not None else float('nan'):.4f} | {max(item['max_abs_cam_Nms']):.3f} | {report.get('fall')} |"
        )
    lines.extend([
        "",
        f"`Delta_CoM_final_minus_q0_m={existing['static_delta_com_final_minus_q0_m']}`",
        f"`H_ref_peak_roll_CAM_Nms={existing['H_ref_peak_roll_CAM_Nms']}`",
        f"`H_ref_peak_pitch_CAM_Nms={existing['H_ref_peak_pitch_CAM_Nms']}`",
        "",
        f"`FAILURE_CLASSIFICATION={payload['failure_classification']}`",
    ])
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--duration-s", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=35)
    parser.add_argument(
        "--analyze-only", action="store_true",
        help="Regenerate analysis from existing raw telemetry without launching IsaacLab.",
    )
    args = parser.parse_args()
    run_root = args.run_root or RUNS / f"stage_a_v5_moe_pushing_locomotion_expert_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    run_root = run_root.resolve()
    if abs(float(args.duration_s) - 10.0) < 1.0e-12:
        pass
    elif args.duration_s <= TRANSITION_S + 1.0:
        raise ValueError("duration must exceed 2.5 s transition by at least 1 s")
    if not OFFICIAL_ONNX.is_file() or sha256(OFFICIAL_ONNX) != OFFICIAL_SHA:
        raise RuntimeError("FROZEN_OFFICIAL_ONNX_PROVENANCE_FAILED")
    candidate = posture_candidate()
    write_json(run_root / "contract.json", {
        "label": "STAGE_A_V5_TRANSITION_VS_STEADY_DIAGNOSIS",
        "official_onnx": str(OFFICIAL_ONNX), "official_onnx_sha256": OFFICIAL_SHA,
        "posture_source": str(POSTURE), "candidate": "Z072_BETA06",
        "full_q29": candidate["full_q_29d"], "waist_pitch_rad": candidate["waist_pitch_joint_rad"],
        "command": [0.3, 0.0, 0.0], "root_height_m": ROOT_HEIGHT_M,
        "box": False, "external_force": False, "training": False,
    })
    if args.analyze_only:
        rollouts = {}
        for mode in ("existing_transition", "direct_final_reset"):
            label = f"v5_{mode}"
            target = run_root / "raw_rollouts" / mode
            report_path = target / f"{label}.json"
            telemetry = target / f"{label}_telemetry.csv"
            if not report_path.is_file() or not telemetry.is_file():
                raise RuntimeError(f"V5_ANALYZE_ONLY_ARTIFACT_MISSING:{mode}")
            report = json.loads(report_path.read_text())
            rollouts[mode] = {
                "mode": mode,
                "exit_code": int(report.get("exit_code", 0)),
                "log": str(run_root / "logs" / f"{mode}.log"),
                "report": report,
                "telemetry_csv": str(telemetry),
                "videos": report.get("videos", {}),
                "reused_raw_rollout": True,
            }
    else:
        rollouts = {
            mode: run_rollout(run_root, mode, duration_s=float(args.duration_s), seed=int(args.seed))
            for mode in ("existing_transition", "direct_final_reset")
        }
    dynamics = DynamicsModel.build()
    (run_root / "analysis").mkdir(parents=True, exist_ok=True)
    analysis, traces, foot_events = {}, {}, []
    for mode, rollout in rollouts.items():
        telemetry = Path(rollout["telemetry_csv"])
        if not telemetry.is_file():
            raise RuntimeError(f"V5_TELEMETRY_MISSING:{mode}:{telemetry}")
        summary, trace, events = analyze(read_rows(telemetry), dynamics, candidate, mode)
        analysis[mode] = summary
        traces[mode] = trace
        foot_events.extend(events)
        np.savez_compressed(run_root / "analysis" / f"{mode}_trace.npz", **trace)
    plots = plot(run_root, traces)
    with (run_root / "analysis" / "foot_capture_events.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(list(foot_events[0]) if foot_events else ["mode", "side", "event", "time_s", "capture_x_m", "capture_y_m", "foot_x_m", "foot_y_m", "foot_minus_capture_xy_m", "capture_support_margin_m"]))
        writer.writeheader(); writer.writerows(foot_events)
    classification = classify(analysis["existing_transition"], analysis["direct_final_reset"], {mode: item["report"] for mode, item in rollouts.items()})
    result = {
        "run_root": str(run_root), "rollouts": rollouts, "analysis": analysis,
        "plots": [str(path) for path in plots], "foot_capture_events_csv": str(run_root / "analysis" / "foot_capture_events.csv"),
        "failure_classification": classification,
        "next_action": "Build hard-routed MoE push lower expert only after this no-training result is reviewed in the V5 campaign.",
    }
    write_json(run_root / "transition_vs_direct_diagnosis.json", result)
    write_markdown(run_root / "transition_vs_direct_diagnosis.md", result)
    print(json.dumps(clean(result), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
