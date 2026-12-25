#!/usr/bin/env python3
"""S2A read-only native FALCON force gate.

This wrapper does not modify the trusted FALCON checkout.  It imports the
official loco_manip simulator and calls its sim_step() unchanged, including
the EE_xfrc -> body-frame -x -> xfrc_applied hand-force path.  The viewer and
DDS bridge are kept in their official forms where possible, but the run is
noninteractive and deterministic from the MuJoCo reset state.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort
import yaml


REPO = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
SIM2REAL = REPO / "sim2real"
MODEL_PATH = SIM2REAL / "models/falcon/g1_29dof.onnx"
CONFIG_PATH = SIM2REAL / "config/g1/g1_29dof_falcon.yaml"
RUN_ROOT = Path("/root/autodl-tmp/robotics/runs/s2a_native_force_gate_20260820")
DT = 0.005
CONTROL_DT = 0.02
CONTROL_STEPS = 4
SETTLE_S = 2.0
RAMP_S = 1.0
STEADY_S = 7.0
TOTAL_S = SETTLE_S + RAMP_S + STEADY_S
VIDEO_FPS = 20
WIDTH = 640
HEIGHT = 480


class DummyViewer:
    """Keep official BaseSimulator construction headless."""

    def __init__(self, *args, **kwargs):
        self.opt = SimpleNamespace(flags={})

    def is_running(self):
        return True

    def sync(self):
        return None

    def close(self):
        return None


# The official simulator invokes viewer.launch_passive during construction.
# Replacing only the viewer object does not alter physics or policy semantics.
mujoco.viewer.launch_passive = lambda *args, **kwargs: DummyViewer()
os.chdir(SIM2REAL)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SIM2REAL))
from sim2real.sim_env.loco_manip import LocoManipSimulator  # noqa: E402


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    out = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(out, np.asarray(q, dtype=np.float64))
    return out.reshape(3, 3)


def rpy_from_mat(r: np.ndarray) -> tuple[float, float, float]:
    # ZYX yaw-pitch-roll convention.
    pitch = math.asin(float(np.clip(-r[2, 0], -1.0, 1.0)))
    roll = math.atan2(float(r[2, 1]), float(r[2, 2]))
    yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
    return roll, pitch, yaw


def body_vel(model: mujoco.MjModel, data: mujoco.MjData, body_id: int):
    world = np.zeros(6, dtype=np.float64)
    local = np.zeros(6, dtype=np.float64)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body_id, world, 0)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body_id, local, 1)
    return world, local


def make_sim(config: dict) -> LocoManipSimulator:
    # This is the official simulator class.  Relative paths are made absolute
    # only because this wrapper is launched from the project workspace.
    config = dict(config)
    config["ROBOT_SCENE"] = str((SIM2REAL / config["ROBOT_SCENE"]).resolve())
    config["ASSET_ROOT"] = str((SIM2REAL / config["ASSET_ROOT"]).resolve())
    simulator = LocoManipSimulator(config)
    # Use the official loco_manip.py EE_xfrc branch, but hold the elastic band
    # itself disabled so only the requested hand wrench is present.
    simulator.elastic_band.enable = False
    simulator.elastic_band.estimate = True
    simulator.elastic_band.apply_force = 0.0
    simulator.mj_model.opt.timestep = DT
    simulator.dt = DT
    return simulator


def reset_sim(simulator: LocoManipSimulator, config: dict):
    mujoco.mj_resetData(simulator.mj_model, simulator.mj_data)
    # The XML supplies the official floating-base height.  Use the official
    # deployment default joint vector for the common lower/upper reset; C1 and
    # any Foundation checkpoint are never loaded.
    simulator.mj_data.qpos[7 : 7 + 29] = np.asarray(config["DEFAULT_DOF_ANGLES"], dtype=np.float64)
    simulator.mj_data.qvel[:] = 0.0
    simulator.mj_data.xfrc_applied[:] = 0.0
    simulator.mj_data.ctrl[:] = 0.0
    mujoco.mj_forward(simulator.mj_model, simulator.mj_data)


def set_low_cmd(simulator: LocoManipSimulator, q_target: np.ndarray, config: dict):
    """Populate the official Unitree low_cmd consumed by BaseSimulator.compute_torques."""
    cmd = simulator.robot_bridge.low_cmd
    motors = list(cmd.motor_cmd)
    kp = np.asarray(config["MOTOR_KP"], dtype=np.float64)
    kd = np.asarray(config["MOTOR_KD"], dtype=np.float64)
    for i in range(29):
        motors[i].q = float(q_target[i])
        motors[i].dq = 0.0
        motors[i].kp = float(kp[i])
        motors[i].kd = float(kd[i])
        motors[i].tau = 0.0


def make_policy(config: dict):
    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    obs_names = sorted(config["obs_dict"]["actor_obs"])
    obs_scales = config["obs_scales"]
    history_len = int(config["history_length_dict"]["actor_obs"])
    default = np.asarray(config["DEFAULT_DOF_ANGLES"], dtype=np.float64)
    upper_idx = np.arange(15, 29, dtype=np.int64)
    obs_dim = 115
    obs_history = np.zeros((1, obs_dim * history_len), dtype=np.float32)
    previous_action = np.zeros(29, dtype=np.float64)

    def infer(simulator: LocoManipSimulator, sim_time: float):
        data = simulator.mj_data
        q = np.asarray(data.qpos[7 : 7 + 29], dtype=np.float64)
        dq_j = np.asarray(data.qvel[6 : 6 + 29], dtype=np.float64)
        base_quat = np.asarray(data.qpos[3:7], dtype=np.float64)[None, :]
        # This is the same state convention as UnitreeSdk2Bridge: base
        # position is unused by the policy, gyro is qvel[3:6], and motor q/dq
        # are qpos[7:] / qvel[6:].
        base_ang_vel = np.asarray(data.qvel[3:6], dtype=np.float64)[None, :]
        projected_gravity = np.zeros((1, 3), dtype=np.float64)
        projected_gravity[0] = quat_rotate_inverse(base_quat[0], np.array([0.0, 0.0, -1.0]))
        phase = (sim_time % float(config["GAIT_PERIOD"])) / float(config["GAIT_PERIOD"])
        current = {
            "actions": previous_action[None, :],
            "base_ang_vel": base_ang_vel,
            "command_ang_vel": np.array([[0.0]], dtype=np.float64),
            "command_base_height": np.array([[float(config["DESIRED_BASE_HEIGHT"])]], dtype=np.float64),
            "command_lin_vel": np.array([[0.30, 0.0]], dtype=np.float64),
            "command_stand": np.array([[1.0]], dtype=np.float64),
            "command_waist_dofs": np.zeros((1, 3), dtype=np.float64),
            "dof_pos": (q - default)[None, :],
            "dof_vel": dq_j[None, :],
            "phase_time": np.array([[phase]], dtype=np.float64),
            "projected_gravity": projected_gravity,
            # Official/default upper target: all 14 upper defaults are zero.
            "ref_upper_dof_pos": default[upper_idx][None, :],
        }
        parts = []
        for name in obs_names:
            parts.append(current[name] * float(obs_scales[name]))
        frame = np.concatenate(parts, axis=1).astype(np.float32)
        obs_history[:] = np.concatenate((obs_history[:, obs_dim:], frame), axis=1)
        action = np.asarray(session.run([output_name], {input_name: obs_history})[0][0], dtype=np.float64)
        if action.shape != (29,):
            raise RuntimeError(f"Unexpected native FALCON action shape: {action.shape}")
        previous_action[:] = action
        # LocoManipPolicy.rl_inference: policy action * 0.25, with the
        # default upper residual (zero here) added before default q.
        q_target = default + 0.25 * action
        q_target = np.clip(q_target, np.asarray(config["motor_pos_lower_limit_list"]), np.asarray(config["motor_pos_upper_limit_list"]))
        return q_target, q.copy(), default[upper_idx].copy(), action.copy()

    def reset_history():
        nonlocal obs_history, previous_action
        obs_history = np.zeros((1, obs_dim * history_len), dtype=np.float32)
        previous_action = np.zeros(29, dtype=np.float64)

    return infer, reset_history


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return quat_to_mat(q).T @ np.asarray(v, dtype=np.float64)


def render_frame(renderer, camera, data, body_id, azimuth):
    camera.azimuth = float(azimuth)
    camera.distance = 3.0
    camera.elevation = -12.0
    camera.lookat[:] = data.xpos[body_id]
    camera.lookat[2] += 0.30
    renderer.update_scene(data, camera=camera)
    return renderer.render()


def evaluate_case(case: str, force_per_hand: float, simulator, infer, reset_history, config):
    case_root = RUN_ROOT / case
    case_root.mkdir(parents=True, exist_ok=True)
    reset_sim(simulator, config)
    reset_history()
    model, data = simulator.mj_model, simulator.mj_data
    pelvis = int(model.body("pelvis").id)
    torso = int(model.body("torso_link").id)
    left_hand = int(model.body("left_rubber_hand").id)
    right_hand = int(model.body("right_rubber_hand").id)
    waist_yaw_j = int(model.joint("waist_yaw_joint").id)
    waist_roll_j = int(model.joint("waist_roll_joint").id)
    waist_pitch_j = int(model.joint("waist_pitch_joint").id)
    waist_adr = [int(model.jnt_qposadr[j]) for j in [waist_yaw_j, waist_roll_j, waist_pitch_j]]
    q_target = np.asarray(config["DEFAULT_DOF_ANGLES"], dtype=np.float64).copy()
    set_low_cmd(simulator, q_target, config)
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    front_writer = imageio.get_writer(str(case_root / "GLOBAL_FRONT.mp4"), fps=VIDEO_FPS, codec="libx264", pixelformat="yuv420p", macro_block_size=2, ffmpeg_log_level="error")
    side_writer = imageio.get_writer(str(case_root / "GLOBAL_SIDE.mp4"), fps=VIDEO_FPS, codec="libx264", pixelformat="yuv420p", macro_block_size=2, ffmpeg_log_level="error")
    rows = []
    q_ref_upper = np.asarray(config["DEFAULT_DOF_ANGLES"], dtype=np.float64)[15:29]
    policy_action = np.zeros(29, dtype=np.float64)
    next_policy = 0.0
    next_frame = 0.0
    total_steps = int(round(TOTAL_S / DT))
    fall = False
    max_torque_ratio = 0.0
    saturation_samples = 0
    try:
        for step in range(total_steps):
            t = float(data.time)
            if t + 1e-12 >= next_policy:
                q_target, q_actual_before, q_ref_upper, policy_action = infer(simulator, t)
                set_low_cmd(simulator, q_target, config)
                next_policy += CONTROL_DT
            if t < SETTLE_S:
                applied = 0.0
            elif t < SETTLE_S + RAMP_S:
                applied = force_per_hand * (t - SETTLE_S) / RAMP_S
            else:
                applied = force_per_hand
            # This scalar is consumed by the official loco_manip.py branch;
            # it writes the same body-frame -x force to both rubber hands.
            simulator.elastic_band.apply_force = float(applied)
            simulator.sim_step()
            mujoco.mj_forward(model, data)
            root_q = np.asarray(data.qpos[3:7], dtype=np.float64)
            root_R = quat_to_mat(root_q)
            root_roll, root_pitch, root_yaw = rpy_from_mat(root_R)
            world_v, body_v = body_vel(model, data, pelvis)
            torso_R = np.asarray(data.xmat[torso], dtype=np.float64).reshape(3, 3)
            pelvis_R = np.asarray(data.xmat[pelvis], dtype=np.float64).reshape(3, 3)
            _, torso_world_pitch, _ = rpy_from_mat(torso_R)
            _, torso_rel_pitch, _ = rpy_from_mat(pelvis_R.T @ torso_R)
            left_force_w = np.asarray(data.xfrc_applied[left_hand, :3], dtype=np.float64).copy()
            right_force_w = np.asarray(data.xfrc_applied[right_hand, :3], dtype=np.float64).copy()
            left_force_b = root_R.T @ left_force_w
            right_force_b = root_R.T @ right_force_w
            q_actual = np.asarray(data.qpos[7:36], dtype=np.float64).copy()
            qdot_actual = np.asarray(data.qvel[6:35], dtype=np.float64).copy()
            tau = np.asarray(data.actuator_force[6:35], dtype=np.float64).copy()
            effort = np.asarray(config["motor_effort_limit_list"], dtype=np.float64)
            ratio = np.abs(tau) / np.maximum(effort, 1e-9)
            max_torque_ratio = max(max_torque_ratio, float(np.max(ratio)))
            saturated = bool(np.any(ratio >= 0.999))
            saturation_samples += int(saturated)
            root_z = float(data.qpos[2])
            fall_now = bool(root_z < 0.45 or abs(root_roll) > 1.0 or abs(root_pitch) > 1.0 or not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all())
            fall = fall or fall_now
            rows.append({
                "time_s": float(data.time), "phase": "settle" if t < SETTLE_S else ("ramp" if t < SETTLE_S + RAMP_S else "steady"),
                "force_per_hand_cmd_N": float(applied), "force_total_cmd_N": float(2 * applied),
                "left_force_world_x_N": float(left_force_w[0]), "left_force_world_y_N": float(left_force_w[1]), "left_force_world_z_N": float(left_force_w[2]),
                "right_force_world_x_N": float(right_force_w[0]), "right_force_world_y_N": float(right_force_w[1]), "right_force_world_z_N": float(right_force_w[2]),
                "left_force_body_x_N": float(left_force_b[0]), "left_force_body_y_N": float(left_force_b[1]), "left_force_body_z_N": float(left_force_b[2]),
                "right_force_body_x_N": float(right_force_b[0]), "right_force_body_y_N": float(right_force_b[1]), "right_force_body_z_N": float(right_force_b[2]),
                "root_vx_body_mps": float(body_v[3]), "root_vy_body_mps": float(body_v[4]), "root_wz_body_rps": float(body_v[2]),
                "root_vx_world_mps": float(world_v[3]), "root_vy_world_mps": float(world_v[4]), "root_z_m": root_z,
                "root_roll_rad": root_roll, "root_pitch_rad": root_pitch, "root_yaw_rad": root_yaw,
                "torso_world_pitch_rad": torso_world_pitch, "torso_rel_pelvis_pitch_rad": torso_rel_pitch,
                "waist_yaw_rad": float(data.qpos[waist_adr[0]]), "waist_roll_rad": float(data.qpos[waist_adr[1]]), "waist_pitch_rad": float(data.qpos[waist_adr[2]]),
                "upper_q_ref_error_rad": float(np.mean(np.abs(q_actual[15:29] - q_ref_upper))),
                "torque_saturated": int(saturated), "max_torque_ratio": float(np.max(ratio)), "fall": int(fall_now),
                "world_x_m": float(data.qpos[0]), "world_y_m": float(data.qpos[1]), "world_z_m": root_z,
                "q_29": json.dumps(q_actual.tolist(), separators=(",", ":")), "qdot_29": json.dumps(qdot_actual.tolist(), separators=(",", ":")),
                "upper_q_ref_14": json.dumps(q_ref_upper.tolist(), separators=(",", ":")),
            })
            if float(data.time) + 1e-12 >= next_frame:
                front_writer.append_data(render_frame(renderer, camera, data, pelvis, 90.0))
                side_writer.append_data(render_frame(renderer, camera, data, pelvis, 180.0))
                next_frame += 1.0 / VIDEO_FPS
    finally:
        front_writer.close(); side_writer.close(); renderer.close()
    tele_path = case_root / "telemetry.csv"
    with tele_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    steady = [r for r in rows if r["phase"] == "steady"]
    ramp = [r for r in rows if r["phase"] == "ramp"]
    settle = [r for r in rows if r["phase"] == "settle"]
    mean = lambda key, rs: float(np.mean([r[key] for r in rs])) if rs else float("nan")
    p95 = lambda key, rs: float(np.percentile(np.abs([r[key] for r in rs]), 95)) if rs else float("nan")
    result = {
        "status": "PASS" if not fall else "FALL",
        "case": case, "force_per_hand_N": force_per_hand, "force_total_N": 2 * force_per_hand,
        "schedule_s": {"settle": SETTLE_S, "smooth_ramp": RAMP_S, "steady": STEADY_S},
        "reset": "official XML floating-base reset plus config DEFAULT_DOF_ANGLES; identical for N0/N5/N10",
        "upper_target": "official/default upper: config DEFAULT_DOF_ANGLES[15:29] (all zeros)",
        "command": {"vx": 0.30, "vy": 0.0, "wz": 0.0, "walking_flag": 1.0, "base_height_m": float(config["DESIRED_BASE_HEIGHT"])},
        "metrics": {
            "settle_root_vx_body_mps": mean("root_vx_body_mps", settle),
            "ramp_root_vx_body_mps": mean("root_vx_body_mps", ramp),
            "steady_root_vx_body_mps": mean("root_vx_body_mps", steady),
            "steady_root_vy_abs_mps": mean("root_vy_body_mps", steady),
            "steady_root_wz_abs_rps": mean("root_wz_body_rps", steady),
            "steady_world_displacement_x_m": float(steady[-1]["world_x_m"] - steady[0]["world_x_m"]) if steady else float("nan"),
            "steady_root_z_m": mean("root_z_m", steady),
            "steady_root_roll_mean_rad": mean("root_roll_rad", steady),
            "steady_root_pitch_mean_rad": mean("root_pitch_rad", steady),
            "steady_root_yaw_mean_rad": mean("root_yaw_rad", steady),
            "steady_torso_world_pitch_mean_rad": mean("torso_world_pitch_rad", steady),
            "steady_torso_rel_pelvis_pitch_mean_rad": mean("torso_rel_pelvis_pitch_rad", steady),
            "steady_waist_yaw_mean_rad": mean("waist_yaw_rad", steady),
            "steady_waist_roll_mean_rad": mean("waist_roll_rad", steady),
            "steady_waist_pitch_mean_rad": mean("waist_pitch_rad", steady),
            "steady_upper_q_ref_error_mean_rad": mean("upper_q_ref_error_rad", steady),
            "steady_left_force_body_xyz_N": [mean(k, steady) for k in ["left_force_body_x_N", "left_force_body_y_N", "left_force_body_z_N"]],
            "steady_right_force_body_xyz_N": [mean(k, steady) for k in ["right_force_body_x_N", "right_force_body_y_N", "right_force_body_z_N"]],
            "steady_left_force_world_xyz_N": [mean(k, steady) for k in ["left_force_world_x_N", "left_force_world_y_N", "left_force_world_z_N"]],
            "steady_right_force_world_xyz_N": [mean(k, steady) for k in ["right_force_world_x_N", "right_force_world_y_N", "right_force_world_z_N"]],
            "steady_torque_saturation_fraction": float(np.mean([r["torque_saturated"] for r in steady])) if steady else float("nan"),
            "max_torque_ratio": max_torque_ratio,
            "fall": bool(fall),
        },
        "native_force_path": "trusted FALCON sim2real/sim_env/loco_manip.py LocoManipSimulator.sim_step; EE_xfrc -> root-quat rotation -> xfrc_applied on left_rubber_hand/right_rubber_hand",
        "videos": {"front": str((case_root / "GLOBAL_FRONT.mp4").resolve()), "side": str((case_root / "GLOBAL_SIDE.mp4").resolve())},
        "telemetry": str(tele_path.resolve()),
    }
    (case_root / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return result


def main():
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    config["ENABLE_ELASTIC_BAND"] = True
    config["use_upper_body_controller"] = False
    model_hash = __import__("hashlib").sha256(MODEL_PATH.read_bytes()).hexdigest()
    if model_hash != "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0":
        raise RuntimeError(f"ONNX SHA256 mismatch: {model_hash}")
    simulator = make_sim(config)
    infer, reset_history = make_policy(config)
    results = []
    for case, force in [("N0", 0.0), ("N5", 5.0), ("N10", 10.0)]:
        results.append(evaluate_case(case, force, simulator, infer, reset_history, config))
    summary = {
        "status": "PASS" if results and not any(r["status"] == "FALL" for r in results) else "FAIL",
        "trusted_repo": str(REPO), "trusted_commit": "a967a6d8494f57777cf8d266a644ac8e45833301",
        "onnx": str(MODEL_PATH), "onnx_sha256": model_hash,
        "official_entrypoint": str(REPO / "sim2real/sim_env/loco_manip.py"),
        "official_force_semantics": "same body-frame -x force from EE_xfrc, root-quat rotated to world, applied at left/right rubber-hand body xfrc_applied",
        "cases": results,
        "fall_criterion": "root z < 0.45 m OR abs(root roll/pitch)>1 rad OR non-finite q/qvel",
    }
    (RUN_ROOT / "S2A_NATIVE_FORCE_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
