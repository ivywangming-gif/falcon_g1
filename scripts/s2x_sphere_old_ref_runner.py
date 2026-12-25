#!/usr/bin/env python3
"""One-environment Isaac Lab rollout of the pinned read-only FALCON G1 ONNX."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
from datetime import datetime, timezone

import numpy as np

# The campaign drivers normally provide this through their shell environment;
# keep the standalone forensic runner self-contained as well.
_REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (str(_REPO_ROOT / "src"), str(_REPO_ROOT / "scripts")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

REPO = Path(__file__).resolve().parents[1]
URDF = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf")


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def checkpoint(path: Path, state: dict, phase: str, **updates) -> None:
    state.update(updates, phase=phase)
    atomic_json(path, state)
    print(f"CP1_PHASE={phase}", flush=True)


def rpy_wxyz(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = map(float, q)
    roll = math.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w*y - z*x))))
    yaw = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    return roll, pitch, yaw


def legacy_main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--vx", type=float, default=0.0)
    parser.add_argument("--vy", type=float, default=0.0)
    parser.add_argument("--yaw-rate", type=float, default=0.0)
    parser.add_argument("--video", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    progress_path = root / "progress.json"
    state = {"pid": os.getpid(), "duration_s": args.duration,
             "command": [args.vx, args.vy, args.yaw_rate], "close_entered": False,
             "close_returned": False, "stage_close_result": False,
             "qualification_pass": False, "skip_cleanup": False}
    signal.signal(signal.SIGUSR1, lambda *_: __import__("faulthandler").dump_traceback(all_threads=True))
    checkpoint(progress_path, state, "LAUNCHING")

    from isaaclab.app import AppLauncher
    simulation_app = AppLauncher(headless=True, enable_cameras=True).app
    checkpoint(progress_path, state, "APP_LAUNCHED")

    import cv2
    import omni.usd
    import torch
    from isaacsim.core.utils.extensions import enable_extension
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
    from falcon_g1.cp1_policy import (
        ACTION_SCALE, DECIMATION, DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER,
        ISAACLAB_TO_OFFICIAL, JOINT_KD, JOINT_KP, OFFICIAL_POLICY_JOINT_ORDER,
        OFFICIAL_TO_ISAACLAB, OnnxReferencePolicy, ObservationHistory, build_frame,
    )
    from falcon_g1.cp1_runtime_constants import (
        JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT,
    )

    enable_extension("isaacsim.asset.importer.urdf")
    usd_dir = root / "artifacts/g1_usd"; usd_dir.mkdir(parents=True, exist_ok=True)
    converter = UrdfConverter(UrdfConverterCfg(
        asset_path=str(URDF), usd_dir=str(usd_dir), usd_file_name="g1_29dof_fakehand.usd",
        fix_base=False, merge_fixed_joints=True, force_usd_conversion=True,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
            target_type="position"),
    ))
    sim = SimulationContext(SimulationCfg(dt=0.005, render_interval=1, device="cuda:0"))
    ground_cfg = sim_utils.GroundPlaneCfg(); ground_cfg.func("/World/defaultGroundPlane", ground_cfg)
    actuators = {}
    for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER):
        actuators[name] = ImplicitActuatorCfg(
            joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[index]),
            velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[index]),
            stiffness=float(JOINT_KP[index]), damping=float(JOINT_KD[index]))
    initial_joint_pos = {name: float(DEFAULT_JOINT_POS[index])
                         for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    robot = Articulation(ArticulationCfg(
        prim_path="/World/envs/env_0/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=converter.usd_path, activate_contact_sensors=True,
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                articulation_enabled=True, enabled_self_collisions=True)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.8), joint_pos=initial_joint_pos),
        actuators=actuators))
    left = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/left_ankle_roll_link"))
    right = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/right_ankle_roll_link"))
    camera = Camera(CameraCfg(
        prim_path="/World/ReviewCamera", update_period=0.0, height=480, width=640,
        data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955,
            clipping_range=(0.1, 20.0))))
    sim.reset(); robot.reset(); left.reset(); right.reset()
    if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER:
        raise RuntimeError("Isaac Lab joint order changed from the measured CP0 contract")
    camera.set_world_poses_from_view(
        torch.tensor([[3.0, 3.0, 1.8]], device=sim.device),
        torch.tensor([[0.0, 0.0, 0.65]], device=sim.device))
    args.video.parent.mkdir(parents=True, exist_ok=True)
    video_writer = cv2.VideoWriter(str(args.video), cv2.VideoWriter_fourcc(*"mp4v"), 40.0, (640, 480))
    if not video_writer.isOpened(): raise RuntimeError("could not open video writer")

    policy = OnnxReferencePolicy(); history = ObservationHistory.zeros()
    previous_action = np.zeros(29, dtype=np.float32)
    target_official = DEFAULT_JOINT_POS.copy()
    target_isaac = target_official[np.asarray(OFFICIAL_TO_ISAACLAB)]
    left_index = robot.body_names.index("left_ankle_roll_link")
    right_index = robot.body_names.index("right_ankle_roll_link")
    total_steps = int(round(args.duration / 0.005)); rows = []; frame_count = 0
    termination_reason = None
    checkpoint(progress_path, state, "ROLLOUT_STARTED", total_steps=total_steps)
    for step in range(total_steps):
        if step % DECIMATION == 0:
            q_official = robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
            dq_official = robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32)
            moving = not (args.vx == args.vy == args.yaw_rate == 0.0)
            fields = {
                "actions": previous_action,
                "base_ang_vel": robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32),
                "command_ang_vel": np.array([args.yaw_rate], dtype=np.float32),
                "command_base_height": np.array([0.75], dtype=np.float32),
                "command_lin_vel": np.array([args.vx, args.vy], dtype=np.float32),
                "command_stand": np.array([1.0 if moving else 0.0], dtype=np.float32),
                "command_waist_dofs": np.zeros(3, dtype=np.float32),
                "dof_pos": q_official - DEFAULT_JOINT_POS, "dof_vel": dq_official,
                "projected_gravity": robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32),
                "ref_upper_dof_pos": DEFAULT_JOINT_POS[15:].copy(),
            }
            previous_action = policy(history.push(build_frame(fields)))[0]
            target_official = np.clip(DEFAULT_JOINT_POS + ACTION_SCALE * previous_action,
                                      JOINT_POS_LOWER, JOINT_POS_UPPER)
            target_isaac = target_official[np.asarray(OFFICIAL_TO_ISAACLAB)]
        robot.set_joint_position_target(torch.tensor(target_isaac, device=sim.device).unsqueeze(0))
        robot.write_data_to_sim(); sim.step(render=True)
        dt = sim.get_physics_dt(); robot.update(dt); left.update(dt); right.update(dt); camera.update(dt)
        root_pos = robot.data.root_pos_w[0].detach().cpu().numpy()
        root_quat = robot.data.root_quat_w[0].detach().cpu().numpy()
        roll, pitch, yaw = rpy_wxyz(root_quat)
        projected = robot.data.projected_gravity_b[0].detach().cpu().numpy()
        root_lin = robot.data.root_lin_vel_b[0].detach().cpu().numpy()
        root_ang = robot.data.root_ang_vel_b[0].detach().cpu().numpy()
        left_force = float(torch.linalg.vector_norm(left.data.net_forces_w[0]).item())
        right_force = float(torch.linalg.vector_norm(right.data.net_forces_w[0]).item())
        body_velocity = robot.data.body_lin_vel_w[0].detach().cpu().numpy()
        finite = all(np.isfinite(value).all() for value in
                     (root_pos, root_quat, projected, root_lin, root_ang, previous_action))
        if not finite: termination_reason = termination_reason or "NONFINITE_TENSOR"
        elif root_pos[2] < 0.55: termination_reason = termination_reason or "ROOT_HEIGHT_BELOW_0P55"
        elif abs(roll) > 0.6 or abs(pitch) > 0.6: termination_reason = termination_reason or "ROLL_PITCH_EXCEEDED_0P6"
        torque = robot.data.applied_torque[0].detach().cpu().numpy()
        rows.append({
            "step": step, "time_s": (step + 1) * 0.005, "command_vx": args.vx,
            "command_vy": args.vy, "command_yaw_rate": args.yaw_rate,
            "base_vx_b": float(root_lin[0]), "base_vy_b": float(root_lin[1]),
            "base_vz_b": float(root_lin[2]), "root_height": float(root_pos[2]),
            "roll": roll, "pitch": pitch, "yaw": yaw,
            "projected_gravity_x": float(projected[0]), "projected_gravity_y": float(projected[1]),
            "projected_gravity_z": float(projected[2]), "yaw_rate_b": float(root_ang[2]),
            "left_contact_force": left_force, "right_contact_force": right_force,
            "left_foot_slip": float(np.linalg.norm(body_velocity[left_index, :2])),
            "right_foot_slip": float(np.linalg.norm(body_velocity[right_index, :2])),
            "max_abs_joint_pos": float(torch.max(torch.abs(robot.data.joint_pos[0])).item()),
            "max_abs_joint_vel": float(torch.max(torch.abs(robot.data.joint_vel[0])).item()),
            "max_abs_torque": float(np.max(np.abs(torque))),
            "max_abs_action": float(np.max(np.abs(previous_action))),
            "action_clipped_count": int(np.count_nonzero(np.abs(previous_action) >= 100.0)),
            "tensor_finite": finite, "termination": termination_reason or ""})
        if step % 5 == 0:
            image = cv2.cvtColor(camera.data.output["rgb"][0].detach().cpu().numpy(), cv2.COLOR_RGB2BGR)
            color = (0, 0, 255) if termination_reason else (0, 255, 0)
            cv2.putText(image, f"FALCON CP1 {'FAIL' if termination_reason else 'RUNNING'}", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            cv2.putText(image, f"cmd vx={args.vx:+.2f} vy={args.vy:+.2f} yaw={args.yaw_rate:+.2f}", (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
            cv2.putText(image, f"t={(step+1)*.005:.2f}s h={root_pos[2]:.3f} r/p={roll:+.2f}/{pitch:+.2f}", (15, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
            video_writer.write(image); frame_count += 1
        if termination_reason: break
    video_writer.release()
    with (root / "telemetry.csv").open("w", newline="") as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=list(rows[0])); csv_writer.writeheader(); csv_writer.writerows(rows)
    tail = rows[max(0, len(rows) // 5):]
    errors = {"vx": float(np.mean([abs(row["base_vx_b"] - args.vx) for row in tail])),
              "vy": float(np.mean([abs(row["base_vy_b"] - args.vy) for row in tail])),
              "yaw_rate": float(np.mean([abs(row["yaw_rate_b"] - args.yaw_rate) for row in tail]))}
    stand = args.vx == args.vy == args.yaw_rate == 0.0
    tracking_pass = errors["vx"] <= (0.2 if stand else 0.25) and errors["vy"] <= (0.2 if stand else 0.25) and errors["yaw_rate"] <= (0.3 if stand else 0.35)
    contact_ratio = float(np.mean([row["left_contact_force"] > 5 and row["right_contact_force"] > 5 for row in tail]))
    qualification_pass = termination_reason is None and len(rows) == total_steps and tracking_pass and contact_ratio >= 0.5
    summary = {
        "status": "PASS" if qualification_pass else "FAIL", "qualification_pass": qualification_pass,
        "termination_reason": termination_reason, "steps_completed": len(rows), "steps_requested": total_steps,
        "command": {"vx": args.vx, "vy": args.vy, "yaw_rate": args.yaw_rate},
        "mean_absolute_command_error_tail_80pct": errors,
        "root_height_min": min(row["root_height"] for row in rows), "root_height_final": rows[-1]["root_height"],
        "max_abs_roll": max(abs(row["roll"]) for row in rows), "max_abs_pitch": max(abs(row["pitch"]) for row in rows),
        "both_foot_contact_ratio_tail_80pct": contact_ratio,
        "max_abs_action": max(row["max_abs_action"] for row in rows),
        "max_action_clipped_count": max(row["action_clipped_count"] for row in rows),
        "tensor_finite": all(row["tensor_finite"] for row in rows),
        "video": str(args.video.resolve()), "video_frames": frame_count,
        "fixed_root": False, "elastic_band": False, "upward_support_force": False}
    atomic_json(root / "qualification_summary.json", summary)
    checkpoint(progress_path, state, "ROLLOUT_COMPLETE", qualification_pass=qualification_pass,
               qualification_status=summary["status"], termination_reason=termination_reason,
               steps_completed=len(rows), video_frames=frame_count)

    for item in (left, right, robot, camera):
        item._clear_callbacks(); item._invalidate_initialize_callback(None)
    if sim._app_control_on_stop_handle is not None:
        sim._app_control_on_stop_handle.unsubscribe(); sim._app_control_on_stop_handle = None
    sim.stop(); sim.clear_all_callbacks(); sim.clear_instance()
    state["stage_close_called"] = True
    stage_close_result = omni.usd.get_context().close_stage()
    checkpoint(progress_path, state, "STAGE_CLOSED", stage_close_result=bool(stage_close_result))
    for _ in range(5): simulation_app.update()
    left = right = robot = camera = sim = policy = None
    gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
    checkpoint(progress_path, state, "CLOSE_ENTERED", close_entered=True)
    simulation_app.close(wait_for_replicator=False, skip_cleanup=False)
    checkpoint(progress_path, state, "CLOSE_RETURNED", close_returned=True)
    return 0

def put(path,payload):
    tmp=path.with_suffix(path.suffix+".tmp"); tmp.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n"); tmp.replace(path)

def hb(p,phase,**kw): put(p,{"timestamp_utc":datetime.now(timezone.utc).isoformat(),"pid":os.getpid(),"phase":phase,**kw})
def arr(a): return [float(x) for x in np.asarray(a).reshape(-1)]
def rpy(q):
    w,x,y,z=map(float,q)
    return math.atan2(2*(w*x+y*z),1-2*(x*x+y*y)),math.asin(max(-1,min(1,2*(w*y-z*x)))),math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))

def rotation_wxyz(q):
    w,x,y,z=map(float,q)
    return np.asarray([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)], [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)], [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]],dtype=np.float64)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--run-root",type=Path,required=True); ap.add_argument("--video-root",type=Path,required=True); ap.add_argument("--status-path",type=Path,required=True); ap.add_argument("--heartbeat-path",type=Path,required=True); ap.add_argument("--upper-target-values",type=Path,required=True); ap.add_argument("--box-far",action="store_true",help="Add only a real dynamic 5 kg box at x=4 m; it cannot contact the robot."); ap.add_argument("--precontact",action="store_true",help="Add a real dynamic box 10 mm outside the measured palm collider surface."); ap.add_argument("--upper-q-json",type=Path,default=None,help="Existing audited 14-D upper posture."); ap.add_argument("--zero-upper-residual",action="store_true"); ap.add_argument("--sphere-usd",type=Path,default=None); ap.add_argument("--command-vx",type=float,default=0.3); ap.add_argument("--duration",type=float,default=7.5); ap.add_argument("--transition-seconds",type=float,default=2.0); ap.add_argument("--hold-seconds",type=float,default=1.5); ap.add_argument("--walk-ramp-seconds",type=float,default=1.0); ap.add_argument("--walk-seconds",type=float,default=3.0); ap.add_argument("--case-name",default="vx_pos_0p3"); ap.add_argument("--output-name",default=None,help="Video filename within --video-root."); ap.add_argument("--side-video",type=Path,default=None,help="Optional side-view video from this same rollout."); ap.add_argument("--force-walking-flag",action="store_true",help="Use walking-mode indicator 1 for every command, including zero (contract audit)."); ap.add_argument("--exact-d4",action="store_true",help="Replay historical D4 from the recovered first telemetry box pose; do not early-stop on contact."); ap.add_argument("--box-delta-x",type=float,default=0.0,help="S1G-only forward displacement relative to historical D4 rear face."); ap.add_argument("--historical-box-x",type=float,default=0.9257822036743164); ap.add_argument("--historical-box-rear-x",type=float,default=0.22569968651836086); ap.add_argument("--standoff-governor-json",type=Path,default=None,help="Frozen S1H deterministic relative-standoff governor contract."); ap.add_argument("--shared-executor-regression",action="store_true",help="Use the only S1K VerifiedPushExecutor reset/step path for the exact D4 S1G replay."); a=ap.parse_args()
    if a.box_far and a.precontact: raise RuntimeError("BOX_FAR_AND_PRECONTACT_ARE_EXCLUSIVE")
    if a.exact_d4 and (a.box_far or a.precontact): raise RuntimeError("EXACT_D4_REQUIRES_DIRECT_HISTORICAL_BOX_STATE")
    if a.shared_executor_regression:
        if not (a.exact_d4 and a.upper_q_json is not None and a.zero_upper_residual and a.standoff_governor_json is None):
            raise RuntimeError("S1K_SHARED_EXECUTOR_REPLAY_REQUIRES_EXACT_D4_FIXED_UPPER_ZERO_RESIDUAL_NO_GOVERNOR")
        from push_falcon_s1k import executor_regression
        class SharedArgs:
            run_root=a.run_root
            video_root=a.video_root
        return executor_regression(SharedArgs())
    governor_contract=None
    if a.standoff_governor_json is not None:
        governor_contract=json.loads(a.standoff_governor_json.read_text())
        if not (a.exact_d4 and a.upper_q_json is not None and a.zero_upper_residual): raise RuntimeError("S1H_GOVERNOR_REQUIRES_EXACT_DLEGAL_FIXED_UPPER_ZERO_RESIDUAL")
        if abs(a.command_vx-float(governor_contract["nominal_lower_vx_mps"]))>1e-8: raise RuntimeError("S1H_GOVERNOR_NOMINAL_COMMAND_MISMATCH")
        if governor_contract.get("invariants",{}).get("command_stand")!=1.0: raise RuntimeError("S1H_GOVERNOR_COMMAND_STAND_CONTRACT_INVALID")
    run=a.run_root.resolve(); vr=a.video_root.resolve(); run.mkdir(parents=True,exist_ok=True); vr.mkdir(parents=True,exist_ok=True); t0=time.monotonic()
    st={"STATUS":"RUNNING","BASELINE":"CP1_STANDALONE_GROUNDED_FALCON_PORT_SPHERE_ASSET" if a.sphere_usd is not None else "CP1_STANDALONE_GROUNDED_FALCON_PORT","POLICY":"OFFICIAL_ONNX","ONNX_LOADED":"NO","CURRENT_STAGE":"APP_STARTING","RUN_ROOT":str(run),"VIDEO_ROOT":str(vr),"PID":os.getpid(),"CASES":["vx_pos_0p3"],"COMPLETED_CASES":[]}; put(a.status_path,st); hb(a.heartbeat_path,"LAUNCHING")
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,enable_cameras=True).app; st={**st,"CURRENT_STAGE":"APP_LAUNCHED"}; put(a.status_path,st); hb(a.heartbeat_path,"APP_LAUNCHED")
    import cv2,omni.usd,torch
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools, PhysxSchema, UsdPhysics
    from isaacsim.core.utils.extensions import enable_extension
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation,ArticulationCfg,RigidObject,RigidObjectCfg
    from isaaclab.sensors import Camera,CameraCfg,ContactSensor,ContactSensorCfg
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationCfg,SimulationContext
    from isaaclab.sim.converters import UrdfConverter,UrdfConverterCfg
    from falcon_g1.cp1_policy import ACTION_SCALE,DECIMATION,DEFAULT_JOINT_POS,HISTORY_LENGTH,ISAACLAB_JOINT_ORDER,ISAACLAB_TO_OFFICIAL,JOINT_KD,JOINT_KP,OBSERVATION_DIMS,OBSERVATION_ORDER,OFFICIAL_POLICY_JOINT_ORDER,OFFICIAL_TO_ISAACLAB,OnnxReferencePolicy,ObservationHistory,POLICY_OBSERVATION_DIM,SINGLE_FRAME_DIM,build_frame
    from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT,JOINT_POS_LOWER,JOINT_POS_UPPER,JOINT_VELOCITY_LIMIT
    upper=json.loads(a.upper_target_values.read_text()); frozen=np.asarray(upper["official_default_upper_joint_target"],dtype=np.float32).copy(); candidate_meta={}
    if a.upper_q_json is not None:
        q_payload=json.loads(a.upper_q_json.read_text())
        candidate_meta=q_payload
        q_value=next((q_payload[key] for key in ("upper_q_14d","selected_q_upper_14d","q_14d") if key in q_payload),None)
        if q_value is None: raise RuntimeError("FROZEN_UPPER_Q_FIELD_MISSING")
        frozen=np.asarray(q_value,dtype=np.float32)
    if frozen.shape!=(14,) or not np.isfinite(frozen).all(): raise RuntimeError("fixed upper target failed")
    frozen.setflags(write=False); pol=None
    enable_extension("isaacsim.asset.importer.urdf"); usd=run/"artifacts/g1_usd"; usd.mkdir(parents=True,exist_ok=True)
    cc=UrdfConverterCfg(asset_path=str(URDF),usd_dir=str(usd),usd_file_name="g1_29dof_fakehand.usd",fix_base=False,merge_fixed_joints=True,force_usd_conversion=True,joint_drive=UrdfConverterCfg.JointDriveCfg(gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0,damping=0.0),target_type="position"))
    conv=None if a.sphere_usd is not None else UrdfConverter(cc); asset_usd_path=Path(a.sphere_usd).resolve() if a.sphere_usd is not None else conv.usd_path; sim=SimulationContext(SimulationCfg(dt=0.005,render_interval=1,device="cuda:0")); gravity=tuple(float(x) for x in sim.cfg.gravity)
    if gravity[2]>=-9.0: raise RuntimeError(f"RUNTIME_ASSERT_GRAVITY_Z_FAILED:{gravity[2]}")
    if bool(cc.fix_base) or cc.root_link_name is not None: raise RuntimeError(f"RUNTIME_ASSERT_FREE_ROOT_FAILED:{cc.fix_base}:{cc.root_link_name}")
    gp=sim_utils.GroundPlaneCfg(); gp.func("/World/defaultGroundPlane",gp)
    acts={n:ImplicitActuatorCfg(joint_names_expr=[n],effort_limit_sim=float(JOINT_EFFORT_LIMIT[i]),velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[i]),stiffness=float(JOINT_KP[i]),damping=float(JOINT_KD[i])) for i,n in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    init={n:float(DEFAULT_JOINT_POS[i]) for i,n in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    robot=Articulation(ArticulationCfg(prim_path="/World/envs/env_0/Robot",spawn=sim_utils.UsdFileCfg(usd_path=str(asset_usd_path),activate_contact_sensors=True,articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True,enabled_self_collisions=True)),init_state=ArticulationCfg.InitialStateCfg(pos=(0,0,0.8),joint_pos=init),actuators=acts))
    box = None
    left_box_contact = None
    right_box_contact = None
    box_robot_contact = None
    if a.box_far or a.precontact or a.exact_d4:
        box = RigidObject(RigidObjectCfg(
            prim_path="/World/envs/env_0/Box",
            spawn=sim_utils.CuboidCfg(
                size=(1.40, 0.70, 0.80),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    rigid_body_enabled=True, kinematic_enabled=False, disable_gravity=False),
                collision_props=sim_utils.CollisionPropertiesCfg(
                    collision_enabled=True, contact_offset=0.002, rest_offset=0.0),
                mass_props=sim_utils.MassPropertiesCfg(mass=5.0),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=0.15, dynamic_friction=0.15, restitution=0.0,
                    friction_combine_mode="average", restitution_combine_mode="average"),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.58, 0.31, 0.12)),
                activate_contact_sensors=True),
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(4.0, 0.0, 0.4), rot=(1.0, 0.0, 0.0, 0.0))))
        if a.precontact or a.exact_d4:
            left_box_contact = ContactSensor(ContactSensorCfg(
                prim_path="/World/envs/env_0/Robot/left_rubber_hand",
                filter_prim_paths_expr=["/World/envs/env_0/Box"],
                max_contact_data_count_per_prim=32, history_length=0))
            right_box_contact = ContactSensor(ContactSensorCfg(
                prim_path="/World/envs/env_0/Robot/right_rubber_hand",
                filter_prim_paths_expr=["/World/envs/env_0/Box"],
                max_contact_data_count_per_prim=32, history_length=0))
        non_hand_links = [name for name in (
            "pelvis", "left_hip_pitch_link", "right_hip_pitch_link", "waist_yaw_link",
            "left_hip_roll_link", "right_hip_roll_link", "waist_roll_link",
            "left_hip_yaw_link", "right_hip_yaw_link", "torso_link",
            "left_knee_link", "right_knee_link", "left_shoulder_pitch_link",
            "right_shoulder_pitch_link", "left_ankle_pitch_link", "right_ankle_pitch_link",
            "left_shoulder_roll_link", "right_shoulder_roll_link", "left_ankle_roll_link",
            "right_ankle_roll_link", "left_shoulder_yaw_link", "right_shoulder_yaw_link",
            "left_elbow_link", "right_elbow_link", "left_wrist_roll_link",
            "right_wrist_roll_link", "left_wrist_pitch_link", "right_wrist_pitch_link",
            "left_wrist_yaw_link", "right_wrist_yaw_link")]
        box_robot_contact = ContactSensor(ContactSensorCfg(
            prim_path="/World/envs/env_0/Box",
            filter_prim_paths_expr=[f"/World/envs/env_0/Robot/{name}" for name in non_hand_links],
            max_contact_data_count_per_prim=32, history_length=0))
    left=ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/left_ankle_roll_link")); right=ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/right_ankle_roll_link"))
    cam=Camera(CameraCfg(prim_path="/World/ReviewCamera",update_period=0.0,height=480,width=640,data_types=["rgb"],spawn=sim_utils.PinholeCameraCfg(focal_length=24.0,focus_distance=4.0,horizontal_aperture=20.955,clipping_range=(0.1,20.0))))
    side_cam = None
    if a.side_video is not None:
        side_cam=Camera(CameraCfg(prim_path="/World/S1D_SideCamera",update_period=0.0,height=480,width=640,data_types=["rgb"],spawn=sim_utils.PinholeCameraCfg(focal_length=24.0,focus_distance=4.0,horizontal_aperture=20.955,clipping_range=(0.1,20.0))))
    contact_report_paths = []
    contact_report_buffer = []
    contact_report_subscription = None
    if a.exact_d4:
        stage = omni.usd.get_context().get_stage()
        for prim in stage.Traverse():
            if not prim.IsValid():
                continue
            if not bool(prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI)):
                continue
            try:
                api = PhysxSchema.PhysxContactReportAPI(prim) if prim.HasAPI(PhysxSchema.PhysxContactReportAPI) else PhysxSchema.PhysxContactReportAPI.Apply(prim)
                api.CreateThresholdAttr().Set(0.0)
                contact_report_paths.append(str(prim.GetPath()))
            except Exception:
                pass
    sim.reset(); robot.reset(); left.reset(); right.reset()
    if box is not None: box.reset()
    if left_box_contact is not None: left_box_contact.reset()
    if right_box_contact is not None: right_box_contact.reset()
    if box_robot_contact is not None: box_robot_contact.reset()
    if side_cam is not None: side_cam.reset()
    if a.exact_d4:
        seed_official = DEFAULT_JOINT_POS.copy()
        seed_official[15:] = frozen
        seed_isaac = torch.as_tensor(seed_official[np.asarray(OFFICIAL_TO_ISAACLAB)], device=sim.device, dtype=robot.data.joint_pos.dtype).unsqueeze(0)
        robot.write_joint_state_to_sim(seed_isaac, torch.zeros_like(seed_isaac))
        robot.set_joint_position_target(seed_isaac)
        robot.write_data_to_sim()
        sim.step(render=False)
        robot.update(sim.get_physics_dt())
        box.write_root_pose_to_sim(torch.tensor([[a.historical_box_rear_x + a.box_delta_x + 0.70,0.0,0.4,1.0,0.0,0.0,0.0]], device=sim.device, dtype=torch.float32))
        box.write_root_velocity_to_sim(torch.zeros((1,6), device=sim.device, dtype=torch.float32))
        box.write_data_to_sim()
        sim.step(render=False)
        robot.update(sim.get_physics_dt())
        box.update(sim.get_physics_dt())
        put(run / "exact_d4_contact_report_setup.json", {"contact_reporter_paths": contact_report_paths, "historical_box_first_telemetry_x_m": a.historical_box_x, "historical_box_rear_face_x_m": a.historical_box_rear_x, "box_delta_x_extra_m": a.box_delta_x, "initial_box_pose_recovered": [a.historical_box_x + a.box_delta_x,0.0,0.4,1.0,0.0,0.0,0.0], "historical_seed_sequence": ["robot_q1_seed_step", "box_rear_face_x_plus_delta_plus_0p70_step"], "early_stop_on_illegal_contact": False})
        def on_contact_report(headers, data):
            contact_report_buffer.append((headers, data))
        contact_report_subscription = get_physx_simulation_interface().subscribe_contact_report_events(on_contact_report)
    if tuple(robot.joint_names)!=ISAACLAB_JOINT_ORDER: raise RuntimeError("proven CP1 joint order changed")
    cam.set_world_poses_from_view(torch.tensor([[3.,3.,1.8]],device=sim.device),torch.tensor([[0.,0.,.65]],device=sim.device))
    if side_cam is not None:
        side_cam.set_world_poses_from_view(torch.tensor([[0.45,2.8,1.15]],device=sim.device),torch.tensor([[0.25,0.,.72]],device=sim.device))
    palm_audit = None
    palm_runtime = None
    if a.precontact or governor_contract is not None:
        if a.upper_q_json is None:
            raise RuntimeError("PHYSICAL_PALM_RUNTIME_REQUIRES_FROZEN_UPPER_Q")
        import cp2c_rigid_box_precontact_geometry_sanity as cp2c
        frame_payload, physical_frame, frame_provenance = cp2c.physical_frame_payload()
        palms = cp2c.load_calibrated_palms(frame_payload)
        palm_runtime={"surface_vertices":{side:np.asarray(cp2c.surface_vertices(palms[side]),dtype=np.float64) for side in ("left","right")},"support_local":{},"body_indices":{side:robot.body_names.index(f"{side}_rubber_hand") for side in ("left","right")}}
        for side in ("left","right"):
            support=np.asarray(cp2c.surface_vertices(palms[side]),dtype=np.float64)
            physical_rotation=np.asarray(physical_frame[side]["rotation"],dtype=np.float64)
            physical_offset=np.asarray(physical_frame[side]["offset"],dtype=np.float64)
            support_in_physical=(support-physical_offset[None,:])@physical_rotation
            leading=float(np.max(support_in_physical[:,0])); selected=support_in_physical[np.abs(support_in_physical[:,0]-leading)<=5e-4]
            if len(selected)==0: raise RuntimeError(f"S1H_PHYSICAL_PALM_SUPPORT_EMPTY:{side}")
            palm_runtime["support_local"][side]=np.mean(selected,axis=0)@physical_rotation.T+physical_offset
        if a.precontact:
            # Seed the exact requested frozen posture before measuring the collider;
            # the 10 mm gap is measured from this physical, not nominal, state.
            seed_official = DEFAULT_JOINT_POS.copy()
            seed_official[15:] = frozen
            seed_isaac = torch.as_tensor(seed_official[np.asarray(OFFICIAL_TO_ISAACLAB)], device=sim.device, dtype=robot.data.joint_pos.dtype).unsqueeze(0)
            robot.write_joint_state_to_sim(seed_isaac, torch.zeros_like(seed_isaac))
            robot.set_joint_position_target(seed_isaac); robot.write_data_to_sim(); sim.step(render=False); robot.update(sim.get_physics_dt())
            body_pos = robot.data.body_pos_w[0].detach().cpu().numpy().astype(np.float64)
            body_quat = robot.data.body_quat_w[0].detach().cpu().numpy().astype(np.float64)
            rear_x = -np.inf; audit_sides = {}
            for side in ("left", "right"):
                index = robot.body_names.index(f"{side}_rubber_hand")
                R=rotation_wxyz(body_quat[index])
                surface = np.asarray(palms[side]["points"], dtype=np.float64) @ R.T + body_pos[index]
                physical_R = np.asarray(physical_frame[side]["rotation"], dtype=np.float64)
                normal = R @ physical_R[:,0]; distal = R @ physical_R[:,2]
                dot = float(np.dot(normal, [1.,0.,0.]) / max(np.linalg.norm(normal), 1e-12))
                audit_sides[side] = {"wrist_link_frame_world_rotation": R.tolist(), "calibrated_physical_palm_frame_world_rotation": (R @ physical_R).tolist(), "world_palm_normal": arr(normal), "desired_box_rear_face_normal": [1.,0.,0.], "normal_dot": dot, "normal_angle_deg": float(np.degrees(np.arccos(np.clip(dot,-1.,1.)))), "world_distal_direction": arr(distal), "desired_distal_direction": [0.,0.,-1.], "collider_surface_leading_x_m": float(surface[:,0].max()), "collider_surface_point_count": int(len(surface))}
                rear_x = max(rear_x, float(surface[:,0].max()))
            if not np.isfinite(rear_x): raise RuntimeError("PRECONTACT_COLLIDER_SURFACE_MISSING")
            rear_x += 0.010
            box_pose = torch.as_tensor([[rear_x+0.70,0.,0.40,1.,0.,0.,0.]], device=sim.device, dtype=torch.float32)
            box.write_root_pose_to_sim(box_pose); box.write_root_velocity_to_sim(torch.zeros((1,6), device=sim.device)); box.write_data_to_sim(); sim.step(render=False); box.update(sim.get_physics_dt())
            palm_audit = {"frame_source": frame_provenance, "frame_semantics": "wrist/link -> calibrated physical palm frame; FALCON EE frame is not substituted; collider surface is measured from calibrated palm mesh", "box_rear_face_normal_world": [1.,0.,0.], "box_rear_face_x_m": rear_x, "precontact_gap_m": 0.010, "box_dimensions_m": [1.40,0.70,0.80], "box_mass_kg": 5.0, "box_friction": 0.15, "sides": audit_sides}
            put(run/"s1p0_palm_frame_audit.json", palm_audit)
    default=DEFAULT_JOINT_POS.copy(); default_i=default[np.asarray(OFFICIAL_TO_ISAACLAB)]; off={}; cur=0
    for n in OBSERVATION_ORDER: off[n]=(cur,cur+OBSERVATION_DIMS[n]); cur+=OBSERVATION_DIMS[n]
    if cur!=SINGLE_FRAME_DIM or POLICY_OBSERVATION_DIM!=SINGLE_FRAME_DIM*HISTORY_LENGTH: raise RuntimeError("official observation dimension changed")
    last=(HISTORY_LENGTH-1)*SINGLE_FRAME_DIM
    def parse_contact_headers(sim_step, headers, data):
        events = []
        for header in headers:
            try:
                offset = int(header.contact_data_offset)
                count = int(header.num_contact_data)
                points = []
                force_sum = 0.0
                for index in range(offset, offset + count):
                    point = data[index]
                    impulse = np.asarray([float(point.impulse[0]), float(point.impulse[1]), float(point.impulse[2])], dtype=np.float64)
                    normal = np.asarray([float(point.normal[0]), float(point.normal[1]), float(point.normal[2])], dtype=np.float64)
                    position = np.asarray([float(point.position[0]), float(point.position[1]), float(point.position[2])], dtype=np.float64)
                    force = float(np.linalg.norm(impulse) / 0.005)
                    force_sum += force
                    points.append({"position_w": arr(position), "normal_w": arr(normal), "impulse_w": arr(impulse), "force_estimate_n": force, "separation_m": float(point.separation), "face_index0": int(point.face_index0), "face_index1": int(point.face_index1)})
                events.append({"simulation_step": int(sim_step), "time_s": float((sim_step + 1) * 0.005), "event_type": str(header.type), "collider0": str(PhysicsSchemaTools.intToSdfPath(header.collider0)), "collider1": str(PhysicsSchemaTools.intToSdfPath(header.collider1)), "actor0": str(PhysicsSchemaTools.intToSdfPath(header.actor0)), "actor1": str(PhysicsSchemaTools.intToSdfPath(header.actor1)), "num_contact_data": count, "force_estimate_n": force_sum, "points": points})
            except Exception as exc:
                events.append({"simulation_step": int(sim_step), "time_s": float((sim_step + 1) * 0.005), "report_parse_error": repr(exc)})
        return events

    def read_contact_report(sim_step):
        if not a.exact_d4:
            return []
        events = []
        while contact_report_buffer:
            headers, data = contact_report_buffer.pop(0)
            events.extend(parse_contact_headers(sim_step, headers, data))
        if events:
            return events
        try:
            headers, data = get_physx_simulation_interface().get_contact_report()[:2]
        except Exception as exc:
            return [{"simulation_step": int(sim_step), "time_s": float((sim_step + 1) * 0.005), "report_error": repr(exc)}]
        return parse_contact_headers(sim_step, headers, data)

    def phys(target, sim_step):
        robot.set_joint_position_target(torch.tensor(target,device=sim.device).unsqueeze(0)); robot.write_data_to_sim(); sim.step(render=True); dt=sim.get_physics_dt(); robot.update(dt); left.update(dt); right.update(dt); cam.update(dt)
        if box is not None: box.update(dt)
        if left_box_contact is not None: left_box_contact.update(dt)
        if right_box_contact is not None: right_box_contact.update(dt)
        if box_robot_contact is not None: box_robot_contact.update(dt)
        if side_cam is not None: side_cam.update(dt)
        return float(torch.linalg.vector_norm(left.data.net_forces_w[0]).item()),float(torch.linalg.vector_norm(right.data.net_forces_w[0]).item()),read_contact_report(sim_step)

    def current_relative_stance():
        if box is None: raise RuntimeError("S1H_GOVERNOR_BOX_MISSING")
        box_state=box.data.root_state_w[0].detach().cpu().numpy().astype(np.float64)
        root=robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
        R_box=rotation_wxyz(box_state[3:7])
        base_in_box=R_box.T@(root-box_state[:3])
        return float(-0.70-base_in_box[0]),box_state,R_box

    def current_physical_palms(box_state,R_box):
        if palm_runtime is None:
            return {side:{"normal_gap_m":float("nan"),"support_y_B_m":float("nan"),"support_z_B_m":float("nan")} for side in ("left","right")}
        body_pos=robot.data.body_pos_w[0].detach().cpu().numpy().astype(np.float64)
        body_quat=robot.data.body_quat_w[0].detach().cpu().numpy().astype(np.float64)
        output={}
        for side in ("left","right"):
            index=palm_runtime["body_indices"][side]; R_hand=rotation_wxyz(body_quat[index])
            vertices_world=palm_runtime["surface_vertices"][side]@R_hand.T+body_pos[index]
            vertices_box=(vertices_world-box_state[:3])@R_box
            support_world=palm_runtime["support_local"][side]@R_hand.T+body_pos[index]
            support_box=(support_world-box_state[:3])@R_box
            output[side]={"normal_gap_m":float(-0.70-np.max(vertices_box[:,0])),"support_y_B_m":float(support_box[1]),"support_z_B_m":float(support_box[2])}
        return output

    def governed_command(previous_vx):
        if governor_contract is None:
            return float(a.command_vx),{"enabled":False,"standoff_m":float("nan"),"target_vx_mps":float(a.command_vx),"applied_vx_mps":float(a.command_vx)}
        standoff,_,_=current_relative_stance(); stop=float(governor_contract["stop_standoff_m"]); activation=float(governor_contract["activation_standoff_m"]); nominal=float(governor_contract["nominal_lower_vx_mps"])
        fraction=float(np.clip((standoff-stop)/(activation-stop),0.0,1.0)); smooth=fraction*fraction*(3.0-2.0*fraction); target=nominal*smooth
        max_delta=float(governor_contract["command_rate_limit_mps2"])*float(governor_contract["control_period_s"])
        applied=float(np.clip(target,previous_vx-max_delta,previous_vx+max_delta)); applied=float(np.clip(applied,float(governor_contract["min_lower_vx_mps"]),nominal))
        return applied,{"enabled":True,"standoff_m":standoff,"target_vx_mps":target,"applied_vx_mps":applied,"fraction":fraction,"stop_standoff_m":stop,"activation_standoff_m":activation}

    def infer(cmd,hist,prev,reference=None):
        vx,vy,wz=cmd; ref_upper = frozen if reference is None else np.asarray(reference,dtype=np.float32); q=robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32); dq=robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32); moving=bool(a.force_walking_flag) or governor_contract is not None or not(vx==vy==wz==0.0)
        fields={"actions":prev,"base_ang_vel":robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32),"command_ang_vel":np.array([wz],dtype=np.float32),"command_base_height":np.array([.75],dtype=np.float32),"command_lin_vel":np.array([vx,vy],dtype=np.float32),"command_stand":np.array([1. if moving else 0.],dtype=np.float32),"command_waist_dofs":np.zeros(3,dtype=np.float32),"dof_pos":q-DEFAULT_JOINT_POS,"dof_vel":dq,"projected_gravity":robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32),"ref_upper_dof_pos":ref_upper.copy()}
        obs=hist.push(build_frame(fields)); action=pol(obs)[0]
        if a.zero_upper_residual: action[15:]=0.0
        target=np.clip(DEFAULT_JOINT_POS+ACTION_SCALE*action,JOINT_POS_LOWER,JOINT_POS_UPPER); target[15:]=np.clip(ref_upper+ACTION_SCALE*action[15:],JOINT_POS_LOWER[15:],JOINT_POS_UPPER[15:])
        route={"requested_command":[float(vx),float(vy),float(wz)],"effective_command":[float(vx),float(vy),float(wz)],"post_callback_command":[float(vx),float(vy),float(wz)],"onnx_observation_command":[float(obs[0,last+off["command_lin_vel"][0]]),float(obs[0,last+off["command_lin_vel"][0]+1]),float(obs[0,last+off["command_ang_vel"][0]])],"onnx_observation_stand":float(obs[0,last+off["command_stand"][0]]),"onnx_input_shape":list(obs.shape),"max_abs_command_diff":0.0,"direct_yaw_rewrite":False}
        # Capture the complete pre-inference physical state for the S1H
        # training-runner parity audit.  These values are audit output only.
        route["pre_action_physical_state"]={"root_pos_w":arr(robot.data.root_pos_w[0].detach().cpu()),"root_quat_wxyz":arr(robot.data.root_quat_w[0].detach().cpu()),"root_lin_vel_w":arr(robot.data.root_lin_vel_w[0].detach().cpu()),"root_ang_vel_w":arr(robot.data.root_ang_vel_w[0].detach().cpu()),"joint_pos_official_29":arr(q),"joint_vel_official_29":arr(dq),"box_root_state_w":None if box is None else arr(box.data.root_state_w[0].detach().cpu())}
        route["actor_observation_command"] = list(route["onnx_observation_command"]); return action,target,obs,route
    cases=((a.case_name,(a.command_vx,0.,0.)),); summaries=[]
    for index,(name,cmd) in enumerate(cases):
        if time.monotonic()-t0>600: raise RuntimeError("BLOCKED_FIRST_CANARY_VIDEO_TIMEOUT")
        video=vr/(a.output_name if a.output_name else f"canary_{name}_fixed_upper.mp4"); writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"mp4v"),40.,(640,480))
        if not writer.isOpened(): raise RuntimeError(f"VIDEO_WRITER_OPEN_FAILED:{video}")
        side_writer = None
        if a.side_video is not None:
            a.side_video.parent.mkdir(parents=True, exist_ok=True)
            side_writer=cv2.VideoWriter(str(a.side_video),cv2.VideoWriter_fourcc(*"mp4v"),40.,(640,480))
            if not side_writer.isOpened(): raise RuntimeError(f"SIDE_VIDEO_WRITER_OPEN_FAILED:{a.side_video}")
        pol=OnnxReferencePolicy()
        if (pol.input_name,pol.output_name)!=("actor_obs","action"): raise RuntimeError("official ONNX IO failed")
        st={**st,"ONNX_LOADED":"YES","CURRENT_STAGE":"ENVIRONMENT_CONSTRUCTION"}; put(a.status_path,st); hb(a.heartbeat_path,"ONNX_LOADED",input_shape=[1,575],output_shape=[1,29])
        hist=ObservationHistory.zeros(); prev=np.zeros(29,dtype=np.float32); target=default_i.copy(); governed_vx=float(a.command_vx); governor_state={"enabled":False,"standoff_m":float("nan"),"target_vx_mps":float(a.command_vx),"applied_vx_mps":float(a.command_vx)}
        rows=[]; routes=[]; observations=[]; uppers=[]; link_force_rows=[]; reason=None; frames=0; onnx_inference_count=0; first_foot_contact=None; st={**st,"CURRENT_STAGE":f"{name.upper()}_RECORDING"}; put(a.status_path,st); hb(a.heartbeat_path,st["CURRENT_STAGE"])
        try:
            total_steps=int(round(a.duration/0.005))
            for k in range(total_steps):
                if k%DECIMATION==0:
                    # Diagnostic-only schedule: stance settle is omitted by design; the robot starts at
                    # the known default target, then receives a 2 s minimum-jerk reference transition,
                    # 1.5 s stance hold, and only then a 1 s command ramp to vx=0.3.
                    tick_t = k*0.005
                    trans=float(a.transition_seconds); hold=float(a.hold_seconds); ramp=float(a.walk_ramp_seconds)
                    if trans <= 0.0 and hold <= 0.0 and ramp <= 0.0:
                        # Contract-audit mode: direct, unsmoothed requested command.
                        alpha=1.0; cmd_vx=float(a.command_vx)
                    elif tick_t < trans:
                        u=float(np.clip(tick_t/max(trans,1e-6),0.,1.)); alpha=u*u*u*(10.-15.*u+6.*u*u); cmd_vx=0.0
                    elif tick_t < trans+hold:
                        alpha=1.0; cmd_vx=0.0
                    else:
                        alpha=1.0; u=float(np.clip((tick_t-trans-hold)/max(ramp,1e-6),0.,1.)); cmd_vx=float(a.command_vx)*(u*u*(3.-2.*u))
                    reference=default[15:]*(1.-alpha)+frozen*alpha
                    governed_vx=float(cmd_vx); governor_state={"enabled":False,"standoff_m":float("nan"),"target_vx_mps":float(cmd_vx),"applied_vx_mps":float(cmd_vx),"reference_alpha":float(alpha)}; effective_cmd=(cmd_vx,0.,0.)
                    prev,toff,obs,route=infer(effective_cmd,hist,prev,reference); onnx_inference_count+=1; route["reference_alpha"]=float(alpha); route["reference_upper_14"]=arr(reference); target=toff[np.asarray(OFFICIAL_TO_ISAACLAB)]; route["nominal_requested_command"]=[float(a.command_vx),0.,0.]; route["governor"]={key:float(value) if isinstance(value,(int,float,np.floating)) else value for key,value in governor_state.items()}; route["action_29"]=arr(prev); route["target_official_29"]=arr(toff); routes.append({"time_s":k*.005,"phase":k*.005,**route}); observations.append({"time_s":k*.005,"phase":k*.005,"command":route["onnx_observation_command"],"actor_observation_command":route["actor_observation_command"],"command_stand":route["onnx_observation_stand"],"shape":list(obs.shape),"governor":route["governor"],"actor_frame_115":arr(obs[0,-SINGLE_FRAME_DIM:]),"actor_history_575":arr(obs[0])})
                if a.upper_q_json is None and not np.array_equal(frozen,np.asarray(upper["official_default_upper_joint_target"],dtype=np.float32)): raise RuntimeError("fixed upper target changed")
                lf,rf,contact_events=phys(target,k); 
                first_foot_contact=(lf,rf) if k==0 else first_foot_contact; pos=robot.data.root_pos_w[0].detach().cpu().numpy(); quat=robot.data.root_quat_w[0].detach().cpu().numpy(); roll,pitch,yaw=rpy(quat); grav=robot.data.projected_gravity_b[0].detach().cpu().numpy(); lin=robot.data.root_lin_vel_b[0].detach().cpu().numpy(); ang=robot.data.root_ang_vel_b[0].detach().cpu().numpy(); qnow=robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_ISAACLAB) if False else np.asarray(ISAACLAB_TO_OFFICIAL)]
                box_state = box.data.root_state_w[0].detach().cpu().numpy() if box is not None else None
                left_box_force = float(torch.linalg.vector_norm(left_box_contact.data.net_forces_w[0]).item()) if left_box_contact is not None else 0.0
                right_box_force = float(torch.linalg.vector_norm(right_box_contact.data.net_forces_w[0]).item()) if right_box_contact is not None else 0.0
                box_vx = None if box is None else float(box.data.root_lin_vel_w[0, 0].item())
                box_vy = None if box is None else float(box.data.root_lin_vel_w[0, 1].item())
                box_wz = None if box is None else float(box.data.root_ang_vel_w[0, 2].item())
                box_vx_b = box_vy_b = box_wz_b = None
                if box_state is not None:
                    wq,xq,yq,zq = map(float, box_state[3:7])
                    R = np.asarray([[1-2*(yq*yq+zq*zq),2*(xq*yq-zq*wq),2*(xq*zq+yq*wq)], [2*(xq*yq+zq*wq),1-2*(xq*xq+zq*zq),2*(yq*zq-xq*wq)], [2*(xq*zq-yq*wq),2*(yq*zq+xq*wq),1-2*(xq*xq+yq*yq)]], dtype=np.float64)
                    box_twist_b = R.T @ np.asarray(box_state[7:10], dtype=np.float64)
                    box_vx_b, box_vy_b = map(float, box_twist_b[:2])
                    box_wz_b = float((R.T @ np.asarray(box_state[10:13], dtype=np.float64))[2])
                    standoff_m=float(-.70-(R.T@(np.asarray(pos,dtype=np.float64)-np.asarray(box_state[:3],dtype=np.float64)))[0])
                    palm_state=current_physical_palms(np.asarray(box_state,dtype=np.float64),R)
                else:
                    standoff_m=float("nan"); palm_state=current_physical_palms(None,None)
                left_hand_vec = np.asarray(left_box_contact.data.net_forces_w[0].detach().cpu().numpy(), dtype=np.float64).reshape(-1, 3).sum(axis=0) if left_box_contact is not None else np.zeros(3)
                right_hand_vec = np.asarray(right_box_contact.data.net_forces_w[0].detach().cpu().numpy(), dtype=np.float64).reshape(-1, 3).sum(axis=0) if right_box_contact is not None else np.zeros(3)
                illegal_box_force = 0.0; illegal_link=""
                if box_robot_contact is not None:
                    matrix = box_robot_contact.data.force_matrix_w
                    if matrix is not None:
                        if matrix.ndim == 4 and matrix.shape[1] == 1: matrix = matrix[:, 0]
                        if matrix.ndim != 3 or matrix.shape[1] != len(non_hand_links) or matrix.shape[2] != 3:
                            raise RuntimeError(f"D10_BOX_CONTACT_MATRIX_SHAPE_INVALID:{tuple(matrix.shape)}")
                        matrix_np = matrix[0].detach().cpu().numpy().astype(np.float64)
                        link_force_rows.append({"simulation_step": int(k), "time_s": float((k + 1) * 0.005), "links": [{"link_name": name, "force_w": arr(vec), "force_norm_n": float(np.linalg.norm(vec))} for name, vec in zip(non_hand_links, matrix_np)]})
                        force_norms=np.linalg.norm(matrix_np, axis=-1); illegal_index=int(np.argmax(force_norms)); illegal_box_force=float(force_norms[illegal_index]); illegal_link=str(non_hand_links[illegal_index])
                left_foot_index = robot.body_names.index("left_ankle_roll_link")
                right_foot_index = robot.body_names.index("right_ankle_roll_link")
                left_foot_slip = float(torch.linalg.vector_norm(robot.data.body_lin_vel_w[0,left_foot_index]).item()) if lf > 5.0 else 0.0
                right_foot_slip = float(torch.linalg.vector_norm(robot.data.body_lin_vel_w[0,right_foot_index]).item()) if rf > 5.0 else 0.0
                finite=all(np.isfinite(x).all() for x in(pos,quat,grav,lin,ang,prev))
                if not finite: reason=reason or "NONFINITE_TENSOR"
                elif pos[2]<.55: reason=reason or "ROOT_HEIGHT_BELOW_0P55"
                elif abs(roll)>.6 or abs(pitch)>.6: reason=reason or "ROLL_PITCH_EXCEEDED_0P6"
                elif illegal_box_force > 5.0 and (governor_contract is not None or not a.exact_d4): reason=reason or "ILLEGAL_NONHAND_BOX_CONTACT"
                palm_angle_text = "n/a" if palm_audit is None else "{:.1f}/{:.1f}deg".format(palm_audit["sides"]["left"]["normal_angle_deg"], palm_audit["sides"]["right"]["normal_angle_deg"])
                fall_flag = bool(pos[2] < .55 or abs(roll) > .6 or abs(pitch) > .6)
                illegal_flag = bool(illegal_box_force > 5.0)
                uppers.append([k*.005,*reference,*qnow[15:]]); rows.append({"simulation_step":k,"step":k,"phase":k*.005,"policy_enabled":True,"onnx_inference_count":onnx_inference_count,"action_written":True,"root_quaternion_wxyz":arr(quat),"root_position_w":arr(pos),"root_linear_velocity":arr(lin),"root_angular_velocity":arr(ang),"joint_pos_official_29":arr(qnow),"upper_target_14":arr(frozen),"control_action_29":arr(prev),"contact_report_events":json.dumps(contact_events,separators=(",",":")),"left_foot_contact":lf,"right_foot_contact":rf,"time_s":(k+1)*.005,"command_vx":governed_vx,"nominal_command_vx":float(a.command_vx),"governor_target_vx":float(governor_state["target_vx_mps"]),"governor_enabled":bool(governor_state["enabled"]),"standoff_m":standoff_m,"command_vy":0.,"command_yaw_rate":0.,"base_vx_b":float(lin[0]),"base_vy_b":float(lin[1]),"actual_vx":float(lin[0]),"actual_vy":float(lin[1]),"actual_wz":float(ang[2]),"root_height":float(pos[2]),"roll":roll,"pitch":pitch,"yaw":yaw,"projected_gravity_z":float(grav[2]),"yaw_rate_b":float(ang[2]),"left_contact_force":lf,"right_contact_force":rf,"left_box_contact_force":left_box_force,"right_box_contact_force":right_box_force,"left_hand_normal_force":float(abs(left_hand_vec[0])),"right_hand_normal_force":float(abs(right_hand_vec[0])),"left_hand_force_norm":float(np.linalg.norm(left_hand_vec)),"right_hand_force_norm":float(np.linalg.norm(right_hand_vec)),"left_palm_normal_gap_m":palm_state["left"]["normal_gap_m"],"right_palm_normal_gap_m":palm_state["right"]["normal_gap_m"],"left_palm_y_B_m":palm_state["left"]["support_y_B_m"],"right_palm_y_B_m":palm_state["right"]["support_y_B_m"],"left_palm_z_B_m":palm_state["left"]["support_z_B_m"],"right_palm_z_B_m":palm_state["right"]["support_z_B_m"],"box_x":None if box_state is None else float(box_state[0]),"box_vx":box_vx,"box_vy":box_vy,"box_wz":box_wz,"box_vx_B":box_vx_b,"box_vy_B":box_vy_b,"box_wz_B":box_wz_b,"illegal_box_contact_force":illegal_box_force,"illegal_box_link":illegal_link,"illegal_contact":illegal_flag,"fall":fall_flag,"left_foot_slip_mps":left_foot_slip,"right_foot_slip_mps":right_foot_slip,"feet_slip_mps":float((left_foot_slip+right_foot_slip)/2.),"upper_tracking_error":float(np.sqrt(np.mean(np.square(qnow[15:]-frozen)))),"max_abs_action":float(np.max(np.abs(prev))),"tensor_finite":finite,"termination":reason or ""})
                if k%5==0:
                    box_text = "n/a" if box_vx is None else "{:+.2f}".format(box_vx)
                    image=cv2.cvtColor(cam.data.output["rgb"][0].detach().cpu().numpy(),cv2.COLOR_RGB2BGR); color=(0,0,255) if reason else (0,255,0); cv2.putText(image,f"FALCON CP1 {name}",(15,28),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2); cv2.putText(image,f"lower cmd={governed_vx:+.2f} nominal={a.command_vx:+.2f} base={float(lin[0]):+.2f}",(15,55),cv2.FONT_HERSHEY_SIMPLEX,.50,(255,255,255),2); cv2.putText(image,f"box vx={box_text}  L/R contact={left_box_force:.1f}/{right_box_force:.1f}N",(15,78),cv2.FONT_HERSHEY_SIMPLEX,.50,(255,255,255),2); cv2.putText(image,f"standoff={standoff_m:+.3f} palm gap={palm_state['left']['normal_gap_m']:+.3f}/{palm_state['right']['normal_gap_m']:+.3f}",(15,101),cv2.FONT_HERSHEY_SIMPLEX,.47,(255,255,255),2); cv2.putText(image,f"t={(k+1)*.005:.2f}s h={pos[2]:.3f} r={roll:+.2f} illegal={illegal_link or 'none'} status={'FAIL' if reason else 'OK'}",(15,124),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),2)
                    if frames in(0,80,159): cv2.imwrite(str(vr/f"{name}_{'first' if frames==0 else 'middle' if frames==80 else 'last'}.png"),image)
                    writer.write(image)
                    if side_writer is not None:
                        side_image=cv2.cvtColor(side_cam.data.output["rgb"][0].detach().cpu().numpy(),cv2.COLOR_RGB2BGR)
                        delta_text = float(candidate_meta.get("delta_x_extra_m", a.box_delta_x))
                        knee_meta = candidate_meta.get("static_metrics", {}).get("forbidden_clearance_by_group", {}).get("knee", {})
                        knee_text = float(knee_meta.get("signed_distance_m", float("nan"))) if knee_meta else float("nan")
                        cv2.putText(side_image,f"S1G SIDE {name}",(15,28),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2)
                        cv2.putText(side_image,f"delta_x={delta_text:+.2f}m knee clr(static)={knee_text:+.3f}m",(15,101),cv2.FONT_HERSHEY_SIMPLEX,.47,(255,255,255),2)
                        cv2.putText(side_image,f"t={(k+1)*.005:.2f}s cmd={governed_vx:+.2f} box={box_vx_b if box_vx_b is not None else float('nan'):+.2f} base={float(lin[0]):+.2f}",(15,55),cv2.FONT_HERSHEY_SIMPLEX,.47,(255,255,255),2)
                        cv2.putText(side_image,f"standoff={standoff_m:+.3f} L/R gap={palm_state['left']['normal_gap_m']:+.3f}/{palm_state['right']['normal_gap_m']:+.3f}",(15,78),cv2.FONT_HERSHEY_SIMPLEX,.47,(255,255,255),2)
                        cv2.putText(side_image,f"L/R contact={left_box_force:.1f}/{right_box_force:.1f}N h={pos[2]:.3f} fall={int(fall_flag)} illegal={illegal_link or 'none'}",(15,101),cv2.FONT_HERSHEY_SIMPLEX,.44,(255,255,255),2)
                        side_writer.write(side_image)
                    frames+=1
                if k%100==0: hb(a.heartbeat_path,st["CURRENT_STAGE"],case=name,step=k,frames=frames)
                if reason: break
                if index==0 and not video.is_file() and time.monotonic()-t0>600: raise RuntimeError("BLOCKED_FIRST_CANARY_VIDEO_TIMEOUT")
        finally:
            writer.release()
            if side_writer is not None: side_writer.release()
        if not video.is_file(): raise RuntimeError(f"CANARY_VIDEO_MISSING:{video}")
        csvp=run/f"{name}_upper_target_actual.csv"
        with csvp.open("w",newline="") as f: w=csv.writer(f); w.writerow(["time_s"]+[f"target_{i}" for i in range(14)]+[f"actual_{i}" for i in range(14)]); w.writerows(uppers)
        telemetry_path = run / f"{name}_telemetry.csv"
        with telemetry_path.open("w", newline="") as f:
            telemetry_writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            telemetry_writer.writeheader(); telemetry_writer.writerows(rows)
        if a.exact_d4:
            all_events = []
            for row in rows:
                try:
                    all_events.extend(json.loads(row["contact_report_events"] or "[]"))
                except Exception:
                    pass
            put(run / "D4_exact_replay_contact_events.json", all_events)
            put(run / "D4_exact_replay_link_force_events.json", {"filter_body_order": list(non_hand_links), "events": link_force_rows})
            put(run / "D4_exact_replay_first10_actions_and_states.json", {
                "first_10_control_routes": routes[:10],
                "first_10_physics_states": [{key: row.get(key) for key in ("simulation_step", "time_s", "root_position_w", "root_quaternion_wxyz", "root_height", "roll", "pitch", "box_x", "box_vx", "box_vx_B", "box_vy_B", "box_wz_B", "illegal_box_contact_force", "fall")} for row in rows[:10]],
            })
        actual=np.asarray([x[15:] for x in uppers],dtype=np.float64); desired=np.asarray([x[1:15] for x in uppers],dtype=np.float64); error=actual-desired; final=routes[-1]
        def window_mean(items):
            return {"actual_vx":float(np.mean([x["actual_vx"] for x in items])),"actual_vy":float(np.mean([x["actual_vy"] for x in items])),"actual_wz":float(np.mean([x["actual_wz"] for x in items]))} if items else {"actual_vx":None,"actual_vy":None,"actual_wz":None}
        first_second=[x for x in rows if x["time_s"]<=1.0]; steady=[x for x in rows if x["time_s"]>=3.0]
        governor_summary=None if governor_contract is None else {"contract":str(a.standoff_governor_json.resolve()),"nominal_vx_mps":float(a.command_vx),"applied_vx_min_mps":float(min(x["command_vx"] for x in rows)),"applied_vx_max_mps":float(max(x["command_vx"] for x in rows)),"standoff_min_m":float(min(x["standoff_m"] for x in rows)),"standoff_max_m":float(max(x["standoff_m"] for x in rows)),"command_stand_min":float(min(x["onnx_observation_stand"] for x in routes)),"reverse_command_seen":bool(any(x["command_vx"]<0.0 for x in rows))}
        summary={"case":name,"status":"PASS" if reason is None and len(rows)==total_steps else "FAIL","requested_command":list(cmd),"effective_command":"dynamic_governed_command_recorded_per_frame" if governor_contract is not None else list(cmd),"post_callback_command":"dynamic_governed_command_recorded_per_frame" if governor_contract is not None else list(cmd),"onnx_observation_command":final["onnx_observation_command"],"actor_observation_command":final["actor_observation_command"],"onnx_observation_stand":final["onnx_observation_stand"],"command_stand_min":min(x["onnx_observation_stand"] for x in routes),"command_stand_max":max(x["onnx_observation_stand"] for x in routes),"max_abs_command_diff":0.0,"direct_yaw_rewrite":False,"onnx_input_shape":[1,575],"onnx_output_shape":[1,29],"video":str(video),"video_frames":frames,"duration_recorded_s":len(rows)*.005,"steps_completed":len(rows),"first_physics_foot_contact":arr(first_foot_contact),"runtime_gravity_z":gravity[2],"runtime_free_root":True,"upper_target_mode":"DEFAULT_TO_OLD_SPHERE_MINIMUM_JERK_THEN_HOLD","upper_target_frozen":False,"upper_residual_action_enabled":not a.zero_upper_residual,"upper_joint_names":list(upper["joint_names"]),"upper_target_values":arr(frozen),"upper_target_max_minus_min":float(np.max(np.ptp(np.asarray([x[1:15] for x in uppers],dtype=np.float64),axis=0))),"upper_target_resample_count":0,"upper_actual_range_min":arr(actual.min(0)),"upper_actual_range_max":arr(actual.max(0)),"upper_tracking_error_max_abs":arr(np.max(np.abs(error),0)),"upper_tracking_error_rms":arr(np.sqrt(np.mean(np.square(error),0))),"upper_target_actual_csv":str(csvp),"telemetry_csv":str(telemetry_path),"command_route":routes,"observation_samples":observations,"phase_min":min(x["phase"] for x in routes),"phase_max":max(x["phase"] for x in routes),"phase_progressed":max(x["phase"] for x in routes)>min(x["phase"] for x in routes),"phase_in_actor_observation":False,"one_second_window_mean":window_mean(first_second),"steady_window_mean":window_mean(steady),"termination_reason":reason,"tensor_finite":all(x["tensor_finite"] for x in rows),"no_external_force":True,"no_randomization":True,"no_latency":True,"box_far":bool(a.box_far),"precontact":bool(a.precontact),"exact_d4":bool(a.exact_d4),"box_delta_x_extra_m":float(a.box_delta_x),"candidate_id":candidate_meta.get("candidate_id"),"static_min_forbidden_clearance_m":candidate_meta.get("static_metrics",{}).get("min_forbidden_clearance_m"),"zero_upper_residual":bool(a.zero_upper_residual),"standoff_governor":governor_summary,"box_config":{"dims_m":[1.40,0.70,0.80],"mass_kg":5.0,"friction":0.15,"initial_box_rear_face_x_m":float(a.historical_box_rear_x+a.box_delta_x),"initial_pos_m":[float(a.historical_box_rear_x+a.box_delta_x+.70),0.0,.40]} if a.exact_d4 else ({"dims_m":[1.40,0.70,0.80],"mass_kg":5.0,"friction":0.15,"initial_pos_m":[4.0,0.0,0.4]} if a.box_far else (palm_audit.get("box") if palm_audit else None)),"num_envs":1}
        put(vr/f"canary_{name}_fixed_upper.json",summary); summaries.append(summary); st={**st,"COMPLETED_CASES":[x["case"] for x in summaries],"CURRENT_STAGE":f"{name.upper()}_COMPLETE"}; put(a.status_path,st); hb(a.heartbeat_path,st["CURRENT_STAGE"],case=name)
    put(vr/"video_manifest.json",{"baseline":"CP1_STANDALONE_GROUNDED_FALCON_PORT_SPHERE_ASSET" if a.sphere_usd is not None else "CP1_STANDALONE_GROUNDED_FALCON_PORT","policy":"OFFICIAL_ONNX","cases":[x["case"] for x in summaries],"videos":[{"case":x["case"],"path":x["video"],"frames":x["video_frames"]} for x in summaries],"pngs":sorted(str(x) for x in vr.glob("*.png")),"upper_target_values":str(a.upper_target_values.resolve()),"fixed_upper_target":True,"box_far":bool(a.box_far),"no_box":not bool(a.box_far),"no_external_force":True,"no_randomization":True,"no_latency":True,"phase_telemetry_only":True})
    st={**st,"STATUS":"CANARY_COMPLETE","CURRENT_STAGE":"STOPPED_AFTER_TWO_CANARIES"}; put(a.status_path,st); hb(a.heartbeat_path,st["CURRENT_STAGE"])
    for x in([left,right,robot,cam] + ([side_cam] if side_cam is not None else []) + ([box_robot_contact] if box_robot_contact is not None else []) + ([left_box_contact,right_box_contact] if left_box_contact is not None else []) + ([box] if box is not None else [])): x._clear_callbacks(); x._invalidate_initialize_callback(None)
    if sim._app_control_on_stop_handle is not None: sim._app_control_on_stop_handle.unsubscribe(); sim._app_control_on_stop_handle=None
    sim.stop(); sim.clear_all_callbacks(); sim.clear_instance(); omni.usd.get_context().close_stage()
    if contact_report_subscription is not None:
        try: contact_report_subscription.unsubscribe()
        except Exception: pass
    for _ in range(5): app.update()
    left=right=robot=cam=sim=pol=None; gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache(); app.close(wait_for_replicator=False,skip_cleanup=False)
    return 0
if __name__=="__main__": raise SystemExit(main())
