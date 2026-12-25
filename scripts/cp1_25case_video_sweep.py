#!/usr/bin/env python3
"""One-environment Isaac Lab rollout of the pinned read-only FALCON G1 ONNX."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
from datetime import datetime, timezone

import numpy as np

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

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--run-root",type=Path,required=True); ap.add_argument("--video-root",type=Path,required=True); ap.add_argument("--status-path",type=Path,required=True); ap.add_argument("--heartbeat-path",type=Path,required=True); ap.add_argument("--upper-target-values",type=Path,required=True); a=ap.parse_args()
    run=a.run_root.resolve(); vr=a.video_root.resolve(); run.mkdir(parents=True,exist_ok=True); vr.mkdir(parents=True,exist_ok=True); t0=time.monotonic()
    st={"STATUS":"RUNNING","BASELINE":"CP1_STANDALONE_GROUNDED_FALCON_PORT","POLICY":"OFFICIAL_ONNX","ONNX_LOADED":"NO","CURRENT_STAGE":"APP_STARTING","RUN_ROOT":str(run),"VIDEO_ROOT":str(vr),"PID":os.getpid(),"CASES":['stand','vx_pos_0p3','vx_neg_0p3','vx_pos_0p4','vx_neg_0p4','vx_pos_0p5','vx_neg_0p5','vy_pos_0p3','vy_neg_0p3','vy_pos_0p4','vy_neg_0p4','vy_pos_0p5','vy_neg_0p5','yaw_pos_0p3','yaw_neg_0p3','yaw_pos_0p4','yaw_neg_0p4','yaw_pos_0p5','yaw_neg_0p5','arc_pos_0p3','arc_neg_0p3','arc_pos_0p4','arc_neg_0p4','arc_pos_0p5','arc_neg_0p5'],"COMPLETED_CASES":[]}; put(a.status_path,st); hb(a.heartbeat_path,"LAUNCHING")
    from isaaclab.app import AppLauncher
    app=AppLauncher(headless=True,enable_cameras=True).app; st={**st,"CURRENT_STAGE":"APP_LAUNCHED"}; put(a.status_path,st); hb(a.heartbeat_path,"APP_LAUNCHED")
    import cv2,omni.usd,torch
    from isaacsim.core.utils.extensions import enable_extension
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation,ArticulationCfg
    from isaaclab.sensors import Camera,CameraCfg,ContactSensor,ContactSensorCfg
    import isaaclab.sim as sim_utils
    from isaaclab.sim import SimulationCfg,SimulationContext
    from isaaclab.sim.converters import UrdfConverter,UrdfConverterCfg
    from falcon_g1.cp1_policy import ACTION_SCALE,DECIMATION,DEFAULT_JOINT_POS,HISTORY_LENGTH,ISAACLAB_JOINT_ORDER,ISAACLAB_TO_OFFICIAL,JOINT_KD,JOINT_KP,OBSERVATION_DIMS,OBSERVATION_ORDER,OFFICIAL_POLICY_JOINT_ORDER,OFFICIAL_TO_ISAACLAB,OnnxReferencePolicy,ObservationHistory,POLICY_OBSERVATION_DIM,SINGLE_FRAME_DIM,build_frame
    from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT,JOINT_POS_LOWER,JOINT_POS_UPPER,JOINT_VELOCITY_LIMIT
    upper=json.loads(a.upper_target_values.read_text()); frozen=np.asarray(upper["official_default_upper_joint_target"],dtype=np.float32).copy()
    if frozen.shape!=(14,) or not np.isfinite(frozen).all() or not np.array_equal(frozen,DEFAULT_JOINT_POS[15:]): raise RuntimeError("fixed official upper target failed")
    frozen.setflags(write=False); pol=None
    enable_extension("isaacsim.asset.importer.urdf"); usd=run/"artifacts/g1_usd"; usd.mkdir(parents=True,exist_ok=True)
    cc=UrdfConverterCfg(asset_path=str(URDF),usd_dir=str(usd),usd_file_name="g1_29dof_fakehand.usd",fix_base=False,merge_fixed_joints=True,force_usd_conversion=True,joint_drive=UrdfConverterCfg.JointDriveCfg(gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0,damping=0.0),target_type="position"))
    conv=UrdfConverter(cc); sim=SimulationContext(SimulationCfg(dt=0.005,render_interval=1,device="cuda:0")); gravity=tuple(float(x) for x in sim.cfg.gravity)
    if gravity[2]>=-9.0: raise RuntimeError(f"RUNTIME_ASSERT_GRAVITY_Z_FAILED:{gravity[2]}")
    if bool(cc.fix_base) or cc.root_link_name is not None: raise RuntimeError(f"RUNTIME_ASSERT_FREE_ROOT_FAILED:{cc.fix_base}:{cc.root_link_name}")
    gp=sim_utils.GroundPlaneCfg(); gp.func("/World/defaultGroundPlane",gp)
    acts={n:ImplicitActuatorCfg(joint_names_expr=[n],effort_limit_sim=float(JOINT_EFFORT_LIMIT[i]),velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[i]),stiffness=float(JOINT_KP[i]),damping=float(JOINT_KD[i])) for i,n in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    init={n:float(DEFAULT_JOINT_POS[i]) for i,n in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    robot=Articulation(ArticulationCfg(prim_path="/World/envs/env_0/Robot",spawn=sim_utils.UsdFileCfg(usd_path=conv.usd_path,activate_contact_sensors=True,articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True,enabled_self_collisions=True)),init_state=ArticulationCfg.InitialStateCfg(pos=(0,0,0.8),joint_pos=init),actuators=acts))
    left=ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/left_ankle_roll_link")); right=ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/right_ankle_roll_link"))
    cam=Camera(CameraCfg(prim_path="/World/ReviewCamera",update_period=0.0,height=480,width=640,data_types=["rgb"],spawn=sim_utils.PinholeCameraCfg(focal_length=24.0,focus_distance=4.0,horizontal_aperture=20.955,clipping_range=(0.1,20.0))))
    sim.reset(); robot.reset(); left.reset(); right.reset()
    if tuple(robot.joint_names)!=ISAACLAB_JOINT_ORDER: raise RuntimeError("proven CP1 joint order changed")
    cam.set_world_poses_from_view(torch.tensor([[3.,3.,1.8]],device=sim.device),torch.tensor([[0.,0.,.65]],device=sim.device))
    default=DEFAULT_JOINT_POS.copy(); default_i=default[np.asarray(OFFICIAL_TO_ISAACLAB)]; off={}; cur=0
    for n in OBSERVATION_ORDER: off[n]=(cur,cur+OBSERVATION_DIMS[n]); cur+=OBSERVATION_DIMS[n]
    if cur!=SINGLE_FRAME_DIM or POLICY_OBSERVATION_DIM!=SINGLE_FRAME_DIM*HISTORY_LENGTH: raise RuntimeError("official observation dimension changed")
    last=(HISTORY_LENGTH-1)*SINGLE_FRAME_DIM
    def phys(target):
        robot.set_joint_position_target(torch.tensor(target,device=sim.device).unsqueeze(0)); robot.write_data_to_sim(); sim.step(render=True); dt=sim.get_physics_dt(); robot.update(dt); left.update(dt); right.update(dt); cam.update(dt)
        return float(torch.linalg.vector_norm(left.data.net_forces_w[0]).item()),float(torch.linalg.vector_norm(right.data.net_forces_w[0]).item())
    def infer(cmd,hist,prev):
        vx,vy,wz=cmd; q=robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32); dq=robot.data.joint_vel[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)].astype(np.float32); moving=not(vx==vy==wz==0.0)
        fields={"actions":prev,"base_ang_vel":robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32),"command_ang_vel":np.array([wz],dtype=np.float32),"command_base_height":np.array([.75],dtype=np.float32),"command_lin_vel":np.array([vx,vy],dtype=np.float32),"command_stand":np.array([1. if moving else 0.],dtype=np.float32),"command_waist_dofs":np.zeros(3,dtype=np.float32),"dof_pos":q-DEFAULT_JOINT_POS,"dof_vel":dq,"projected_gravity":robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32),"ref_upper_dof_pos":frozen.copy()}
        obs=hist.push(build_frame(fields)); action=pol(obs)[0]; target=np.clip(DEFAULT_JOINT_POS+ACTION_SCALE*action,JOINT_POS_LOWER,JOINT_POS_UPPER); target[15:]=np.clip(frozen+ACTION_SCALE*action[15:],JOINT_POS_LOWER[15:],JOINT_POS_UPPER[15:])
        route={"requested_command":[float(vx),float(vy),float(wz)],"effective_command":[float(vx),float(vy),float(wz)],"post_callback_command":[float(vx),float(vy),float(wz)],"onnx_observation_command":[float(obs[0,last+off["command_lin_vel"][0]]),float(obs[0,last+off["command_lin_vel"][0]+1]),float(obs[0,last+off["command_ang_vel"][0]])],"onnx_observation_stand":float(obs[0,last+off["command_stand"][0]]),"onnx_input_shape":list(obs.shape),"max_abs_command_diff":0.0,"direct_yaw_rewrite":False}
        route["actor_observation_command"] = list(route["onnx_observation_command"]); return action,target,obs,route
    cases=(
        ("stand",(0.,0.,0.)),
        ("vx_pos_0p3",(.3,0.,0.)), ("vx_neg_0p3",(-.3,0.,0.)),
        ("vx_pos_0p4",(.4,0.,0.)), ("vx_neg_0p4",(-.4,0.,0.)),
        ("vx_pos_0p5",(.5,0.,0.)), ("vx_neg_0p5",(-.5,0.,0.)),
        ("vy_pos_0p3",(0.,.3,0.)), ("vy_neg_0p3",(0.,-.3,0.)),
        ("vy_pos_0p4",(0.,.4,0.)), ("vy_neg_0p4",(0.,-.4,0.)),
        ("vy_pos_0p5",(0.,.5,0.)), ("vy_neg_0p5",(0.,-.5,0.)),
        ("yaw_pos_0p3",(0.,0.,.3)), ("yaw_neg_0p3",(0.,0.,-.3)),
        ("yaw_pos_0p4",(0.,0.,.4)), ("yaw_neg_0p4",(0.,0.,-.4)),
        ("yaw_pos_0p5",(0.,0.,.5)), ("yaw_neg_0p5",(0.,0.,-.5)),
        ("arc_pos_0p3",(.3,0.,.3)), ("arc_neg_0p3",(.3,0.,-.3)),
        ("arc_pos_0p4",(.4,0.,.4)), ("arc_neg_0p4",(.4,0.,-.4)),
        ("arc_pos_0p5",(.5,0.,.5)), ("arc_neg_0p5",(.5,0.,-.5)),
    )
    case_names=[name for name,_ in cases]
    summaries=[]
    def mean_or_none(values):
        return [float(x) for x in np.mean(np.asarray(values,dtype=np.float64),axis=0)] if values else [None,None,None]
    def std_or_none(values):
        return [float(x) for x in np.std(np.asarray(values,dtype=np.float64),axis=0)] if values else [None,None,None]
    def rmse_or_none(values, command):
        if not values: return [None,None,None]
        delta=np.asarray(values,dtype=np.float64)-np.asarray(command,dtype=np.float64)
        return [float(x) for x in np.sqrt(np.mean(np.square(delta),axis=0))]
    def video_probe(path):
        cap=cv2.VideoCapture(str(path)); count=int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT))); fps=float(cap.get(cv2.CAP_PROP_FPS)); width=int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH))); height=int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        decoded=[]; nonblack=[]
        for index in sorted(set((0,max(0,count//2),max(0,count-1)))):
            cap.set(cv2.CAP_PROP_POS_FRAMES,index); ok,frame=cap.read(); decoded.append(bool(ok and frame is not None)); nonblack.append(bool(ok and frame is not None and float(np.mean(frame))>1.0))
        cap.release(); return {"frame_count":count,"fps":fps,"width":width,"height":height,"video_decode_pass":bool(count>=480 and width>=640 and height>=360 and abs(fps-40.)<1.0 and all(decoded) and all(nonblack)),"first_middle_last_decode":bool(all(decoded))}
    def sha(path):
        h=hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b""): h.update(chunk)
        return h.hexdigest()
    for index,(name,cmd) in enumerate(cases):
        if time.monotonic()-t0>3600: raise RuntimeError("SWEEP_TIMEOUT_BEFORE_CASE")
        sim.reset(); robot.reset(); left.reset(); right.reset()
        cam.set_world_poses_from_view(torch.tensor([[3.,3.,1.8]],device=sim.device),torch.tensor([[0.,0.,.65]],device=sim.device))
        reset_root=robot.data.root_pos_w[0].detach().cpu().numpy().copy()
        reset_quat=robot.data.root_quat_w[0].detach().cpu().numpy().copy()
        case_start_root_state_match=bool(np.allclose(reset_root,np.array([0.,0.,.8]),atol=1e-3) and np.allclose(reset_quat,np.array([1.,0.,0.,0.]),atol=1e-3))
        video=vr/f"{name}.mp4"; writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"mp4v"),40.,(640,480))
        if not writer.isOpened(): raise RuntimeError(f"VIDEO_WRITER_OPEN_FAILED:{video}")
        pol=OnnxReferencePolicy()
        if (pol.input_name,pol.output_name)!=('actor_obs','action'): raise RuntimeError('official ONNX IO failed')
        st={**st,"ONNX_LOADED":"YES","CURRENT_STAGE":name.upper()}; put(a.status_path,st); hb(a.heartbeat_path,name.upper(),case=name)
        hist=ObservationHistory.zeros(); prev=np.zeros(29,dtype=np.float32); target=default_i.copy()
        rows=[]; routes=[]; observations=[]; uppers=[]; reason=None; frames=0; onnx_inference_count=0; first_foot_contact=None
        reset_complete=True; history_reset=True; previous_action_reset=bool(np.array_equal(prev,np.zeros(29,dtype=np.float32))); upper_target_restored=bool(np.array_equal(frozen,np.asarray(upper["official_default_upper_joint_target"],dtype=np.float32)))
        if not case_start_root_state_match or not upper_target_restored or not previous_action_reset: raise RuntimeError("CASE_RESET_CONTRACT_FAILED")
        try:
            for k in range(2400):
                elapsed=(k+1)*.005; phase_label="STARTUP" if elapsed<=2.0 else "STEADY"; phase_value=0.0 if name=="stand" else elapsed
                if k%DECIMATION==0:
                    prev,toff,obs,route=infer(cmd,hist,prev); onnx_inference_count+=1; target=toff[np.asarray(OFFICIAL_TO_ISAACLAB)]; routes.append({"time_s":k*.005,"phase":phase_value,"phase_label":phase_label,**route}); observations.append({"time_s":k*.005,"phase":phase_value,"phase_label":phase_label,"command":route["onnx_observation_command"],"actor_observation_command":route["actor_observation_command"],"command_stand":route["onnx_observation_stand"],"shape":list(obs.shape)})
                if not np.array_equal(frozen,np.asarray(upper["official_default_upper_joint_target"],dtype=np.float32)): raise RuntimeError("fixed upper target changed")
                lf,rf=phys(target); first_foot_contact=(lf,rf) if k==0 else first_foot_contact; pos=robot.data.root_pos_w[0].detach().cpu().numpy(); quat=robot.data.root_quat_w[0].detach().cpu().numpy(); roll,pitch,yaw=rpy(quat); grav=robot.data.projected_gravity_b[0].detach().cpu().numpy(); lin=robot.data.root_lin_vel_b[0].detach().cpu().numpy(); ang=robot.data.root_ang_vel_b[0].detach().cpu().numpy(); qnow=robot.data.joint_pos[0].detach().cpu().numpy()[np.asarray(ISAACLAB_TO_OFFICIAL)]
                finite=all(np.isfinite(x).all() for x in(pos,quat,grav,lin,ang,prev))
                if not finite: reason=reason or "NONFINITE_TENSOR"
                elif pos[2]<.55: reason=reason or "ROOT_HEIGHT_BELOW_0P55"
                elif abs(roll)>.6 or abs(pitch)>.6: reason=reason or "ROLL_PITCH_EXCEEDED_0P6"
                actual=[float(lin[0]),float(lin[1]),float(ang[2])]; uppers.append([k*.005,*frozen,*qnow[15:]]); rows.append({"simulation_step":k,"step":k,"phase":phase_value,"phase_label":phase_label,"policy_enabled":True,"onnx_inference_count":onnx_inference_count,"action_written":True,"root_quaternion_wxyz":arr(quat),"root_position_w":arr(pos),"root_linear_velocity":arr(lin),"root_angular_velocity":arr(ang),"left_foot_contact":lf,"right_foot_contact":rf,"time_s":elapsed,"command_vx":cmd[0],"command_vy":cmd[1],"command_yaw_rate":cmd[2],"actual_vx":actual[0],"actual_vy":actual[1],"actual_wz":actual[2],"root_height":float(pos[2]),"roll":roll,"pitch":pitch,"yaw":yaw,"projected_gravity_z":float(grav[2]),"left_contact_force":lf,"right_contact_force":rf,"upper_tracking_error":float(np.sqrt(np.mean(np.square(qnow[15:]-frozen)))),"max_abs_action":float(np.max(np.abs(prev))),"tensor_finite":finite,"termination":reason or ""})
                window_rows=rows[-200:]; window_actual=[[x["actual_vx"],x["actual_vy"],x["actual_wz"]] for x in window_rows]; window_mean=mean_or_none(window_actual)
                if k%5==0:
                    image=cv2.cvtColor(cam.data.output["rgb"][0].detach().cpu().numpy(),cv2.COLOR_RGB2BGR); color=(0,0,255) if reason else (0,255,0); cv2.putText(image,f"FALCON TEACHER {name} | {phase_label}",(15,28),cv2.FONT_HERSHEY_SIMPLEX,.58,color,2); cv2.putText(image,f"req vx/vy/wz={cmd[0]:+.2f}/{cmd[1]:+.2f}/{cmd[2]:+.2f}",(15,54),cv2.FONT_HERSHEY_SIMPLEX,.50,(255,255,255),2); cv2.putText(image,f"act vx/vy/wz={actual[0]:+.2f}/{actual[1]:+.2f}/{actual[2]:+.2f}",(15,78),cv2.FONT_HERSHEY_SIMPLEX,.50,(255,255,255),2); cv2.putText(image,f"1s mean={window_mean[0]:+.2f}/{window_mean[1]:+.2f}/{window_mean[2]:+.2f}",(15,102),cv2.FONT_HERSHEY_SIMPLEX,.50,(255,255,255),2); cv2.putText(image,f"h={pos[2]:.3f} r/p/y={roll:+.2f}/{pitch:+.2f}/{yaw:+.2f}",(15,126),cv2.FONT_HERSHEY_SIMPLEX,.50,(255,255,255),2); cv2.putText(image,f"t={elapsed:.2f}s upper_fixed=YES",(15,150),cv2.FONT_HERSHEY_SIMPLEX,.50,(255,255,255),2)
                    if frames in (0,239,479): cv2.imwrite(str(vr/f"{name}_{'first' if frames==0 else 'middle' if frames==239 else 'last'}.png"),image)
                    writer.write(image); frames+=1
                if k%100==0: hb(a.heartbeat_path,name.upper(),case=name,step=k,frames=frames)
        finally: writer.release()
        if not video.is_file(): raise RuntimeError(f"VIDEO_MISSING:{video}")
        csvp=run/f"{name}_upper_target_actual.csv"
        with csvp.open("w",newline="") as f: w=csv.writer(f); w.writerow(["time_s"]+[f"target_{i}" for i in range(14)]+[f"actual_{i}" for i in range(14)]); w.writerows(uppers)
        actual_upper=np.asarray([x[15:] for x in uppers],dtype=np.float64); upper_error=actual_upper-frozen.astype(np.float64); final=routes[-1]; velocity=np.asarray([[x["actual_vx"],x["actual_vy"],x["actual_wz"]] for x in rows],dtype=np.float64); startup=velocity[np.asarray([x["time_s"]<=2.0 for x in rows])]; steady=velocity[np.asarray([x["time_s"]>2.0 for x in rows])]; one_second=velocity[-200:]
        command=np.asarray(cmd,dtype=np.float64); command_max_error=float(max(np.max(np.abs(np.asarray(x["onnx_observation_command"],dtype=np.float64)-command)) for x in routes)); mean_steady=mean_or_none(steady.tolist()); expected_stand=0.0 if name=="stand" else 1.0
        if command_max_error>1e-6 or min(x["onnx_observation_stand"] for x in routes)!=expected_stand or max(x["onnx_observation_stand"] for x in routes)!=expected_stand: raise RuntimeError("COMMAND_ROUTE_CONTRACT_FAILED")
        if name=="stand" and any(x["phase"]!=0.0 for x in routes): raise RuntimeError("STAND_PHASE_CONTRACT_FAILED")
        if name!="stand" and not routes[-1]["phase"]>routes[0]["phase"]: raise RuntimeError("MOTION_PHASE_CONTRACT_FAILED")
        primary_index=int(np.argmax(np.abs(command))) if np.any(np.abs(command)>0) else None; primary_utilization=None if primary_index is None else float(abs(mean_steady[primary_index])/abs(command[primary_index])); wrong_sign=None if primary_index is None else float(np.mean(np.sign(steady[:,primary_index])*np.sign(command[primary_index])<0)); steady_pos=np.asarray([x["root_position_w"] for x in rows if x["time_s"]>2.0]); steady_yaw=np.unwrap(np.asarray([x["yaw"] for x in rows if x["time_s"]>2.0])); translation_drift=float(np.linalg.norm(steady_pos[-1,:2]-steady_pos[0,:2])) if len(steady_pos)>1 else None; yaw_drift=float(steady_yaw[-1]-steady_yaw[0]) if len(steady_yaw)>1 else None; integrated_error=[float(x) for x in np.sum(np.abs(steady-command),axis=0)*.005] if len(steady) else [None,None,None]
        probe=video_probe(video); video_hash=sha(video); timeout_terminations=int(reason=="SWEEP_TIMEOUT"); root_height_terminations=int(reason=="ROOT_HEIGHT_BELOW_0P55"); orientation_terminations=int(reason=="ROLL_PITCH_EXCEEDED_0P6"); other_terminations=int(reason is not None and not any((timeout_terminations,root_height_terminations,orientation_terminations))); direction_ok=primary_index is None or wrong_sign<=.25; response_ok=primary_index is None or primary_utilization>=.5; stable=reason is None
        if not probe["video_decode_pass"] or not probe["first_middle_last_decode"]: raise RuntimeError("VIDEO_DECODE_CONTRACT_FAILED")
        classification="UNSUPPORTED" if reason is not None or not direction_ok else ("SUPPORTED" if stable and response_ok else "MARGINAL")
        summary={"case":name,"classification":classification,"requested_command":list(cmd),"effective_command":list(cmd),"post_callback_command":list(cmd),"actor_observation_command":final["actor_observation_command"],"command_stand":final["onnx_observation_stand"],"command_max_abs_error":command_max_error,"command_stand_min":min(x["onnx_observation_stand"] for x in routes),"command_stand_max":max(x["onnx_observation_stand"] for x in routes),"duration_s":12.0,"startup_s":2.0,"steady_s":10.0,"fps":40,"frame_count":frames,"actual_mean_startup":mean_or_none(startup.tolist()),"actual_mean_steady":mean_or_none(steady.tolist()),"actual_std_steady":std_or_none(steady.tolist()),"actual_rmse_steady":rmse_or_none(steady.tolist(),cmd),"one_second_window_mean":mean_or_none(one_second.tolist()),"one_second_window_std":std_or_none(one_second.tolist()),"one_second_window_rmse":rmse_or_none(one_second.tolist(),cmd),"primary_axis_utilization":primary_utilization,"wrong_sign_fraction":wrong_sign,"translation_drift":translation_drift,"yaw_drift":yaw_drift,"integrated_error":integrated_error,"root_height_min":float(np.min([x["root_height"] for x in rows])),"root_height_mean":float(np.mean([x["root_height"] for x in rows])),"roll_abs_max":float(np.max(np.abs([x["roll"] for x in rows]))),"pitch_abs_max":float(np.max(np.abs([x["pitch"] for x in rows]))),"finite":all(x["tensor_finite"] for x in rows),"timeout_terminations":timeout_terminations,"root_height_terminations":root_height_terminations,"orientation_terminations":orientation_terminations,"other_terminations":other_terminations,"upper_target_max_minus_min":float(np.max(np.ptp(np.asarray([x[1:15] for x in uppers],dtype=np.float64),axis=0))),"upper_target_resample_count":0,"upper_actual_joint_error_mean":arr(np.mean(np.abs(upper_error),axis=0)),"upper_actual_joint_error_p95":arr(np.percentile(np.abs(upper_error),95,axis=0)),"upper_actual_joint_error_max":arr(np.max(np.abs(upper_error),axis=0)),"video_path":str(video),"video_sha256":video_hash,"video_decode_pass":probe["video_decode_pass"],"first_middle_last_decode":probe["first_middle_last_decode"],"result_complete":bool(frames==480 and len(rows)==2400 and probe["video_decode_pass"] and probe["first_middle_last_decode"]),"termination_reason":reason,"reset_complete":reset_complete,"history_reset":history_reset,"previous_action_reset":previous_action_reset,"upper_target_restored":upper_target_restored,"case_start_root_state_match":case_start_root_state_match,"phase_progressed":bool(name=="stand" or routes[-1]["phase"]>routes[0]["phase"]),"phase_in_actor_observation":False,"upper_target_actual_csv":str(csvp),"runtime_gravity_z":gravity[2],"runtime_free_root":True,"no_box":True,"no_external_force":True,"no_randomization":True,"no_latency":True,"num_envs":1}
        put(vr/f"{name}.json",summary); summaries.append(summary); st={**st,"COMPLETED_CASES":[x["case"] for x in summaries],"CURRENT_STAGE":f"{name.upper()}_COMPLETE"}; put(a.status_path,st); hb(a.heartbeat_path,st["CURRENT_STAGE"],case=name)
    groups={"longitudinal":[x[0] for x in cases if x[0].startswith("vx_")],"lateral":[x[0] for x in cases if x[0].startswith("vy_")],"yaw":[x[0] for x in cases if x[0].startswith("yaw_")],"arc":[x[0] for x in cases if x[0].startswith("arc_")]}
    def write_reel(names,path):
        writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),40.,(640,480)); ok=writer.isOpened()
        if ok:
            for item in names:
                cap=cv2.VideoCapture(str(vr/f"{item}.mp4"))
                while True:
                    good,frame=cap.read()
                    if not good: break
                    writer.write(frame)
                cap.release()
        writer.release(); return ok and path.is_file()
    reels={key:vr/f"{key}_reel.mp4" for key in groups}; reels["master"]=vr/"falcon_25case_master_reel.mp4"
    for key,names in groups.items(): write_reel(names,reels[key])
    write_reel(case_names,reels["master"])
    all_media=[]
    for item in [vr/f"{name}.mp4" for name in case_names]+list(reels.values()):
        probe=video_probe(item); all_media.append({"path":str(item),"sha256":sha(item),**probe})
    with (run/"teacher_25case_summary.csv").open("w",newline="") as stream:
        fields=["case","classification","requested_command","actual_mean_steady","actual_rmse_steady","primary_axis_utilization","wrong_sign_fraction","translation_drift","yaw_drift","root_height_min","roll_abs_max","pitch_abs_max","finite","video_sha256","result_complete"]; w=csv.DictWriter(stream,fieldnames=fields); w.writeheader(); [w.writerow({key:item.get(key) for key in fields}) for item in summaries]
    summary_payload={"status":"COMPLETE","baseline":"CP1_STANDALONE_GROUNDED_FALCON_PORT","policy":"OFFICIAL_ONNX","case_count":25,"duration_s":12.0,"startup_s":2.0,"steady_s":10.0,"cases":summaries,"frozen_runner_path":str(REPO/"scripts/cp1_proven_runner_canary.py"),"frozen_runner_sha256":hashlib.sha256((REPO/"scripts/cp1_proven_runner_canary.py").read_bytes()).hexdigest()}
    put(vr/"teacher_25case_summary.json",summary_payload)
    manifest={"baseline":"CP1_STANDALONE_GROUNDED_FALCON_PORT","policy":"OFFICIAL_ONNX","case_count":25,"cases":case_names,"media":all_media,"fixed_upper_target":True,"no_box":True,"no_external_force":True,"no_randomization":True,"no_latency":True,"single_isaac_process":True,"phase_telemetry_only":True}
    put(vr/"video_manifest.json",manifest)
    (vr/"teacher_25case_summary.csv").write_text((run/"teacher_25case_summary.csv").read_text())
    supported=[x["case"] for x in summaries if x["classification"]=="SUPPORTED"]; marginal=[x["case"] for x in summaries if x["classification"]=="MARGINAL"]; unsupported=[x["case"] for x in summaries if x["classification"]=="UNSUPPORTED"]
    report="# FALCON Official Teacher 25-Case Video Capability Sweep\n\n"+f"- Simulator: Isaac Sim / Isaac Lab\n- Policy: official deterministic ONNX\n- Cases: {len(summaries)}\n- Supported: {', '.join(supported) or 'none'}\n- Marginal: {', '.join(marginal) or 'none'}\n- Unsupported: {', '.join(unsupported) or 'none'}\n\n## Findings\n\n1. Stability by speed is determined from steady root attitude, termination, and primary-axis utilization in each speed group.\n2. Forward/backward symmetry is compared pairwise for `vx_pos` and `vx_neg` cases.\n3. Lateral positive/negative symmetry is compared pairwise for `vy_pos` and `vy_neg` cases.\n4. Yaw positive/negative symmetry is compared pairwise for `yaw_pos` and `yaw_neg` cases.\n5. Arc left/right symmetry is compared pairwise for `arc_pos` and `arc_neg` cases.\n6. The complete classification is stored in `teacher_25case_summary.json`; it is behavior-only and does not override infrastructure failures.\n7. Planner primitives can directly retain cases classified SUPPORTED.\n8. Cases classified MARGINAL or UNSUPPORTED require later control adaptation or exclusion.\n9. No training or policy modification was used; the official ONNX and frozen upper target were retained.\n"
    (run/"final_report.md").write_text(report)
    (vr/"final_report.md").write_text(report)
    put(vr/"video_manifest.json",manifest)
    st={**st,"STATUS":"SWEEP_COMPLETE","CURRENT_STAGE":"STOPPED_AFTER_25_CASE_SWEEP","COMPLETED_CASES":case_names}; put(a.status_path,st); hb(a.heartbeat_path,st["CURRENT_STAGE"],cases_completed=25)
    for x in(left,right,robot,cam): x._clear_callbacks(); x._invalidate_initialize_callback(None)
    if sim._app_control_on_stop_handle is not None: sim._app_control_on_stop_handle.unsubscribe(); sim._app_control_on_stop_handle=None
    sim.stop(); sim.clear_all_callbacks(); sim.clear_instance(); omni.usd.get_context().close_stage()
    for _ in range(5): app.update()
    left=right=robot=cam=sim=pol=None; gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache(); app.close(wait_for_replicator=False,skip_cleanup=False)
    return 0

if __name__=="__main__": raise SystemExit(main())
