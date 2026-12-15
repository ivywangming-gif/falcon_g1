#!/usr/bin/env python3
"""ADAPT no-box velocity and deterministic fixed-command box isolation trials."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import mujoco as mj
import numpy as np

from scene_contract import CONFIG, ROOT, compiled, initial, mc, orig, sha, write_json
from run_trial import contacts as mc_contacts
from adapt_adapter import AdaptAdapter


BASE = ROOT / "results/matched_2m/cross_track_recovery/isolation"
SOURCE_SCENE = ROOT / "results/matched_2m/scene.xml"
DT = 0.005
GOLDEN = mc.load_q_upper(ROOT / "frozen_c4/config/golden_q_upper.json")


def csv_write(path, rows):
    if not rows:
        raise ValueError(f"no rows written to {path}")
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def no_box_scene(path):
    tree = ET.parse(SOURCE_SCENE)
    world = tree.find("worldbody")
    box = world.find("body[@name='push_box']")
    if box is None:
        raise ValueError("source shared scene has no push_box body")
    world.remove(box)
    contact = tree.find("contact")
    if contact is not None:
        for pair in list(contact.findall("pair")):
            if pair.get("name") == "floor_push_box":
                contact.remove(pair)
    tree.write(path, encoding="utf-8", xml_declaration=True)


def initialize(plant, adapter, seed, box, q2_initialization_json=None):
    if q2_initialization_json is not None:
        payload = json.loads(Path(q2_initialization_json).read_text())
        initial_state = payload["trial_initial_state"]
        root_pose = np.asarray(initial_state["root_pose"], dtype=np.float64)
        if box:
            box_pose = np.asarray(initial_state["box_pose"], dtype=np.float64)
            plant.reset(root_pose[:3], root_pose[3:], adapter.initial_q,
                        box_center=box_pose[:3], box_yaw=orig.quat_yaw(box_pose[3:]))
        else:
            plant.reset(root_pose[:3], root_pose[3:], adapter.initial_q)
        plant.disable_support()
        return {"initialization": "Q2_RECONSTRUCTED_START_REPLAY", "source_trial": str(q2_initialization_json),
                "source_initial_state": initial_state, "box_present": bool(box),
                "root_pose": root_pose.tolist(), "support_enabled": plant.band.enable}
    if box:
        return initial(plant, adapter.initial_q, seed)
    old = orig.load_historical_static_contract()
    plant.reset(old["root_pos"], old["root_quat"], adapter.initial_q)
    plant.disable_support()
    return {"initialization": "historical static rear template, Golden upper, ADAPT initial lower",
            "root_pos": old["root_pos"].tolist(), "root_quat": old["root_quat"].tolist(),
            "startup_geometry_valid": True, "support_enabled": plant.band.enable}


def no_box_contacts(plant, pre_velocity):
    model, data = plant.model, plant.data
    feet = ("left_ankle_roll_link", "right_ankle_roll_link")
    support, slip, entries = np.zeros(2), np.zeros(2), []
    for index, contact in enumerate(data.contact):
        if plant.floor_geom_id not in (contact.geom1, contact.geom2):
            continue
        other = contact.geom2 if contact.geom1 == plant.floor_geom_id else contact.geom1
        body_id = model.geom_bodyid[other]
        body = model.body(body_id).name
        wrench = np.zeros(6)
        mj.mj_contactForce(model, data, index, wrench)
        force = max(0., float(wrench[0]))
        if force <= 0.05:
            continue
        entries.append({"body": body, "geom": model.geom(other).name,
                        "normal_N": force, "dist_m": float(contact.dist)})
        if body in feet:
            side = feet.index(body)
            support[side] += force
            jac = np.zeros((3, model.nv))
            mj.mj_jac(model, data, jac, None, contact.pos, body_id)
            slip[side] = max(slip[side], float(np.linalg.norm((jac @ pre_velocity)[:2])))
    empty_forces = np.zeros((2, 3))
    return np.zeros(2), empty_forces, empty_forces.copy(), support, slip, {}, {}, {}, [], np.zeros(3), entries


def command_for_no_box(time_s):
    if time_s < 1.0:
        return np.zeros(3, dtype=np.float32), "STAND"
    if time_s < 3.0:
        return np.array([.30, 0, 0], dtype=np.float32), "FORWARD"
    if time_s < 5.0:
        return np.array([-.30, 0, 0], dtype=np.float32), "BACKWARD"
    if time_s < 7.0:
        return np.array([0, .12, 0], dtype=np.float32), "LATERAL_LEFT"
    if time_s < 9.0:
        return np.array([0, -.12, 0], dtype=np.float32), "LATERAL_RIGHT"
    if time_s < 11.0:
        return np.array([0, 0, .30], dtype=np.float32), "YAW_LEFT"
    if time_s < 13.0:
        return np.array([0, 0, -.30], dtype=np.float32), "YAW_RIGHT"
    return np.zeros(3, dtype=np.float32), "STOP"


def command_for_q2_response(time_s, profile="full"):
    """Matched no-box/box schedule including the Q2 low-speed mixed command."""
    if profile == "q2_mixed_pair":
        schedule = (
            (0.0, 1.0, (0.0, 0.0, 0.0), "STAND"),
            (1.0, 5.0, (0.075, -0.120, 0.107), "Q2_MIXED"),
            (5.0, 6.0, (0.0, 0.0, 0.0), "STOP_AFTER_MIXED"),
            (6.0, 9.0, (0.075, -0.120, 0.107), "Q2_MIXED_RESTART"),
        )
        for start, end, command, phase in schedule:
            if start <= time_s < end:
                return np.asarray(command, dtype=np.float32), phase
        return np.zeros(3, dtype=np.float32), "STOP_FINAL"
    schedule = (
        (0.0, 0.8, (0.0, 0.0, 0.0), "STAND"),
        (0.8, 2.0, (0.30, 0.0, 0.0), "FORWARD"),
        (2.0, 2.6, (0.0, 0.0, 0.0), "STOP_AFTER_FORWARD"),
        (2.6, 3.8, (0.30, 0.0, 0.0), "FORWARD_RESTART"),
        (3.8, 5.0, (-0.30, 0.0, 0.0), "BACKWARD"),
        (5.0, 6.2, (0.0, 0.12, 0.0), "LATERAL_LEFT"),
        (6.2, 7.4, (0.0, -0.12, 0.0), "LATERAL_RIGHT"),
        (7.4, 8.6, (0.0, 0.0, 0.30), "YAW_POSITIVE"),
        (8.6, 9.8, (0.0, 0.0, -0.30), "YAW_NEGATIVE"),
        (9.8, 11.8, (0.075, -0.120, 0.107), "Q2_MIXED"),
        (11.8, 12.4, (0.0, 0.0, 0.0), "STOP_AFTER_MIXED"),
        (12.4, 14.4, (0.075, -0.120, 0.107), "Q2_MIXED_RESTART"),
    )
    for start, end, command, phase in schedule:
        if start <= time_s < end:
            return np.asarray(command, dtype=np.float32), phase
    return np.zeros(3, dtype=np.float32), "STOP_FINAL"


def apply_wrist_load(model, data, command, time_s, args):
    """Apply a smooth body-backward load at both current wrist-yaw origins."""
    data.xfrc_applied[:] = 0.0
    data.qfrc_applied[:] = 0.0
    requested = (args.wrist_force_left_N, args.wrist_force_right_N)
    if not any(requested):
        return {"phase": "NO_LOAD", "left_N": 0.0, "right_N": 0.0,
                "left_force_world_N": [0.0, 0.0, 0.0], "right_force_world_N": [0.0, 0.0, 0.0],
                "generalized_wrench_parity_max": 0.0}, 0.0

    ramp = args.wrist_force_ramp_s
    if time_s < 1.0 or time_s >= 9.0:
        phase, scale = "UNLOADED", 0.0
    elif time_s < 1.0 + ramp:
        u = (time_s - 1.0) / ramp
        phase, scale = "RAMP", 0.5 - 0.5 * math.cos(math.pi * u)
    elif time_s < 9.0 - ramp:
        phase, scale = "HOLD", 1.0
    else:
        u = (time_s - (9.0 - ramp)) / ramp
        phase, scale = "RELEASE", 0.5 + 0.5 * math.cos(math.pi * u)

    body_xy = np.asarray(command[:2], dtype=np.float64)
    if np.linalg.norm(body_xy) > 1e-8:
        direction_body = -body_xy / np.linalg.norm(body_xy)
    else:
        direction_body = np.array([-1.0, 0.0])
    base_rot = data.xmat[model.body("pelvis").id].reshape(3, 3)
    yaw = math.atan2(base_rot[1, 0], base_rot[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    direction_world = np.array([c * direction_body[0] - s * direction_body[1],
                                s * direction_body[0] + c * direction_body[1], 0.0])

    records = []
    expected = np.zeros(model.nv)
    submitted = np.zeros(model.nv)
    force_vectors = []
    for side, magnitude in zip(("left", "right"), requested):
        body_id = model.body(f"{side}_wrist_yaw_link").id
        force = direction_world * magnitude * scale
        point = data.xpos[body_id].copy()
        com = data.xipos[body_id].copy()
        torque_com = np.cross(point - com, force)
        data.xfrc_applied[body_id, :3] = force
        data.xfrc_applied[body_id, 3:] = torque_com
        mj.mj_applyFT(model, data, force, np.zeros(3), point, body_id, expected)
        mj.mj_applyFT(model, data, force, torque_com, com, body_id, submitted)
        force_vectors.append(force.tolist())
        records.append({"body": model.body(body_id).name, "body_id": int(body_id),
                        "application_point_world_m": point.tolist(), "body_com_world_m": com.tolist(),
                        "force_world_N": force.tolist(), "torque_about_com_world_Nm": torque_com.tolist(),
                        "extra_torque_at_application_point_Nm": (torque_com - np.cross(point-com, force)).tolist()})
    parity = float(np.max(np.abs(expected - submitted)))
    if parity > 1e-8 or np.any(data.xfrc_applied[model.body("pelvis").id]) or np.any(data.qfrc_applied):
        raise RuntimeError(f"Wrist wrench mapping failed parity/root isolation: {parity}")
    return ({"phase": phase, "left_N": requested[0] * scale, "right_N": requested[1] * scale,
             "left_force_world_N": force_vectors[0], "right_force_world_N": force_vectors[1],
             "wrists": records, "generalized_wrench_parity_max": parity}, parity)


def trial(args):
    out = (BASE / args.name).resolve()
    out.mkdir(parents=True, exist_ok=False)
    scene = out / "scene.xml"
    no_box_scenario = args.scenario in ("no_box", "q2_profile_no_box")
    include_box = args.scenario in ("fixed_box", "q2_profile_box")
    if no_box_scenario:
        no_box_scene(scene)
    else:
        shutil.copyfile(SOURCE_SCENE, scene)
    config = mc.load_yaml(CONFIG)
    plant = mc.Plant(scene, config, include_box=include_box)
    model, data = plant.model, plant.data
    if include_box:
        physical = compiled(model, scene)
    else:
        assert (model.nq, model.nv) == (36, 35)
        assert [model.body(i).name for i in range(model.nbody) if model.body(i).name.startswith("obstacle_")] == []
        physical = {"engine": mj.__version__, "model_sha256": sha(scene), "nq": model.nq,
                    "nv": model.nv, "nu": model.nu, "box_present": False,
                    "robot_body_mass_kg": model.body_mass[1:].tolist(),
                    "dof_damping": model.dof_damping.tolist(),
                    "dof_armature": model.dof_armature.tolist(),
                    "dof_frictionloss": model.dof_frictionloss.tolist()}
    adapter = AdaptAdapter(plant, args.seed, observer_dynamics=args.observer_dynamics)
    adapter.effort = adapter.caps
    wrist_body_ids = np.array([model.body("left_wrist_yaw_link").id,
                               model.body("right_wrist_yaw_link").id], dtype=int)
    root_body_id = model.body("pelvis").id
    unapproved_body_ids = np.array([body_id for body_id in range(model.nbody)
                                    if body_id not in set(wrist_body_ids.tolist())], dtype=int)
    startup = initialize(plant, adapter, args.seed, include_box,
                         args.q2_initialization_json if args.scenario.startswith("q2_profile_") else None)
    adapter.reset()
    if plant.band.enable:
        raise RuntimeError("hidden support must be disabled before integration")
    physics_rows, command_rows, lower_rows, contact_rows, policy_io, wrench_rows = [], [], [], [], [], []
    qpos_history, qvel_history = [], []
    target = adapter.initial_q.copy()
    root_qadr = model.joint("floating_base_joint").qposadr[0]
    root_dadr = model.joint("floating_base_joint").dofadr[0]
    post = mj.MjData(model)
    init_box = np.array([1.8, 0.0]) if include_box else np.zeros(2)
    yaw0 = 0.0
    if include_box:
        robot, box = orig.planar_states(plant)
        init_box = box.center_world_xy_m.copy()
        yaw0 = box.yaw_rad
    duration = args.seconds
    total_10hz = round(duration * 10)
    first_failure = None
    stop_at = None
    pushes = include_box
    phase_name = "FIXED_FORWARD"
    actual = np.zeros(3)
    positions = []
    sample_times = []
    render_enabled = not args.no_video
    if render_enabled:
        model.vis.global_.offwidth, model.vis.global_.offheight = 480, 360
        renderer = mj.Renderer(model, width=480, height=360)
        render_data = mj.MjData(model)
        video_path = out / "isolation.mp4"
        process = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                                     "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "960x360",
                                     "-framerate", "5", "-i", "-", "-vf", "fps=25",
                                     "-c:v", "libx264", "-threads", "2",
                                     "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", str(video_path)],
                                    stdin=subprocess.PIPE)
        from PIL import Image, ImageDraw
    else:
        renderer = process = None
    for high_tick in range(total_10hz):
        t = float(data.time)
        if args.scenario.startswith("q2_profile_"):
            command, phase_name = command_for_q2_response(t, args.profile)
        elif include_box:
            robot, box = orig.planar_states(plant)
            box_delta = box.center_world_xy_m - init_box
            progress = float(box_delta @ np.array([math.cos(yaw0), math.sin(yaw0)]))
            if stop_at is None and progress >= args.distance:
                stop_at = t
            if stop_at is None:
                command = np.array([args.vx, args.vy, args.wz], dtype=np.float32)
                phase_name = "FIXED_FORWARD"
            elif t - stop_at < args.stop_ramp_s:
                command = np.array([args.vx, args.vy, args.wz], dtype=np.float32) * max(0., 1-(t-stop_at)/args.stop_ramp_s)
                phase_name = "DETERMINISTIC_DECELERATION"
            else:
                command = np.zeros(3, dtype=np.float32)
                phase_name = "STOP"
        else:
            command, phase_name = command_for_no_box(t)
        command_rows.append({"time_s": t, "phase": phase_name,
                             "cmd_vx_mps": float(command[0]), "cmd_vy_mps": float(command[1]),
                             "cmd_wz_rad_s": float(command[2])})
        for _ in range(5):
            command = command.copy()
            target = np.asarray(adapter.infer(command), dtype=np.float64)
            policy_telemetry = adapter.telemetry
            raw_action = np.asarray(policy_telemetry["actor_raw_29"], dtype=np.float32).copy()
            residual = np.asarray(policy_telemetry["momentum_residual_35"], dtype=np.float32).copy()
            actor_observation = np.asarray(policy_telemetry["actor_observation_554"], dtype=np.float32).copy()
            policy_io.append({"time_s": float(data.time), "command": command.copy(),
                              "actor_raw_29": raw_action, "momentum_residual_35": residual,
                              "actor_observation_554": actor_observation})
            lower_rows.append({"time_s": float(data.time), "phase": phase_name,
                               "cmd_vx_mps": float(command[0]), "cmd_vy_mps": float(command[1]),
                               "cmd_wz_rad_s": float(command[2]),
                               "actor_observation_l2": float(np.linalg.norm(actor_observation)),
                               "observer_residual_l2": float(np.linalg.norm(residual)),
                               **{f"actor_raw_{i:02d}": float(v) for i, v in enumerate(raw_action[:15])},
                               **{f"observer_residual_{i:02d}": float(v) for i, v in enumerate(residual)},
                               **{f"target_{name}": float(v) for name, v in zip(mc.CANONICAL_JOINTS, target)}})
            for _ in range(4):
                before_v = data.qvel.copy()
                wrench_sample, wrench_parity = apply_wrist_load(model, data, command, float(data.time), args)
                wrench_sample["time_s"] = float(data.time)
                wrench_sample["root_wrench_N_Nm"] = data.xfrc_applied[root_body_id].tolist()
                wrench_rows.append(wrench_sample)
                adapter.step(target, allow_wrist_wrenches=bool(wrench_sample["left_N"] or wrench_sample["right_N"]))
                sample_t = float(data.time)
                contacts_now = mc_contacts(plant, before_v) if include_box else no_box_contacts(plant, before_v)
                load, wrench, moment, feet, slip, forbidden, other, robot_contact, floor_mu, floor_force, items = contacts_now
                post.qpos[:] = data.qpos
                post.qvel[:] = data.qvel
                mj.mj_kinematics(model, post)
                mj.mj_comPos(model, post)
                mj.mj_comVel(model, post)
                root_rot = post.xmat[plant.base_id].reshape(3, 3)
                spatial = post.cvel[plant.base_id]
                linear_body = root_rot.T @ spatial[3:]
                angular_body = root_rot.T @ spatial[:3]
                actual = np.array([linear_body[0], linear_body[1], angular_body[2]])
                sensor_state = adapter.state_from_plant()
                sensor_velocity = np.array([sensor_state.linear_velocity[0], sensor_state.linear_velocity[1],
                                            sensor_state.angular_velocity[2]])
                root_z = float(post.xpos[plant.base_id, 2])
                roll = math.atan2(root_rot[2, 1], root_rot[2, 2])
                pitch = math.atan2(-root_rot[2, 0], math.hypot(root_rot[2, 1], root_rot[2, 2]))
                if include_box:
                    box_rot = post.xmat[plant.box_body_id].reshape(3, 3)
                    box_yaw = math.atan2(box_rot[1, 0], box_rot[0, 0])
                    delta = data.qpos[plant.box_qadr:plant.box_qadr+2] - init_box
                    progress = float(delta @ np.array([math.cos(yaw0), math.sin(yaw0)]))
                    cross = float(delta @ np.array([-math.sin(yaw0), math.cos(yaw0)]))
                    box_x, box_y = map(float, post.xpos[plant.box_body_id, :2])
                    box_yaw_err = math.degrees(orig.wrap(box_yaw-yaw0))
                else:
                    progress = cross = box_x = box_y = box_yaw_err = 0.
                dqmax = float(np.max(np.abs(plant.dq())))
                fall = root_z < .35 or max(abs(roll), abs(pitch)) > 1.25 or dqmax > 45
                row = {"time_s": sample_t, "phase": phase_name, "cmd_vx_mps": float(command[0]),
                       "cmd_vy_mps": float(command[1]), "cmd_wz_rad_s": float(command[2]),
                       "root_vx_body_mps": float(actual[0]), "root_vy_body_mps": float(actual[1]),
                       "root_wz_body_rad_s": float(actual[2]),
                       "error_vx_mps": float(actual[0]-command[0]),
                       "error_vy_mps": float(actual[1]-command[1]),
                       "error_wz_rad_s": float(actual[2]-command[2]),
                       "adapt_imu_vx_mps": float(sensor_velocity[0]),
                       "adapt_imu_vy_mps": float(sensor_velocity[1]),
                       "adapt_imu_wz_rad_s": float(sensor_velocity[2]),
                       "pelvis_z_m": root_z, "root_roll_rad": roll, "root_pitch_rad": pitch,
                       "box_progress_m": progress, "box_cross_track_m": cross,
                       "box_x_m": box_x, "box_y_m": box_y, "box_yaw_error_deg": box_yaw_err,
                       "left_wrist_normal_N": float(load[0]), "right_wrist_normal_N": float(load[1]),
                       "left_wrist_force_world_xyz_N": json.dumps(wrench[0].tolist()),
                       "right_wrist_force_world_xyz_N": json.dumps(wrench[1].tolist()),
                       "external_wrist_load_left_N": wrench_sample["left_N"],
                       "external_wrist_load_right_N": wrench_sample["right_N"],
                       "external_wrist_force_world_json": json.dumps([wrench_sample["left_force_world_N"],
                                                                       wrench_sample["right_force_world_N"]]),
                       "forbidden_contact_bodies": "|".join(sorted(forbidden)),
                       "forbidden_contact_force_N": float(sum(forbidden.values())),
                       "left_foot_support_N": float(feet[0]), "right_foot_support_N": float(feet[1]),
                       "left_foot_slip_mps": float(slip[0]), "right_foot_slip_mps": float(slip[1]),
                       "upper_error_max_rad": float(np.max(np.abs(plant.q()[15:]-GOLDEN))),
                       "torque_saturated_count": int(np.sum(adapter.telemetry["torque_saturated"])),
                       "fall": bool(fall),
                       "hidden_wrench_max_N": float(np.max(np.abs(data.xfrc_applied[unapproved_body_ids]))),
                       "root_external_wrench_max_N": float(np.max(np.abs(data.xfrc_applied[root_body_id]))),
                       "wrench_generalized_parity_max": wrench_parity}
                row.update({f"q_{name}": float(v) for name, v in zip(mc.CANONICAL_JOINTS, plant.q())})
                row.update({f"tau_{name}_Nm": float(v) for name, v in zip(mc.CANONICAL_JOINTS, adapter.telemetry["torque_Nm"])})
                physics_rows.append(row)
                qpos_history.append(data.qpos.copy())
                qvel_history.append(data.qvel.copy())
                contact_rows.extend({"time_s": sample_t-DT, **item} for item in items)
                if len(physics_rows) % 8 == 0:
                    sample_times.append(sample_t)
                    positions.append(data.qpos.copy())
                if high_tick % 1 == 0 and len(physics_rows) % 4 == 0:
                    adapter.after_tick(target)
                if fall and first_failure is None:
                    first_failure = {"time_s": sample_t, "reason": "FALL_OR_DQ_LIMIT",
                                     "pelvis_z_m": root_z, "roll_rad": roll, "pitch_rad": pitch, "dq_max": dqmax}
                elif args.stop_on_safety and first_failure is None and float(sum(forbidden.values())) > 1.0:
                    first_failure = {"time_s": sample_t, "reason": "FORBIDDEN_BOX_CONTACT",
                                     "contact_bodies": sorted(forbidden),
                                     "force_N": float(sum(forbidden.values()))}
                if first_failure is not None and args.stop_on_safety:
                    break
        if first_failure is not None and args.stop_on_safety:
            break
        if render_enabled and high_tick % 2 == 0:
            import PIL.Image
            from PIL import ImageDraw
            frame = PIL.Image.new("RGB", (960, 360), (20, 25, 31))
            for col, azimuth in enumerate((90, 40)):
                render_data.qpos[:] = data.qpos
                render_data.qvel[:] = data.qvel
                mj.mj_forward(model, render_data)
                cam = mj.MjvCamera()
                mj.mjv_defaultCamera(cam)
                cam.type = mj.mjtCamera.mjCAMERA_FREE
                cam.distance, cam.azimuth, cam.elevation = 3.3, azimuth, -14
                cam.lookat[:] = [float(data.qpos[root_qadr]), 0, .7]
                renderer.update_scene(render_data, camera=cam)
                frame.paste(PIL.Image.fromarray(renderer.render()), (col*480, 0))
            draw = ImageDraw.Draw(frame)
            row = physics_rows[-1]
            box_text = f"box progress {row['box_progress_m']:.3f} m  cross-track {row['box_cross_track_m']:.3f} m"
            hud = f"{args.scenario} t={row['time_s']:.2f}s phase={phase_name} cmd={command} actual={[row['root_vx_body_mps'],row['root_vy_body_mps'],row['root_wz_body_rad_s']]} z={row['pelvis_z_m']:.3f}m load={row['external_wrist_load_left_N']:.1f}/{row['external_wrist_load_right_N']:.1f}N"
            draw.rectangle((0, 0, 960, 40), fill=(10, 15, 20))
            draw.text((8, 4), hud, fill="white")
            draw.text((8, 22), box_text + f"  wrists N={row['left_wrist_normal_N']:.1f}/{row['right_wrist_normal_N']:.1f}",
                      fill="white")
            process.stdin.write(np.asarray(frame).tobytes())
    if render_enabled:
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("video encoder failed")
        renderer.close()
    if positions and sample_times[-1] != float(data.time):
        sample_times.append(float(data.time))
        positions.append(data.qpos.copy())
    if positions:
        np.savez_compressed(out/"render_states.npz", time_s=sample_times, qpos=positions)
    csv_write(out/"trace_200hz.csv", physics_rows)
    csv_write(out/"commands_10hz.csv", command_rows)
    csv_write(out/"lower_50hz.csv", lower_rows)
    csv_write(out/"contacts_200hz.csv", contact_rows or [{"time_s": "", "body1": "", "body2": ""}])
    with (out/"wrist_wrenches_200hz.jsonl").open("w") as stream:
        for row in wrench_rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    np.savez_compressed(out/"physics_200hz.npz", qpos=qpos_history, qvel=qvel_history,
                        time_s=np.asarray([r["time_s"] for r in physics_rows]))
    np.savez_compressed(out/"policy_io.npz",
                        time_s=np.asarray([row["time_s"] for row in policy_io]),
                        command=np.asarray([row["command"] for row in policy_io]),
                        actor_raw_29=np.asarray([row["actor_raw_29"] for row in policy_io]),
                        momentum_residual_35=np.asarray([row["momentum_residual_35"] for row in policy_io]),
                        actor_observation_554=np.asarray([row["actor_observation_554"] for row in policy_io]))
    phase_summaries = {}
    for phase in sorted({row["phase"] for row in physics_rows}):
        selected = [row for row in physics_rows if row["phase"] == phase]
        phase_summaries[phase] = {}
        for axis, command_key, actual_key, error_key in (
            ("vx", "cmd_vx_mps", "root_vx_body_mps", "error_vx_mps"),
            ("vy", "cmd_vy_mps", "root_vy_body_mps", "error_vy_mps"),
            ("wz", "cmd_wz_rad_s", "root_wz_body_rad_s", "error_wz_rad_s"),
        ):
            cmd_values = np.asarray([r[command_key] for r in selected])
            actual_values = np.asarray([r[actual_key] for r in selected])
            error_values = np.asarray([r[error_key] for r in selected])
            phase_summaries[phase][axis] = {
                "command_mean": float(np.mean(cmd_values)), "actual_mean": float(np.mean(actual_values)),
                "signed_error_mean": float(np.mean(error_values)), "mae": float(np.mean(np.abs(error_values))),
                "rmse": float(np.sqrt(np.mean(error_values**2))),
            }
    manifest = {"scenario": args.scenario, "seed": args.seed, "physics_dt_s": model.opt.timestep,
                "command_hz": 10, "adapt_hz": 50, "gravity": model.opt.gravity.tolist(),
                "checkpoint_sha256": adapter.contract()["checkpoint_sha256"],
                "upper_config_sha256": adapter.contract()["upper_hold_config_sha256"],
                "scene_sha256": sha(scene), "physics": physical, "startup": startup,
                "first_failure": first_failure, "final_time_s": float(data.time),
                "physics_steps": len(physics_rows), "stop_command_started_s": stop_at,
                "box_final_progress_m": physics_rows[-1]["box_progress_m"],
                "box_final_cross_track_m": physics_rows[-1]["box_cross_track_m"],
                "velocity_tracking_by_phase": phase_summaries,
                "pelvis_z_m": {"mean": float(np.mean([r["pelvis_z_m"] for r in physics_rows])),
                               "min": float(np.min([r["pelvis_z_m"] for r in physics_rows])),
                               "max": float(np.max([r["pelvis_z_m"] for r in physics_rows]))},
                "root_velocity_definition": "pelvis center of mass spatial velocity rotated to pelvis frame",
                "actor_velocity_definition": "ADAPT pelvis-offset IMU site spatial velocity rotated to pelvis frame; logged separately",
                "total_torque_saturated_samples": int(sum(r["torque_saturated_count"] > 0 for r in physics_rows)),
                "policy_history_resets": 1, "policy_history_frame_count": 5,
                "policy_io_samples": len(policy_io), "observer_history_reset_after_start": False,
                "observer_dynamics_mode": adapter.observer_dynamics,
                "observer_dynamics_match": adapter.observer_dynamics_match,
                "force_applied_to_root": False,
                "root_external_wrench_max_N": float(max(row["root_external_wrench_max_N"] for row in physics_rows)),
                "external_wrist_force_contract": {
                    "body_names": ["left_wrist_yaw_link", "right_wrist_yaw_link"],
                    "application_point": "current wrist-yaw body origin; MuJoCo COM wrench includes (origin-COM) x force",
                    "frame": "world force vector from current pelvis yaw and body-frame command direction",
                    "direction": "opposite horizontal command; body -X when command translation is zero",
                    "requested_left_right_N": [args.wrist_force_left_N, args.wrist_force_right_N],
                    "window": "smooth ramp 1.0-1.25 s, hold through mixed command and loaded stop, release 8.75-9.0 s",
                    "generalized_wrench_parity_max": float(max((row["generalized_wrench_parity_max"] for row in wrench_rows), default=0.0)),
                    "actor_force_truth_input": False,
                    "enabled": bool(args.wrist_force_left_N or args.wrist_force_right_N),
                },
                "real_g1_low_cmd_sent": False, "c4_weights_or_inputs_used": False}
    manifest["q2_initialization_json"] = str(args.q2_initialization_json) if args.q2_initialization_json else None
    manifest["stop_on_safety"] = bool(args.stop_on_safety)
    manifest["command_profile"] = ("MATCHED_Q2_MIXED_ONLY_FRESH_START" if args.profile == "q2_mixed_pair"
                                    else "MATCHED_Q2_RESPONSE_22P4S") if args.scenario.startswith("q2_profile_") else "LEGACY"
    write_json(out/"manifest.json", manifest)
    print(json.dumps({"out": str(out), "scenario": args.scenario, "physics_steps": len(physics_rows),
                      "elapsed_s": float(data.time), "first_failure": first_failure,
                      "final_box_progress_m": manifest["box_final_progress_m"]}, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("no_box", "fixed_box", "q2_profile_no_box", "q2_profile_box"), required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, default=4046)
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--vx", type=float, default=.30)
    parser.add_argument("--vy", type=float, default=0.0)
    parser.add_argument("--wz", type=float, default=0.0)
    parser.add_argument("--distance", type=float, default=.5)
    parser.add_argument("--stop-ramp-s", type=float, default=.4)
    parser.add_argument("--q2-initialization-json", type=Path,
                        default=ROOT / "results/matched_2m/reposition_q2_adapt_u8500_seed4046_audit/Q2_REPOSITION_DIAGNOSTIC.json")
    parser.add_argument("--profile", choices=("full", "q2_mixed_pair"), default="full")
    parser.add_argument("--observer-dynamics", choices=("native", "plant_matched"), default="native")
    parser.add_argument("--wrist-force-left-N", type=float, default=0.0)
    parser.add_argument("--wrist-force-right-N", type=float, default=0.0)
    parser.add_argument("--wrist-force-ramp-s", type=float, default=0.25)
    parser.add_argument("--stop-on-safety", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.wrist_force_left_N < 0 or args.wrist_force_right_N < 0:
        parser.error("wrist loads must be nonnegative magnitudes")
    if args.wrist_force_left_N or args.wrist_force_right_N:
        if args.scenario != "q2_profile_no_box" or args.profile != "q2_mixed_pair":
            parser.error("wrist-load observer diagnostics require q2_profile_no_box with q2_mixed_pair")
        if args.wrist_force_ramp_s <= 0 or args.wrist_force_ramp_s >= 4.0:
            parser.error("wrist-force-ramp-s must be in (0, 4)")
    trial(args)


if __name__ == "__main__":
    main()
