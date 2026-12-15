#!/usr/bin/env python3
"""Isolated ADAPT U8500 Q1 reposition physics trial (no historical-state replay)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from dataclasses import dataclass

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from scene_contract import C4, CONFIG, ROOT as PROJECT, SOURCE_SCENE, mc, orig, sha, write_json
from adapt_adapter import AdaptAdapter, CHECKPOINT_SHA, GOLDEN_SHA, ONNX_SHA

FIG3_RUN = Path("/home/ivy/robotics/runs/G1_NEW_BOX_ACCESS_AWARE_FIG3_20261109T171450+0800")
FIG3_SCRIPTS = FIG3_RUN / "scripts"
PLAN_PATH = FIG3_RUN / "NEW_BOX_ACCESS_AWARE_PLAN_OPTIMIZED.json"
DEPLOYMENT_ROOT = Path("/home/ivy/robotics/audit/deployment_original/g1_box_push_deploy_u300_three_package_wiring_v2")
sys.path.insert(0, str(FIG3_SCRIPTS))
sys.path.insert(0, str(DEPLOYMENT_ROOT))
import mujoco_stages_isaac_gate_phase_candidate as historical
import runtime.reposition_controller as reposition_controller
from runtime.reposition_controller import RepositionExecutor

DT = 0.005
PHYSICS_STEPS_PER_COMMAND = 20
POLICY_DECIMATION = 4
WRISTS = ("left_wrist_yaw_link", "right_wrist_yaw_link")
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


@dataclass
class LimitedRepositionCommand:
    requested: np.ndarray
    effective: np.ndarray
    rate_limited: bool


class AdaptRepositionLimiter:
    """Keep the old 10 Hz slew limits while preserving ADAPT's diagonal command direction."""
    LIMITS = np.asarray((0.03, 0.04, 0.08), dtype=np.float32)

    def __init__(self):
        self.previous = np.zeros(3, dtype=np.float32)

    def apply(self, requested, *, push):
        value = np.asarray(requested, dtype=np.float32).reshape(3)
        if not np.isfinite(value).all():
            raise FloatingPointError("reposition command is not finite")
        bounds = np.asarray((-0.36, -0.36, -0.30), dtype=np.float32)
        upper = np.asarray((0.36, 0.36, 0.30), dtype=np.float32)
        value = np.clip(value, bounds, upper)
        effective = self.previous + np.clip(value - self.previous, -self.LIMITS, self.LIMITS)
        limited = bool(np.any(np.abs(effective - value) > 1.0e-6))
        self.previous = effective.copy()
        return LimitedRepositionCommand(value, effective, limited)


def adapt_direction_preserving_body_command(root_xy, root_yaw, target_xy, target_yaw):
    """Bound translation by vector norm instead of independently clipping body X/Y."""
    error = np.asarray(target_xy, dtype=np.float64) - np.asarray(root_xy, dtype=np.float64)
    c, s = math.cos(float(root_yaw)), math.sin(float(root_yaw))
    body = np.asarray((c * error[0] + s * error[1], -s * error[0] + c * error[1]))
    distance = float(np.linalg.norm(error))
    yaw_error = reposition_controller.wrap_angle(float(target_yaw) - float(root_yaw))
    if distance <= 0.055 and abs(yaw_error) <= math.radians(2.0):
        return np.zeros(3, dtype=np.float32)
    translation = 1.35 * body
    if abs(body[0]) > 0.08 and 0.0 < abs(translation[0]) < 0.24:
        translation[0] = math.copysign(0.24, translation[0])
    if abs(body[1]) > 0.06 and 0.0 < abs(translation[1]) < 0.08:
        translation[1] = math.copysign(0.08, translation[1])
    norm = float(np.linalg.norm(translation))
    if norm > 0.36:
        translation *= 0.36 / norm
    yaw = float(np.clip(2.0 * yaw_error, -0.30, 0.30))
    if abs(yaw_error) > math.radians(8.0) and 0.0 < abs(yaw) < 0.12:
        yaw = math.copysign(0.12, yaw)
    return np.asarray((translation[0], translation[1], yaw), dtype=np.float32)


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


def row_write(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def box_contact_summary(plant):
    details = historical.detailed_box_contacts(plant)
    wrist = {name: 0.0 for name in WRISTS}
    other = {}
    for item in details["contacts"]:
        body = str(item["other_body"])
        normal = float(item["normal_force_N"])
        if body in wrist:
            wrist[body] += normal
        elif body not in ("world", "") and normal > 0.01:
            other[body] = other.get(body, 0.0) + normal
    return details, wrist, other


def state_row(plant, *, phase, internal_phase, command, target, adapter, step_index):
    robot, box = historical.planar_states(plant)
    root = plant.root_pos()
    q, dq = plant.q(), plant.dq()
    telemetry = adapter.telemetry
    details, wrist, other = box_contact_summary(plant)
    ground = historical.detailed_ground_contacts(plant)
    foot_force = {name: 0.0 for name in FEET}
    foot_slip = {name: 0.0 for name in FEET}
    for contact in ground["foot_contacts"]:
        body = str(contact["other_body"])
        if body in foot_force:
            foot_force[body] += float(contact["normal_force_N"])
            foot_slip[body] = max(foot_slip[body], float(contact["tangential_slip_speed_mps"]))
    velocity_world, angular_body = plant.root_body_velocity()
    # root_body_velocity returns pelvis velocity in the pelvis frame.
    health = plant.health()
    row = {
        "step": int(step_index), "time_s": float(plant.data.time), "phase": phase,
        "reposition_phase": internal_phase, "cmd_vx": float(command[0]),
        "cmd_vy": float(command[1]), "cmd_wz": float(command[2]),
        "root_x_m": float(robot.world_xy_m[0]), "root_y_m": float(robot.world_xy_m[1]),
        "root_yaw_rad": float(robot.yaw_rad), "pelvis_z_m": float(root[2]),
        "root_vx_body_mps": float(robot.velocity_body_mps[0]),
        "root_vy_body_mps": float(robot.velocity_body_mps[1]),
        "root_wz_body_rad_s": float(robot.yaw_rate_radps),
        "box_x_m": float(box.center_world_xy_m[0]), "box_y_m": float(box.center_world_xy_m[1]),
        "box_yaw_rad": float(box.yaw_rad), "box_vx_world_mps": float(box.velocity_world_mps[0]),
        "box_vy_world_mps": float(box.velocity_world_mps[1]), "box_wz_rad_s": float(box.yaw_rate_radps),
        "left_wrist_N": float(wrist[WRISTS[0]]), "right_wrist_N": float(wrist[WRISTS[1]]),
        "left_foot_N": float(foot_force[FEET[0]]), "right_foot_N": float(foot_force[FEET[1]]),
        "left_foot_slip_mps": float(foot_slip[FEET[0]]), "right_foot_slip_mps": float(foot_slip[FEET[1]]),
        "forbidden_box_body_contact_N": float(sum(other.values())),
        "obstacle_robot_contact": bool(historical.obstacle_contacts(plant)["robot_contact"]),
        "obstacle_box_contact": bool(historical.obstacle_contacts(plant)["box_contact"]),
        "fallen": bool(health["fall"]), "finite": bool(health["finite"]),
        "dq_max_radps": float(health["dq_max_radps"]),
        "actor_upper_target_error_rad": float(telemetry.get("upper_actuator_target_error_rad", 0.0)),
        "c4_vx": float(command[0]), "torque_saturated_count": int(np.count_nonzero(telemetry.get("torque_saturated", []))),
    }
    for i in range(29):
        row[f"q_{i:02d}_rad"] = float(q[i])
        row[f"dq_{i:02d}_radps"] = float(dq[i])
        row[f"qtarget_{i:02d}_rad"] = float(target[i])
        row[f"tau_{i:02d}_Nm"] = float(telemetry.get("torque_Nm", np.zeros(29))[i])
    for body in WRISTS:
        bid = plant.model.body(body).id
        row[f"{body}_x_m"] = float(plant.data.xpos[bid, 0])
        row[f"{body}_y_m"] = float(plant.data.xpos[bid, 1])
        row[f"{body}_z_m"] = float(plant.data.xpos[bid, 2])
    return row, details, ground


def route_clearance_report(model, route, start_xy, staging_xy):
    """Check the translated route against unchanged world-fixed obstacle boxes."""
    params = historical.planner_parameters()
    radius = float(params["robot_radius_m"])
    inflated = radius + float(params["tracking_margin_m"])
    obstacles = []
    for gid in range(model.ngeom):
        name = str(model.geom(gid).name or "")
        if not name.startswith("obstacle_"):
            continue
        center = np.asarray(model.geom_pos[gid][:2], dtype=np.float64)
        half = np.asarray(model.geom_size[gid][:2], dtype=np.float64)
        obstacles.append({"name": name, "bounds_xy_m": [
            float(center[0] - half[0]), float(center[0] + half[0]),
            float(center[1] - half[1]), float(center[1] + half[1])],
            "center_xy_m": center.tolist(), "size_xy_m": (2.0 * half).tolist()})

    def segment_points(points):
        dense = []
        for a, b in zip(points[:-1], points[1:]):
            count = max(2, int(np.linalg.norm(b - a) / 0.005))
            dense.extend(a + (b - a) * t for t in np.linspace(0.0, 1.0, count))
        if len(points) == 1:
            dense.append(points[0])
        return np.asarray(dense, dtype=np.float64)

    paths = {
        "translated_planned_route": segment_points(np.asarray(route, dtype=np.float64)),
        "withdraw_and_join_staging_segments": segment_points(np.asarray([start_xy, staging_xy, route[0]], dtype=np.float64)),
    }
    checks = {}
    for path_name, points in paths.items():
        rows = []
        for obstacle in obstacles:
            x0, x1, y0, y1 = obstacle["bounds_xy_m"]
            delta_x = np.maximum(np.maximum(x0 - points[:, 0], 0.0), points[:, 0] - x1)
            delta_y = np.maximum(np.maximum(y0 - points[:, 1], 0.0), points[:, 1] - y1)
            distance = np.hypot(delta_x, delta_y)
            index = int(np.argmin(distance))
            rows.append({"obstacle": obstacle["name"], "min_center_to_aabb_m": float(distance[index]),
                         "closest_path_xy_m": points[index].tolist(),
                         "clearance_after_robot_radius_m": float(distance[index] - radius),
                         "clearance_after_radius_plus_tracking_margin_m": float(distance[index] - inflated)})
        checks[path_name] = {"obstacles": rows,
                             "minimum_clearance_after_radius_plus_tracking_margin_m": min(
                                 row["clearance_after_radius_plus_tracking_margin_m"] for row in rows)}
    return {"robot_radius_m": radius, "tracking_margin_m": float(params["tracking_margin_m"]),
            "world_obstacle_geometry": obstacles, "path_checks": checks,
            "route_clear_under_planner_margin": bool(checks["translated_planned_route"]["minimum_clearance_after_radius_plus_tracking_margin_m"] >= 0.0)}


def start_state(plant, adapter, case, source_face, actual_box_pose, route):
    static = orig.load_historical_static_contract()
    dims = 2.0 * plant.model.geom("push_box_geom").size.copy()
    bq = actual_box_pose
    box_yaw = float(bq["yaw"])
    box_center = np.asarray([bq["x"], bq["y"], dims[2] / 2.0], dtype=np.float64)
    box_quat = orig.zquat(box_yaw)
    source_root = np.r_[static["root_pos"], static["root_quat"]]
    source_box_center = np.asarray(static["box_center"], dtype=np.float64).copy()
    source_box_center[2] = dims[2] / 2.0
    source_box = np.r_[source_box_center, static["box_quat"]]
    source_face_root = orig.historical_static_face_root(source_root, source_box, source_face, dims)
    source_yaw = float(orig.quat_yaw(source_box[3:7]))
    relative_xy = orig.rot2(-source_yaw) @ (source_face_root[:2] - source_box[:2])
    root_pose = source_face_root.copy()
    root_pose[:2] = box_center[:2] + orig.rot2(box_yaw) @ relative_xy
    root_pose[3:7] = orig.quat_mul(orig.zquat(box_yaw - source_yaw), source_face_root[3:7])
    route_start_distance = float(np.linalg.norm(root_pose[:2] - np.asarray(route[0], dtype=np.float64)))
    if route_start_distance > 0.25:
        raise RuntimeError(f"reconstructed root is not at optimized route entry ({route_start_distance:.3f} m)")
    plant.reset(root_pose[:3], root_pose[3:7], adapter.initial_q,
                box_center=box_center, box_yaw=box_yaw)
    plant.disable_support()
    mj.mj_forward(plant.model, plant.data)
    adapter.reset()
    return {
        "initialization": "ISOLATED_STATIC_RECONSTRUCTED_STATE",
        "source_face": source_face,
        "source_static_contract": str(orig.HISTORICAL_STATIC_CONTRACT_PATH),
        "source_static_contract_sha256": static["sha256"],
        "source_static_box_pose": source_box.tolist(), "source_face_root_pose": source_face_root.tolist(),
        "root_pose": root_pose.tolist(), "box_pose": np.r_[box_center, box_quat].tolist(),
        "distance_to_optimized_route_entry_m": route_start_distance,
        "initial_q_29": adapter.initial_q.tolist(), "initial_qvel_zero": True,
        "adapt_observer_history": "freshly reset from reconstructed physical state",
        "c4_history": "freshly reset and configured for target-face reference",
        "support_enabled": bool(plant.band.enable), "reset_after_trial_start": False,
    }


def run(args):
    if args.adapt_direction_preserving_reposition:
        reposition_controller.body_command = adapt_direction_preserving_body_command
    case_name = "Q1_REAR_TO_RIGHT" if args.case == "q1" else "Q2_RIGHT_TO_REAR"
    out = (args.out or (PROJECT / f"results/matched_2m/reposition_{args.case}_adapt_u8500_reconstructed")).resolve()
    out.mkdir(parents=True, exist_ok=False)
    scene = out / "scene.xml"
    shutil.copyfile(SOURCE_SCENE, scene)
    assert sha(C4) == mc.C4_SHA_EXPECTED
    config = mc.load_yaml(CONFIG)
    plant = mc.Plant(scene, config, include_box=True)
    model = plant.model
    box_id = model.body("push_box").id
    box_geom = model.geom("push_box_geom").id
    box_floor_pair = model.pair("floor_push_box").id
    dimensions = (2.0 * model.geom_size[box_geom]).copy()
    np.testing.assert_allclose(dimensions, [1.12, 0.545, 0.97], atol=1e-12, rtol=0)
    assert abs(float(model.body_mass[box_id]) - 2.0) < 1e-12
    assert np.isclose(model.opt.timestep, DT)
    obstacles = [str(model.geom(i).name) for i in range(model.ngeom) if str(model.geom(i).name).startswith("obstacle_")]
    if len(obstacles) != 3:
        raise RuntimeError(f"expected original 3 obstacle geoms in scene, got {obstacles}")
    physical = {
        "scene_source": str(SOURCE_SCENE), "scene_source_sha256": sha(SOURCE_SCENE),
        "scene_copy_sha256": sha(scene), "mujoco_version": mj.__version__,
        "box_dimensions_m": dimensions.tolist(), "box_mass_kg": float(model.body_mass[box_id]),
        "box_floor_pair_friction": model.pair_friction[box_floor_pair].tolist(),
        "box_floor_pair_condim": int(model.pair_dim[box_floor_pair]), "obstacle_geoms": obstacles,
        "physics_dt_s": float(model.opt.timestep), "hidden_support": False,
    }
    plan = json.loads(PLAN_PATH.read_text())
    case = next(item for item in plan["cases"] if item["case"] == case_name)
    source_face, target_face = str(case["source_face"]), str(case["target_face"])
    actual_box = dict(case["box_pose_q"])
    box_source = {"kind": "optimized_plan_static_box_pose", "path": str(PLAN_PATH), "sha256": sha(PLAN_PATH)}
    if args.case == "q2":
        source_trace = args.box_source.resolve()
        with source_trace.open(newline="") as stream:
            source_rows = list(csv.DictReader(stream))
        if not source_rows:
            raise RuntimeError(f"empty dynamic box source trace: {source_trace}")
        last = source_rows[-1]
        actual_box = {"x": float(last["box_x_m"]), "y": float(last["box_y_m"]), "yaw": float(last["box_yaw_rad"])}
        box_source = {"kind": "actual_dynamic_box_pose_from_right_adapt_seed4046", "trace": str(source_trace),
                      "trace_sha256": sha(source_trace), "source_time_s": float(last["time_s"]),
                      "source_phase": last.get("phase", "unknown"), "source_row": last}
    nominal = case["box_pose_q"]
    route_nominal = np.asarray(case["planned_base_xy"], dtype=np.float64)
    route_rel = route_nominal - np.asarray([nominal["x"], nominal["y"]], dtype=np.float64)[None, :]
    route_rotation = historical.rot2(float(actual_box["yaw"]) - float(nominal["yaw"]))
    route = np.asarray([np.asarray([actual_box["x"], actual_box["y"]], dtype=np.float64) + route_rotation @ point
                        for point in route_rel])
    adapter = AdaptAdapter(plant, args.seed)
    adapter.effort = adapter.caps
    init = start_state(plant, adapter, case, source_face, actual_box, route)
    if plant.band.enable:
        raise RuntimeError("elastic support was not disabled")
    c4 = mc.C4Pipeline(C4, CONFIG, PROJECT / "frozen_c4/config/golden_q_upper.json")
    c4.reset()
    robot0, box0 = historical.planar_states(plant)
    tangent = np.asarray(mc.SOURCE_FACE_TANGENTS[target_face], dtype=np.float64)
    tangent_world = historical.rot2(box0.yaw_rad) @ tangent
    probe_length = 0.7 if target_face == "right" else 3.8
    historical.build_c4_reference(c4, target_face, box0.center_world_xy_m, box0.yaw_rad,
                                   probe_length, box0, current_robot=robot0,
                                   path_tangent_world=tangent_world)
    executor = RepositionExecutor()
    executor.limiter = AdaptRepositionLimiter() if args.adapt_direction_preserving_reposition else c4.limiter
    executor.begin(route, source_face, target_face)
    source_outward = historical.fig3_face_outward(source_face, box0.yaw_rad)
    release_staging = route[0] + 0.30 * source_outward
    route_clearance = route_clearance_report(model, route, robot0.world_xy_m, release_staging)

    commands, trace, contact_events = [], [], []
    qpos, times = [plant.data.qpos.copy()], [float(plant.data.time)]
    last_command = np.zeros(3, dtype=np.float32)
    target = adapter.initial_q.copy()
    stage = "REPOSITION"
    first_event = {"time_s": 0.0, "event": "ISOLATED_RECONSTRUCTED_START",
                   "root_xy": robot0.world_xy_m.tolist(), "box_se2": [*box0.center_world_xy_m, box0.yaw_rad]}
    failure = None
    event_seen = {}
    high_ticks = 0
    actor_calls = 0
    c4_actor_calls = 0
    executor_calls = 0
    physics_steps = 0
    substep_count = 0
    engage_ticks = 0
    row, contact, ground = state_row(plant, phase=stage, internal_phase=executor.phase,
                                     command=last_command, target=target, adapter=adapter, step_index=0)
    trace.append(row)
    contact_events.append({"time_s": 0.0, "phase": stage, "contacts": jsonable(contact["contacts"]),
                           "ground_contacts": jsonable(ground["foot_contacts"])})

    try:
        for high in range(args.max_high_ticks):
            high_ticks += 1
            robot, box = historical.planar_states(plant)
            internal = str(executor.phase)
            action_phase = stage
            guard_inner = internal
            target_xy = target_yaw = template_error = None
            info = {}
            push_stage = f"PUSH_{target_face.upper()}"
            if stage == push_stage:
                result = c4.step(robot, box, (float(plant.data.time) / 1.6) % 1.0)
                command = np.asarray(result["effective_command"], dtype=np.float32)
                raw_action = result["raw_action_3"].copy()
                c4_actor_calls += 1
                c4_observation = result["observation_320"].copy()
            else:
                box_speed = float(np.linalg.norm(box.velocity_world_mps))
                box_forces = plant.box_body_force_map()
                contact_max = float(max(box_forces.values(), default=0.0))
                if internal == "RELEASE":
                    outward = historical.fig3_face_outward(source_face, box.yaw_rad)
                    staging = route[0] + 0.30 * outward
                    delta = route[min(1, len(route) - 1)] - route[0]
                    route_yaw = math.atan2(float(delta[1]), float(delta[0])) if np.linalg.norm(delta) > 1e-8 else robot.yaw_rad
                    release_stage = str(executor.release_stage)
                    target_xy = staging if release_stage in ("WITHDRAW", "ALIGN_ROUTE") else route[0]
                    target_yaw = float(robot.yaw_rad) if release_stage == "WITHDRAW" else route_yaw
                    info.update({"release_stage": release_stage, "staging_xy": staging.tolist(), "route_yaw_rad": route_yaw})
                elif internal == "PRE_ATTACH":
                    target_xy, target_yaw, meta = historical.fig3_template_target(plant, plan, target_face, outward_offset_m=0.16)
                    template_error = historical.fig3_template_error(plant, plan, target_face)
                    info.update(meta)
                elif internal == "ENGAGE":
                    offset = -0.05 if engage_ticks >= 20 else 0.0
                    target_xy, target_yaw, meta = historical.fig3_template_target(plant, plan, target_face, outward_offset_m=offset)
                    template_error = historical.fig3_template_error(plant, plan, target_face)
                    info.update(meta)
                engage_progress = 0.0 if "engage_box_start" not in event_seen else float(
                    np.dot(box.center_world_xy_m - np.asarray(event_seen["engage_box_start"]), tangent_world))
                command, phase_after, step_info = executor.step(
                    robot_xy=robot.world_xy_m, robot_yaw=robot.yaw_rad,
                    box_speed_mps=box_speed, box_yaw_rate_radps=box.yaw_rate_radps,
                    command=last_command, robot_box_contact_max_n=contact_max,
                    target_xy=target_xy, target_yaw=target_yaw,
                    template_error=template_error, engage_progress_m=engage_progress)
                command = np.asarray(command, dtype=np.float32)
                raw_action = np.zeros(3, dtype=np.float32)
                c4_observation = historical.direct_c4_history_tick(c4, robot, box, (float(plant.data.time) / 1.6) % 1.0)
                executor_calls += 1
                info.update(step_info)
                if phase_after == "ENGAGE" and "engage_box_start" not in event_seen:
                    event_seen["engage_box_start"] = box.center_world_xy_m.copy()
                    engage_ticks = 0
                elif internal == "ENGAGE":
                    engage_ticks += 1
                internal = str(phase_after)

            commands.append({
                "time_s": float(plant.data.time), "phase": action_phase, "reposition_phase": internal,
                "cmd_vx": float(command[0]), "cmd_vy": float(command[1]), "cmd_wz": float(command[2]),
                "c4_actor_called": bool(action_phase == push_stage),
                "actor_ax": float(raw_action[0]), "actor_ay": float(raw_action[1]), "actor_aw": float(raw_action[2]),
                "c4_observation_norm": float(np.linalg.norm(c4_observation)),
                "executor_info_json": json.dumps(jsonable(info), sort_keys=True),
                "box_x_m": float(box.center_world_xy_m[0]), "box_y_m": float(box.center_world_xy_m[1]),
                "box_yaw_rad": float(box.yaw_rad), "root_x_m": float(robot.world_xy_m[0]),
                "root_y_m": float(robot.world_xy_m[1]), "root_yaw_rad": float(robot.yaw_rad),
            })
            last_command = command.copy()

            for sub in range(PHYSICS_STEPS_PER_COMMAND):
                if sub % POLICY_DECIMATION == 0:
                    target = np.asarray(adapter.infer(command), dtype=np.float64)
                    actor_calls += 1
                before_box = plant.box_body_force_map()
                adapter.step(target)
                physics_steps += 1
                substep_count += 1
                if sub % POLICY_DECIMATION == POLICY_DECIMATION - 1:
                    adapter.after_tick(target)
                phase_label = action_phase
                row, detail, ground = state_row(plant, phase=phase_label, internal_phase=internal,
                                                 command=command, target=target, adapter=adapter,
                                                 step_index=physics_steps)
                trace.append(row)
                qpos.append(plant.data.qpos.copy())
                times.append(float(plant.data.time))
                if detail["contacts"] or ground["foot_contacts"]:
                    contact_events.append({"time_s": float(plant.data.time), "phase": phase_label,
                                           "contacts": jsonable(detail["contacts"]),
                                           "ground_contacts": jsonable(ground["foot_contacts"])})
                for body in WRISTS:
                    key = f"first_{body}_box_contact"
                    force_now = float(row["left_wrist_N"] if body.startswith("left") else row["right_wrist_N"])
                    if force_now > 0.01 and key not in event_seen:
                        event_seen[key] = True
                        if first_event["event"] == "ISOLATED_RECONSTRUCTED_START":
                            first_event = {"time_s": float(plant.data.time), "event": "FIRST_WRIST_BOX_CONTACT",
                                           "body": body, "normal_force_N": force_now}
                obs = historical.obstacle_contacts(plant)
                health = plant.health()
                if not health["finite"] or health["fall"] or health["dq_max_radps"] > 45.0:
                    failure = f"PHYSICAL_UNSAFE_STATE:fall={health['fall']},finite={health['finite']},dq={health['dq_max_radps']:.3f}"
                elif obs["robot_contact"] or obs["box_contact"]:
                    failure = f"OBSTACLE_CONTACT:robot={obs['robot_force_N']},box={obs['box_force_N']}"
                elif action_phase == "REPOSITION" and historical.reposition_contact_gate_fails(
                        outer_phase="REPOSITION", inner_phase=guard_inner,
                        max_contact_force_n=float(max(plant.box_body_force_map().values(), default=0.0)),
                        target_face=target_face, contacts=historical.contact_rows_with_box_face(plant),
                        allowed_body_tokens=plant.allowed_push_body_tokens, threshold_n=1.0):
                    failure = f"REPOSITION_CONTACT_GATE:{guard_inner}"
                if failure:
                    if first_event.get("event") == "ISOLATED_RECONSTRUCTED_START":
                        first_event = {"time_s": float(plant.data.time), "event": "FIRST_FAILURE", "reason": failure,
                                       "phase": phase_label, "reposition_phase": internal}
                    break
            if failure:
                break
            # RepositionExecutor's internal PUSH is only accepted when the same
            # positive-progress and centerline gate used by the historical runner passes.
            if executor.phase == "PUSH" and stage == "REPOSITION":
                robot, box = historical.planar_states(plant)
                progress = float(np.dot(box.center_world_xy_m - np.asarray(event_seen.get("engage_box_start", box.center_world_xy_m)), tangent_world))
                err = historical.fig3_template_error(plant, plan, target_face)
                if progress >= 0.01 and abs(err["tangent_error_m"]) <= 0.08 and abs(err["normal_error_m"]) <= 0.15 and abs(err["yaw_error_rad"]) <= math.radians(12):
                    stage = push_stage
                    if first_event.get("event") == "ISOLATED_RECONSTRUCTED_START":
                        first_event = {"time_s": float(plant.data.time), "event": f"{args.case.upper()}_REPOSITION_REATTACHED_AND_{target_face.upper()}_PUSH_STARTED",
                                       "positive_box_progress_m": progress, "template_error": err}
                else:
                    failure = "REATTACH_GATE_REJECTED"
                    break
            if stage == push_stage:
                robot, box = historical.planar_states(plant)
                start_xy = np.asarray([actual_box["x"], actual_box["y"]], dtype=np.float64)
                progress = float(np.dot(box.center_world_xy_m - start_xy, tangent_world))
                if progress >= args.push_probe_m:
                    failure = f"{args.case.upper()}_NEXT_PUSH_PROBE_COMPLETE"
                    break
            if failure:
                break
    except Exception as exc:
        failure = f"RUNNER_EXCEPTION:{type(exc).__name__}:{exc}"
        if first_event.get("event") == "ISOLATED_RECONSTRUCTED_START":
            first_event = {"time_s": float(plant.data.time), "event": "FIRST_FAILURE", "reason": failure,
                           "phase": stage, "reposition_phase": str(executor.phase)}

    if failure is None:
        failure = f"REPOSITION_TIMEOUT:{executor.phase}:{getattr(executor, 'release_stage', 'n/a')}" if stage == "REPOSITION" else "MAX_HIGH_TICKS_REACHED"
    final_robot, final_box = historical.planar_states(plant)
    if stage == "REPOSITION" and executor.phase == "RELEASE":
        if executor.release_stage in ("WITHDRAW", "ALIGN_ROUTE"):
            final_target_xy = route[0] + 0.30 * historical.fig3_face_outward(source_face, final_box.yaw_rad)
        else:
            final_target_xy = route[0]
    else:
        final_target_xy = route[-1]
    terminal_route_error = float(np.linalg.norm(final_robot.world_xy_m - final_target_xy))
    bilateral = np.asarray([
        float(item["left_wrist_N"]) > 1.0 and float(item["right_wrist_N"]) > 1.0 for item in trace
    ], dtype=bool)
    bilateral_longest = 0
    run_length = 0
    for active in bilateral:
        run_length = run_length + 1 if active else 0
        bilateral_longest = max(bilateral_longest, run_length)
    left_contact_times = [float(item["time_s"]) for item in trace if float(item["left_wrist_N"]) > 1.0]
    right_contact_times = [float(item["time_s"]) for item in trace if float(item["right_wrist_N"]) > 1.0]
    forbidden_peak = max((float(item["forbidden_box_body_contact_N"]) for item in trace), default=0.0)
    max_pelvis = max(float(item["pelvis_z_m"]) for item in trace)
    min_pelvis = min(float(item["pelvis_z_m"]) for item in trace)
    probe_reached = failure == f"{args.case.upper()}_NEXT_PUSH_PROBE_COMPLETE"
    status = f"DIAGNOSTIC_{args.case.upper()}_PUSH_PROBE_REACHED_NOT_QUALIFIED" if probe_reached else (
        f"FAIL_{args.case.upper()}_REPOSITION_TIMEOUT" if str(failure).startswith("REPOSITION_TIMEOUT") else "FAIL_OR_INCOMPLETE")
    if status.startswith("FAIL") and first_event.get("event") == "ISOLATED_RECONSTRUCTED_START":
        first_event = {"time_s": float(plant.data.time), "event": "REPOSITION_TIMEOUT",
                       "phase": stage, "executor_phase": str(executor.phase),
                       "release_stage": str(getattr(executor, "release_stage", "n/a")),
                       "distance_to_current_phase_target_m": terminal_route_error,
                       "root_body_velocity_mps": final_robot.velocity_body_mps.tolist(),
                       "root_yaw_rate_radps": final_robot.yaw_rate_radps,
                       "last_command_body": last_command.tolist()}

    row_write(out / "commands_10hz.csv", commands)
    row_write(out / "trace_200hz.csv", trace)
    with (out / "contacts_200hz.jsonl").open("w") as stream:
        for item in contact_events:
            stream.write(json.dumps(jsonable(item), allow_nan=False) + "\n")
    np.savez_compressed(out / "frames.npz", time_s=np.asarray(times), qpos=np.asarray(qpos))
    ledger = {
        "status": status,
        "failure_or_stop_reason": failure or "MAX_HIGH_TICKS_REACHED",
        "first_event": jsonable(first_event), "trial_initial_state": init,
        "case": case["case"], "source_face": source_face, "target_face": target_face,
        "route_source": str(PLAN_PATH), "route_sha256": sha(PLAN_PATH),
        "planned_base_xy_nominal": route_nominal.tolist(), "planned_base_xy_transformed_to_actual_box": route.tolist(),
        "dynamic_box_pose_source": box_source, "actual_box_start_pose": actual_box,
        "actual_final_box_pose": jsonable(plant.box_state()), "actual_final_root_pose": plant.root_pos().tolist(),
        "actual_final_root_yaw_rad": plant.root_yaw(), "simulation_time_s": float(plant.data.time),
        "final_phase_target_xy_m": final_target_xy.tolist(), "final_phase_target_error_m": terminal_route_error,
        "route_obstacle_clearance_audit": route_clearance,
        "contact_and_height_summary": {"left_wrist_first_contact_s": min(left_contact_times) if left_contact_times else None,
                                        "right_wrist_first_contact_s": min(right_contact_times) if right_contact_times else None,
                                        "left_wrist_peak_N": max((float(x["left_wrist_N"]) for x in trace), default=0.0),
                                        "right_wrist_peak_N": max((float(x["right_wrist_N"]) for x in trace), default=0.0),
                                        "bilateral_samples_over_1N": int(np.count_nonzero(bilateral)),
                                        "bilateral_longest_consecutive_samples": int(bilateral_longest),
                                        "bilateral_longest_consecutive_duration_s": float(bilateral_longest * DT),
                                        "forbidden_robot_box_contact_peak_N": forbidden_peak,
                                        "pelvis_height_min_m": min_pelvis, "pelvis_height_max_m": max_pelvis},
        "high_level_calls": high_ticks, "reposition_executor_calls": executor_calls,
        "frozen_c4_actor_calls": c4_actor_calls, "adapt_actor_infer_calls": actor_calls,
        "physics_steps": physics_steps, "physics_dt_s": DT, "policy_period_s": 0.02,
        "simulation_continued_without_reset_or_teleport": True,
        "reposition_command_adapter": (
            "ADAPT_DIRECTION_PRESERVING_VECTOR_CAP_0P36MPS; legacy 10Hz slew limits retained"
            if args.adapt_direction_preserving_reposition else "LEGACY_INDEPENDENT_AXIS_CLIP_AND_C4_LIMITER"),
        "weights": {"adapt_checkpoint_sha256": CHECKPOINT_SHA, "adapt_onnx_sha256": ONNX_SHA,
                    "golden_sha256": GOLDEN_SHA, "c4_checkpoint": str(C4), "c4_sha256": sha(C4)},
        "physical_contract": physical,
        "files": {"trace_csv": str(out / "trace_200hz.csv"), "commands_csv": str(out / "commands_10hz.csv"),
                  "contacts_jsonl": str(out / "contacts_200hz.jsonl"), "frames_npz": str(out / "frames.npz")},
    }
    stem = f"{args.case.upper()}_REPOSITION_DIAGNOSTIC"
    write_json(out / f"{stem}.json", ledger)
    (out / f"{stem}.md").write_text(
        f"# {args.case.upper()} Reposition Diagnostic\n\n"
        f"Status: `{ledger['status']}`\n\n"
        f"First event: `{json.dumps(jsonable(first_event), sort_keys=True)}`\n\n"
        f"Stop reason: `{failure or 'MAX_HIGH_TICKS_REACHED'}`\n\n"
        f"Physical time: {plant.data.time:.3f}s; 10 Hz high-level calls: {high_ticks}; "
        f"RepositionExecutor calls: {executor_calls}; C4 actor calls: {c4_actor_calls}; "
        f"ADAPT actor calls: {actor_calls}; MuJoCo steps: {physics_steps}.\n\n"
        f"Initial state is `ISOLATED_STATIC_RECONSTRUCTED_STATE`: historical static {source_face}-face root/box geometry, "
        "ADAPT default lower plus frozen Golden upper, zero velocities, fresh ADAPT Observer/history and fresh C4 history. "
        "It is not a continuation of a prior push episode. The source obstacle scene and dynamic 2 kg box are retained.\n\n"
        f"Reposition command law: `{ledger['reposition_command_adapter']}`. C4 PUSH mapping and limiter remain unchanged.\n"
    )
    write_json(out / "trial.json", {
        "mode": "ISOLATED_REPOSITION_DIAGNOSTIC",
        "checkpoint_sha256": CHECKPOINT_SHA, "c4_sha256": sha(C4),
        "face": target_face, "distance_m": probe_length,
        "case": case["case"], "source_face": source_face, "target_face": target_face,
        "initialization": "ISOLATED_STATIC_RECONSTRUCTED_STATE",
        "reposition_command_adapter": ledger["reposition_command_adapter"],
    })
    # render_rollout replays saved solver poses only; it does not step physics.
    if len(times) >= 2:
        proc = subprocess.run([
            sys.executable, str(HERE / "render_rollout.py"), "--trial", str(out),
            "--label", f"ADAPT U8500 isolated {case['case']}", "--out", str(out / "videos")],
            cwd=PROJECT, text=True, capture_output=True)
        (out / "render.log").write_text(proc.stdout + proc.stderr)
        if proc.returncode != 0:
            ledger["render_error"] = proc.stderr[-2000:]
            write_json(out / f"{stem}.json", ledger)
    print(json.dumps(jsonable(ledger), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("q1", "q2"), default="q1")
    parser.add_argument("--seed", type=int, default=4046)
    parser.add_argument("--max-high-ticks", type=int, default=450)
    parser.add_argument("--push-probe-m", type=float, default=0.03)
    parser.add_argument("--adapt-direction-preserving-reposition", action="store_true",
                        help="Use a vector-norm route command limiter for ADAPT; C4 PUSH remains unchanged")
    parser.add_argument("--box-source", type=Path, default=PROJECT / "results/matched_2m/right_adapt_seed4046/trace_200hz.csv")
    parser.add_argument("--out", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
