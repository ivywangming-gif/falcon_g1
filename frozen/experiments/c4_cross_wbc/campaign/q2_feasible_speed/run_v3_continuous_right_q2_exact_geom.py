#!/usr/bin/env python3
"""Continuous Right 0.7 m push, settle, Q2, and V2 Rear reattach diagnostic."""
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
import traceback

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import mujoco as mj
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "campaign/matched_2m"))
sys.path.insert(0, "/home/ivy/robotics/audit/deployment_original/g1_box_push_deploy_u300_three_package_wiring_v2")
import run_segmented_q2_target_consistent as q2  # noqa: E402

mc = q2.mc
orig = q2.orig
historical = q2.historical
PLAN_PATH = q2.PLAN_PATH
GEOMETRY = q2.GEOMETRY
SOURCE_SCENE = q2.SOURCE_SCENE
CONFIG = q2.CONFIG
PROJECT = q2.PROJECT
ADAPT_SHA = q2.CHECKPOINT_SHA
GOLDEN_SHA = q2.GOLDEN_SHA
ONNX_SHA = q2.ONNX_SHA
DT = 0.005
POLICY_STRIDE = 4
HIGH_STRIDE = 20
HIGH_DT = 0.1
MAX_FORCE_N = 1.0
BOX_NAMES = ("left_wrist_yaw_link", "right_wrist_yaw_link")
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
BRAKE_M = {"lateral_left": 0.065, "forward": 0.105, "turn_negative": 0.025}
V3_BEST_SHA = "10f3e4bbcf42f7c1061fa51ed221e340e40028013adc19fccf0607aa66139180"


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wrap(value: float) -> float:
    return math.atan2(math.sin(float(value)), math.cos(float(value)))


def rot(yaw: float) -> np.ndarray:
    return np.asarray(((math.cos(yaw), -math.sin(yaw)), (math.sin(yaw), math.cos(yaw))))


def apply_reposition_command(limiter, requested: np.ndarray) -> np.ndarray:
    """Use measured ADAPT route speeds with the C4 limiter's shared slew state."""
    value = np.asarray(requested, dtype=np.float32).reshape(3)
    value = np.clip(value, (-0.36, -0.36, -0.20), (0.36, 0.36, 0.20))
    effective = limiter.previous + np.clip(value - limiter.previous, -limiter.LIMITS, limiter.LIMITS)
    limiter.previous = effective.copy()
    return effective


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(item) for item in value]
    return value


class NumpyC4Actor:
    def __init__(self, export_path: Path, metadata_path: Path):
        metadata = json.loads(metadata_path.read_text())
        if metadata.get("schema") != "C4_ADAPT_V3_NUMPY_ACTOR_EXPORT.v1":
            raise RuntimeError("C4_ADAPT_NUMPY_EXPORT_SCHEMA_FAIL")
        if metadata.get("source_checkpoint_sha256") != V3_BEST_SHA:
            raise RuntimeError("C4_ADAPT_V3_BEST_CHECKPOINT_SHA_FAIL")
        if digest(export_path) != metadata.get("export_sha256"):
            raise RuntimeError("C4_ADAPT_NUMPY_EXPORT_SHA_FAIL")
        self.meta = metadata
        with np.load(export_path) as archive:
            self.weights = {key: np.asarray(archive[key], dtype=np.float32) for key in archive.files}

    def __call__(self, raw_observation: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw_observation, dtype=np.float32).reshape(320)
        if not np.isfinite(raw).all():
            raise FloatingPointError("C4_ADAPT_RAW_OBSERVATION_NONFINITE")
        x = (raw - self.weights["norm_mean"]) / self.weights["norm_std"]
        for index in range(3):
            x = x @ self.weights[f"w{index}"].T + self.weights[f"b{index}"]
            x = np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))
        result = x @ self.weights["w_mean"].T + self.weights["b_mean"]
        if not np.isfinite(result).all():
            raise FloatingPointError("C4_ADAPT_ACTOR_NONFINITE")
        return result.astype(np.float32)


def route_clearance(model: mj.MjModel, live_qpos: np.ndarray, box_qadr: int,
                    targets: list[tuple[np.ndarray, float]]) -> dict:
    """Static exact-geom audit in cloned state; dynamic contact gates remain authoritative."""
    data = mj.MjData(model)
    data.qpos[:] = live_qpos
    data.qvel[:] = 0.0
    robot_geoms = []
    obstacle_geoms = [i for i in range(model.ngeom) if str(model.geom(i).name or "").startswith("obstacle_")]
    box_geom = model.geom("push_box_geom").id
    for geom_id in range(model.ngeom):
        body = str(model.body(int(model.geom_bodyid[geom_id])).name or "")
        if (body not in ("world", "push_box") and geom_id not in obstacle_geoms
                and (int(model.geom_contype[geom_id]) or int(model.geom_conaffinity[geom_id]))):
            robot_geoms.append(geom_id)
    if len(obstacle_geoms) < 3:
        raise RuntimeError("AUTHORED_OBSTACLE_GEOMS_MISSING")

    def pair_enabled(first: int, second: int) -> bool:
        return bool((int(model.geom_contype[first]) & int(model.geom_conaffinity[second]))
                    or (int(model.geom_contype[second]) & int(model.geom_conaffinity[first])))

    def minimum_distance(target_geoms: list[int]) -> tuple[float, str, str]:
        best, robot_name, target_name = math.inf, "", ""
        for robot_geom in robot_geoms:
            for target_geom in target_geoms:
                if not pair_enabled(robot_geom, target_geom):
                    continue
                distance = float(mj.mj_geomDistance(model, data, robot_geom, target_geom, 10.0, None))
                if distance < best:
                    best = distance
                    robot_name = str(model.geom(robot_geom).name or f"geom_{robot_geom}")
                    target_name = str(model.geom(target_geom).name or f"geom_{target_geom}")
        return best, robot_name, target_name

    start = live_qpos[:7].copy()
    route = [(start[:2].copy(), orig.quat_yaw(start[3:7]))]
    route.extend((np.asarray(position, dtype=np.float64), float(yaw)) for position, yaw in targets)
    minimum_box, minimum_obstacle = math.inf, math.inf
    closest_box_pair, closest_obstacle, closest_obstacle_pair = ("", ""), "", ("", "")
    samples = 0
    for (xy0, yaw0), (xy1, yaw1) in zip(route[:-1], route[1:]):
        distance = float(np.linalg.norm(xy1 - xy0))
        yaw_delta = wrap(yaw1 - yaw0)
        count = max(1, math.ceil(distance / 0.01), math.ceil(abs(yaw_delta) / math.radians(1.0)))
        for index in range(count + 1):
            fraction = index / count
            xy = xy0 + fraction * (xy1 - xy0)
            yaw = yaw0 + fraction * yaw_delta
            data.qpos[:3] = (xy[0], xy[1], start[2])
            data.qpos[3:7] = orig.zquat(yaw)
            mj.mj_forward(model, data)
            box_distance, box_robot, box_target = minimum_distance([box_geom])
            if box_distance < minimum_box:
                minimum_box = box_distance
                closest_box_pair = (box_robot, box_target)
            obst, obstacle_robot, obstacle_name = minimum_distance(obstacle_geoms)
            if obst < minimum_obstacle:
                minimum_obstacle, closest_obstacle = obst, obstacle_name
                closest_obstacle_pair = (obstacle_robot, obstacle_name)
            samples += 1
    return {
        "classification": "STATIC_MUJOCO_SIGNED_GEOM_DISTANCE_PREFLIGHT_DYNAMIC_GATES_STILL_REQUIRED",
        "samples": samples,
        "minimum_exact_box_clearance_m": minimum_box,
        "minimum_exact_obstacle_clearance_m": minimum_obstacle,
        "closest_box_geom_pair": closest_box_pair,
        "closest_obstacle": closest_obstacle,
        "closest_obstacle_geom_pair": closest_obstacle_pair,
        "robot_collision_geom_count": len(robot_geoms),
        "obstacle_geom_count": len(obstacle_geoms),
        "box_pose_from_live_state": live_qpos[box_qadr:box_qadr + 7].tolist(),
        "source_dimensions_m": [1.12, 0.545, 0.97],
        "uses_separate_mjdata_clone": True,
        "uses_contact_filter_enabled_pairs": True,
        "distance_method": "mujoco.mj_geomDistance_signed_3d",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--actor-npz", type=Path, required=True)
    parser.add_argument("--actor-meta", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=90.0)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"refusing nonempty output directory: {out}")
    if mj.__version__ != "3.3.6":
        raise RuntimeError(f"MUJOCO_VERSION_MISMATCH:{mj.__version__}")
    if abs(DT - 0.005) > 1e-12 or POLICY_STRIDE != 4 or HIGH_STRIDE != 20:
        raise RuntimeError("CONTROL_CADENCE_CONTRACT_FAIL")

    actor = NumpyC4Actor(args.actor_npz.resolve(), args.actor_meta.resolve())
    scene_path = out / "scene.xml"
    shutil.copyfile(SOURCE_SCENE, scene_path)
    config = mc.load_yaml(CONFIG)
    plant = mc.Plant(scene_path, config, include_box=True)
    model = plant.model
    box_geom = model.geom("push_box_geom").id
    box_body = model.body("push_box").id
    pair_id = model.pair("floor_push_box").id
    dims = 2 * model.geom_size[box_geom]
    np.testing.assert_allclose(dims, [1.12, 0.545, 0.97], atol=1e-12, rtol=0)
    if abs(float(model.body_mass[box_body]) - 2.0) > 1e-12:
        raise RuntimeError("BOX_MASS_CONTRACT_FAIL")
    np.testing.assert_allclose(model.pair_friction[pair_id], [0.5, 0.5, 0.0001, 0.0001, 0.0001], atol=1e-8)
    obstacle_count = sum(str(model.geom(i).name or "").startswith("obstacle_") for i in range(model.ngeom))
    if obstacle_count != 3:
        raise RuntimeError(f"AUTHORED_OBSTACLE_COUNT_FAIL:{obstacle_count}")

    preflight = json.loads(GEOMETRY.read_text())
    box_pose = preflight["box"]["pose_xy_yaw"]
    root_pose = np.asarray(preflight["robot_start"]["world_pose"], dtype=np.float64)
    q = np.asarray(mc.load_q_upper(PROJECT / "frozen_c4/config/golden_q_upper.json"), dtype=np.float64)
    # AdaptAdapter owns the frozen 15D lower default; its initial_q appends the
    # same immutable Golden 14D upper reference.
    adapter = q2.AdaptAdapter(plant, args.seed)
    if adapter.initial_q.shape != (29,) or q.shape != (14,):
        raise RuntimeError("G1_29D_OR_GOLDEN_14D_SHAPE_FAIL")
    np.testing.assert_allclose(adapter.initial_q[15:], q, atol=1e-7, rtol=0)
    perturb_rng = np.random.default_rng(args.seed)
    perturb = perturb_rng.uniform([-0.001, -0.001, -0.001], [0.001, 0.001, 0.001])
    root_pose[:2] += perturb[:2]
    root_pose[3:7] = orig.quat_mul(orig.zquat(float(perturb[2])), root_pose[3:7])
    plant.reset(root_pose[:3], root_pose[3:7], adapter.initial_q,
                box_center=np.asarray((box_pose[0], box_pose[1], 0.485)), box_yaw=float(box_pose[2]))
    adapter.reset()
    plant.disable_support()
    if plant.band.enable:
        raise RuntimeError("UNEXPECTED_SUPPORT_BAND_ENABLED")

    c4 = mc.C4Pipeline(q2.C4, q2.CONFIG, PROJECT / "frozen_c4/config/golden_q_upper.json")
    c4.reset()
    c4.actor_output_v2 = actor
    c4.raw_actor_mean = actor
    c4.limiter = mc.HighLevelCommandLimiter(initial=np.asarray((0.30, 0.0, 0.0), dtype=np.float32))
    robot, box = q2.state(plant)
    right_tangent = rot(float(box.yaw_rad)) @ np.asarray(mc.SOURCE_FACE_TANGENTS["right"], dtype=np.float64)
    c4.configure_reference("right", box.center_world_xy_m, box.yaw_rad, 0.7, box,
                           current_robot=robot, path_tangent_world=right_tangent)
    # Match the selected V2 Actor's frozen normalizer to the legacy source
    # observation builder before any physics step.
    np.testing.assert_allclose(actor.weights["norm_mean"], c4.norm_mean.numpy(), atol=0.0, rtol=0.0)
    np.testing.assert_allclose(actor.weights["norm_std"], c4.norm_std.numpy(), atol=1e-7, rtol=0.0)

    initial_contacts = q2.contacts(plant)
    init_detail, init_wrists, init_forbidden, _, _, _, init_obs = initial_contacts
    if init_forbidden or init_obs["robot_contact"] or init_obs["box_contact"]:
        raise RuntimeError(f"UNSAFE_RIGHT_START:{init_forbidden}:{init_obs}")
    if max(init_wrists.values(), default=0.0) > MAX_FORCE_N:
        raise RuntimeError(f"RIGHT_START_ALREADY_LOADED:{init_wrists}")

    plan = json.loads(PLAN_PATH.read_text())
    max_steps = int(args.max_seconds / DT)
    trace: list[dict] = []
    command_rows: list[dict] = []
    c4_rows: list[dict] = []
    contact_rows: list[dict] = []
    frames = [plant.data.qpos.copy()]
    frame_times = [float(plant.data.time)]
    events = [{"time_s": 0.0, "event": "INITIAL_RIGHT_PUSH_STANCE", "seed": args.seed}]
    current_target = adapter.initial_q.copy()
    command = np.asarray((0.30, 0.0, 0.0), dtype=np.float32)
    phase = "RIGHT_PUSH"
    stage = "RIGHT_PUSH"
    failure: str | None = None
    high_ticks = 0
    physics_steps = 0
    adapt_inferences = 0
    c4_actor_calls = 0
    route_records: list[dict] = []
    route_specs: list[dict] = []
    route_index = 0
    push_origin = np.asarray(box.center_world_xy_m, dtype=np.float64).copy()
    push_tangent = right_tangent / np.linalg.norm(right_tangent)
    stop_reason = ""
    stop_count = 0
    stage_started = 0.0
    stage_origin_root = None
    stage_origin_box = None
    segment_unit = None
    requested_stop = False
    box_settle_origin = None
    box_route_origin = None
    withdraw_box_origin = None
    withdraw_origin = None
    withdraw_outward = None
    rear_origin = None
    rear_tangent = None
    rear_dual_contact_ticks = 0
    rear_dual_start_progress = None
    rear_progress = 0.0
    right_progress = 0.0
    rear_progress_after_rebase = None

    def high_level_update(now_s: float) -> None:
        nonlocal command, phase, stage, high_ticks, requested_stop, stop_count
        nonlocal stage_started, stage_origin_root, stage_origin_box, segment_unit
        nonlocal box_settle_origin, box_route_origin, withdraw_box_origin, withdraw_origin, withdraw_outward
        nonlocal rear_dual_contact_ticks, rear_dual_start_progress
        nonlocal route_index, route_specs, rear_origin, rear_tangent, rear_progress, right_progress
        nonlocal rear_progress_after_rebase, c4_actor_calls
        nonlocal failure, stop_reason
        robot_now, box_now = q2.state(plant)
        detail, wrists, forbidden, ground, feet, slip, obstacles = q2.contacts(plant)
        max_wrist = max(wrists.values(), default=0.0)
        c4_result = None
        phase = stage

        if stage == "RIGHT_PUSH":
            c4_result = c4.step(robot_now, box_now, (now_s / 1.6) % 1.0)
            command = np.asarray(c4_result["effective_command"], dtype=np.float32)
            c4_actor_calls += 1
            right_progress = float(np.dot(box_now.center_world_xy_m - push_origin, push_tangent))
            if right_progress >= 0.7:
                stage = "RIGHT_STOP"
                stop_reason = "RIGHT_PUSH_0P7_REACHED"
                box_settle_origin = box_now.center_world_xy_m.copy()
                stage_started = now_s
                stop_count = 0
                events.append({"time_s": now_s, "event": "RIGHT_0P7_REACHED_STOP_REQUEST", "progress_m": right_progress})
                command = c4.limiter.zero()
                phase = stage
            c4_raw = c4_result["raw_action_3"]
            obs320 = c4_result["observation_320"]
            requested = c4_result["requested_command"]
            effective = command.copy()
        elif stage == "RIGHT_STOP":
            command = c4.limiter.zero()
            obs_frame = c4.history_tick(robot_now, box_now, (now_s / 1.6) % 1.0)
            c4_raw = np.zeros(3, dtype=np.float32)
            obs320 = c4.builder.history.reshape(320).copy()
            requested = np.zeros(3, dtype=np.float32)
            effective = command.copy()
            v = float(np.linalg.norm(robot_now.velocity_body_mps[:2]))
            w = abs(float(robot_now.yaw_rate_radps))
            bv = float(np.linalg.norm(box_now.velocity_world_mps))
            bw = abs(float(box_now.yaw_rate_radps))
            settled = v <= 0.04 and w <= 0.10 and bv <= 0.025 and bw <= 0.05
            stop_count = stop_count + 1 if settled else 0
            if stop_count >= 5:
                if max_wrist <= MAX_FORCE_N:
                    stage = "Q2_PREFLIGHT"
                    box_route_origin = box_now.center_world_xy_m.copy()
                    stage_started = now_s
                    events.append({"time_s": now_s, "event": "RIGHT_PUSH_STOP_SETTLED", "wrist_N": wrists,
                                   "root_speed_mps": v, "box_speed_mps": bv})
                elif now_s - stage_started >= 2.0:
                    stage = "WITHDRAW"
                    withdraw_origin = robot_now.world_xy_m.copy()
                    withdraw_outward = -push_tangent
                    withdraw_box_origin = box_now.center_world_xy_m.copy()
                    stage_started = now_s
                    events.append({"time_s": now_s, "event": "WITHDRAW_REQUIRED_FOR_WRIST_RELEASE", "wrist_N": wrists})
            if now_s - stage_started > 6.0 and stage == "RIGHT_STOP":
                failure = "RIGHT_PUSH_STOP_SETTLE_TIMEOUT"
            phase = stage
        elif stage == "WITHDRAW":
            command = apply_reposition_command(c4.limiter, np.asarray((-0.30, 0.0, 0.0), dtype=np.float32))
            c4.history_tick(robot_now, box_now, (now_s / 1.6) % 1.0)
            c4_raw = np.zeros(3, dtype=np.float32)
            obs320 = c4.builder.history.reshape(320).copy()
            requested = np.asarray((-0.30, 0.0, 0.0), dtype=np.float32)
            effective = command.copy()
            displacement = float(np.dot(robot_now.world_xy_m - withdraw_origin, withdraw_outward))
            box_displacement = float(np.linalg.norm(box_now.center_world_xy_m - withdraw_box_origin))
            if box_displacement > 0.015:
                failure = f"BOX_DRIFT_DURING_WITHDRAW:{box_displacement:.6f}"
            if displacement >= 0.18:
                stage = "WITHDRAW_BRAKE"
                stage_started = now_s
                stop_count = 0
                events.append({"time_s": now_s, "event": "WITHDRAW_DISTANCE_REACHED", "outward_m": displacement})
                command = c4.limiter.zero()
            if now_s - stage_started > 3.0 and stage == "WITHDRAW":
                failure = "WITHDRAW_DISTANCE_TIMEOUT"
            phase = stage
        elif stage == "WITHDRAW_BRAKE":
            command = c4.limiter.zero()
            c4.history_tick(robot_now, box_now, (now_s / 1.6) % 1.0)
            c4_raw = np.zeros(3, dtype=np.float32)
            obs320 = c4.builder.history.reshape(320).copy()
            requested = np.zeros(3, dtype=np.float32)
            effective = command.copy()
            v = float(np.linalg.norm(robot_now.velocity_body_mps[:2]))
            w = abs(float(robot_now.yaw_rate_radps))
            bv = float(np.linalg.norm(box_now.velocity_world_mps))
            bw = abs(float(box_now.yaw_rate_radps))
            settled = v <= 0.04 and w <= 0.10 and bv <= 0.025 and bw <= 0.05 and max_wrist <= MAX_FORCE_N
            box_displacement = float(np.linalg.norm(box_now.center_world_xy_m - withdraw_box_origin))
            if box_displacement > 0.015:
                failure = f"BOX_DRIFT_DURING_WITHDRAW_BRAKE:{box_displacement:.6f}"
            stop_count = stop_count + 1 if settled else 0
            if stop_count >= 5:
                stage = "Q2_PREFLIGHT"
                box_route_origin = box_now.center_world_xy_m.copy()
                stage_started = now_s
                events.append({"time_s": now_s, "event": "WITHDRAW_AND_SETTLE_COMPLETE", "wrist_N": wrists})
            if now_s - stage_started > 4.0 and stage == "WITHDRAW_BRAKE":
                failure = "WITHDRAW_BRAKE_SETTLE_TIMEOUT"
            phase = stage
        elif stage == "WALK":
            spec = route_specs[route_index]
            phase = spec["name"]
            goal = spec["target_xy"]
            if spec["kind"] == "turn":
                remaining = math.copysign(1.0, spec["command"][2]) * wrap(spec["target_yaw"] - robot_now.yaw_rad)
                if remaining <= spec["brake"] + math.radians(0.5):
                    requested_stop = True
            else:
                error_world = goal - robot_now.world_xy_m
                remaining = float(np.linalg.norm(error_world))
                if remaining <= spec["brake"] + 0.025:
                    requested_stop = True
            if requested_stop:
                requested = np.zeros(3, dtype=np.float32)
            elif spec["kind"] == "turn":
                requested = spec["command"]
            else:
                world_direction = error_world / max(remaining, 1e-9)
                c, s = math.cos(robot_now.yaw_rad), math.sin(robot_now.yaw_rad)
                body_direction = np.asarray((c * world_direction[0] + s * world_direction[1],
                                             -s * world_direction[0] + c * world_direction[1]))
                speed = float(np.linalg.norm(spec["command"][:2]))
                requested = np.asarray((speed * body_direction[0], speed * body_direction[1],
                                        spec["command"][2]), dtype=np.float32)
            command = apply_reposition_command(c4.limiter, requested)
            c4.history_tick(robot_now, box_now, (now_s / 1.6) % 1.0)
            c4_raw = np.zeros(3, dtype=np.float32)
            obs320 = c4.builder.history.reshape(320).copy()
            effective = command.copy()
            if requested_stop:
                stage = "Q2_BRAKE"
                stop_reason = spec["name"]
                stage_started = now_s
                stop_count = 0
                stage_origin_root = robot_now.world_xy_m.copy()
                stage_origin_box = box_now.center_world_xy_m.copy()
                events.append({"time_s": now_s, "event": "Q2_BRAKE_REQUEST", "primitive": spec["name"],
                               "remaining_m_or_rad": remaining})
                phase = stage
        elif stage == "Q2_BRAKE":
            command = c4.limiter.zero()
            c4.history_tick(robot_now, box_now, (now_s / 1.6) % 1.0)
            c4_raw = np.zeros(3, dtype=np.float32)
            obs320 = c4.builder.history.reshape(320).copy()
            requested = np.zeros(3, dtype=np.float32)
            effective = command.copy()
            v = float(np.linalg.norm(robot_now.velocity_body_mps[:2]))
            w = abs(float(robot_now.yaw_rate_radps))
            bv = float(np.linalg.norm(box_now.velocity_world_mps))
            bw = abs(float(box_now.yaw_rate_radps))
            settled = v <= 0.04 and w <= 0.10 and bv <= 0.025 and bw <= 0.05 and max_wrist <= MAX_FORCE_N
            stop_count = stop_count + 1 if settled else 0
            if now_s - stage_started > 4.0 and stop_count < 5:
                failure = f"Q2_BRAKE_SETTLE_TIMEOUT:{stop_reason}"
            if stop_count >= 5:
                spec = route_specs[route_index]
                translation_error = float(np.linalg.norm(spec["target_xy"] - robot_now.world_xy_m))
                yaw_error = abs(wrap(spec["target_yaw"] - robot_now.yaw_rad))
                pose_error = max(translation_error / 0.15, yaw_error / math.radians(7.0))
                box_drift = float(np.linalg.norm(box_now.center_world_xy_m - box_route_origin))
                clear, current_wrist, forbidden, _, _, _, obs_now = q2.contacts(plant)
                record = {"primitive": spec["name"], "normalized_pose_error": pose_error,
                          "translation_error_m": translation_error, "yaw_error_rad": yaw_error,
                          "translation_tolerance_m": 0.15, "yaw_tolerance_rad": math.radians(7.0),
                          "box_drift_m": box_drift,
                          "wrist_contact_N": current_wrist, "forbidden_box_contacts_N": forbidden,
                          "obstacle_contact": obs_now}
                route_records.append(record)
                if translation_error > 0.15 or yaw_error > math.radians(7.0):
                    failure = f"STANCE_NOT_REACHABLE_WITH_CURRENT_LOCOMOTION_PRIMITIVES:{spec['name']}"
                elif box_drift > 0.015:
                    failure = f"UNPLANNED_BOX_MOTION_DURING_Q2:{spec['name']}"
                elif forbidden or obs_now["robot_contact"] or obs_now["box_contact"]:
                    failure = f"Q2_FORBIDDEN_OR_OBSTACLE_CONTACT:{spec['name']}"
                else:
                    events.append({"time_s": now_s, "event": "Q2_WAYPOINT_SETTLED", **record})
                    route_index += 1
                    requested_stop = False
                    if route_index >= len(route_specs):
                        stage = "REAR_CHECK"
                    else:
                        stage = "WALK"
                        next_spec = route_specs[route_index]
                        if next_spec["kind"] == "turn":
                            segment_unit = None
                        else:
                            delta = next_spec["target_xy"] - robot_now.world_xy_m
                            segment_unit = delta / max(float(np.linalg.norm(delta)), 1e-9)
                            next_spec["start_xy"] = robot_now.world_xy_m.copy()
                    stage_started = now_s
                    phase = stage
            else:
                c4_raw = np.zeros(3, dtype=np.float32)
                effective = command.copy()
        elif stage == "REAR_CHECK":
            command = c4.limiter.zero()
            c4.history_tick(robot_now, box_now, (now_s / 1.6) % 1.0)
            c4_raw = np.zeros(3, dtype=np.float32)
            obs320 = c4.builder.history.reshape(320).copy()
            requested = np.zeros(3, dtype=np.float32)
            effective = command.copy()
            target_xy, target_yaw, axes = historical.fig3_template_target(plant, plan, "rear", outward_offset_m=0.16)
            template_error = historical.fig3_template_error(plant, plan, "rear")
            pose_error = float(np.linalg.norm(robot_now.world_xy_m - target_xy))
            box_drift = float(np.linalg.norm(box_now.center_world_xy_m - box_route_origin))
            if pose_error <= 0.08 and abs(wrap(robot_now.yaw_rad - target_yaw)) <= math.radians(6.0) and abs(template_error["tangent_error_m"]) <= 0.06 and max_wrist <= MAX_FORCE_N and box_drift <= 0.015:
                history_before = c4.builder.history.copy()
                limiter_before = c4.limiter.previous.copy()
                reset_count_before = c4.history_reset_count
                rear_origin = box_now.center_world_xy_m.copy()
                rear_tangent = rot(float(box_now.yaw_rad)) @ np.asarray(mc.SOURCE_FACE_TANGENTS["rear"], dtype=np.float64)
                rear_progress_after_rebase = 0.0
                c4.configure_reference("rear", box_now.center_world_xy_m, box_now.yaw_rad, 3.8,
                                       box_now, current_robot=robot_now, path_tangent_world=rear_tangent)
                if not np.array_equal(c4.builder.history, history_before) or not np.array_equal(c4.limiter.previous, limiter_before) or c4.history_reset_count != reset_count_before:
                    raise RuntimeError("C4_OR_ADAPT_STATE_RESET_AT_FACE_TRANSITION")
                stage = "REAR_PUSH_START"
                stage_started = now_s
                events.append({"time_s": now_s, "event": "Q2_REAR_ENGAGE_GATE_PASS",
                               "preattach_error_m": pose_error,"template_error": template_error,
                               "target_yaw_rad": target_yaw,"target_axes": axes,
                               "reference_rebase_preserved_history": True})
            else:
                failure = "REAR_ENGAGE_GATE_FAIL"
        elif stage == "REAR_PUSH_START":
            c4_result = c4.step(robot_now, box_now, (now_s / 1.6) % 1.0)
            command = np.asarray(c4_result["effective_command"], dtype=np.float32)
            c4_raw = c4_result["raw_action_3"]
            obs320 = c4_result["observation_320"]
            requested = c4_result["requested_command"]
            effective = command.copy()
            c4_actor_calls += 1
            rear_progress = float(np.dot(box_now.center_world_xy_m - rear_origin, rear_tangent))
            left_force, right_force = (float(value) for value in (q2.contacts(plant)[1][BOX_NAMES[0]],
                                                                   q2.contacts(plant)[1][BOX_NAMES[1]]))
            if left_force > 0.05 and right_force > 0.05:
                if rear_dual_contact_ticks == 0:
                    rear_dual_start_progress = rear_progress
                rear_dual_contact_ticks += 1
            else:
                rear_dual_contact_ticks = 0
                rear_dual_start_progress = None
            dual_progress = (rear_progress - rear_dual_start_progress
                             if rear_dual_start_progress is not None else 0.0)
            if dual_progress >= 0.05 and rear_dual_contact_ticks >= 3:
                stage = "DONE"
                phase = stage
                events.append({"time_s": now_s, "event": "REAR_PUSH_STARTED_AFTER_Q2",
                               "rear_progress_m": rear_progress,"dual_contact_progress_m": dual_progress,
                               "dual_wrist_samples": rear_dual_contact_ticks})
            elif now_s - stage_started > 5.0:
                failure = "REAR_REATTACH_DID_NOT_START_BILATERAL_PUSH"
        else:
            command = c4.limiter.zero()
            c4_raw = np.zeros(3, dtype=np.float32)
            obs320 = c4.builder.history.reshape(320).copy()
            requested = np.zeros(3, dtype=np.float32)
            effective = command.copy()

        c4_rows.append({"time_s": now_s, "tick": high_ticks, "stage": stage,
                        "observation_320_json": json.dumps(np.asarray(obs320).reshape(320).tolist()),
                        "raw_action_3_json": json.dumps(np.asarray(c4_raw).reshape(3).tolist()),
                        "requested_vx": float(requested[0]), "requested_vy": float(requested[1]),
                        "requested_wz": float(requested[2]), "effective_vx": float(effective[0]),
                        "effective_vy": float(effective[1]), "effective_wz": float(effective[2]),
                        "root_x_m": float(robot_now.world_xy_m[0]), "root_y_m": float(robot_now.world_xy_m[1]),
                        "box_x_m": float(box_now.center_world_xy_m[0]), "box_y_m": float(box_now.center_world_xy_m[1]),
                        "box_yaw_rad": float(box_now.yaw_rad)})
        high_ticks += 1

        if stage == "Q2_PREFLIGHT":
            robot_now, box_now = q2.state(plant)
            current_local = rot(-float(box_now.yaw_rad)) @ (robot_now.world_xy_m - box_now.center_world_xy_m)
            outer_local = np.asarray((-1.35, min(-0.632463870048523, float(current_local[1]))))
            side_local = np.asarray((-1.35, 0.0))
            outer = box_now.center_world_xy_m + rot(float(box_now.yaw_rad)) @ outer_local
            side = box_now.center_world_xy_m + rot(float(box_now.yaw_rad)) @ side_local
            preattach, preattach_yaw, target_axes = historical.fig3_template_target(
                plant, plan, "rear", outward_offset_m=0.16)
            route_targets = [(outer, robot_now.yaw_rad), (side, robot_now.yaw_rad),
                             (side, preattach_yaw), (preattach, preattach_yaw)]
            clearance = route_clearance(model, plant.data.qpos.copy(), plant.box_qadr, route_targets)
            (out, side_end, turn, attach) = route_targets
            route_specs = [
                {"name":"Q2_LATERAL_LEFT_OUTER_LANE","kind":"translation","target_xy":out[0],
                 "target_yaw":out[1],"command":np.asarray((0.0,0.30,0.04),dtype=np.float32),
                 "brake":BRAKE_M["lateral_left"]},
                {"name":"Q2_FORWARD_ALONG_REAR_SIDE","kind":"translation","target_xy":side_end[0],
                 "target_yaw":side_end[1],"command":np.asarray((0.30,0.0,0.0),dtype=np.float32),
                 "brake":BRAKE_M["forward"]},
                {"name":"Q2_TURN_NEGATIVE_REAR_HEADING","kind":"turn","target_xy":turn[0],
                 "target_yaw":turn[1],"command":np.asarray((0.0,0.0,-0.20),dtype=np.float32),
                 "brake":BRAKE_M["turn_negative"]},
                {"name":"Q2_FORWARD_REAR_PREATTACH","kind":"translation","target_xy":attach[0],
                 "target_yaw":attach[1],"command":np.asarray((0.30,0.0,0.0),dtype=np.float32),
                 "brake":BRAKE_M["forward"]},
            ]
            events.append({"time_s": float(plant.data.time), "event": "Q2_LIVE_ROUTE_REPLANNED",
                           "box_pose": [*box_now.center_world_xy_m.tolist(),box_now.yaw_rad],
                           "robot_pose": [*robot_now.world_xy_m.tolist(),robot_now.yaw_rad],
                           "waypoints_world": [np.asarray(t[0]).tolist() for t in route_targets],
                           "static_clearance": clearance})
            if clearance["minimum_exact_box_clearance_m"] < 0.0 or clearance["minimum_exact_obstacle_clearance_m"] < 0.0:
                failure = "POST_PUSH_ROUTE_EXACT_GEOMETRY_CLEARANCE_FAIL"
                stage = "FAILED"
            else:
                route_index = 0
                first = route_specs[0]
                delta = first["target_xy"] - robot_now.world_xy_m
                segment_unit = delta / max(float(np.linalg.norm(delta)), 1e-9)
                first["start_xy"] = robot_now.world_xy_m.copy()
                stage = "WALK"
                stage_started = float(plant.data.time)

        command_rows.append({"time_s": float(plant.data.time),"stage": stage,
                             "cmd_vx_mps": float(command[0]),"cmd_vy_mps": float(command[1]),
                             "cmd_wz_rad_s": float(command[2])})

    for physics_tick in range(max_steps):
        now = float(plant.data.time)
        if physics_tick % HIGH_STRIDE == 0:
            try:
                high_level_update(now)
            except Exception as exc:
                failure = f"RUNNER_EXCEPTION:{type(exc).__name__}:{exc}"
                events.append({"time_s": now, "event": "RUNNER_EXCEPTION",
                               "exception_type": type(exc).__name__, "message": str(exc),
                               "traceback": traceback.format_exc()})
            if failure or stage in ("DONE", "FAILED"):
                break
        if physics_tick % POLICY_STRIDE == 0:
            current_target = np.asarray(adapter.infer(command), dtype=np.float64)
            adapt_inferences += 1
        if np.any(plant.data.xfrc_applied) or np.any(plant.data.qfrc_applied):
            failure = "UNEXPECTED_APPLIED_WRENCH"
            break
        contact_release_phase = stage in ("RIGHT_PUSH", "RIGHT_STOP", "WITHDRAW", "WITHDRAW_BRAKE",
                                          "REAR_PUSH_START")
        outer = "CONTACT_RELEASE" if contact_release_phase else "REPOSITION"
        if outer == "REPOSITION":
            contacts_now = q2.contacts(plant)
            detail, wrists, forbidden, ground, feet, slip, obstacles = contacts_now
            if max(wrists.values(), default=0.0) > MAX_FORCE_N:
                failure = f"FAIL_REPOSITION_WRIST_CONTACT:{wrists}"
                break
            if forbidden:
                failure = f"FAIL_FORBIDDEN_BOX_CONTACT:{forbidden}"
                break
            if obstacles["robot_contact"] or obstacles["box_contact"]:
                failure = "FAIL_OBSTACLE_CONTACT"
                break
            if box_route_origin is not None:
                _, box_now = q2.state(plant)
                drift = float(np.linalg.norm(box_now.center_world_xy_m - box_route_origin))
                if drift > 0.015:
                    failure = f"UNPLANNED_BOX_DRIFT_DURING_REPOSITION:{drift:.6f}"
                    break
        pre_velocity = plant.data.qvel.copy()
        adapter.step(current_target)
        physics_steps += 1
        if physics_tick % POLICY_STRIDE == POLICY_STRIDE - 1:
            adapter.after_tick(current_target)
        row, detail, ground, obstacles = q2.row(plant, adapter, command, current_target, phase, physics_steps)
        trace.append(row)
        frames.append(plant.data.qpos.copy())
        frame_times.append(float(plant.data.time))
        if detail["contacts"] or ground["foot_contacts"]:
            contact_rows.append({"time_s": float(plant.data.time),"phase": phase,
                                 "contacts": jsonable(detail["contacts"]),
                                 "ground_contacts": jsonable(ground["foot_contacts"])})
        if row["forbidden_box_body_contact_N"] > MAX_FORCE_N:
            failure = "FAIL_FORBIDDEN_ROBOT_BOX_CONTACT"
            break
        if obstacles["robot_contact"] or obstacles["box_contact"]:
            failure = "FAIL_OBSTACLE_CONTACT"
            break
        if not contact_release_phase:
            _, wrist_forces, _, _, _, _, _ = q2.contacts(plant)
            if max(wrist_forces.values(), default=0.0) > MAX_FORCE_N:
                failure = f"FAIL_REPOSITION_WRIST_CONTACT:{wrist_forces}"
                break
        health = plant.health()
        if not health["finite"] or health["fall"] or health["dq_max_radps"] > 45:
            failure = "FAIL_PHYSICS_FALL_OR_DQ"
            break
        if stage in ("RIGHT_PUSH", "REAR_PUSH_START") and max(q2.contacts(plant)[1].values()) > 0.0:
            pass

    if failure is None and stage != "DONE":
        failure = "TIMEOUT"
    np.savez_compressed(out / "frames.npz", time_s=np.asarray(frame_times), qpos=np.asarray(frames))
    q2.save_csv(out / "trace_200hz.csv", trace)
    q2.save_csv(out / "events_10hz.csv", command_rows)
    q2.save_csv(out / "c4_trace_10hz.csv", c4_rows)
    q2.write_json(out / "events.json", events)
    with (out / "contacts_200hz.jsonl").open("w", encoding="utf-8") as stream:
        for item in contact_rows:
            stream.write(json.dumps(item, allow_nan=False) + "\n")
    final_robot, final_box = q2.state(plant)
    status = "PASS_DIAGNOSTIC_CONTINUOUS_RIGHT_Q2_REAR_START" if stage == "DONE" else (failure or "FAIL_UNKNOWN")
    summary = {
        "schema": "C4_ADAPT_V3_CONTINUOUS_RIGHT_Q2_EXACT_GEOMETRY_DIAGNOSTIC.v1",
        "status": status,
        "failure": failure,
        "failure_stage": stage if failure else None,
        "seed": int(args.seed),
        "initialization": "LEGAL_RIGHT_STANCE_FROM_STATIC_PREFLIGHT; ONLY_INITIAL_RESET",
        "initial_perturbation_xy_yaw": perturb.tolist(),
        "engine": {"name":"MuJoCo CPU","version":mj.__version__,"timestep_s":DT,
                   "physics_hz":200,"adapt_hz":50,"c4_hz":10},
        "source_scene_sha256": digest(SOURCE_SCENE),
        "runtime_scene_sha256": digest(scene_path),
        "box_dimensions_m": dims.tolist(),"box_mass_kg":float(model.body_mass[box_body]),
        "box_floor_pair_friction":model.pair_friction[pair_id].tolist(),"authored_obstacle_count":obstacle_count,
        "weights": {"c4_adapt_v3_best_sha256":V3_BEST_SHA,"numpy_export_sha256":actor.meta["export_sha256"],
                    "adapt_u8500_sha256":ADAPT_SHA,"golden_14d_sha256":GOLDEN_SHA,"adapt_onnx_sha256":ONNX_SHA,
                    "frozen_c4_parent_sha256":q2.sha(q2.C4)},
        "right_push_progress_m":float(right_progress),
        "q2_route_records":route_records,
        "rear_push_progress_after_rebase_m":(None if rear_progress_after_rebase is None else float(rear_progress)),
        "rear_dual_wrist_contact_ticks":int(rear_dual_contact_ticks),
        "final_robot_pose_xy_yaw":[*final_robot.world_xy_m.tolist(),float(final_robot.yaw_rad)],
        "final_box_pose_xy_yaw":[*final_box.center_world_xy_m.tolist(),float(final_box.yaw_rad)],
        "final_pelvis_height_m":float(plant.root_pos()[2]),
        "simulation_time_s":float(plant.data.time),"physics_steps":physics_steps,
        "adapt_inferences":adapt_inferences,"c4_actor_calls":c4_actor_calls,
        "no_midrun_reset_or_teleport":True,"adapt_reset_count_after_start":0,
        "c4_history_reset_count_after_start":0,"shared_rate_limiter_throughout":True,
        "external_wrench":False,"real_g1_lowcmd_sent":False,
        "video_status":"NOT_RENDERED" if args.no_video else "PENDING_RENDER",
        "files":{"scene":str(scene_path),"trace_200hz":str(out/"trace_200hz.csv"),
                 "c4_trace_10hz":str(out/"c4_trace_10hz.csv"),"frames":str(out/"frames.npz"),
                 "contacts":str(out/"contacts_200hz.jsonl")},
    }
    q2.write_json(out / "Q2_CONTINUOUS_PHYSICS_RESULT.json", summary)
    (out / "trial.json").write_text(json.dumps({
        "mode":"C4_ADAPT_V3_RIGHT_PUSH_Q2_REAR_ENGAGE_DIAGNOSTIC","checkpoint_sha256":V3_BEST_SHA,
        "c4_sha256":q2.sha(q2.C4),"lower_checkpoint_sha256":ADAPT_SHA,"face":"right",
        "distance_m":0.7,"seed":int(args.seed),"status":status,
    },indent=2)+"\n")
    if not args.no_video and len(frames) > 1:
        proc = subprocess.run([
            sys.executable,str(ROOT/"campaign/matched_2m/render_rollout.py"),"--trial",str(out),
            "--label","C4_ADAPT V2 U500 · Right 0.7m then continuous Q2","--out",str(out/"videos")
        ],cwd=ROOT,text=True,capture_output=True)
        (out/"render.log").write_text(proc.stdout+proc.stderr)
        summary["video_status"]="RENDERED" if proc.returncode==0 else "RENDER_FAILED"
        summary["render_returncode"]=proc.returncode
        q2.write_json(out/"Q2_CONTINUOUS_PHYSICS_RESULT.json",summary)
    print(json.dumps(jsonable(summary),indent=2),flush=True)
    if failure and failure not in ("TIMEOUT",):
        return


if __name__ == "__main__":
    main()
