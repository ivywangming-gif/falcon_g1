#!/usr/bin/env python3
"""One-state MuJoCo execution of Rear 4.2 -> Q1 -> Right 0.7 -> Q2 -> Rear 3.8."""
from __future__ import annotations

import argparse
import csv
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

PROJECT = Path(__file__).resolve().parents[3]
Q2_DIR = PROJECT / "campaign/q2_feasible_speed"
MATCHED_DIR = PROJECT / "campaign/matched_2m"
DEPLOYMENT = Path("/home/ivy/robotics/audit/deployment_original/g1_box_push_deploy_u300_three_package_wiring_v2")
sys.path[:0] = [str(Q2_DIR), str(MATCHED_DIR), str(DEPLOYMENT)]
import run_v3_continuous_right_q2_exact_geom as base  # noqa: E402
import run_reposition_q1 as q1  # noqa: E402
from runtime.reposition_controller import RepositionConfig, body_command  # noqa: E402

q2 = base.q2
mc = q2.mc
orig = q2.orig
historical = q2.historical
PLAN_PATH = q2.PLAN_PATH
SOURCE_SCENE = q2.SOURCE_SCENE
CONFIG = q2.CONFIG
ADAPT_SHA = base.ADAPT_SHA
GOLDEN_SHA = base.GOLDEN_SHA
V3_SHA = base.V3_BEST_SHA
C4_SHA_EXPECTED = "1af2fec531d3d1898ff2594b972c57605a49d848126ab7694997b37c71122d71"
DT = 0.005
POLICY_STRIDE = 4
HIGH_STRIDE = 20
PUSH_LIMIT_S = 20.0
STOP_LIMIT_S = 8.0
INITIAL_PRECONTACT_CLEARANCE_M = 0.05
ALLOWED_PROPULSION_BODIES = {"left_wrist_yaw_link", "right_wrist_yaw_link", "left_rubber_hand", "right_rubber_hand"}
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


def sha(path: Path) -> str:
    return base.digest(path)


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


def save_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


def wrap(value: float) -> float:
    return math.atan2(math.sin(float(value)), math.cos(float(value)))


def rotate(yaw: float) -> np.ndarray:
    return np.asarray(((math.cos(yaw), -math.sin(yaw)), (math.sin(yaw), math.cos(yaw))))


def preattach_guard_command(
    command: np.ndarray,
    robot,
    target_xy: np.ndarray,
    target_yaw: float,
    yaw_aligned: bool,
    brake_latched: bool,
    brake_completed: bool,
) -> tuple[np.ndarray, str | None, bool, bool, bool]:
    """Brake before pre-attach translation, then rotate in place.

    The historical executor mixed translation and a large yaw correction after
    reaching the route endpoint.  With ADAPT, the resulting body-frame
    translation can sweep a shoulder into the box before the yaw gate passes.
    This adapter only changes the reposition command; C4 push commands and all
    frozen weights remain untouched.
    """
    yaw_error = wrap(float(target_yaw) - float(robot.yaw_rad))
    speed = float(np.linalg.norm(np.asarray(robot.velocity_body_mps[:2], dtype=np.float64)))
    distance = float(np.linalg.norm(np.asarray(target_xy, dtype=np.float64) - np.asarray(robot.world_xy_m, dtype=np.float64)))
    # A zero-command latch can let ADAPT's passive yaw drift accumulate.  The
    # previous 0.20 rad unlock threshold left guard12 parked at roughly
    # 0.19 rad and unable to satisfy the 6 degree pre-attach gate.  Re-enter
    # the validated rotation primitive as soon as drift leaves the tighter
    # settle band.
    if brake_latched:
        if speed > 0.04:
            return np.zeros(3, dtype=np.float32), "BRAKE_SETTLE", yaw_aligned, brake_latched, brake_completed
        # Release the one-shot brake once translational motion has settled.
        # Without this transition guard12 stayed at ~0.2 m from PRE_ATTACH.
        brake_latched = False
        brake_completed = True
    # Guard19 reached the valid route endpoint at the right speed, but a
    # 0.25 m trigger was too late: the robot still carried about 0.23 m/s into
    # the pre-attach gate and touched the wrist/box pair.  Start the measured
    # stop phase at 0.45 m so braking completes before the final approach.
    if (not brake_completed and not brake_latched and distance <= 0.45
            and speed > 0.04):
        brake_latched = True
    if brake_latched:
        reason = "BRAKE_SETTLE" if speed > 0.04 else "PREATTACH_HOLD"
        return np.zeros(3, dtype=np.float32), reason, yaw_aligned, brake_latched, brake_completed
    # Hysteresis prevents a 6-8 degree target from alternating between a full
    # yaw command and a translation command at each 10 Hz update, while still
    # recovering if the walking policy drifts after the first alignment.
    # The formal PRE_ATTACH gate is 6 degrees (0.1047 rad).  Keep walking
    # whenever the measured yaw is already inside that gate; otherwise the
    # prior 0.08 rad trigger prevented the final translational approach.
    if yaw_aligned and abs(yaw_error) > 0.12:
        yaw_aligned = False
    if not yaw_aligned and abs(yaw_error) > 0.105:
        # ADAPT has a measured turn-start dead zone near 0.12 rad/s.  Use the
        # validated 0.30 rad/s command to start a large turn, then taper only
        # after the error is below 0.30 rad.
        magnitude = 0.30 if abs(yaw_error) > 0.30 else max(0.16, min(0.30, 1.5 * abs(yaw_error)))
        return np.asarray((0.0, 0.0, math.copysign(magnitude, yaw_error)), dtype=np.float32), "ROTATE_ONLY", False, brake_latched, brake_completed
    yaw_aligned = True
    if distance > 0.08:
        # The target is still outside the pre-attach distance gate.  Preserve
        # the executor's measured translation request.  In the small-error
        # region a bounded yaw hold prevents translation-induced drift without
        # reintroducing the large simultaneous sweep that caused the shoulder
        # collision.
        yaw_hold = float(np.clip(0.8 * yaw_error, -0.12, 0.12))
        return np.asarray((command[0], command[1], yaw_hold), dtype=np.float32), "TRANSLATE_YAW_HOLD", yaw_aligned, brake_latched, brake_completed
    if speed > 0.08:
        return np.zeros(3, dtype=np.float32), "BRAKE_SETTLE", yaw_aligned, brake_latched, brake_completed
    return np.zeros(3, dtype=np.float32), "PREATTACH_HOLD", yaw_aligned, brake_latched, brake_completed


def body_name(name: str) -> str:
    return str(name).split("/")[-1]


def box_contacts(plant):
    detail = historical.detailed_box_contacts(plant)
    wrist = {name: 0.0 for name in ("left_wrist_yaw_link", "right_wrist_yaw_link")}
    palm = {name: 0.0 for name in ("left", "right")}
    forbidden: dict[str, float] = {}
    for item in detail["contacts"]:
        other = body_name(item["other_body"])
        force = float(item["normal_force_N"])
        side = "left" if other.startswith("left") or "left" in item["other_geom"] else "right"
        if other in wrist:
            wrist[other] += force
        elif bool(item.get("is_palm_v2")) or "rubber_hand" in other or "palm_v2" in item["other_geom"].lower():
            palm[side] += force
        elif other not in ("world", "") and force > 0.01:
            forbidden[other] = forbidden.get(other, 0.0) + force
    ground = historical.detailed_ground_contacts(plant)
    feet = {name: 0.0 for name in FEET}
    slip = {name: 0.0 for name in FEET}
    for item in ground["foot_contacts"]:
        name = body_name(item["other_body"])
        if name in feet:
            feet[name] += float(item["normal_force_N"])
            slip[name] = max(slip[name], float(item["tangential_slip_speed_mps"]))
    return detail, wrist, palm, forbidden, ground, feet, slip, historical.obstacle_contacts(plant)


class SharedC4Limiter:
    """Expose the existing C4 slew state through RepositionExecutor's API."""
    def __init__(self, limiter):
        self.limiter = limiter
        self.last_requested = np.zeros(3, dtype=np.float32)
        self.last_effective = limiter.previous.copy()

    def apply(self, requested, *, push=False):
        raw = np.asarray(requested, dtype=np.float32).reshape(3)
        raw = np.clip(raw, (-0.36, -0.36, -0.20), (0.36, 0.36, 0.20))
        previous = self.limiter.previous.copy()
        effective = previous + np.clip(raw - previous, -self.limiter.LIMITS, self.limiter.LIMITS)
        self.limiter.previous = effective.astype(np.float32)
        self.last_requested = raw.copy()
        self.last_effective = effective.astype(np.float32).copy()
        return type("LimitedCommand", (), {"effective": effective.astype(np.float32),
                                             "requested": raw, "rate_limited": bool(np.any(np.abs(raw-effective) > 1e-6))})()


def transformed_route(case: dict, box_now) -> np.ndarray:
    nominal = case["box_pose_q"]
    points = np.asarray(case["planned_base_xy"], dtype=np.float64)
    local = points - np.asarray((nominal["x"], nominal["y"]), dtype=np.float64)
    return np.asarray([box_now.center_world_xy_m + rotate(box_now.yaw_rad - float(nominal["yaw"])) @ p for p in local])


def route_targets(route: np.ndarray, fallback_yaw: float) -> list[tuple[np.ndarray, float]]:
    targets = []
    for index, point in enumerate(route):
        before = route[max(index - 1, 0)]
        after = route[min(index + 1, len(route) - 1)]
        delta = after - before
        yaw = math.atan2(float(delta[1]), float(delta[0])) if np.linalg.norm(delta) > 1e-8 else fallback_yaw
        targets.append((point.copy(), yaw))
    return targets


def fixed_reference(c4, face: str, start_xy: np.ndarray, yaw: float, length: float) -> dict:
    """Switch to a planner-predeclared reference; never derive it from live state."""
    synthetic_box = mc.BoxPlanarState(np.asarray(start_xy, dtype=np.float64), float(yaw), np.zeros(2), 0.0, 0.0)
    history = c4.builder.history.copy()
    limiter = c4.limiter.previous.copy()
    resets = c4.history_reset_count
    tangent = rotate(yaw) @ np.asarray(mc.SOURCE_FACE_TANGENTS[face], dtype=np.float64)
    historical.build_c4_reference(c4, face, np.asarray(start_xy), yaw, length, synthetic_box,
                                  path_tangent_world=tangent)
    if not np.array_equal(history, c4.builder.history) or not np.array_equal(limiter, c4.limiter.previous):
        raise RuntimeError("C4_STATE_MUTATED_WHILE_SELECTING_FIXED_REFERENCE")
    if c4.history_reset_count != resets:
        raise RuntimeError("C4_HISTORY_RESET_AT_SEGMENT_BOUNDARY")
    return {"face": face, "fixed_start_box_xy_m": np.asarray(start_xy).tolist(),
            "fixed_start_yaw_rad": float(yaw), "length_m": float(length),
            "reference_source": "IMMUTABLE_FIG3_PLANNER_SEGMENT", "history_preserved": True,
            "limiter_preserved": True, "history_reset_count": int(resets)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7401)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--actor-npz", type=Path, default=PROJECT / "campaign/c4_adapt/v3/results/continuous_q2/v3_u100_actor.npz")
    parser.add_argument("--actor-meta", type=Path, default=PROJECT / "campaign/c4_adapt/v3/results/continuous_q2/v3_u100_actor.json")
    parser.add_argument("--max-seconds", type=float, default=180.0)
    parser.add_argument("--push-limit-s", type=float, default=PUSH_LIMIT_S)
    parser.add_argument("--long-rear-stop-coast-m", type=float, default=0.0)
    parser.add_argument("--right-stop-coast-m", type=float, default=0.0)
    parser.add_argument("--initial-dx-m", type=float, default=0.0)
    parser.add_argument("--initial-dy-m", type=float, default=0.0)
    parser.add_argument("--initial-dyaw-rad", type=float, default=0.0)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    perturbation = np.asarray((args.initial_dx_m, args.initial_dy_m, args.initial_dyaw_rad))
    if not np.isfinite(perturbation).all() or np.any(np.abs(perturbation) > (0.02, 0.02, 0.03)):
        raise ValueError("INITIAL_PERTURBATION_EXCEEDS_DECLARED_SMALL_POSE_RANGE")
    shutil.copyfile(Path(__file__), out / "runner_source.py")
    source_sha = sha(out / "runner_source.py")
    (out / "resolved_arguments.json").write_text(json.dumps(jsonable(vars(args)), indent=2) + "\n")
    if mj.__version__ != "3.3.6":
        raise RuntimeError(f"MUJOCO_VERSION_MISMATCH:{mj.__version__}")
    actor = base.NumpyC4Actor(args.actor_npz.resolve(), args.actor_meta.resolve())
    scene = out / "scene.xml"
    shutil.copyfile(SOURCE_SCENE, scene)
    config = mc.load_yaml(CONFIG)
    plant = mc.Plant(scene, config, include_box=True)
    model = plant.model
    box_id = model.body("push_box").id
    box_geom_id = model.geom("push_box_geom").id
    pair_id = model.pair("floor_push_box").id
    dims = 2.0 * model.geom_size[box_geom_id]
    np.testing.assert_allclose(dims, [1.12, 0.545, 0.97], atol=1e-12, rtol=0)
    if abs(float(model.body_mass[box_id]) - 2.0) > 1e-12 or not np.isclose(model.opt.timestep, DT):
        raise RuntimeError("BOX_OR_PHYSICS_TUPLE_FAIL")
    np.testing.assert_allclose(model.pair_friction[pair_id], [0.5, 0.5, 0.0001, 0.0001, 0.0001], atol=1e-8)
    if sum(str(model.geom(i).name or "").startswith("obstacle_") for i in range(model.ngeom)) != 3:
        raise RuntimeError("AUTHORED_OBSTACLE_COUNT_FAIL")

    plan = json.loads(PLAN_PATH.read_text())
    cases = {item["case"]: item for item in plan["cases"]}
    static = orig.load_historical_static_contract()
    first_segment = plan["push_segments"][0]
    first_push = next(item for item in plan["planner_edge_sequence"] if item.get("edge_type") == "PUSH")
    initial_box = first_segment["start_se2"]
    initial_stance = first_push["contact_frame"]["source"]["robot_stance_target"]
    plan_start = plan["scene"]["start_box_se2"]
    if any(abs(float(initial_box[key]) - float(plan_start[index])) > 1e-9
           for index, key in enumerate(("x", "y", "yaw"))):
        raise RuntimeError("FIG3_INITIAL_BOX_DOES_NOT_MATCH_FORMAL_PLAN")
    plan_goal = plan["scene"]["goal_box_se2"]
    final_segment = plan["push_segments"][-1]
    rear_distance = sum(float(item["length_m"]) for item in plan["push_segments"]
                        if item["template"] == "rear")
    right_distance = sum(float(item["length_m"]) for item in plan["push_segments"]
                         if item["template"] == "right")
    if (not np.isclose(rear_distance, 8.0, atol=1e-9) or
            not np.isclose(right_distance, 0.7, atol=1e-9) or
            any(abs(float(final_segment["goal_se2"][key]) - float(plan_goal[index])) > 1e-9
                for index, key in enumerate(("x", "y", "yaw")))):
        raise RuntimeError("FIG3_SEGMENT_SEQUENCE_DOES_NOT_MATCH_FORMAL_GOAL")
    box_center = np.asarray((initial_box["x"], initial_box["y"], dims[2] / 2.0), dtype=np.float64)
    box_yaw = float(initial_box["yaw"])
    root_source = np.r_[static["root_pos"], static["root_quat"]]
    root_pose = root_source.copy()
    rear_normal = np.asarray(first_push["contact_frame"]["source"]["normal_world_xy"], dtype=np.float64)
    root_pose[:2] = (float(initial_stance["x"]), float(initial_stance["y"]))
    root_pose[:2] += INITIAL_PRECONTACT_CLEARANCE_M * rear_normal
    root_pose[:2] += perturbation[:2]
    initial_root_yaw = float(initial_stance["yaw"]) + float(perturbation[2])
    root_pose[3:7] = orig.zquat(initial_root_yaw)
    adapter = q2.AdaptAdapter(plant, args.seed)
    golden_path = PROJECT / "frozen_c4/config/golden_q_upper.json"
    if sha(golden_path) != GOLDEN_SHA:
        raise RuntimeError("GOLDEN_Q_UPPER_SHA_MISMATCH")
    golden = np.asarray(mc.load_q_upper(golden_path), dtype=np.float64)
    if adapter.initial_q.shape != (29,) or golden.shape != (14,):
        raise RuntimeError("G1_29D_OR_GOLDEN_14D_SHAPE_FAIL")
    np.testing.assert_allclose(adapter.initial_q[15:], golden, atol=1e-7, rtol=0)
    # The only plant reset in this run.
    plant.reset(root_pose[:3], root_pose[3:7], adapter.initial_q, box_center=box_center, box_yaw=box_yaw)
    adapter.reset()
    plant.disable_support()
    if plant.band.enable:
        raise RuntimeError("UNEXPECTED_SUPPORT_BAND_ENABLED")
    c4 = mc.C4Pipeline(q2.C4, q2.CONFIG, PROJECT / "frozen_c4/config/golden_q_upper.json")
    if sha(q2.C4) != C4_SHA_EXPECTED:
        raise RuntimeError("FROZEN_C4_CHECKPOINT_SHA_MISMATCH")
    c4.reset()
    c4.actor_output_v2 = actor
    c4.raw_actor_mean = actor
    c4.limiter = mc.HighLevelCommandLimiter(initial=np.asarray((0.30, 0.0, 0.0), dtype=np.float32))
    np.testing.assert_allclose(actor.weights["norm_mean"], c4.norm_mean.numpy(), atol=0.0, rtol=0.0)
    np.testing.assert_allclose(actor.weights["norm_std"], c4.norm_std.numpy(), atol=1e-7, rtol=0.0)
    robot0, box0 = q2.state(plant)

    # All C4 segment origins are immutable world-frame planner points, declared before stepping.
    rear0 = box0.center_world_xy_m.copy()
    rear_end = rear0 + rotate(box_yaw) @ np.asarray((4.2, 0.0), dtype=np.float64)
    right_end = rear_end + rotate(box_yaw) @ np.asarray((0.0, 0.7), dtype=np.float64)
    references = {
        "REAR_4P2": {"face": "rear", "start": rear0, "yaw": box_yaw, "length": 4.2},
        "RIGHT_0P7": {"face": "right", "start": rear_end, "yaw": box_yaw, "length": 0.7},
        "REAR_3P8": {"face": "rear", "start": right_end, "yaw": box_yaw, "length": 3.8},
    }
    reference_ledger = {"declared_before_physics": True, "transitions": []}
    reference_ledger["transitions"].append(fixed_reference(c4, "rear", rear0, box_yaw, 4.2))
    initial_contacts = box_contacts(plant)
    if initial_contacts[3] or initial_contacts[7]["robot_contact"] or initial_contacts[7]["box_contact"]:
        raise RuntimeError("UNSAFE_INITIAL_REAR_STANCE")
    if max((*initial_contacts[1].values(), *initial_contacts[2].values()), default=0.0) > 1.0:
        raise RuntimeError("INITIAL_REAR_STANCE_HAS_NONZERO_WRIST_OR_PALM_LOAD")

    root_ref = np.asarray(root_pose[:2], dtype=np.float64)
    max_steps = int(args.max_seconds / DT)
    stage = "REAR_4P2_PUSH"
    command = np.asarray((0.30, 0.0, 0.0), dtype=np.float32)
    target = adapter.initial_q.copy()
    stage_start_time = 0.0
    stop_count = 0
    push_origin = rear0.copy()
    push_tangent = rotate(box_yaw) @ np.asarray((1.0, 0.0))
    push_length = 4.2
    push_case = "REAR_4P2"
    push_max_cross = 0.0
    push_max_yaw = 0.0
    stop_box_origin = None
    push_segments: list[dict] = []
    route_records: list[dict] = []
    route_waypoint_events: list[dict] = []
    route_specs: list[tuple[np.ndarray, float]] = []
    route_clearances: list[dict] = []
    executor = q2.RepositionExecutor()
    executor.limiter = SharedC4Limiter(c4.limiter)
    engagement_origin = None
    engagement_start_time = None
    route_terminal_xy = None
    route_terminal_yaw = None
    route_box_origin = None
    route_last_index = -1
    preattach_guard_latched = False
    preattach_yaw_aligned = False
    preattach_brake_latched = False
    preattach_brake_completed = False
    preattach_guard_events: list[dict] = []
    release_stage_events: list[dict] = []
    join_route_guard_events: list[dict] = []
    last_release_stage = None
    task_failures: list[str] = []
    safety_failure = None
    failure_phase = None
    events = [{"time_s": 0.0, "event": "INITIAL_LEGAL_REAR_STANCE", "seed": int(args.seed),
               "plant_reset_count": 1, "adapt_reset_count": int(adapter.reset_count) if hasattr(adapter, "reset_count") else "not_exposed",
               "c4_history_reset_count": c4.history_reset_count}]
    trace: list[dict] = []
    commands: list[dict] = []
    c4_rows: list[dict] = []
    contacts_log: list[dict] = []
    frames = [plant.data.qpos.copy()]
    frame_times = [0.0]
    high_ticks = physics_steps = c4_calls = adapt_calls = 0
    torque_saturation_samples = 0

    def set_push(face: str, name: str, length: float, fixed_start: np.ndarray, now: float):
        nonlocal stage, stage_start_time, push_origin, push_tangent, push_length, push_case, push_max_cross, push_max_yaw, command
        ref = references[name]
        reference_ledger["transitions"].append(fixed_reference(c4, face, fixed_start, box_yaw, length))
        box = q2.state(plant)[1]
        push_origin = np.asarray(fixed_start, dtype=np.float64).copy()
        push_tangent = rotate(box_yaw) @ np.asarray(mc.SOURCE_FACE_TANGENTS[face], dtype=np.float64)
        push_tangent /= max(np.linalg.norm(push_tangent), 1e-9)
        push_length = float(length)
        push_case = name
        push_max_cross = push_max_yaw = 0.0
        stage = name + "_PUSH"
        stage_start_time = now
        command = c4.limiter.previous.copy()
        events.append({"time_s": now, "event": "PUSH_STAGE_START", "segment": name,
                       "fixed_reference": ref, "box_live_pose": [*box.center_world_xy_m.tolist(), box.yaw_rad]})

    def start_route(case_name: str, source: str, target_face: str, now: float):
        nonlocal stage, route_specs, executor, engagement_origin, engagement_start_time, route_terminal_xy, route_terminal_yaw, route_box_origin, route_last_index, preattach_yaw_aligned, preattach_brake_latched, preattach_brake_completed, last_release_stage
        robot, box = q2.state(plant)
        case = cases[case_name]
        route = transformed_route(case, box)
        nominal = case["box_pose_q"]
        start_route_yaw = math.atan2(float(route[1, 1] - route[0, 1]), float(route[1, 0] - route[0, 0]))
        staging = route[0] + 0.30 * historical.fig3_face_outward(source, box.yaw_rad)
        route_specs = q1.route_clearance_report(model, route, robot.world_xy_m, staging)
        targets = route_targets(route, start_route_yaw)
        preflight_qpos = plant.data.qpos.copy()
        preflight_qpos[:2] = staging
        preflight_qpos[3:7] = orig.zquat(robot.yaw_rad)
        exact = base.route_clearance(model, preflight_qpos, plant.box_qadr, targets)
        route_clearances.append({"case": case_name, "route_report": route_specs, "exact_geometry": exact})
        if (not route_specs["route_clear_under_planner_margin"] or
                exact["minimum_exact_box_clearance_m"] < 0.0 or exact["minimum_exact_obstacle_clearance_m"] < 0.0):
            raise RuntimeError(f"{case_name}_ROUTE_PREFLIGHT_FAIL")
        # The measured ADAPT route primitive requires the historical
        # six-waypoint lookahead to keep walking; the one-waypoint variant
        # stalls at the first route sample. The pre-attach guard handles the
        # remaining endpoint transition without mixing in box contact.
        executor = q2.RepositionExecutor(RepositionConfig(lookahead_waypoints=6, waypoint_reached_m=0.12))
        executor.limiter = SharedC4Limiter(c4.limiter)
        executor.begin(route, source, target_face)
        executor.phase = "RELEASE"
        executor.release_stage = "WITHDRAW"
        executor.settle_count = 0
        engagement_origin = None
        engagement_start_time = None
        route_terminal_xy = None
        route_terminal_yaw = None
        route_box_origin = box.center_world_xy_m.copy()
        route_last_index = -1
        preattach_yaw_aligned = False
        preattach_brake_latched = False
        preattach_brake_completed = False
        last_release_stage = None
        stage = case_name + "_REPOSITION"
        events.append({"time_s": now, "event": "REPOSITION_START", "case": case_name,
                       "source_face": source, "target_face": target_face,
                       "live_box_pose": [*box.center_world_xy_m.tolist(), box.yaw_rad],
                       "route_points": route.tolist(), "preflight": route_clearances[-1]})

    def high_update(now: float):
        nonlocal command, stage, stage_start_time, stop_count, high_ticks, c4_calls
        nonlocal push_max_cross, push_max_yaw, engagement_origin, engagement_start_time, route_terminal_xy, route_terminal_yaw, task_failures
        nonlocal stop_box_origin, route_last_index
        nonlocal safety_failure, failure_phase, preattach_guard_latched, preattach_yaw_aligned, preattach_brake_latched, preattach_brake_completed, last_release_stage
        high_ticks += 1
        robot, box = q2.state(plant)
        _, wrists, palms, forbidden, _, _, _, obstacle = box_contacts(plant)
        if any(value > 0.01 for value in forbidden.values()):
            raise RuntimeError(f"FAIL_FORBIDDEN_BOX_CONTACT:{forbidden}")
        if obstacle["robot_contact"] or obstacle["box_contact"]:
            raise RuntimeError("FAIL_STATIC_OBSTACLE_CONTACT")
        push_state = stage in ("REAR_4P2_PUSH", "RIGHT_0P7_PUSH", "REAR_3P8_PUSH")
        if push_state:
            result = c4.step(robot, box, (now / 1.6) % 1.0)
            command = np.asarray(result["effective_command"], dtype=np.float32)
            c4_calls += 1
            progress = float(np.dot(box.center_world_xy_m - push_origin, push_tangent))
            cross = float(np.dot(box.center_world_xy_m - push_origin, np.asarray((-push_tangent[1], push_tangent[0]))))
            yaw_error = wrap(box.yaw_rad - box_yaw)
            push_max_cross = max(push_max_cross, abs(cross))
            push_max_yaw = max(push_max_yaw, abs(yaw_error))
            requested = result["requested_command"]
            raw = result["raw_action_3"]
            obs = result["observation_320"]
            elapsed = now - stage_start_time
            stop_coast_compensation = (args.long_rear_stop_coast_m if push_length >= 3.0
                                       else args.right_stop_coast_m if push_case == "RIGHT_0P7" else 0.0)
            reached = progress >= push_length - stop_coast_compensation - 0.01
            timeout = elapsed >= args.push_limit_s
            if reached or timeout:
                stop_count = 0
                stage = push_case + "_STOP"
                stage_start_time = now
                stop_box_origin = box.center_world_xy_m.copy()
                command = c4.limiter.zero()
                events.append({"time_s": now, "event": "PUSH_STOP_REQUEST", "segment": push_case,
                               "progress_m": progress, "requested_m": push_length, "timeout": timeout})
            phase = stage
        elif stage.endswith("_STOP") and stage != "FINAL_STOP":
            command = c4.limiter.zero()
            obs = c4.history_tick(robot, box, (now / 1.6) % 1.0)
            requested = np.zeros(3, dtype=np.float32)
            raw = np.zeros(3, dtype=np.float32)
            obs = c4.builder.history.reshape(320).copy()
            v = float(np.linalg.norm(robot.velocity_body_mps[:2]))
            w = abs(float(robot.yaw_rate_radps))
            bv = float(np.linalg.norm(box.velocity_world_mps))
            bw = abs(float(box.yaw_rate_radps))
            max_contact = max((*wrists.values(), *palms.values()), default=0.0)
            settled = v <= 0.04 and w <= 0.10 and bv <= 0.025 and bw <= 0.05
            stop_count = stop_count + 1 if settled else 0
            if now - stage_start_time > STOP_LIMIT_S and stop_count < 5:
                raise RuntimeError(f"{push_case}_STOP_SETTLE_TIMEOUT")
            if stop_count >= 5:
                progress = float(np.dot(box.center_world_xy_m - push_origin, push_tangent))
                tangent = push_tangent
                cross = float(np.dot(box.center_world_xy_m - push_origin, np.asarray((-tangent[1], tangent[0]))))
                final_error = float(np.linalg.norm(box.center_world_xy_m - (push_origin + push_length * tangent)))
                yaw_error = abs(wrap(box.yaw_rad - box_yaw))
                box_stop_drift = float(np.linalg.norm(box.center_world_xy_m - stop_box_origin))
                passed = (progress >= push_length - 0.05 and push_max_cross <= 0.08
                          and push_max_yaw <= math.radians(8.0)
                          and yaw_error <= math.radians(5.0) and final_error <= 0.05)
                record = {"segment": push_case, "progress_m": progress, "target_m": push_length,
                          "stop_coast_compensation_m": float(args.long_rear_stop_coast_m if push_length >= 3.0
                                                               else args.right_stop_coast_m if push_case == "RIGHT_0P7" else 0.0),
                          "max_cross_track_m": push_max_cross, "final_cross_track_m": cross,
                          "max_abs_yaw_error_rad": push_max_yaw, "final_abs_yaw_error_rad": yaw_error,
                          "final_center_error_m": final_error, "box_stop_drift_m": box_stop_drift,
                          "wrist_force_at_robot_stop_N": max_contact, "stop_settled": True,
                          "task_path_pass": bool(passed), "bilateral_contact_diagnostic_only": True,
                          "left_wrist_peak_N": float(max_force_by_segment.get(push_case, {}).get("left_wrist", 0.0)),
                          "right_wrist_peak_N": float(max_force_by_segment.get(push_case, {}).get("right_wrist", 0.0)),
                          "left_palm_peak_N": float(max_force_by_segment.get(push_case, {}).get("left_palm", 0.0)),
                          "right_palm_peak_N": float(max_force_by_segment.get(push_case, {}).get("right_palm", 0.0))}
                push_segments.append(record)
                events.append({"time_s": now, "event": "PUSH_STAGE_STOPPED", **record})
                if not passed:
                    task_failures.append(f"{push_case}_PATH_OR_ENDPOINT_GATE_FAIL")
                    failure_phase = stage
                    safety_failure = f"FAIL_{push_case}_PATH_OR_ENDPOINT_GATE_FAIL"
                    events.append({"time_s": now, "event": "CONTINUOUS_SEQUENCE_ABORTED",
                                   "phase": stage, "reason": safety_failure})
                    stage = "FAILED"
                elif push_case == "REAR_4P2":
                    start_route("Q1_REAR_TO_RIGHT", "rear", "right", now)
                elif push_case == "RIGHT_0P7":
                    start_route("Q2_RIGHT_TO_REAR", "right", "rear", now)
                else:
                    stage = "FINAL_STOP"
                    stage_start_time = now
                    stop_count = 0
                c4_calls += 0
            phase = stage
        elif stage.endswith("_REPOSITION"):
            # Q2's validated clearance lane includes a long rear-side
            # transit plus the final yaw/approach gate.  Keep Q1's historical
            # 55 s watchdog, but give Q2 its measured 90 s budget so a slow
            # final PRE_ATTACH correction is classified by its real gates
            # rather than by an unrelated timeout.
            reposition_timeout_s = 90.0 if executor.source_face == "right" else 55.0
            if now - stage_start_time > reposition_timeout_s:
                raise RuntimeError(f"{stage}_TIMEOUT_AT_{executor.phase}")
            internal = str(executor.phase)
            release_stage_before = str(executor.release_stage) if internal == "RELEASE" else None
            if internal == "RELEASE":
                outward = historical.fig3_face_outward(executor.source_face, box.yaw_rad)
                if executor.release_stage == "WITHDRAW":
                    target_xy = executor.route[0] + 0.30 * outward
                    target_yaw = robot.yaw_rad
                else:
                    target_xy = executor.route[0]
                    delta = executor.route[min(1, len(executor.route)-1)] - executor.route[0]
                    target_yaw = math.atan2(float(delta[1]), float(delta[0])) if np.linalg.norm(delta) > 1e-8 else robot.yaw_rad
                template_error = None
            elif internal in ("PRE_ATTACH", "ENGAGE"):
                if internal == "PRE_ATTACH":
                    template_xy, target_yaw, _ = historical.fig3_template_target(
                        plant, plan, executor.target_face, outward_offset_m=0.16)
                    # PRE_ATTACH uses the authoritative contact template; the
                    # route endpoint is only a navigation waypoint and can be
                    # outside the live tangent/normal gate.
                    target_xy = template_xy
                else:
                    if engagement_start_time is None:
                        engagement_start_time = now
                    # Hold the current contact template briefly, then move
                    # 5 cm inward to create positive box progress, matching
                    # the validated reposition executor contract.
                    engage_offset = -0.05 if now - engagement_start_time >= 2.0 else 0.0
                    target_xy, target_yaw, _ = historical.fig3_template_target(
                        plant, plan, executor.target_face, outward_offset_m=engage_offset)
                template_error = historical.fig3_template_error(plant, plan, executor.target_face)
            else:
                target_xy = target_yaw = template_error = None
            if internal == "ENGAGE" and engagement_origin is None:
                engagement_origin = box.center_world_xy_m.copy()
            tangent_local = np.asarray(mc.SOURCE_FACE_TANGENTS[executor.target_face], dtype=np.float64)
            tangent_world = rotate(box.yaw_rad) @ tangent_local
            engage_progress = (float(np.dot(box.center_world_xy_m-engagement_origin, tangent_world))
                               if engagement_origin is not None else 0.0)
            max_wrist = max((*wrists.values(), *palms.values()), default=0.0)
            command, phase_after, info = executor.step(
                robot_xy=robot.world_xy_m, robot_yaw=robot.yaw_rad,
                box_speed_mps=float(np.linalg.norm(box.velocity_world_mps)),
                box_yaw_rate_radps=box.yaw_rate_radps, command=command,
                robot_box_contact_max_n=max_wrist, target_xy=target_xy, target_yaw=target_yaw,
                template_error=template_error, engage_progress_m=engage_progress)
            command = np.asarray(command, dtype=np.float32)
            if internal == "RELEASE":
                release_stage_after = str(executor.release_stage)
                # Do not enter the base-route primitive until the robot is
                # aligned with that route's heading.  The generic executor
                # transitions JOIN_ROUTE on distance alone; with a diagonal
                # approach this lets ADAPT sweep the wrists across the box on
                # the first lookahead command.  Hold JOIN_ROUTE and perform a
                # bounded in-place turn at the gate instead.
                if (executor.source_face == "right"
                        and release_stage_before == "JOIN_ROUTE"
                        and phase_after == "REPOSITION"
                        and target_yaw is not None
                        and abs(wrap(float(target_yaw) - float(robot.yaw_rad))) > math.radians(6.0)):
                    route_gate_yaw_error = wrap(float(target_yaw) - float(robot.yaw_rad))
                    executor.phase = "RELEASE"
                    executor.release_stage = "JOIN_ROUTE"
                    phase_after = "RELEASE"
                    release_stage_after = "JOIN_ROUTE"
                    command = np.asarray((0.0, 0.0, math.copysign(0.30, route_gate_yaw_error)), dtype=np.float32)
                    executor.limiter.limiter.previous = command.copy()
                    executor.limiter.last_requested = command.copy()
                    executor.limiter.last_effective = command.copy()
                    join_route_guard_events.append({
                        "time_s": now,
                        "case": "RIGHT_TO_REAR",
                        "guard": "ROTATE_TO_ROUTE_YAW_AT_GATE",
                        "distance_m": float(np.linalg.norm(np.asarray(target_xy, dtype=np.float64) - np.asarray(robot.world_xy_m, dtype=np.float64))),
                        "route_yaw_rad": float(target_yaw),
                        "robot_yaw_rad": float(robot.yaw_rad),
                        "yaw_error_rad": route_gate_yaw_error,
                        "command": command.tolist(),
                    })
                if release_stage_after != last_release_stage:
                    release_stage_events.append({
                        "time_s": now,
                        "case": executor.source_face.upper() + "_TO_" + executor.target_face.upper(),
                        "stage_before": release_stage_before,
                        "stage_after": release_stage_after,
                        "robot_xy_m": robot.world_xy_m.tolist(),
                        "robot_yaw_rad": float(robot.yaw_rad),
                        "target_xy_m": np.asarray(target_xy, dtype=np.float64).tolist() if target_xy is not None else None,
                        "target_yaw_rad": float(target_yaw) if target_yaw is not None else None,
                        "yaw_error_rad": wrap(float(target_yaw) - float(robot.yaw_rad)) if target_yaw is not None else None,
                    })
                    last_release_stage = release_stage_after
                # The generic executor's ALIGN_ROUTE command combines a
                # translation request with a large yaw error.  ADAPT can
                # enter that low-speed mixed-command regime without turning
                # far enough to satisfy the route gate.  Isolate yaw for this
                # Q2 release substate and bypass only the shared slew state,
                # matching the validated pre-attach rotate primitive.  This
                # does not change C4, weights, or plant physics.
                if (executor.source_face == "right"
                        and release_stage_before == "ALIGN_ROUTE"
                        and release_stage_after == "ALIGN_ROUTE"):
                    release_yaw_error = wrap(float(target_yaw) - float(robot.yaw_rad))
                    if abs(release_yaw_error) > math.radians(6.0):
                        command = np.asarray((0.0, 0.0, math.copysign(0.30, release_yaw_error)), dtype=np.float32)
                        executor.limiter.limiter.previous = command.copy()
                        executor.limiter.last_effective = command.copy()
                        info["release_guard"] = "ROTATE_ONLY"
                        info["release_guard_yaw_error_rad"] = release_yaw_error
                    else:
                        command = np.zeros(3, dtype=np.float32)
                        executor.limiter.limiter.previous = command.copy()
                        executor.limiter.last_effective = command.copy()
                        info["release_guard"] = "ALIGN_SETTLE"
                elif (executor.source_face == "right"
                      and release_stage_before == "ALIGN_ROUTE"
                      and release_stage_after == "JOIN_ROUTE"):
                    release_stage_events.append({
                        "time_s": now,
                        "case": executor.source_face.upper() + "_TO_" + executor.target_face.upper(),
                        "stage_before": "ALIGN_ROUTE",
                        "stage_after": "JOIN_ROUTE",
                        "robot_xy_m": robot.world_xy_m.tolist(),
                        "robot_yaw_rad": float(robot.yaw_rad),
                        "target_xy_m": np.asarray(target_xy, dtype=np.float64).tolist() if target_xy is not None else None,
                        "target_yaw_rad": float(target_yaw) if target_yaw is not None else None,
                        "yaw_error_rad": wrap(float(target_yaw) - float(robot.yaw_rad)) if target_yaw is not None else None,
                        "release_guard": "YAW_GATE_REACHED",
                    })
                    last_release_stage = "JOIN_ROUTE"
                # JOIN_ROUTE must cover the remaining gap to route[0].  In
                # this Q2 geometry the target lies mostly lateral to a robot
                # already facing the route yaw; the generic controller then
                # asks ADAPT for a sub-envelope 0.12 m/s lateral walk and
                # stalls.  Reorient toward the reachable route point first,
                # then use the validated forward-speed primitive.  The route
                # and final PRE_ATTACH yaw gates remain unchanged.
                if (executor.source_face == "right"
                        and release_stage_before == "JOIN_ROUTE"
                        and phase_after == "RELEASE"):
                    join_error = np.asarray(target_xy, dtype=np.float64) - np.asarray(robot.world_xy_m, dtype=np.float64)
                    join_distance = float(np.linalg.norm(join_error))
                    if join_distance > 0.08:
                        join_heading = math.atan2(float(join_error[1]), float(join_error[0]))
                        join_yaw_error = wrap(join_heading - float(robot.yaw_rad))
                        if abs(join_yaw_error) > 0.14:
                            command = np.asarray((0.0, 0.0, math.copysign(0.30, join_yaw_error)), dtype=np.float32)
                            executor.limiter.limiter.previous = command.copy()
                            guard = "ROTATE_TO_JOIN_BEARING"
                        else:
                            command = body_command(robot.world_xy_m, robot.yaw_rad, target_xy, join_heading)
                            guard = "FORWARD_JOIN_ROUTE"
                            executor.limiter.limiter.previous = command.copy()
                        executor.limiter.last_requested = command.copy()
                        executor.limiter.last_effective = command.copy()
                        join_route_guard_events.append({
                            "time_s": now,
                            "case": executor.source_face.upper() + "_TO_" + executor.target_face.upper(),
                            "guard": guard,
                            "distance_m": join_distance,
                            "target_xy_m": np.asarray(target_xy, dtype=np.float64).tolist(),
                            "join_heading_rad": join_heading,
                            "robot_yaw_rad": float(robot.yaw_rad),
                            "yaw_error_rad": join_yaw_error,
                            "command": command.tolist(),
                        })
                # Keep command telemetry aligned with the guarded command;
                # the executor's generic request is intentionally replaced in
                # ALIGN_ROUTE.
                executor.limiter.last_requested = command.copy()
                executor.limiter.last_effective = command.copy()
            if phase_after == "ENGAGE" and route_terminal_xy is None:
                # Record the navigation pose before ENGAGE's inward motion;
                # route pose quality is a reposition gate, while contact
                # quality is checked separately after the inward step.
                route_terminal_xy = robot.world_xy_m.copy()
                route_terminal_yaw = float(robot.yaw_rad)
            if internal == "PRE_ATTACH" and target_yaw is not None:
                command, guard_reason, preattach_yaw_aligned, preattach_brake_latched, preattach_brake_completed = preattach_guard_command(
                    command, robot, target_xy, target_yaw, preattach_yaw_aligned, preattach_brake_latched, preattach_brake_completed)
                if (executor.source_face == "right"
                        and guard_reason == "TRANSLATE_YAW_HOLD"
                        and target_xy is not None):
                    # The Q2 rear template can leave a roughly 0.1 m lateral
                    # gap.  Passing the generic P-controller's ~0.11 m/s
                    # request back to ADAPT is below its measured walking
                    # envelope and produces a repeatable near-target stall.
                    # Use the validated 0.30 m/s primitive on the dominant
                    # body-frame error for this final approach only; the
                    # existing distance/yaw/settle gates remain authoritative.
                    error = np.asarray(target_xy, dtype=np.float64) - np.asarray(robot.world_xy_m, dtype=np.float64)
                    c_yaw, s_yaw = math.cos(float(robot.yaw_rad)), math.sin(float(robot.yaw_rad))
                    body_error = np.asarray((c_yaw * error[0] + s_yaw * error[1],
                                             -s_yaw * error[0] + c_yaw * error[1]))
                    dominant = int(np.argmax(np.abs(body_error)))
                    if np.linalg.norm(body_error) > 0.08:
                        approach = np.zeros(2, dtype=np.float32)
                        approach[dominant] = math.copysign(0.30, float(body_error[dominant]))
                        command[:2] = approach
                        preattach_guard_events.append({
                            "time_s": now,
                            "phase": internal,
                            "reason": "Q2_FEASIBLE_SPEED_FINAL_APPROACH",
                            "body_error_m": body_error.tolist(),
                            "distance_m": float(np.linalg.norm(error)),
                            "command": command.tolist(),
                        })
                if guard_reason is not None:
                    # A zero/rotate guard must clear the shared limiter state
                    # so the next 10 Hz tick cannot reintroduce the unsafe
                    # translational request.  Preserve the limiter state for
                    # TRANSLATE_YAW_HOLD: resetting it every tick would pin
                    # vx/vy at one slew increment (0.03/0.04 m/s), which is
                    # below ADAPT's measured walking envelope and caused the
                    # guard17 Q1 stall.
                    if guard_reason in {"ROTATE_ONLY", "BRAKE_SETTLE"}:
                        executor.limiter.limiter.previous = command.copy()
                    executor.limiter.last_effective = command.copy()
                    if not preattach_guard_latched:
                        preattach_guard_latched = True
                    preattach_guard_events.append({
                        "time_s": now, "phase": internal, "reason": guard_reason,
                        "yaw_error_rad": wrap(float(target_yaw) - float(robot.yaw_rad)),
                        "speed_mps": float(np.linalg.norm(np.asarray(robot.velocity_body_mps[:2]))),
                        "command": command.tolist(),
                    })
            requested = np.asarray(executor.limiter.last_requested, dtype=np.float32)
            raw = np.zeros(3, dtype=np.float32)
            obs = c4.history_tick(robot, box, (now / 1.6) % 1.0)
            obs = c4.builder.history.reshape(320).copy()
            if internal == "REPOSITION" and int(executor.route_index) != route_last_index:
                route_waypoint_events.append({"time_s": now,
                    "case": executor.source_face.upper()+"_TO_"+executor.target_face.upper(),
                    "route_index": int(executor.route_index), "target_index": info.get("target_index"),
                    "robot_xy_m": robot.world_xy_m.tolist(),
                    "box_xy_yaw": [*box.center_world_xy_m.tolist(), box.yaw_rad]})
                route_last_index = int(executor.route_index)
            if internal in ("RELEASE", "REPOSITION", "PRE_ATTACH"):
                drift = float(np.linalg.norm(box.center_world_xy_m-route_box_origin))
                if drift > 0.015:
                    raise RuntimeError(f"{executor.source_face.upper()}_TO_{executor.target_face.upper()}_BOX_DRIFT_DURING_{internal}:{drift:.6f}")
            elif internal == "ENGAGE" and engagement_origin is not None:
                engage_delta = box.center_world_xy_m - engagement_origin
                engage_cross = float(np.dot(engage_delta, np.asarray((-tangent_world[1], tangent_world[0]))))
                if engage_progress > 0.10 or abs(engage_cross) > 0.04:
                    raise RuntimeError(f"{executor.source_face.upper()}_TO_{executor.target_face.upper()}_ENGAGE_BOX_DRIFT")
            if phase_after == "PUSH":
                if not template_error or not (abs(template_error["tangent_error_m"]) <= 0.08 and
                                               abs(template_error["normal_error_m"]) <= 0.15 and
                                               abs(template_error["yaw_error_rad"]) <= math.radians(12.0) and
                                               engage_progress >= 0.01):
                    raise RuntimeError(f"{executor.target_face.upper()}_REATTACH_GATE_FAIL")
                terminal_xy = route_terminal_xy if route_terminal_xy is not None else robot.world_xy_m
                terminal_yaw = route_terminal_yaw if route_terminal_yaw is not None else float(robot.yaw_rad)
                route_error = float(np.linalg.norm(terminal_xy - executor.route[-1]))
                route_yaw_error = abs(wrap(terminal_yaw - target_yaw))
                route_record = {"case": executor.source_face.upper() + "_TO_" + executor.target_face.upper(),
                                "route_waypoints": len(executor.route),
                                "route_terminal_translation_error_m": route_error,
                                "route_terminal_yaw_error_rad": route_yaw_error,
                                "reattach_template_error": template_error,
                                "reattach_progress_m": engage_progress,
                                "route_pose_gate_pass": bool(route_error <= 0.15 and route_yaw_error <= math.radians(7.0))}
                route_records.append(route_record)
                if not route_record["route_pose_gate_pass"]:
                    raise RuntimeError(f"{route_record['case']}_ROUTE_POSE_GATE_FAIL")
                target_segment = "RIGHT_0P7" if executor.target_face == "right" else "REAR_3P8"
                ref = references[target_segment]
                set_push(executor.target_face, target_segment, ref["length"], ref["start"], now)
                engagement_origin = None
                engagement_start_time = None
                route_terminal_xy = None
                route_terminal_yaw = None
        elif stage == "FINAL_STOP":
            command = c4.limiter.zero()
            obs = c4.history_tick(robot, box, (now / 1.6) % 1.0)
            obs = c4.builder.history.reshape(320).copy()
            requested = raw = np.zeros(3, dtype=np.float32)
            v = float(np.linalg.norm(robot.velocity_body_mps[:2]))
            w = abs(float(robot.yaw_rate_radps))
            bv = float(np.linalg.norm(box.velocity_world_mps))
            bw = abs(float(box.yaw_rate_radps))
            max_contact = max((*wrists.values(), *palms.values()), default=0.0)
            settled = v <= 0.04 and w <= 0.10 and bv <= 0.025 and bw <= 0.05 and max_contact <= 1.0
            stop_count = stop_count + 1 if settled else 0
            if stop_count >= 5:
                stage = "DONE"
                events.append({"time_s": now, "event": "FINAL_STOP_SETTLED"})
            elif now - stage_start_time > STOP_LIMIT_S:
                raise RuntimeError("FINAL_STOP_SETTLE_TIMEOUT")
        else:
            command = c4.limiter.zero()
            requested = raw = np.zeros(3, dtype=np.float32)
            obs = c4.builder.history.reshape(320).copy()
        c4_rows.append({"time_s": now, "stage": stage, "observation_320_json": json.dumps(np.asarray(obs).reshape(320).tolist()),
                        "c4_actor_called": bool(push_state),
                        "raw_action_3_json": json.dumps(np.asarray(raw).reshape(3).tolist()),
                        "requested_vx": float(requested[0]), "requested_vy": float(requested[1]),
                        "requested_wz": float(requested[2]), "effective_vx": float(command[0]),
                        "effective_vy": float(command[1]), "effective_wz": float(command[2]),
                        "root_x_m": float(robot.world_xy_m[0]), "root_y_m": float(robot.world_xy_m[1]),
                        "box_x_m": float(box.center_world_xy_m[0]), "box_y_m": float(box.center_world_xy_m[1]),
                        "box_yaw_rad": float(box.yaw_rad)})
        executor.limiter.last_requested = np.asarray(requested, dtype=np.float32).copy()
        executor.limiter.last_effective = np.asarray(command, dtype=np.float32).copy()
        commands.append({"time_s": now, "stage": stage, "requested_vx_mps": float(requested[0]),
                         "requested_vy_mps": float(requested[1]), "requested_wz_rad_s": float(requested[2]),
                         "limiter_requested_vx_mps": float(executor.limiter.last_requested[0]),
                         "limiter_requested_vy_mps": float(executor.limiter.last_requested[1]),
                         "limiter_requested_wz_rad_s": float(executor.limiter.last_requested[2]),
                         "limiter_effective_vx_mps": float(executor.limiter.last_effective[0]),
                         "limiter_effective_vy_mps": float(executor.limiter.last_effective[1]),
                         "limiter_effective_wz_rad_s": float(executor.limiter.last_effective[2]),
                         "cmd_vx_mps": float(command[0]),
                         "cmd_vy_mps": float(command[1]), "cmd_wz_rad_s": float(command[2]),
                         "actual_vx_mps": float(robot.velocity_body_mps[0]),
                         "actual_vy_mps": float(robot.velocity_body_mps[1]),
                         "actual_wz_rad_s": float(robot.yaw_rate_radps)})

    max_force_by_segment: dict[str, dict[str, float]] = {}

    _, init_wrist, init_palm, _, _, _, _, _ = box_contacts(plant)
    initial_row, _, _, _ = q2.row(plant, adapter, command, target, stage, 0)
    initial_row.update({"stage": stage, "left_wrist_N": init_wrist["left_wrist_yaw_link"],
                        "c4_actor_called": False,
                        "upper_actual_max_abs_error_rad": float(np.max(np.abs(plant.q()[15:]-golden))),
                        "right_wrist_N": init_wrist["right_wrist_yaw_link"],
                        "left_palm_N": init_palm["left"], "right_palm_N": init_palm["right"],
                        "event": "INITIAL_LEGAL_REAR_STANCE", "box_progress_m": 0.0,
                        "cross_track_m": 0.0, "box_yaw_error_rad": 0.0,
                        "box_x_m": float(box_center[0]), "box_y_m": float(box_center[1]),
                        "box_yaw_rad": float(box_yaw)})
    trace.append(initial_row)

    for physics_tick in range(max_steps):
        now = float(plant.data.time)
        c4_calls_before_tick = c4_calls
        if physics_tick % HIGH_STRIDE == 0:
            try:
                high_update(now)
            except Exception as exc:
                safety_failure = f"RUNNER_EXCEPTION:{type(exc).__name__}:{exc}"
                failure_phase = stage
                events.append({"time_s": now, "event": "RUNNER_EXCEPTION", "message": str(exc),
                               "traceback": traceback.format_exc(), "phase": failure_phase})
                stage = "FAILED"
            if stage in ("DONE", "FAILED"):
                break
        if physics_tick % POLICY_STRIDE == 0:
            target = np.asarray(adapter.infer(command), dtype=np.float64)
            adapt_calls += 1
        if np.any(plant.data.xfrc_applied) or np.any(plant.data.qfrc_applied):
            safety_failure = "UNEXPECTED_APPLIED_WRENCH"
            failure_phase = stage
            stage = "FAILED"
            break
        adapter.step(target)
        physics_steps += 1
        if physics_tick % POLICY_STRIDE == POLICY_STRIDE - 1:
            adapter.after_tick(target)
        detail, wrist, palm, forbidden, ground, feet, slip, obstacle = box_contacts(plant)
        if stage in ("REAR_4P2_PUSH", "REAR_4P2_STOP", "RIGHT_0P7_PUSH", "RIGHT_0P7_STOP", "REAR_3P8_PUSH", "REAR_3P8_STOP"):
            key = push_case
            bucket = max_force_by_segment.setdefault(key, {"left_wrist":0.0,"right_wrist":0.0,"left_palm":0.0,"right_palm":0.0})
            bucket["left_wrist"] = max(bucket["left_wrist"], wrist["left_wrist_yaw_link"])
            bucket["right_wrist"] = max(bucket["right_wrist"], wrist["right_wrist_yaw_link"])
            bucket["left_palm"] = max(bucket["left_palm"], palm["left"])
            bucket["right_palm"] = max(bucket["right_palm"], palm["right"])
        if any(value > 0.01 for value in forbidden.values()):
            safety_failure = f"FAIL_FORBIDDEN_BOX_CONTACT:{forbidden}"
            failure_phase = stage
            events.append({"time_s": float(plant.data.time), "event": "FORBIDDEN_BOX_CONTACT",
                           "phase": failure_phase, "bodies_and_force_N": forbidden})
            stage = "FAILED"
        if obstacle["robot_contact"] or obstacle["box_contact"]:
            safety_failure = "FAIL_STATIC_OBSTACLE_CONTACT"
            failure_phase = stage
            events.append({"time_s": float(plant.data.time), "event": "STATIC_OBSTACLE_CONTACT",
                           "phase": failure_phase, "contacts": obstacle})
            stage = "FAILED"
        if stage.endswith("_REPOSITION"):
            internal = str(executor.phase)
            box_now = q2.state(plant)[1]
            if internal in ("RELEASE", "REPOSITION", "PRE_ATTACH"):
                drift = float(np.linalg.norm(box_now.center_world_xy_m-route_box_origin))
                if drift > 0.015:
                    safety_failure = f"FAIL_BOX_DRIFT_DURING_{internal}:{drift:.6f}"
                    failure_phase = stage
                    stage = "FAILED"
            elif internal == "ENGAGE" and engagement_origin is not None:
                tangent = rotate(box_now.yaw_rad) @ np.asarray(mc.SOURCE_FACE_TANGENTS[executor.target_face], dtype=np.float64)
                delta = box_now.center_world_xy_m-engagement_origin
                progress = float(np.dot(delta,tangent))
                cross = float(np.dot(delta,np.asarray((-tangent[1],tangent[0]))))
                if progress > 0.10 or abs(cross) > 0.04:
                    safety_failure = "FAIL_BOX_DRIFT_DURING_ENGAGE"
                    failure_phase = stage
                    stage = "FAILED"
        if stage.endswith("_REPOSITION") and executor.phase == "REPOSITION" and max((*wrist.values(), *palm.values()), default=0.0) > 1.0:
            safety_failure = "FAIL_WRIST_CONTACT_DURING_BASE_ROUTE"
            failure_phase = stage
            stage = "FAILED"
        if stage.endswith("_REPOSITION") and executor.phase == "PRE_ATTACH" and max((*wrist.values(), *palm.values()), default=0.0) > 1.0:
            safety_failure = "FAIL_WRIST_CONTACT_DURING_PRE_ATTACH"
            failure_phase = stage
            stage = "FAILED"
        health = plant.health()
        if not health["finite"] or health["fall"] or health["dq_max_radps"] > 45.0:
            safety_failure = "FAIL_NONFINITE_FALL_OR_DQ"
            failure_phase = stage
            stage = "FAILED"
        row, _, _, _ = q2.row(plant, adapter, command, target, stage, physics_steps)
        saturated = int(row.get("torque_saturated_count", 0))
        if saturated:
            torque_saturation_samples += 1
            if "UNEXPLAINED_ACTUATOR_SATURATION" not in task_failures:
                task_failures.append("UNEXPLAINED_ACTUATOR_SATURATION")
        box_for_row = q2.state(plant)[1]
        if stage in ("REAR_4P2_PUSH", "REAR_4P2_STOP", "RIGHT_0P7_PUSH", "RIGHT_0P7_STOP", "REAR_3P8_PUSH", "REAR_3P8_STOP"):
            frame_progress = float(np.dot(box_for_row.center_world_xy_m-push_origin,push_tangent))
            frame_cross = float(np.dot(box_for_row.center_world_xy_m-push_origin,
                                       np.asarray((-push_tangent[1],push_tangent[0]))))
            # Include every physical sample and stopping drift, not just
            # 10 Hz endpoints, in the declared task/path gate.
            push_max_cross = max(push_max_cross, abs(frame_cross))
            push_max_yaw = max(push_max_yaw, abs(wrap(box_for_row.yaw_rad-box_yaw)))
        else:
            global_tangent = rotate(box_yaw) @ np.asarray((1.0,0.0))
            frame_progress = float(np.dot(box_for_row.center_world_xy_m-rear0,global_tangent))
            frame_cross = float(np.dot(box_for_row.center_world_xy_m-rear0,
                                       np.asarray((-global_tangent[1],global_tangent[0]))))
        latest_event = events[-1] if events else {}
        event_age_s = max(0.0, float(plant.data.time) - float(latest_event.get("time_s", plant.data.time)))
        row.update({"event":latest_event.get("event", "") if event_age_s <= 0.75 else "",
                    "c4_actor_called": bool(c4_calls > c4_calls_before_tick),
                    "upper_actual_max_abs_error_rad": float(np.max(np.abs(plant.q()[15:]-golden))),
                    "event_time_s":float(latest_event.get("time_s", plant.data.time)),
                    "event_age_s":event_age_s,
                    "box_progress_m":frame_progress,"cross_track_m":frame_cross,
                    "box_yaw_error_rad":wrap(box_for_row.yaw_rad-box_yaw),
                    "left_wrist_N": wrist["left_wrist_yaw_link"], "right_wrist_N": wrist["right_wrist_yaw_link"],
                    "left_palm_N": palm["left"], "right_palm_N": palm["right"],
                    "forbidden_box_body_contact_N": float(sum(forbidden.values())),
                    "left_foot_N": feet[FEET[0]], "right_foot_N": feet[FEET[1]],
                    "left_foot_slip_mps": slip[FEET[0]], "right_foot_slip_mps": slip[FEET[1]],
                    "stage": stage, "box_x_m": float(plant.data.qpos[plant.box_qadr]),
                    "box_y_m": float(plant.data.qpos[plant.box_qadr+1]),
                    "box_yaw_rad": float(q2.orig.quat_yaw(plant.data.qpos[plant.box_qadr+3:plant.box_qadr+7]))})
        trace.append(row)
        frames.append(plant.data.qpos.copy())
        frame_times.append(float(plant.data.time))
        if detail["contacts"] or ground["foot_contacts"]:
            contacts_log.append({"time_s": float(plant.data.time), "stage": stage,
                                 "contacts": jsonable(detail["contacts"]),
                                 "ground_contacts": jsonable(ground["foot_contacts"])})
        if stage == "FAILED":
            break
    else:
        safety_failure = safety_failure or "MAX_SECONDS_REACHED"
        stage = "FAILED"

    final_robot, final_box = q2.state(plant)
    for record in push_segments:
        segment = record["segment"]
        samples = [item for item in trace if item.get("stage") in (segment+"_PUSH", segment+"_STOP")]
        bilateral = sum(float(item.get("left_wrist_N", 0.0)) + float(item.get("left_palm_N", 0.0)) > 1.0 and
                        float(item.get("right_wrist_N", 0.0)) + float(item.get("right_palm_N", 0.0)) > 1.0
                        for item in samples)
        record["left_contact_samples_200hz"] = sum(float(item.get("left_wrist_N",0.0))+float(item.get("left_palm_N",0.0)) > 1.0 for item in samples)
        record["right_contact_samples_200hz"] = sum(float(item.get("right_wrist_N",0.0))+float(item.get("right_palm_N",0.0)) > 1.0 for item in samples)
        record["bilateral_contact_samples_200hz"] = int(bilateral)
        record["bilateral_contact_duration_s_diagnostic"] = float(bilateral * DT)
        record["left_contact_impulse_Ns"] = float(sum(float(item.get("left_wrist_N",0.0))+float(item.get("left_palm_N",0.0)) for item in samples) * DT)
        record["right_contact_impulse_Ns"] = float(sum(float(item.get("right_wrist_N",0.0))+float(item.get("right_palm_N",0.0)) for item in samples) * DT)
    status = "PASS_TASK_DIAGNOSTIC_UNQUALIFIED_SAFETY" if stage == "DONE" and not task_failures else (
        "FAIL_TASK_GATE" if stage == "DONE" or (task_failures and "PATH_OR_ENDPOINT_GATE" in str(safety_failure))
        else "FAIL_PHYSICS_OR_RUNNER")
    failure_text = str(safety_failure or "")
    failure_class = ("FORBIDDEN_BODY_CONTACT" if "FAIL_FORBIDDEN_BOX_CONTACT" in failure_text else
                     "STATIC_OBSTACLE_CONTACT" if "FAIL_STATIC_OBSTACLE_CONTACT" in failure_text else
                     "ROUTE_FAILURE" if "ROUTE" in failure_text or "WAYPOINT" in failure_text else
                     "REATTACH_FAILURE" if "REATTACH" in failure_text or "ENGAGE" in failure_text else
                     "REPOSITION_FAILURE" if failure_phase and "REPOSITION" in failure_phase else
                     "STOP_FAILURE" if "STOP" in failure_text or "SETTLE" in failure_text else
                     "PUSH_TRACKING_FAILURE" if task_failures else
                     "PHYSICS_OR_CONTACT_FAILURE" if failure_text else "NONE")
    np.savez_compressed(out / "frames.npz", time_s=np.asarray(frame_times), qpos=np.asarray(frames))
    save_csv(out / "trace_200hz.csv", trace)
    save_csv(out / "commands_10hz.csv", commands)
    save_csv(out / "c4_trace_10hz.csv", c4_rows)
    with (out / "contacts_200hz.jsonl").open("w") as stream:
        for item in contacts_log:
            stream.write(json.dumps(item, allow_nan=False) + "\n")
    (out / "events.json").write_text(json.dumps(jsonable(events), indent=2, allow_nan=False) + "\n")
    summary = {
        "schema": "C4_ADAPT_V3_CONTINUOUS_FIG3_PHYSICS.v1", "status": status, "phase": stage,
        "task_failures": task_failures, "safety_failure": safety_failure,
        "failure_class": failure_class, "failure_phase_at_detection": failure_phase,
        "seed": int(args.seed),
        "seed_semantics": "IDENTIFIER_ONLY; DETERMINISTIC_ADAPTER_HAS_NO_SEED_RANDOMIZATION",
        "initial_root_perturbation_world_dx_dy_dyaw": perturbation.tolist(),
        "runner_source_sha256": source_sha,
        "resolved_arguments": jsonable(vars(args)),
        "initialization": "FIG3_FORMAL_PLAN_INITIAL_REAR_STANCE; ONE_PLANT_RESET; NO_MIDRUN_RESET",
        "root_height_source": "HISTORICAL_STATIC_CONTRACT_ONLY; XY_AND_YAW_FROM_FORMAL_PLAN",
        "formal_plan_sha256": sha(PLAN_PATH),
        "initial_box_pose_xy_yaw": [float(box_center[0]), float(box_center[1]), box_yaw],
        "initial_robot_pose_xy_yaw": [float(root_pose[0]), float(root_pose[1]), initial_root_yaw],
        "initial_robot_stance_target_xy_yaw": [float(initial_stance["x"]), float(initial_stance["y"]), float(initial_stance["yaw"])],
        "initial_precontact_clearance_m_along_rear_normal": INITIAL_PRECONTACT_CLEARANCE_M,
        "engine": {"name":"MuJoCo CPU", "version":mj.__version__, "dt_s":DT, "physics_hz":200, "adapt_hz":50, "c4_hz":10},
        "physics": {"box_dimensions_m":dims.tolist(), "mass_kg":float(model.body_mass[box_id]),
                    "floor_pair_friction":model.pair_friction[pair_id].tolist(), "ground_friction_fixed":True,
                    "authored_obstacles":3, "external_wrench":False},
        "weights": {"v3_selected_best_sha256":V3_SHA, "v3_export_sha256":actor.meta["export_sha256"],
                    "frozen_c4_sha256":sha(q2.C4), "adapt_u8500_sha256":ADAPT_SHA,
                    "golden_14d_sha256":GOLDEN_SHA, "upper_hold_config_sha256":sha(PROJECT/"campaign/matched_2m/ADAPT_UPPER_HOLD_CONFIG.json")},
        "references": references, "reference_transitions": reference_ledger,
        "push_segments": push_segments, "q1_q2_routes":route_clearances, "q1_q2_route_records":route_records,
        "q1_q2_waypoint_events":route_waypoint_events,
        "q1_q2_release_stage_events": release_stage_events,
        "q2_join_route_guard_events": join_route_guard_events,
        "preattach_guard": {
            "enabled": True,
            "policy": "ROTATE_ONLY with 0.30 rad/s turn-start; bounded yaw hold; brake-latch at 0.45 m and wait below 0.04 m/s; Q2 dominant-axis 0.30 m/s final approach",
            "events": preattach_guard_events,
        },
        "final_robot_pose_xy_yaw":[*final_robot.world_xy_m.tolist(),float(final_robot.yaw_rad)],
        "final_box_pose_xy_yaw":[*final_box.center_world_xy_m.tolist(),float(final_box.yaw_rad)],
        "final_pelvis_height_m":float(plant.root_pos()[2]), "simulation_time_s":float(plant.data.time),
        "physics_steps":physics_steps, "adapt_inferences":adapt_calls, "c4_calls":c4_calls,
        "torque_saturation_samples_200hz":torque_saturation_samples,
        "plant_reset_count":1, "adapt_reset_after_initial":False, "c4_history_reset_after_initial":False,
        "c4_history_reset_count":c4.history_reset_count, "no_teleport_or_snapshot_restore":True,
        "no_box_velocity_override":True, "no_real_g1_lowcmd_sent":True,
        "force_safety_qualification":"NOT_ESTABLISHED; contact/actuator limits uncalibrated",
        "slew_contract": "ORIGINAL_PUSH_LIMITER; REPOSITION_DIAGNOSTIC_GUARDS_BYPASS_SLEW; NOT_GLOBAL_RATE_PARITY",
        "path_gate_sampling_hz": 200,
        "video_status":"PENDING" if not args.no_video else "DISABLED",
        "files":{"scene":str(scene), "trace_200hz":str(out/"trace_200hz.csv"),
                  "commands_10hz":str(out/"commands_10hz.csv"), "c4_trace_10hz":str(out/"c4_trace_10hz.csv"),
                  "contacts_200hz":str(out/"contacts_200hz.jsonl"), "frames":str(out/"frames.npz")}}
    q2.write_json(out / "CONTINUOUS_FIG3_RESULT.json", summary)
    contract = {"schema":"C4_ADAPT_V3_CONTINUOUS_FIG3_CONTRACT.v1", "mode":"C4_ADAPT_V3_CONTINUOUS_FIG3",
                "checkpoint_sha256":V3_SHA, "lower_checkpoint_sha256":ADAPT_SHA,
                "c4_sha256":sha(q2.C4), "golden_sha256":GOLDEN_SHA, "seed":int(args.seed),
                "formal_plan_sha256":sha(PLAN_PATH),
                "initial_box_pose_xy_yaw":[float(box_center[0]),float(box_center[1]),box_yaw],
                "initial_robot_pose_xy_yaw":[float(root_pose[0]),float(root_pose[1]),initial_root_yaw],
                "initial_root_perturbation_world_dx_dy_dyaw":perturbation.tolist(),
                "seed_semantics":"IDENTIFIER_ONLY; INITIAL_PERTURBATION_IS_EXPLICIT",
                "runner_source_sha256":source_sha,
                "initial_robot_stance_target_xy_yaw":[float(initial_stance["x"]),float(initial_stance["y"]),float(initial_stance["yaw"])],
                "initial_precontact_clearance_m_along_rear_normal":INITIAL_PRECONTACT_CLEARANCE_M,
                "one_initial_reset":True, "live_pose_reference_reanchor":False,
                "predeclared_segment_references":references,
                "box":{"dimensions_m":dims.tolist(),"mass_kg":2.0,"floor_pair_mu":0.5},
                "status":status}
    (out / "contract.json").write_text(json.dumps(jsonable(contract),indent=2)+"\n")
    if not args.no_video and len(frames) > 1:
        proc = subprocess.run([sys.executable, str(PROJECT/"campaign/c4_adapt/v3/render_continuous_fig3.py"),
                               "--run-dir",str(out)], cwd=PROJECT, text=True,capture_output=True)
        (out/"render.log").write_text(proc.stdout+proc.stderr)
        manifest = out / "videos/REPLAY_RENDER_MANIFEST.json"
        summary["video_status"] = "RENDERED_FFPROBE_VERIFIED" if proc.returncode == 0 and manifest.is_file() else f"RENDER_FAILED:{proc.returncode}"
        summary["render_manifest"] = str(manifest) if manifest.is_file() else None
        if manifest.is_file():
            summary["rendered_views"] = json.loads(manifest.read_text()).get("rendered_views", [])
        q2.write_json(out/"CONTINUOUS_FIG3_RESULT.json",summary)
    print(json.dumps(jsonable(summary),indent=2),flush=True)


if __name__ == "__main__":
    main()
