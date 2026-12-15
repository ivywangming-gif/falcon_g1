"""Execute the frozen Straight controller on the matched open-floor scene."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil

import mujoco as mj
import numpy as np

from scene_contract import C4, CONFIG, FALCON, GOLDEN, ROOT, compiled, initial, mc, orig, sha, write_json

DT = .005
DISTANCE = 2.
WRISTS = ("left_wrist_yaw_link", "right_wrist_yaw_link")
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


class FalconAdapter:
    def __init__(self, plant, seed, golden):
        self.plant = plant
        self.initial_q = orig.load_historical_static_contract()["q"].copy()
        self.initial_q[15:] = golden
        self.actor = mc.FalconRuntime(FALCON, golden, plant.config)
        self.effort = plant.pd.effort
        self.contract = {"onnx": str(FALCON), "checkpoint_sha256": sha(FALCON),
                         "config": str(CONFIG), "config_sha256": sha(CONFIG),
                         "kp": plant.pd.kp, "kd": plant.pd.kd,
                         "effort_limits_Nm": self.effort, "feedforward": "none", "obs_dim": 575,
                         "position_min_rad": plant.pd.lower, "position_max_rad": plant.pd.upper}

    def reset(self):
        self.actor.reset_history()

    def infer(self, command):
        _, ang = self.plant.root_body_velocity()
        self.telemetry = self.actor.infer(
            base_ang_vel_b=ang, projected_gravity_b=self.plant.projected_gravity(),
            command=command, joint_position=self.plant.q(), joint_velocity=self.plant.dq())
        return self.telemetry["joint_target"]

    def step(self, target):
        self.plant.set_target_and_step(target, support=False)

    def after_tick(self, target):
        pass


def dump_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def contacts(plant, pre_velocity):
    model, data = plant.model, plant.data
    box = model.geom("push_box_geom").id
    floor = plant.floor_geom_id
    wrist_normal = np.zeros(2)
    wrist_force = np.zeros((2, 3))
    wrist_moment = np.zeros((2, 3))
    feet_force = np.zeros(2)
    slip = np.zeros(2)
    disallowed, allowed_other, robot_force = {}, {}, {}
    entries, floor_mu = [], []
    gravity_force_on_box = np.zeros(3)
    for index, c in enumerate(data.contact):
        gids = (c.geom1, c.geom2)
        if box not in gids and floor not in gids:
            continue
        receiver = box if box in gids else gids[1-gids.index(floor)]
        other = gids[1-gids.index(receiver)]
        gid = other if box in gids else receiver
        bid = model.geom_bodyid[gid]
        body = model.body(bid).name
        wrench = np.zeros(6)
        mj.mj_contactForce(model, data, index, wrench)
        basis = c.frame.reshape(3, 3).T
        sign = 1 if gids[1] == receiver else -1
        force = sign * (basis @ wrench[:3])
        torque = sign * (basis @ wrench[3:])
        normal = float(wrench[0])
        if box in gids:
            if other == floor:
                gravity_force_on_box += force
                floor_mu.append(c.friction.tolist())
            else:
                robot_force[body] = robot_force.get(body, 0.) + normal
                if body in WRISTS:
                    side = WRISTS.index(body)
                    wrist_normal[side] += normal
                    wrist_force[side] += force
                    wrist_moment[side] += -torque + np.cross(c.pos-data.xpos[bid], -force)
                elif any(token in body.lower() for token in plant.allowed_push_body_tokens):
                    allowed_other[body] = allowed_other.get(body, 0.) + normal
                else:
                    disallowed[body] = disallowed.get(body, 0.) + normal
            entries.append({
                "other_body": "floor" if other == floor else body, "other_geom": model.geom(other).name,
                "geom_ids": list(gids), "position_world_m": c.pos.tolist(),
                "distance_m": c.dist, "normal_N": normal,
                "force_on_box_world_N": force.tolist(), "torque_on_box_at_contact_world_Nm": torque.tolist(),
                "friction": c.friction.tolist(), "condim": int(c.dim)})
        elif normal > .05 and body in FEET:
            side = FEET.index(body)
            feet_force[side] += normal
            jac = np.zeros((3, model.nv))
            mj.mj_jac(model, data, jac, None, c.pos, bid)
            slip[side] = max(slip[side], np.linalg.norm((jac @ pre_velocity)[:2]))
    return wrist_normal, wrist_force, wrist_moment, feet_force, slip, disallowed, allowed_other, robot_force, floor_mu, gravity_force_on_box, entries


def run(args):
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    scene = out / "scene.xml"
    shutil.copyfile(args.scene, scene)
    assert sha(C4) == mc.C4_SHA_EXPECTED
    assert sha(FALCON) == mc.FALCON_SHA_EXPECTED
    assert sha(ROOT / "frozen_c4/models/falcon_g1_29dof.onnx") == mc.FALCON_SHA_EXPECTED
    golden = mc.load_q_upper(GOLDEN)
    config = mc.load_yaml(CONFIG)
    plant = mc.Plant(scene, config, include_box=True)
    physical = compiled(plant.model, scene)
    if args.system == "falcon":
        adapter = FalconAdapter(plant, args.seed, golden)
    else:
        from adapt_adapter import AdaptAdapter
        adapter = AdaptAdapter(plant, args.seed, observer_dynamics=args.observer_dynamics)
        adapter.effort = adapter.caps
        infer_native = adapter.policy.infer
        adapt_io = {}

        def capture_native(observation):
            action = infer_native(observation)
            adapt_io["observation"] = observation.reshape(-1).copy()
            adapt_io["action"] = action.copy()
            return action

        adapter.policy.infer = capture_native
    startup = initial(plant, adapter.initial_q, args.seed, face=args.face)
    adapter.reset()
    assert not plant.band.enable
    data, model = plant.data, plant.model
    robot, box = orig.planar_states(plant)
    x0, y0 = box.center_world_xy_m
    yaw0 = box.yaw_rad
    tangent_local = mc.SOURCE_FACE_TANGENTS[args.face]
    along = orig.rot2(yaw0) @ tangent_local
    cross = np.array([-along[1], along[0]])
    goal = box.center_world_xy_m + args.distance*along
    replay = None if not args.replay else list(csv.DictReader(args.replay.open()))
    mode = "COMMAND_REPLAY_DIAGNOSTIC" if replay else "CLOSED_LOOP"
    c4 = None if replay else mc.C4Pipeline(C4, CONFIG, GOLDEN)
    command_gain = np.asarray(args.wbc_command_gain, dtype=np.float32)
    if args.system != "adapt" and not np.array_equal(command_gain, np.ones(3, dtype=np.float32)):
        raise ValueError("the experimental WBC command gain is ADAPT-only")
    if replay and not np.array_equal(command_gain, np.ones(3, dtype=np.float32)):
        raise ValueError("command-gain trials must keep the live frozen C4 feedback loop")
    response_limiter = mc.HighLevelCommandLimiter() if not np.array_equal(
        command_gain, np.ones(3, dtype=np.float32)
    ) else None
    normalizer_source = None
    if c4:
        c4.reset()
        orig.build_c4_reference(c4, args.face, box.center_world_xy_m, yaw0, args.distance, box,
                                current_robot=robot, path_tangent_world=along)
        norm = c4.payload["actor_norm"]
        mean, std = c4.norm_mean.numpy(), c4.norm_std.numpy()
        assert mean.shape == std.shape == (320,) and np.isfinite(mean).all() and np.isfinite(std).all()
        normalizer_source = {"location": "C4-3100 checkpoint actor_norm", "count": c4.count,
                             "mean_f32_sha256": hashlib.sha256(mean.tobytes()).hexdigest(),
                             "std_f32_sha256": hashlib.sha256(std.tobytes()).hexdigest(),
                             "standalone_sidecar_model_count": float(np.load(ROOT/"frozen_c4/config/ppo_observation_normalizer.npz")["count"])}
        assert c4.count == float(norm["count"])
    rows, high_rows, lower_rows = [], [], []
    obs_history, low_obs, low_raw, low_observer = [], [], [], []
    full_qpos, torque_history, joint_q, joint_dq = [], [], [], []
    render_time, render_positions = [0.], [data.qpos.copy()]
    target = np.asarray(adapter.initial_q).copy()
    initial_qpos = data.qpos.copy()
    initial_qvel = data.qvel.copy()
    post = mj.MjData(model)
    act_dofs = [plant.joint_dadr[name] for name in mc.CANONICAL_JOINTS]
    stop_tick = None
    replay_safety_limiter = None
    push_end_reason = "TIMEOUT"
    first_failure = None
    stage = "PUSH"
    init_invalid = not startup["startup_geometry_valid"]
    max_push_ticks = 20 if args.smoke else 120  # Original straight_episode timeout of 12 s.
    tick_limit = len(replay) + 50 if replay else max_push_ticks if args.smoke else max_push_ticks + 50
    with (out / "contacts_200hz.jsonl").open("w") as contact_log:
        for high_tick in range(tick_limit):
            if init_invalid:
                raise RuntimeError(f"invalid initial geometry: {startup}")
            now = float(data.time)
            robot, box = orig.planar_states(plant)
            gait = (high_tick * .1 / orig.GAIT_CYCLE_S) % 1.
            phase = stage
            action = None
            if replay_safety_limiter is not None:
                requested = np.zeros(3, dtype=np.float32)
                command = replay_safety_limiter.apply(requested, push=False).effective
                phase = "SAFE_STOP"
            elif replay:
                if high_tick >= len(replay):
                    break
                source = replay[high_tick]
                np.testing.assert_allclose(now, float(source["time_s"]), atol=1e-8, rtol=0)
                command = np.array([source[f"effective_{axis}"] for axis in ("vx", "vy", "wz")], dtype=np.float32)
                requested, phase, observation = command.copy(), source["stage"], None
                if phase == "SAFE_STOP" and stop_tick is None:
                    stop_tick = high_tick
                    push_end_reason = "SOURCE_REPLAY_STOP"
            else:
                if phase == "PUSH":
                    result = c4.step(robot, box, gait)
                    action, requested, command, observation = (result[key] for key in (
                        "raw_action_3", "requested_command", "effective_command", "observation_320"))
                else:
                    requested = np.zeros(3, dtype=np.float32)
                    command = c4.limiter.apply(requested, push=False).effective
                    observation = orig.direct_c4_history_tick(c4, robot, box, ((high_tick - stop_tick)*.1/orig.GAIT_CYCLE_S)%1.)
                obs_history.append(observation.copy())
                np.testing.assert_array_equal(observation.reshape(10, 32)[:, 17:21], np.zeros((10, 4)))
            native_command = np.asarray(command, dtype=np.float32).copy()
            if response_limiter is not None:
                response_request = native_command * command_gain
                command = response_limiter.apply(response_request, push=phase == "PUSH").effective.copy()
            row_high = {"time_s": now, "stage": phase, "c4_actor_executed": action is not None,
                        "gait_phase_clock": gait if phase == "PUSH" else ((high_tick - (stop_tick or high_tick))*.1/orig.GAIT_CYCLE_S)%1.,
                        "live_robot_x_m": robot.world_xy_m[0], "live_robot_y_m": robot.world_xy_m[1],
                        "live_box_x_m": box.center_world_xy_m[0], "live_box_y_m": box.center_world_xy_m[1]}
            row_high.update({f"actor_{axis}": "" if action is None else action[i] for i, axis in enumerate(("ax", "ay", "aw"))})
            for name, value in (("requested", requested), ("c4_effective", native_command), ("effective", command)):
                row_high.update({f"{name}_{axis}": value[i] for i, axis in enumerate(("vx", "vy", "wz"))})
            high_rows.append(row_high)
            for sub in range(20):
                if sub % 4 == 0:
                    target = np.asarray(adapter.infer(command), dtype=float)
                    np.testing.assert_allclose(target[15:], golden, rtol=0, atol=3e-7)
                    if not np.isfinite(target).all():
                        raise FloatingPointError("invalid lower target")
                    detail = ({**adapter.telemetry, **adapt_io,
                               "observer_residual": adapter.telemetry["momentum_residual_35"]}
                              if args.system == "adapt" else adapter.telemetry)
                    low_obs.append(np.asarray(detail["observation"]).copy())
                    low_raw.append(np.asarray(detail["action"]).copy())
                    low_observer.append(np.asarray(detail.get("observer_residual", np.empty(0))).copy())
                    lower_rows.append({"time_s": float(data.time), "stage": phase,
                                       "cmd_vx_mps": float(command[0]), "cmd_vy_mps": float(command[1]),
                                       "cmd_wz_rad_s": float(command[2]),
                                       **{name: val for name, val in zip(mc.CANONICAL_JOINTS, target)}})
                prior_velocity = data.qvel.copy()
                assert not np.any(data.xfrc_applied) and not np.any(data.qfrc_applied)
                adapter.step(target)
                assert not np.any(data.xfrc_applied) and not np.any(data.qfrc_applied)
                assert np.all(data.ctrl[:6] == 0)
                load, wrench, moment, foot, slip, illegal, other, robot_contact, observed_mu, floor_force, items = contacts(plant, prior_velocity)
                time_s = float(data.time)
                solver_time = time_s - DT
                contact_log.write(json.dumps({"time_s": solver_time, "contacts": items}, allow_nan=False) + "\n")
                # Compute synchronized post-step poses in scratch data, leaving historical
                # observations and contact solve in the active context untouched.
                post.qpos[:] = data.qpos
                post.qvel[:] = data.qvel
                mj.mj_kinematics(model, post)
                mj.mj_comPos(model, post)
                mj.mj_comVel(model, post)
                pose = post.xmat[plant.base_id].reshape(3, 3)
                roll = math.atan2(pose[2, 1], pose[2, 2])
                pitch = math.atan2(-pose[2, 0], math.hypot(pose[2, 1], pose[2, 2]))
                yaw = math.atan2(pose[1, 0], pose[0, 0])
                velocity = post.cvel[plant.base_id]
                linear, angular = pose.T @ velocity[3:], pose.T @ velocity[:3]
                b_rot = post.xmat[plant.box_body_id].reshape(3, 3)
                b_yaw = math.atan2(b_rot[1, 0], b_rot[0, 0])
                b_roll = math.atan2(b_rot[2, 1], b_rot[2, 2])
                b_pitch = math.atan2(-b_rot[2, 0], math.hypot(b_rot[2, 1], b_rot[2, 2]))
                b_xyz = post.xpos[plant.box_body_id]
                b_v = data.qvel[plant.box_dadr:plant.box_dadr+3].copy()
                b_wz = (b_rot @ data.qvel[plant.box_dadr+3:plant.box_dadr+6])[2]
                bx, by = b_xyz[:2] - np.array([x0, y0])
                box_progress = float(np.dot([bx, by], along))
                box_cross = float(np.dot([bx, by], cross))
                q, dq = plant.q(), plant.dq()
                effort_actual = data.qfrc_actuator[act_dofs].copy()
                saturates = np.abs(effort_actual) >= adapter.effort - 1e-6
                finite = bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all())
                fall = not finite or post.xpos[plant.base_id, 2] < .35 or max(abs(roll), abs(pitch)) > 1.25
                row = {"time_s": time_s, "solver_sample_time_s": solver_time, "stage": phase,
                       "cmd_vx_mps": float(command[0]), "cmd_vy_mps": float(command[1]), "cmd_wz_rad_s": float(command[2]),
                       "root_x_m": post.xpos[plant.base_id, 0], "root_y_m": post.xpos[plant.base_id, 1],
                       "pelvis_z_m": post.xpos[plant.base_id, 2], "root_yaw_rad": yaw,
                       "root_roll_rad": roll, "root_pitch_rad": pitch,
                       "root_vx_body_mps": linear[0], "root_vy_body_mps": linear[1],
                       "root_wz_body_rad_s": angular[2], "root_wz_rad_s": angular[2],
                       "root_wz_world_rad_s": velocity[2], "root_speed_mps": float(np.linalg.norm(linear[:2])),
                       "box_x_m": b_xyz[0], "box_y_m": b_xyz[1], "box_z_m": b_xyz[2],
                       "box_vx_mps": b_v[0], "box_vy_mps": b_v[1], "box_wz_rad_s": float(b_wz),
                       "box_wz_world_rad_s": float(b_wz), "box_yaw_rad": b_yaw, "box_roll_rad": b_roll, "box_pitch_rad": b_pitch,
                       "box_dx_m": box_progress, "box_cross_track_m": box_cross, "box_lateral_error_m": box_cross,
                       "box_yaw_error_deg": math.degrees(orig.wrap(b_yaw-yaw0)),
                       "box_v_along_mps": b_v[:2] @ along, "box_v_cross_mps": b_v[:2] @ cross,
                       "fall": bool(fall), "finite": finite,
                       "max_robot_box_body_N": max(robot_contact.values(), default=0.),
                       "forbidden_box_force_N": sum(illegal.values()),
                       "forbidden_body_force_N": sum(illegal.values()),
                       "allowed_box_body_force_N": float(np.sum(load)+sum(other.values())),
                       "forbidden_box_contact": "|".join(sorted(name for name, value in illegal.items() if value > 0)),
                       "non_wrist_legal_contact_N": sum(other.values()),
                       "box_floor_fx_N": floor_force[0], "box_floor_fy_N": floor_force[1], "box_floor_fz_N": floor_force[2],
                       "box_floor_mu_t1": observed_mu[0][0] if observed_mu else "", "box_floor_mu_t2": observed_mu[0][1] if observed_mu else "",
                       "dq_max_radps": float(np.max(np.abs(dq))),
                       "torque_saturation_fraction": float(np.mean(saturates)),
                       "joint_position_limit_count": int(np.sum((q < joint_lower-1e-6) | (q > joint_upper+1e-6))),
                       "golden_upper_error_max_rad": float(np.max(np.abs(q[15:]-golden))),
                       "golden_upper_error_rms_rad": float(np.sqrt(np.mean((q[15:]-golden)**2))),
                       "hidden_wrench_max_N": float(np.max(np.abs(data.xfrc_applied)))}
                for i, side in enumerate(("left", "right")):
                    row.update({f"{side}_wrist_N": load[i], f"{side}_foot_support_N": foot[i],
                                f"{side}_foot_slip_mps": slip[i] if foot[i] > .05 else "",
                                **{f"{side}_wrist_force_on_box_{axis}_N": value for axis, value in zip("xyz", wrench[i])},
                                **{f"{side}_wrist_torque_origin_{axis}_Nm": value for axis, value in zip("xyz", moment[i])}})
                rows.append(row)
                full_qpos.append(data.qpos.copy())
                joint_q.append(q)
                joint_dq.append(dq)
                torque_history.append(effort_actual)
                if len(rows) % 8 == 0:
                    render_time.append(time_s)
                    render_positions.append(data.qpos.copy())
                if sub % 4 == 3:
                    adapter.after_tick(target)
                immediate = ("UNSAFE_PHYSICAL_STATE" if (fall or row["dq_max_radps"] > 45)
                             else "FORBIDDEN_BODY_CONTACT" if row["forbidden_box_force_N"] > orig.CONTACT_THRESHOLD_N else None)
                if immediate and first_failure is None:
                    first_failure = {"reason": immediate, "time_s": time_s, "stage": phase}
                if not finite:
                    break
            if not rows[-1]["finite"] or rows[-1]["fall"] or rows[-1]["dq_max_radps"] > 45:
                push_end_reason = first_failure["reason"]
                break
            if replay:
                if phase == "PUSH" and first_failure and replay_safety_limiter is None:
                    push_end_reason = first_failure["reason"]
                    stop_tick = high_tick+1
                    replay_safety_limiter = mc.HighLevelCommandLimiter(command)
                if replay_safety_limiter is not None and high_tick+1 >= stop_tick+50:
                    break
            else:
                if phase == "PUSH" and not args.smoke:
                    goal_reached = rows[-1]["box_dx_m"] >= args.distance-1e-3
                    if goal_reached or first_failure or high_tick+1 >= max_push_ticks:
                        push_end_reason = first_failure["reason"] if first_failure else "TARGET_REACHED" if goal_reached else "TIMEOUT"
                        stop_tick = high_tick+1
                        stage = "SAFE_STOP"
                elif phase == "SAFE_STOP" and high_tick+1 >= stop_tick+50:
                    break
    if abs(render_time[-1] - float(data.time)) > 1e-9:
        render_time.append(float(data.time))
        render_positions.append(data.qpos.copy())
    np.savez_compressed(out/"frames.npz", time_s=render_time, qpos=render_positions)
    np.savez_compressed(out/"physics_200hz.npz", qpos=full_qpos, q=joint_q, dq=joint_dq, actuator_effort_Nm=torque_history,
                        time_s=[r["time_s"] for r in rows], golden_upper_rad=golden)
    np.savez_compressed(out/"policy_io.npz", c4_obs_320=np.asarray(obs_history), wbc_obs=np.asarray(low_obs),
                        wbc_action=np.asarray(low_raw), observer_residual=np.asarray(low_observer))
    dump_csv(out/"trace_200hz.csv", rows)
    dump_csv(out/"commands_10hz.csv", high_rows)
    dump_csv(out/"lower_50hz.csv", lower_rows)
    if replay:
        reference = {"replay_source": str(args.replay.resolve()), "replay_source_sha256": sha(args.replay)}
    else:
        reference = c4.source_reference
    wbc_contract = adapter.contract() if args.system == "adapt" else adapter.contract
    control = {"physics_hz": 200, "c4_hz": 10, "wbc_hz": 50, "wbc": wbc_contract,
               "c4_observation_dim": 320, "c4_history_frames": 10, "c4_caller_gait_clock_s": orig.GAIT_CYCLE_S,
               "c4_observer_parity": "SOURCE_320D; ADAPT actual gait phase unavailable" if args.system=="adapt" else "HISTORICAL_MUJOCO_STRAIGHT",
               "c4_observation_parity": "PARTIAL" if args.system=="adapt" else "PASS",
               "normalizer": normalizer_source, "golden_sha256": sha(GOLDEN),
               "source_straight_runner_sha256": sha(orig.__file__), "source_c4_pipeline_sha256": sha(mc.__file__),
               "response_adapter": {"type": "BOUNDED_DIAGONAL_COMMAND_GAIN" if response_limiter else "NONE",
                                    "gain_vx_vy_wz": command_gain.tolist(),
                                    "post_gain_rate_limiter": bool(response_limiter),
                                    "limits_per_0p1s_vx_vy_wz": [0.03, 0.04, 0.08] if response_limiter else None}}
    write_json(out/"trial.json", {"system": args.system, "smoke": args.smoke, "seed": args.seed, "mode": mode,
        "checkpoint": wbc_contract, "checkpoint_sha256": wbc_contract["checkpoint_sha256"],
        "c4_sha256": sha(C4), "initial_box_se2": [x0,y0,yaw0], "target_box_se2": [*goal,yaw0],
        "rear_template_box_frame_se2": [*mc.TEMPLATES["rear"]["xy"], mc.TEMPLATES["rear"]["yaw"]],
        "face_template_box_frame_se2": [*mc.TEMPLATES[args.face]["xy"], mc.TEMPLATES[args.face]["yaw"]],
        "face": args.face, "distance_m": args.distance,
        "wbc_command_gain_vx_vy_wz": command_gain.tolist(),
        "reference": reference, "stop_reason": push_end_reason if not args.smoke else "SMOKE_2S",
        "safe_stop_start_s": None if stop_tick is None else stop_tick*.1,
        "first_failure": first_failure, "physics_steps": len(rows), "actual_final_time_s": rows[-1]["time_s"],
        "startup_geometry": startup, "initial_qpos": initial_qpos, "initial_qvel": initial_qvel,
        "physics": physical, "control": control, "state_overrides_after_start": False,
        "real_g1_low_cmd_sent": False})
    print(args.system, args.seed, mode, args.smoke, push_end_reason, len(rows),
          round(float(rows[-1]["box_dx_m"]), 5), first_failure, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--system", required=True, choices=("falcon", "adapt"))
    ap.add_argument("--face", default="rear", choices=("rear", "right"))
    ap.add_argument("--distance", default=DISTANCE, type=float)
    ap.add_argument("--scene", type=Path, default=ROOT/"results/matched_2m/scene.xml")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seed", default=4046, type=int)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--replay", type=Path)
    ap.add_argument("--observer-dynamics", choices=("native", "plant_matched"), default="native",
                    help="ADAPT observer-only model; native is the unchanged default")
    ap.add_argument("--wbc-command-gain", nargs=3, type=float, default=(1.0, 1.0, 1.0),
                    metavar=("VX", "VY", "WZ"),
                    help="isolated bounded ADAPT command-response gain; does not alter frozen C4 output")
    options = ap.parse_args()
    yaml_config = mc.load_yaml(CONFIG)
    joint_lower = np.asarray(yaml_config["motor_pos_lower_limit_list"])
    joint_upper = np.asarray(yaml_config["motor_pos_upper_limit_list"])
    run(options)
