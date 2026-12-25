#!/usr/bin/env python3
"""S1ZH 3-s C1 dynamic rollout with the frozen S1ZG task palm pads."""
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
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
S1ZG = RUNS / "s1zg_minimal_palm_pusher_contact_20260817_135515"
S1V = RUNS / "push_falcon_s1v_20260815_115011"
DT = .020
for item in (REPO / "src", REPO / "scripts", FALCON):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    return parser.parse_args()


def clean(value):
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)): return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool): return int(value)
    return value if isinstance(value, (str, bool)) or value is None else str(value)


def dump(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def matrix_to_wxyz(matrix: np.ndarray) -> np.ndarray:
    from push_falcon_s1zc_preflight import matrix_to_wxyz as convert
    return np.asarray(convert(np.asarray(matrix, dtype=np.float64)), dtype=np.float64)


def pad_config() -> dict:
    return json.loads((S1ZG / "task_palm_pad_config.json").read_text())


def make_pad_augmenter(config: dict):
    from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload
    _raw, physical, _provenance = physical_palmar_frame_payload()
    center_s1t = np.asarray(config["footprint_center_s1t_frame_m"], dtype=np.float64)
    dimensions = config["dimensions_m"]
    scale = np.asarray((dimensions["thickness_normal"], dimensions["width_lateral"], dimensions["height_distal"]), dtype=np.float64)
    records = {}
    def augment(_executor):
        from pxr import Gf, UsdGeom, UsdPhysics
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        for side in ("left", "right"):
            frame = np.asarray(physical[side]["rotation"], dtype=np.float64)
            offset = np.asarray(physical[side]["offset"], dtype=np.float64)
            center = offset + frame @ center_s1t
            path = f"/World/envs/env_0/Robot/{side}_rubber_hand/TaskPalmPadV0"
            parent = stage.GetPrimAtPath(f"/World/envs/env_0/Robot/{side}_rubber_hand")
            if not parent or not parent.IsValid(): raise RuntimeError(f"S1ZH_PAD_PARENT_MISSING:{side}")
            old = stage.GetPrimAtPath(path)
            if old and old.IsValid(): stage.RemovePrim(path)
            cube = UsdGeom.Cube.Define(stage, path); cube.CreateSizeAttr(1.0)
            xform = UsdGeom.Xformable(cube.GetPrim())
            xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
            w, x, y, z = matrix_to_wxyz(frame)
            xform.AddOrientOp().Set(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))
            xform.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))
            cube.GetDisplayColorPrimvar().Set([Gf.Vec3f(.82, .10, .08)])
            collision = UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            collision.CreateCollisionEnabledAttr().Set(True)
            records[side] = {"path": path, "parent_valid": bool(parent.IsValid()), "collision_enabled": bool(collision.GetCollisionEnabledAttr().Get()), "center_raw_hand_m": center, "rotation_raw_hand": frame, "dimensions_m": scale}
    return augment, records, physical


def set_global_cameras(executor, c1: dict) -> None:
    torch = executor.torch
    root = np.asarray(c1["root_position_world_m"], dtype=np.float64); box = np.asarray(c1["box_center_world_m"], dtype=np.float64)
    target = .5 * (root + box); target[2] = .53
    target_t = torch.tensor([target.tolist()], device=executor.sim.device, dtype=torch.float32)
    main_eye = torch.tensor([[float(target[0] + .15), float(target[1] - 3.4), 1.35]], device=executor.sim.device, dtype=torch.float32)
    side_eye = torch.tensor([[float(target[0] - 2.7), float(target[1] + .10), 1.20]], device=executor.sim.device, dtype=torch.float32)
    executor.main_camera.set_world_poses_from_view(main_eye, target_t)
    executor.side_camera.set_world_poses_from_view(side_eye, target_t)


def rgb_frame(image, cv2) -> np.ndarray:
    value = np.asarray(image)
    if value.ndim != 3 or value.shape[2] < 3: raise RuntimeError(f"S1ZH_CAMERA_FRAME_INVALID:{value.shape}")
    value = np.ascontiguousarray(value[..., :3].astype(np.uint8))
    return cv2.cvtColor(value, cv2.COLOR_RGB2BGR)


def write_images(root: Path, state: dict, cv2) -> None:
    if not cv2.imwrite(str(root / "C1_GLOBAL_FRONT.png"), rgb_frame(state["main_rgb"], cv2)): raise RuntimeError("S1ZH_FRONT_IMAGE_WRITE")
    if not cv2.imwrite(str(root / "C1_GLOBAL_SIDE.png"), rgb_frame(state["side_rgb"], cv2)): raise RuntimeError("S1ZH_SIDE_IMAGE_WRITE")


def contact_classification(executor, state: dict, config: dict, physical: dict) -> dict:
    from stage_b0_rigid_box_contact_push import contact_patch_payload
    from falcon_g1.verified_push_executor import rotation_wxyz
    output = {}
    front = float(config["front_plane_s1t_normal_m"])
    for side, sensor in (("left", executor.left_hand), ("right", executor.right_hand)):
        parsed, _raw = contact_patch_payload(sensor, ("Box",), executor.sim.get_physics_dt())
        points = np.asarray(parsed["Box"]["contact_points_world_m"], dtype=np.float64)
        index = executor._hand_indices[side]
        position = np.asarray(state["body_pos_w"][index], dtype=np.float64)
        rotation = rotation_wxyz(np.asarray(state["body_quat_wxyz"][index], dtype=np.float64))
        raw = (points - position[None, :]) @ rotation if len(points) else np.zeros((0, 3), dtype=np.float64)
        frame = np.asarray(physical[side]["rotation"], dtype=np.float64); offset = np.asarray(physical[side]["offset"], dtype=np.float64)
        local = (raw - offset[None, :]) @ frame if len(raw) else raw
        pad = (local[:, 0] >= front - .007) & (local[:, 0] <= front + .007) & (np.abs(local[:, 1]) <= .042) & (local[:, 2] >= -.041) & (local[:, 2] <= .065)
        output[side] = {"contact_points": int(len(points)), "pad_contact_points": int(np.count_nonzero(pad)), "original_hand_contact_points": int(len(points) - np.count_nonzero(pad)), "normal_force_N": float(parsed["Box"]["normal_force_N"]), "pad_contact": bool(np.count_nonzero(pad) > 0), "original_hand_contact": bool(len(points) - np.count_nonzero(pad) > 0)}
    return output


def box_yaw_deg(state: dict) -> float:
    from falcon_g1.verified_push_executor import rpy_wxyz
    return float(math.degrees(rpy_wxyz(np.asarray(state["box_state_w"][3:7], dtype=np.float64))[2]))


def seed_c1(executor, c1: dict, root_vx_body: float) -> None:
    q = np.asarray(c1["q_ref_29"], dtype=np.float32)
    root = np.asarray(c1["root_position_world_m"], dtype=np.float64)
    rotation = np.asarray(c1["root_rotation_world"], dtype=np.float64)
    quat = matrix_to_wxyz(rotation)
    world_velocity = rotation @ np.asarray((root_vx_body, 0., 0.))
    torch = executor.torch
    q_isaac = torch.tensor(q[executor.OFFICIAL_TO_ISAACLAB], device=executor.sim.device, dtype=executor.robot.data.joint_pos.dtype).unsqueeze(0)
    executor.robot.write_root_pose_to_sim(torch.tensor([[*root, *quat]], device=executor.sim.device, dtype=torch.float32))
    executor.robot.write_root_velocity_to_sim(torch.tensor([[*world_velocity, 0., 0., 0.]], device=executor.sim.device, dtype=torch.float32))
    executor.robot.write_joint_state_to_sim(q_isaac, torch.zeros_like(q_isaac))
    executor.robot.set_joint_position_target(q_isaac)
    box = np.asarray(c1["box_center_world_m"], dtype=np.float64)
    executor.box.write_root_pose_to_sim(torch.tensor([[*box, 1., 0., 0., 0.]], device=executor.sim.device, dtype=torch.float32))
    executor.box.write_root_velocity_to_sim(torch.zeros((1, 6), device=executor.sim.device, dtype=torch.float32))
    executor.robot.write_data_to_sim(); executor.box.write_data_to_sim(); executor.sim.step(render=True); executor._update_all()
    executor._history = executor.ObservationHistory.zeros(); executor._previous_action = np.zeros(29, dtype=np.float32)


def main() -> int:
    args = parse_args(); root = args.run_root.resolve(); static = json.loads((root / "s1zh_static_c1.json").read_text())
    if static.get("status") != "PASS": raise RuntimeError("S1ZH_STATIC_NOT_PASS")
    def mark(stage: str) -> None:
        (root / "s1zh_dynamic_heartbeat.txt").write_text(stage + "\n")
    mark("start")
    import cv2
    from falcon_g1.verified_push_executor import PushReset, VerifiedPushExecutor
    import csv as _csv
    config = pad_config(); augment, pad_records, physical = make_pad_augmenter(config)
    app = VerifiedPushExecutor.launch_app(enable_cameras=True)
    mark("app")
    executor = VerifiedPushExecutor(root, render=True, camera_views=True, usd_path=FROZEN_USD, scene_augmenter=augment)
    rows = []
    writers = []
    try:
        executor.construct(); mark("constructed"); c1 = static["C1"]
        executor.reset(PushReset(upper_q_14d=np.asarray(c1["q_upper_14d"], dtype=np.float32), rear_face_x_m=4.0))
        mark("reset")
        seed_c1(executor, c1, .29682227969169617); mark("seed")
        mark("before_camera_pose")
        set_global_cameras(executor, c1); mark("camera_pose")
        executor.sim.step(render=True); executor._update_all(); mark("camera_render")
        initial = executor.state(); mark("state"); write_images(root, initial, cv2); mark("images")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        front = cv2.VideoWriter(str(root / "C1_DYNAMIC_FRONT.mp4"), fourcc, 25.0, (640, 480))
        side = cv2.VideoWriter(str(root / "C1_DYNAMIC_SIDE.mp4"), fourcc, 25.0, (640, 480)); writers = [front, side]
        if not all(item.isOpened() for item in writers): raise RuntimeError("S1ZH_VIDEO_WRITER_OPEN")
        for index in range(int(round(3.0 / DT))):
            mark(f"loop:{index}")
            state = executor.step((.3, 0., 0.), np.asarray(c1["q_upper_14d"], dtype=np.float32), base_height_command=float(c1["root_position_world_m"][2]), waist_dofs_command=np.asarray(c1["q_lower_15d"][12:15], dtype=np.float32), stand_command=1.0)
            if index == 0: mark("step_return")
            contacts = contact_classification(executor, state, config, physical)
            if index == 0: mark("contact_return")
            front.write(rgb_frame(state["main_rgb"], cv2)); side.write(rgb_frame(state["side_rgb"], cv2))
            mark(f"frame:{index}")
            rows.append({"time_s": float(state["time_s"]), "box_vx_mps": float(state["box_vx_B"]), "box_vy_mps": float(state["box_vy_B"]), "box_wz_radps": float(state["box_wz_B"]), "box_yaw_deg": box_yaw_deg(state), "root_vx_mps": float(state["base_vx_b"]), "fall": bool(state["fall"]), "left_pad_contact": contacts["left"]["pad_contact"], "right_pad_contact": contacts["right"]["pad_contact"], "bilateral_pad_contact": bool(contacts["left"]["pad_contact"] and contacts["right"]["pad_contact"]), "left_pad_contact_points": contacts["left"]["pad_contact_points"], "right_pad_contact_points": contacts["right"]["pad_contact_points"], "left_original_hand_contact": contacts["left"]["original_hand_contact"], "right_original_hand_contact": contacts["right"]["original_hand_contact"], "illegal_contact": bool(state["illegal_contact"]), "illegal_link": str(state["illegal_box_link"]), "illegal_force_N": float(state["illegal_box_contact_force"]), "left_force_N": contacts["left"]["normal_force_N"], "right_force_N": contacts["right"]["normal_force_N"]})
    except BaseException as error:
        import traceback
        (root / "s1zh_dynamic_error.txt").write_text("".join(traceback.format_exception(error)))
        raise
    else:
        for writer in writers: writer.release()
    if not rows: raise RuntimeError("S1ZH_NO_DYNAMIC_ROWS")
    fields = list(rows[0]);
    with (root / "s1zh_dynamic_timeseries.csv").open("w", newline="") as stream:
        writer = _csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    both = np.asarray([row["bilateral_pad_contact"] for row in rows], dtype=np.float64)
    illegal = [row for row in rows if row["illegal_contact"]]
    finite = all(np.isfinite([row["box_vx_mps"], row["box_vy_mps"], row["box_wz_radps"], row["root_vx_mps"], row["box_yaw_deg"]]).all() for row in rows)
    metrics = {"duration_s": float(rows[-1]["time_s"]), "command": [0.3, 0., 0.], "box": {"dimensions_m": [1.4, .7, .8], "mass_kg": 5.0, "ground_friction": .15}, "box_vx_mps": {"mean": float(np.mean([r["box_vx_mps"] for r in rows])), "final": float(rows[-1]["box_vx_mps"])}, "box_vy_mps": {"mean_abs": float(np.mean(np.abs([r["box_vy_mps"] for r in rows]))), "final": float(rows[-1]["box_vy_mps"])}, "box_wz_radps": {"mean_abs": float(np.mean(np.abs([r["box_wz_radps"] for r in rows]))), "final": float(rows[-1]["box_wz_radps"])}, "root_vx_mps": {"mean": float(np.mean([r["root_vx_mps"] for r in rows])), "final": float(rows[-1]["root_vx_mps"])}, "fall": bool(any(row["fall"] for row in rows)), "bilateral_pad_contact_fraction": float(np.mean(both)), "left_pad_contact_fraction": float(np.mean([r["left_pad_contact"] for r in rows])), "right_pad_contact_fraction": float(np.mean([r["right_pad_contact"] for r in rows])), "original_hand_contact_fraction": {"left": float(np.mean([r["left_original_hand_contact"] for r in rows])), "right": float(np.mean([r["right_original_hand_contact"] for r in rows]))}, "illegal_contact": {"any": bool(illegal), "max_force_N": float(max([r["illegal_force_N"] for r in rows], default=0.)), "links": sorted(set(r["illegal_link"] for r in illegal if r["illegal_link"]))}, "box_yaw_drift_deg": float(rows[-1]["box_yaw_deg"] - rows[0]["box_yaw_deg"]), "initialization_finite": bool(finite), "pad_runtime": pad_records}
    metrics["POSTURE_CONTACT_INTERFACE"] = "USABLE" if metrics["initialization_finite"] and not metrics["fall"] and not metrics["illegal_contact"]["any"] and metrics["bilateral_pad_contact_fraction"] > .0 else "FAIL"
    dump(root / "s1zh_dynamic_metrics.json", metrics)
    print("S1ZH_DYNAMIC_STATUS=" + metrics["POSTURE_CONTACT_INTERFACE"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
