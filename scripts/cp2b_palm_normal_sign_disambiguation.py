#!/usr/bin/env python3
"""Compare current/flipped physical palm-normal hypotheses offline and visually."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
FRAME_RUN = Path("/root/autodl-tmp/robotics/runs/cp2b_physical_palm_frame_calibration_20260807_040343")
FRAME_JSON = FRAME_RUN / "physical_palm_frame.json"
SEMANTIC_RUN = Path("/root/autodl-tmp/robotics/runs/cp2b_full_palm_semantic_pose_control_20260807_045743")
POSITIVE_RESULTS = Path("/root/autodl-tmp/robotics/runs/cp2a12_forward_palm_positive_control_recheck_20260807_004000/cp2a12_positive_control_results.json")
VIDEO_FPS = 40
VIDEO_STEPS = 160
DESIRED_NORMAL_W = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
DESIRED_DISTAL_W = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)


def clean(value):
    if isinstance(value, dict): return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [clean(item) for item in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer, bool)) or value is None or isinstance(value, str): return value
    return str(value)


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_static_modules():
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import cp2b_full_palm_semantic_pose_control as semantic
    import cp2b_physical_palm_frame_calibration as calibration
    import cp2a3_static_feasible_contact_pose_search as cp3
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK
    return semantic, calibration, cp3, G1_29_ArmIK


def hypothesis_patches(palms: dict, flipped: bool) -> dict:
    result = {}
    for side in ("left", "right"):
        frame = np.asarray(palms[side]["frame_from_link"], dtype=np.float64).copy()
        if flipped:
            frame[:, 0] *= -1.0
            frame[:, 1] *= -1.0
        result[side] = {"patch_rotation_from_link": frame, "p_palm_local": palms[side]["p_palm_local"]}
    return result


def run_hypothesis(name: str, flipped: bool, semantic, calibration, cp3, G1_29_ArmIK, palms: dict, pose: dict, target_R_B: np.ndarray):
    config = {"ASSET_FILE": str(URDF), "ASSET_ROOT": str(URDF.parent)}
    full_solver = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config=config)
    patches = hypothesis_patches(palms, flipped)
    seeds, symmetry = semantic.load_seeds(cp3, None, full_solver)
    solver = semantic.SemanticOrientationIK(full_solver, patches, target_R_B, symmetry)
    rows = []
    for seed_name, seed, source in seeds:
        seed_source = {"source": source, "symmetry_signs": symmetry}
        q, solver_meta = solver.solve(np.asarray(seed, dtype=np.float64))
        row = semantic.evaluate_solution(full_solver, q, patches, pose, target_R_B, solver_meta, seed_name, seed_source)
        row["hypothesis"] = name
        row["normal_hypothesis_flipped"] = flipped
        rows.append(row)
    passing = [row for row in rows if row["static_hard_gate_pass"]]
    passing.sort(key=lambda row: (-row["joint_limit_margin"], row["palm_normal_max_error_deg"], row["distal_direction_max_error_deg"], row["mirror_q_error_l2"]))
    selected = passing[0] if passing else min(rows, key=lambda row: (row["palm_normal_max_error_deg"] + row["distal_direction_max_error_deg"], row["mirror_q_error_l2"]))
    return {
        "hypothesis": name,
        "normal_local_sign": {side: ("-" if flipped else "+") + "y" if side == "left" else ("+" if flipped else "-") + "y" for side in ("left", "right")},
        "candidate_surface_semantics": {side: ("DORSAL_FACE" if flipped else "PALMAR_FACE") for side in ("left", "right")},
        "distal_local_frozen": {side: palms[side]["distal_local"] for side in ("left", "right")},
        "rows": rows,
        "selected": selected,
        "pass_count": len(passing),
        "static_pass": bool(passing),
        "q_14d": selected["q_14d"],
    }


def render_frames(payload: dict, frame_json: Path, run_root: Path):
    """Render both fixed q hypotheses using the actual Isaac renderer only."""
    import gc
    import cv2
    from isaaclab.app import AppLauncher

    palms = json.loads(frame_json.read_text())
    app = AppLauncher(headless=True, enable_cameras=True).app
    import omni.usd
    import torch
    from pxr import Gf, UsdGeom
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.sensors import Camera, CameraCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS, ISAACLAB_JOINT_ORDER, OFFICIAL_TO_ISAACLAB, OFFICIAL_POLICY_JOINT_ORDER, JOINT_KD, JOINT_KP
    from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_VELOCITY_LIMIT
    from cp2b_p1_best_candidate_diagnosis import curve, update_curve, patch_plane
    import cp2_full_wrist_posture_canary as cp2
    sim = SimulationContext(SimulationCfg(dt=0.005, render_interval=1, device="cuda:0"))
    ground = sim_utils.GroundPlaneCfg(); ground.func("/World/defaultGroundPlane", ground)
    actuators = {name: ImplicitActuatorCfg(joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[index]), velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[index]), stiffness=float(JOINT_KP[index]), damping=float(JOINT_KD[index])) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    initial = {name: float(DEFAULT_JOINT_POS[index]) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
    usd = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
    robot = Articulation(ArticulationCfg(prim_path="/World/envs/env_0/Robot", spawn=sim_utils.UsdFileCfg(usd_path=str(usd), activate_contact_sensors=True, articulation_props=sim_utils.ArticulationRootPropertiesCfg(articulation_enabled=True, enabled_self_collisions=True, fix_root_link=True)), init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.7984153032302856), joint_pos=initial), actuators=actuators))
    def camera(path):
        return Camera(CameraCfg(prim_path=path, update_period=0.0, height=480, width=640, data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=28.0, focus_distance=3.0, horizontal_aperture=20.955, clipping_range=(0.05, 20.0))))
    cameras = {name: camera(f"/World/CP2B_Sign_{name}_Camera") for name in ("front", "side", "hand_close")}
    sim.reset(); robot.reset(); stage = omni.usd.get_context().get_stage()
    if tuple(robot.joint_names) != ISAACLAB_JOINT_ORDER: raise RuntimeError("ISAACLAB_JOINT_ORDER_MISMATCH")
    body_names = tuple(robot.body_names)
    views = {
        "front": ([2.35, 0.0, 1.12], [0.18, 0.0, 0.76]),
        "side": ([0.25, 2.35, 1.18], [0.20, 0.0, 0.76]),
        "hand_close": ([1.30, 1.05, 0.98], [0.28, 0.0, 0.80]),
    }
    for name, (position, target) in views.items():
        cameras[name].set_world_poses_from_view(torch.tensor([position], device=sim.device), torch.tensor([target], device=sim.device))
    root_pose = robot.data.root_pose_w.clone(); root_pose[0, :3] = torch.tensor([0.0, 0.0, 0.7984153032302856], device=sim.device); root_pose[0, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=sim.device)
    root_vel = torch.zeros((1, 6), device=sim.device)
    for hypothesis in payload["hypotheses"]:
        name = hypothesis["hypothesis"]
        q = np.asarray(hypothesis["q_14d"], dtype=np.float32)
        full = np.asarray(DEFAULT_JOINT_POS, dtype=np.float32).copy(); full[15:] = q
        isaac_q = full[np.asarray(OFFICIAL_TO_ISAACLAB)]
        joints = torch.tensor(isaac_q, device=sim.device, dtype=robot.data.joint_pos.dtype).view(1, 29)
        frame_root = run_root / "frames" / name
        for view in cameras: (frame_root / view).mkdir(parents=True, exist_ok=True)
        candidate_patches = hypothesis_patches(palms, name == "H_FLIPPED")
        for side, color in (("left", (1.0, 0.25, 0.05)), ("right", (0.05, 0.85, 0.35))):
            body_index = body_names.index(f"{side}_rubber_hand")
            body_pos = robot.data.body_pos_w[0].detach().cpu().numpy()[body_index].astype(float)
            body_quat = robot.data.body_quat_w[0].detach().cpu().numpy()[body_index].astype(float)
            R = cp2.quat_to_rotation_wxyz(body_quat)
            center = body_pos + R @ np.asarray(palms[side]["p_palm_local"], dtype=float)
            candidate = np.asarray(candidate_patches[side]["patch_rotation_from_link"], dtype=float)
            n = R @ candidate[:, 0]; d = R @ candidate[:, 2]; lateral = R @ candidate[:, 1]
            curve(stage, f"/World/CP2B_Sign_{name}_{side}_PALM_FACE", patch_plane(center, np.column_stack((n, lateral, d)), 0.067), color, Gf, UsdGeom, 0.010)
            curve(stage, f"/World/CP2B_Sign_{name}_{side}_BACK_FACE", patch_plane(center + n * 0.004, np.column_stack((-n, lateral, d)), 0.067), (0.10, 0.45, 1.0), Gf, UsdGeom, 0.008)
            curve(stage, f"/World/CP2B_Sign_{name}_{side}_NORMAL", np.vstack((center, center + n * 0.16)), (1.0, 0.10, 0.10), Gf, UsdGeom, 0.014)
            curve(stage, f"/World/CP2B_Sign_{name}_{side}_DISTAL", np.vstack((center, center + d * 0.16)), (0.85, 0.10, 0.95), Gf, UsdGeom, 0.012)
        for step in range(VIDEO_STEPS):
            robot.write_root_pose_to_sim(root_pose); robot.write_root_velocity_to_sim(root_vel); robot.write_joint_state_to_sim(joints, torch.zeros_like(joints)); robot.set_joint_position_target(joints); robot.write_data_to_sim(); sim.step(render=True); robot.update(sim.get_physics_dt())
            for side in ("left", "right"):
                body_index = body_names.index(f"{side}_rubber_hand")
                body_pos = robot.data.body_pos_w[0].detach().cpu().numpy()[body_index].astype(float)
                body_quat = robot.data.body_quat_w[0].detach().cpu().numpy()[body_index].astype(float)
                R = cp2.quat_to_rotation_wxyz(body_quat); center = body_pos + R @ np.asarray(palms[side]["p_palm_local"], dtype=float)
                candidate = np.asarray(candidate_patches[side]["patch_rotation_from_link"], dtype=float); n = R @ candidate[:, 0]; d = R @ candidate[:, 2]; lateral = R @ candidate[:, 1]
                update_curve(stage, f"/World/CP2B_Sign_{name}_{side}_PALM_FACE", patch_plane(center, np.column_stack((n, lateral, d)), 0.067), Gf, UsdGeom)
                update_curve(stage, f"/World/CP2B_Sign_{name}_{side}_BACK_FACE", patch_plane(center + n * 0.004, np.column_stack((-n, lateral, d)), 0.067), Gf, UsdGeom)
                update_curve(stage, f"/World/CP2B_Sign_{name}_{side}_NORMAL", np.vstack((center, center + n * 0.16)), Gf, UsdGeom)
                update_curve(stage, f"/World/CP2B_Sign_{name}_{side}_DISTAL", np.vstack((center, center + d * 0.16)), Gf, UsdGeom)
            for view, camera_obj in cameras.items():
                camera_obj.update(sim.get_physics_dt()); image = camera_obj.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8); image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR); cv2.imwrite(str(frame_root / view / f"frame_{step + 1:06d}.png"), image)
    for item in (*cameras.values(), robot): item._clear_callbacks(); item._invalidate_initialize_callback(None)
    sim.stop(); sim.clear_all_callbacks(); sim.clear_instance(); omni.usd.get_context().close_stage(); gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache(); app.close(wait_for_replicator=False, skip_cleanup=False)


def run_static(run_root: Path):
    semantic, calibration, cp3, G1_29_ArmIK = load_static_modules()
    metadata, meshes = calibration.load_meshes()
    palms = {side: calibration.identify_palm(meshes[f"{side}_rubber_hand"]) for side in ("left", "right")}
    settled = json.loads(POSITIVE_RESULTS.read_text()); T_WB = np.asarray(settled["settled_pelvis_T_WB"], dtype=np.float64); pose = {"position_W": T_WB[:3, 3], "rotation_W": T_WB[:3, :3], "T_WB": T_WB}
    target_R_W = np.column_stack((DESIRED_NORMAL_W, np.cross(DESIRED_DISTAL_W, DESIRED_NORMAL_W), DESIRED_DISTAL_W)); target_R_B = pose["rotation_W"].T @ target_R_W
    hypotheses = []
    for name, flipped in (("H_CURRENT", False), ("H_FLIPPED", True)):
        hypotheses.append(run_hypothesis(name, flipped, semantic, calibration, cp3, G1_29_ArmIK, palms, pose, target_R_B))
    payload = {"stage": "CP2B_PALM_NORMAL_SIGN_DISAMBIGUATION", "status": "STATIC_BOTH_HYPOTHESES_COMPLETE", "search_paused": True, "contact_point_search_started": False, "dynamic_contact_started": False, "training_started": False, "physical_box_used": False, "distal_axis_frozen_W": DESIRED_DISTAL_W, "normal_target_W": DESIRED_NORMAL_W, "target_rotation_W": target_R_W, "target_rotation_B": target_R_B, "frame_source": str(FRAME_JSON), "geometry_source": str(FRAME_RUN), "hypotheses": hypotheses, "semantic_face_audit": semantic.semantic_face_audit(meshes, palms), "formal_contract_freeze": "WAITING_USER_VIDEO_CONFIRMATION", "previous_stage_reclassification": "PENDING_USER_VIDEO_CONFIRMATION", "video": None}
    atomic_json(run_root / "cp2b_palm_normal_sign_disambiguation.json", payload)
    with (run_root / "cp2b_palm_normal_sign_disambiguation.csv").open("w", newline="") as stream:
        fields = ["hypothesis", "seed_name", "static_hard_gate_pass", "palm_normal_max_error_deg", "distal_direction_max_error_deg", "joint_limits_pass", "self_collision", "mirror_q_error_l2", "hard_gate_reasons"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for hypothesis in hypotheses:
            for row in hypothesis["rows"]: writer.writerow({field: row.get(field) for field in fields})
    lines = ["# CP2B Palm Normal Sign Disambiguation", "", "No contact-point search, contact, or training was started.", "", "The distal axis is frozen to world `[0,0,-1]`. Both hypotheses use position-free full-wrist IK with joint-limit and self-collision hard gates.", ""]
    for hypothesis in hypotheses:
        lines += [f"## {hypothesis['hypothesis']}", "", f"local normal: `{hypothesis['normal_local_sign']}`; candidate surface: `{hypothesis['candidate_surface_semantics']}`; static pass count: `{hypothesis['pass_count']}/3`", ""]
        for row in hypothesis["rows"]:
            lines.append(f"- `{row['seed_name']}`: pass={row['static_hard_gate_pass']}, palm={row['palm_normal_max_error_deg']:.4f} deg, distal={row['distal_direction_max_error_deg']:.4f} deg, self_collision={row['self_collision']}, mirror_l2={row['mirror_q_error_l2']:.4f}")
    lines += ["", "The mesh area audit identifies H_CURRENT as the larger broad PALMAR_FACE and H_FLIPPED as the opposite DORSAL_FACE. Formal contract freeze and previous-stage reclassification remain pending user video confirmation.", ""]
    (run_root / "cp2b_palm_normal_sign_disambiguation_report.md").write_text("\n".join(lines))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--run-root", type=Path, default=None); parser.add_argument("--render", action="store_true")
    args = parser.parse_args(); stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_root = (args.run_root or (REPO.parent / "runs" / f"cp2b_palm_normal_sign_disambiguation_{stamp}")).resolve(); run_root.mkdir(parents=True, exist_ok=True)
    path = run_root / "cp2b_palm_normal_sign_disambiguation.json"
    payload = run_static(run_root) if not path.exists() else json.loads(path.read_text())
    if args.render:
        render_frames(payload, FRAME_JSON, run_root)
        payload["video"] = {"frames_root": str(run_root / "frames"), "video_root": str(REPO.parent / "videos" / run_root.name), "fixed_q": True, "policy_started": False, "physical_box_used": False}
        atomic_json(path, payload)
    print(f"CP2B_PALM_NORMAL_SIGN_DISAMBIGUATION={payload['status']}\nRUN_ROOT={run_root}\nDYNAMIC_CONTACT_STARTED=NO\nTRAINING_REQUIRED=NOT_ESTABLISHED\nFORMAL_CONTRACT_FREEZE=WAITING_USER_VIDEO_CONFIRMATION", flush=True)
    return 0


if __name__ == "__main__": raise SystemExit(main())
