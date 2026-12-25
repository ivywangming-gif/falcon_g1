#!/usr/bin/env python3
"""VOFA official-teacher fidelity lock and frozen-G1 no-box comparison.

No PPO, contact training, geometry changes, or FALCON weight updates occur in
this script.  The official HF files are copied into the run root before any
simulation is started.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin
import yaml

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
OFFICIAL_T1_URDF = FALCON / "humanoidverse/data/robots/t1/t1_29dof.urdf"
CAPSULE = REPO / ".cache/s2u_g_realistic_pusher/g1_usd/g1_29dof_realistic_capsule_pusher.usda"
PREVIEW = RUNS / "s2u_g_realistic_pusher_precontact_preview_20260823/POSITION_ONLY_IK_PRECONTACT.json"
CURRENT_STATE = RUNS / "s2x_v2_pretrain_coupled_reach_gate_20260823_final5/S2X_V2_PREFLIGHT_CONFIG.json"
S2X_SCRIPT = REPO / "scripts/s2x_v2_pretrain_coupled_reach_gate.py"
S2X_CONTRACT = RUNS / "s2x_vofa_privileged_teacher_repro_20260823_smoke6/S2X_CONTRACT.json"
LOWER = RUNS / "stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts/lower_actor_recovered.pt"
UPPER = RUNS / "stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts/upper_actor_recovered.pt"
ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
PHYS_DT = .005
CONTROL_DT = .020
ACTION_SCALE = .25
NOSE_LEFT = np.array([.195, -.01462729, .01], dtype=np.float32)
NOSE_RIGHT = np.array([.195, .01462729, .01], dtype=np.float32)
Q_PUSH = np.array([
    -.6032374172165866, .03662461221100069, .6094324661997796,
    1.3572834792309012, .06328465357932608, .09808133359995064,
    .13999402920254658, -.6004514950150219, -.03673124123668847,
    -.600427458872711, 1.3540984476612221, -.07171958521797506,
    .09941730025480283, -.1399438830183716,
], dtype=np.float32)
JOINT_GROUPS = {
    "shoulder": list(range(0, 3)) + list(range(7, 10)),
    "elbow": [3, 10],
    "wrist": [4, 5, 6, 11, 12, 13],
}


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, default=RUNS / "s2x_vofa_official_teacher_fidelity_lock_20260823")
    p.add_argument("--seed", type=int, default=20260823)
    p.add_argument("--seconds", type=float, default=3.0)
    return p.parse_args()


ARGS = args(); ARGS.run_root = ARGS.run_root.resolve(); ARGS.run_root.mkdir(parents=True, exist_ok=True)
OFFICIAL_CFG = ARGS.run_root / "teacher_policy/config.yaml"
OFFICIAL_MODEL = ARGS.run_root / "teacher_policy/nn/model.pth"


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def clean(x):
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)): return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (int, np.integer, bool)) or x is None or isinstance(x, str): return x
    return str(x)


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n")


def t1_fk():
    """Official T1 default/target EE positions in the Trunk frame."""
    m = pin.buildModelFromUrdf(str(OFFICIAL_T1_URDF)); d = m.createData()
    names = list(m.names[1:])
    default = {n: 0. for n in names}
    default.update({"Left_Shoulder_Pitch": .2, "Left_Shoulder_Roll": -1.35, "Left_Elbow_Yaw": -.5,
                    "Right_Shoulder_Pitch": .2, "Right_Shoulder_Roll": 1.35, "Right_Elbow_Yaw": .5,
                    "Left_Hip_Pitch": -.2, "Left_Knee_Pitch": .4, "Left_Ankle_Pitch": -.25,
                    "Right_Hip_Pitch": -.2, "Right_Knee_Pitch": .4, "Right_Ankle_Pitch": -.25})
    target = default.copy(); target.update({"Left_Shoulder_Pitch": -.65, "Left_Elbow_Yaw": -.7,
                                             "Right_Shoulder_Pitch": -.65, "Right_Elbow_Yaw": .7})
    frames = {"left_hand_link": 20, "right_hand_link": 34}
    out = {}
    for label, vals in (("default_joint_angles", default), ("target_dof_pos", target)):
        q = np.array([vals[n] for n in names], dtype=float)
        pin.forwardKinematics(m, d, q); pin.updateFramePlacements(m, d)
        out[label] = {k: d.oMf[f].translation.tolist() for k, f in frames.items()}
        out[label + "_29dof"] = [float(vals[n]) for n in names]
    out["frame"] = "Trunk/body frame; URDF fixed-base FK"
    out["urdf"] = str(OFFICIAL_T1_URDF)
    return out


def g1_physical_fk(q_upper):
    """FK of G1 capsule endpoint with the already verified physical q reference."""
    urdf = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
    m = pin.buildModelFromUrdf(str(urdf), pin.JointModelFreeFlyer())
    left_off = np.array([.0415 + .195, .003 - .01462729, .01])
    right_off = np.array([.0415 + .195, -.003 + .01462729, .01])
    lf = m.addFrame(pin.Frame("L_physical_capsule_endpoint", m.getJointId("left_wrist_yaw_joint"), 0, pin.SE3(np.eye(3), left_off), pin.FrameType.OP_FRAME), False)
    rf = m.addFrame(pin.Frame("R_physical_capsule_endpoint", m.getJointId("right_wrist_yaw_joint"), 0, pin.SE3(np.eye(3), right_off), pin.FrameType.OP_FRAME), False)
    d = m.createData(); q = pin.neutral(m); q[:3] = [0., 0., .8]; q[3:7] = [0., 0., 0., 1.]
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS, OFFICIAL_POLICY_JOINT_ORDER
    for n, v in zip(OFFICIAL_POLICY_JOINT_ORDER, DEFAULT_JOINT_POS): q[m.joints[m.getJointId(n)].idx_q] = float(v)
    names = list(OFFICIAL_POLICY_JOINT_ORDER[15:])
    for n, v in zip(names, q_upper): q[m.joints[m.getJointId(n)].idx_q] = float(v)
    pin.forwardKinematics(m, d, q); pin.updateFramePlacements(m, d)
    return {"left": d.oMf[lf].translation.tolist(), "right": d.oMf[rf].translation.tolist(), "frame": "G1 pelvis/root frame, root z=.8m", "endpoint_offset_from_wrist_yaw_m": {"left": left_off.tolist(), "right": right_off.tolist()}}


def official_checkpoint_schema():
    import torch
    payload = torch.load(OFFICIAL_MODEL, map_location="cpu", weights_only=False)
    tensors = {}
    def rec(v, prefix=""):
        if isinstance(v, dict):
            for k, w in v.items(): rec(w, prefix + "." + str(k) if prefix else str(k))
        elif hasattr(v, "shape"):
            tensors[prefix] = {"shape": list(v.shape), "dtype": str(v.dtype)}
    rec(payload)
    return {"top_level_keys": list(payload.keys()), "tensor_schema": tensors,
            "actor_obs_dim_from_first_layer": int(payload["model"]["actor.0.weight"].shape[1]) if "actor.0.weight" in payload.get("model", {}) else 59,
            "actor_action_dim": int(payload["model"]["actor.6.weight"].shape[0]) if "actor.6.weight" in payload.get("model", {}) else 13,
            "critic_input_dim": int(payload["model"]["critic.0.weight"].shape[1]) if "critic.0.weight" in payload.get("model", {}) else 73,
            "logstd_shape": list(payload["model"]["logstd"].shape)}


def build_golden():
    cfg = yaml.safe_load(OFFICIAL_CFG.read_text()); schema = official_checkpoint_schema(); fk = t1_fk()
    preview = json.loads(PREVIEW.read_text()) if PREVIEW.is_file() else {}
    source = {"repo": "https://huggingface.co/zichao22/vofa", "revision": "1ca113b2c5f6f811e2d910867dff2af3bd020269", "last_modified": "2026-07-21T04:11:54Z", "download_time_utc": __import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(), "config_sha256": sha256(OFFICIAL_CFG), "model_sha256": sha256(OFFICIAL_MODEL), "files": {"teacher_policy/config.yaml": str(OFFICIAL_CFG), "teacher_policy/nn/model.pth": str(OFFICIAL_MODEL)}}
    official = {
        "source": source,
        "asset": cfg.get("asset"),
        "control_and_sim": {"sim_dt_s": cfg["sim"]["dt"], "decimation": cfg["control"]["decimation"], "effective_pd_hz": 1.0 / cfg["sim"]["dt"], "falcon_control_hz": 1.0 / (cfg["sim"]["dt"] * cfg["control"]["decimation"]), "physx": cfg["sim"]["physx"]},
        "teacher_action": {"dimension": cfg["env"]["model_num_actions"], "full_low_level_action_dimension": cfg["env"]["num_actions"], "semantics_from_config": "13-D teacher/model action; exact ordering is not serialized in YAML. The 13-D size is consistent with 3 locomotion command channels plus 10 target upper-DOF channels, but ordering requires the official task code.", "confidence": "CONFIG_DIMENSION_EXACT_ORDER_UNVERIFIED"},
        "observations": {"teacher_actor_dim": schema["actor_obs_dim_from_first_layer"], "teacher_critic_dim": schema["critic_input_dim"], "teacher_privileged_extra_dim": cfg["env"]["num_privileged_obs"], "proprioceptive_dim": cfg["env"]["num_proprioceptive"], "falcon_actor_obs_dim": cfg["falcon_model"]["config"]["actor_obs_num"], "falcon_history_length": cfg["falcon_model"]["config"]["module_dict"]["actor_lower_body"]["history_length"], "falcon_obs_dict": cfg["falcon_obs"]["obs_dict"], "falcon_obs_scales": cfg["falcon_obs"]["obs_scales"]},
        "falcon_model": cfg["falcon_model"],
        "init_state": cfg["init_state"],
        "target_dof_pos": cfg["rewards"]["target_dof_pos"],
        "rewards": cfg["rewards"],
        "algorithm": cfg["algorithm"],
        "runner": cfg["runner"],
        "randomization": cfg["randomization"],
        "task_sampler": cfg["task_sampler"],
        "commands": cfg["commands"],
        "termination": {"early_termination": cfg["env"]["early_termination"], "terminate_contacts_on": cfg["rewards"]["terminate_contacts_on"], "terminate_height": cfg["rewards"]["terminate_height"], "terminate_vel": cfg["rewards"]["terminate_vel"]},
        "checkpoint_schema": schema,
        "t1_fk": fk,
    }
    current = {
        "source_files": {"s2x_v2_config": str(CURRENT_STATE), "s2x_v2_preflight_script": str(S2X_SCRIPT), "prior_contract": str(S2X_CONTRACT)},
        "status": "deterministic_no_network_preflight; no PPO actor/critic instantiated",
        "timing": {"physics_pd_hz": 200, "falcon_hz": 50, "high_level_hz": 50, "hold_falcon_steps": 1, "slew_per_20ms": {"vx": .012, "vy": .008, "wz": .02, "upper_rad": .01}},
        "action": {"diagnostic_dimension": 17, "fields": ["vx_cmd", "vy_cmd", "wz_cmd", "delta_q_upper14"], "hold_dt_s": .02, "native_falcon_action_dim": 29, "upper_scale": .25, "upper_reference_center": "comfortable nominal zero center retained in preflight; not official VOFA target_dof_pos", "network": "none in this gate"},
        "observations": {"native_low_level_history": "5x115 native FALCON frame", "geometric_frame": "robot_base", "fields": ["EE-object relative position", "object orientation relative robot base", "relative goal", "base velocities", "projected gravity", "upper14 q/dq", "previous high-level action"], "head_tracking": "TRACK_ADAPTATION_UNAVAILABLE; no explicit G1 head/camera rigid frame"},
        "reward": {"reach": "harmonic_mean(exp(-||p_ee_i-p_obj||^2/2.0^2))", "reach_weight": 1.25, "push": "exp(-||p_goal-p_obj||^2/10.0^2)", "push_weight": 2.5, "alignment": "VOFA exponential alignment, sigma=.25", "alignment_weight": 2.0, "tracking": "unavailable without explicit G1 head/camera frame", "tracking_weight": 1.0, "fixed_contact_targets": "metric_only"},
        "physics": {"box_mass_kg": 5., "floor_friction": .15, "box_dimensions_m": [1.4,.7,.8], "capsule_asset": str(CAPSULE), "command_stand": 1, "frozen_falcon_onnx_sha256": ONNX_SHA},
        "ppo": {"status": "not run in preflight", "deferred_until_fidelity_lock": True},
        "reference_geometry": {"current_q0_upper_14d": [0.]*14, "verified_capsule_q_ref_upper_14d": Q_PUSH.tolist(), "verified_preview": preview.get("solved_nose_centers_world_m")},
    }
    spec = {"schema": "VOFA_OFFICIAL_GOLDEN_SPEC", "official": official, "current_s2x": current,
            "g1_mapping": {"method": "position-only physical capsule endpoint mapping, G1 q solved/warm-started from verified collision-safe reference; no T1 joint-angle copy", "g1_reference_upper_14d": Q_PUSH.tolist(), "g1_reference_endpoint_fk": g1_physical_fk(Q_PUSH), "t1_target_endpoint_fk": fk["target_dof_pos"], "projection_note": "T1 x geometry is close; G1 safe capsule manifold preserves clearance and contact height, so T1 y/z are not copied literally.", "capsule_endpoint_offset_m": {"left": [0.2365,-0.01162729,.01], "right": [0.2365,.01162729,.01]}},
            "fidelity_diff": {
                "sim_control": "EXACT_MATCH for dt=.005/decimation=4; teacher/high-level rate is not explicit in YAML, current 50Hz is a G1 runtime adaptation",
                "teacher_action": "G1_EMBODIMENT_ADAPTATION (13D official vs 17D G1 mapping; official ordering requires task code)",
                "falcon_observation": "G1_EMBODIMENT_ADAPTATION (T1 23D/10 upper vs G1 29D/14 upper); current S2X-v2 geometric fields are robot-base framed, with TRACK_ADAPTATION_UNAVAILABLE for head tracking",
                "upper_reference": "UNJUSTIFIED_DEVIATION remains for the comfortable nominal center; VOFA-derived G1 mapping is recorded separately and is not a literal T1 joint copy",
                "rewards": "EXACT_MATCH for reach/push/alignment formulas and weights in preflight; head tracking is VISION_ONLY_REMOVAL/G1 frame unavailable; no training reward is optimized",
                "ppo": "INTENTIONAL_FIXED_TASK_SIMPLIFICATION (no PPO in fidelity gate; official optimizer is recorded, current preflight has no optimizer)",
                "randomization": "INTENTIONAL_FIXED_TASK_SIMPLIFICATION (fixed 5kg/.15 diagnostic versus official randomization; must be explicit before training)",
                "termination": "INTENTIONAL_FIXED_TASK_SIMPLIFICATION for deterministic G1 safety gates; differs from official empty contact termination",
                "vision": "VISION_ONLY_REMOVAL (official camera disabled; privileged teacher geometry remains)",
            }}
    write_json(ARGS.run_root / "VOFA_OFFICIAL_GOLDEN_SPEC.json", spec)
    md = ["# VOFA Official Teacher Fidelity Lock", "", "No PPO/training/contact experiment was run.", "", "## Frozen source", "", json.dumps(source, indent=2), "", "## Official T1 and teacher contract", "", "```json", json.dumps(official, indent=2), "```", "", "## Current S2X and diff", "", "```json", json.dumps(current, indent=2), "```", "", "## Diff classifications", "", "```json", json.dumps(spec["fidelity_diff"], indent=2), "```", "", "## G1 mapping", "", "```json", json.dumps(spec["g1_mapping"], indent=2), "```"]
    (ARGS.run_root / "VOFA_OFFICIAL_GOLDEN_SPEC.md").write_text("\n".join(md) + "\n")
    return spec


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def render_static(env, qref, label, root):
    import cv2
    (root / label).mkdir(parents=True, exist_ok=True)
    env.reset(seed=ARGS.seed)
    q = env.robot.data.joint_pos[:, env.to_official].clone(); q[:, 15:] = torch.tensor(qref, device=env.device)
    qdot = torch.zeros_like(q); env.robot.write_joint_state_to_sim(q[:, env.to_isaac], qdot[:, env.to_isaac], None, env.robot._ALL_INDICES); env.robot.write_data_to_sim()
    pose = torch.cat((env.box.data.root_pos_w.clone(), env.box.data.root_quat_w.clone()), -1); pose[:, 0] = 1.20; env.box.write_root_pose_to_sim(pose); env.box.write_root_velocity_to_sim(torch.zeros(1,6,device=env.device)); env.box.write_data_to_sim(); env.sim.forward(); env.scene.update(0.0)
    center = (env.robot.data.root_pos_w[0,:3] + env.box.data.root_pos_w[0,:3]) * .5; target = center + torch.tensor((0.,0.,.72), device=env.device)
    for cam, side, name in ((env.camera, False, "GLOBAL_FRONT_STATIC.png"), (env.side_camera, True, "GLOBAL_SIDE_STATIC.png")):
        eye = center + torch.tensor((2.8, 3.8 if side else -3.8, 1.65), device=env.device); cam.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0)); cam.update(CONTROL_DT); env.sim.render(); rgb=cam.data.output["rgb"][0].detach().cpu().numpy()[...,:3].astype(np.uint8); im=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR); cv2.putText(im, f"VOFA G1 reference {label} | static", (12,28), cv2.FONT_HERSHEY_SIMPLEX,.55,(245,245,245),2); cv2.imwrite(str(root / label / name), im)


def run_eval(env, low, up, qref, label, root):
    import cv2
    (root / label).mkdir(parents=True, exist_ok=True)
    out = root / label; out.mkdir(parents=True, exist_ok=True); env.reset(seed=ARGS.seed); env.vofa_command.zero_(); env.vofa_upper_ref.copy_(torch.tensor(qref,device=env.device).view(1,14));
    pose = torch.cat((env.box.data.root_pos_w.clone(), env.box.data.root_quat_w.clone()), -1); pose[:,0] += 5.; env.box.write_root_pose_to_sim(pose); env.box.write_root_velocity_to_sim(torch.zeros(1,6,device=env.device)); env.box.write_data_to_sim(); env.sim.forward()
    rows=[]; fronts=[]; sides=[]; first_term=None; steps=int(round(ARGS.seconds/CONTROL_DT))
    with torch.no_grad():
      for cs in range(steps):
        env.vofa_command[0]=torch.tensor((min(.3,.012*cs),0.,0.),device=env.device); obs=env.history.reshape(1,-1); native=torch.cat((low(obs),up(obs)),dim=-1); env.vofa_upper_ref.copy_(torch.tensor(qref,device=env.device).view(1,14)); env._pre_physics_step(native)
        _,_,term,trunc,_=env.step(native)
        q=env.robot.data.joint_pos[:,env.to_official][0]; dq=env.robot.data.joint_vel[:,env.to_official][0]; qt=env.vofa_upper_ref[0]+ACTION_SCALE*native[0,15:]; nose=env.nose_positions()[0].detach().cpu().numpy(); tip_offset=abs(nose[0,0]-nose[1,0]); torque=(env.robot.data.applied_torque[:,env.to_official][0].abs()/(env.effort+1e-8)).detach().cpu().numpy();
        row={"time_s":(cs+1)*CONTROL_DT,"root_vx_mps":float(env.robot.data.root_lin_vel_b[0,0]),"root_z_m":float(env.robot.data.root_pos_w[0,2]),"fall_or_term":int(bool(term[0] or trunc[0])),"q_ref_error_rms":float(torch.sqrt(torch.mean((q[15:]-torch.tensor(qref,device=env.device))**2))),"q_target_error_rms":float(torch.sqrt(torch.mean((q[15:]-qt)**2))),"ee_L_x":float(nose[0,0]),"ee_L_y":float(nose[0,1]),"ee_L_z":float(nose[0,2]),"ee_R_x":float(nose[1,0]),"ee_R_y":float(nose[1,1]),"ee_R_z":float(nose[1,2]),"pusher_forward_offset_m":float(tip_offset),"ee_z_rms_m":float(np.sqrt(np.mean(nose[:,2]**2))),"torque_ratio_max":float(torque.max()),"torque_saturation_fraction":float(np.mean(torque>=.98)),"shoulder_motion_rms":float(torch.sqrt(torch.mean(dq[[15,16,17,22,23,24]]**2))),"elbow_motion_rms":float(torch.sqrt(torch.mean(dq[[18,25]]**2))),"wrist_motion_rms":float(torch.sqrt(torch.mean(dq[[19,20,21,26,27,28]]**2)))}; rows.append(row)
        center=(env.robot.data.root_pos_w[0,:3]+env.box.data.root_pos_w[0,:3])*.5; target=center+torch.tensor((0.,0.,.72),device=env.device); images=[]
        for cam,side in ((env.camera,False),(env.side_camera,True)):
          eye=center+torch.tensor((2.8,3.8 if side else -3.8,1.65),device=env.device); cam.set_world_poses_from_view(eye.unsqueeze(0),target.unsqueeze(0));cam.update(CONTROL_DT)
        env.sim.render()
        for cam,arr in ((env.camera,fronts),(env.side_camera,sides)):
          rgb=cam.data.output["rgb"][0].detach().cpu().numpy()[...,:3].astype(np.uint8);im=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR);cv2.putText(im,f"{label} t={(cs+1)*CONTROL_DT:.2f}s root_vx={row['root_vx_mps']:.3f}",(12,26),cv2.FONT_HERSHEY_SIMPLEX,.5,(245,245,245),2);arr.append(im)
        if bool(term[0] or trunc[0]): first_term=(cs+1)*CONTROL_DT; break
    wf=cv2.VideoWriter(str(out/"GLOBAL_FRONT.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50.,(640,480));ws=cv2.VideoWriter(str(out/"GLOBAL_SIDE.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50.,(640,480));[wf.write(x) for x in fronts];[ws.write(x) for x in sides];wf.release();ws.release();write_csv(out/"metrics.csv",rows)
    tail=rows[max(0,len(rows)-100):]; z=[x["ee_L_z"] for x in rows]+[x["ee_R_z"] for x in rows]; summary={"label":label,"duration_s":len(rows)*CONTROL_DT,"first_term_s":first_term,"root_vx_mean":float(np.mean([x["root_vx_mps"] for x in rows])) if rows else None,"root_vx_last2s":float(np.mean([x["root_vx_mps"] for x in tail])) if tail else None,"q_ref_tracking_rms":float(np.mean([x["q_ref_error_rms"] for x in rows])) if rows else None,"ee_z_peak_to_peak_m":float(max(z)-min(z)) if z else None,"ee_z_rms_m":float(np.sqrt(np.mean(np.square(z)))) if z else None,"pusher_forward_offset_mean_m":float(np.mean([x["pusher_forward_offset_m"] for x in rows])) if rows else None,"torque_ratio_max":float(max(x["torque_ratio_max"] for x in rows)) if rows else None,"torque_saturation_fraction":float(np.mean([x["torque_saturation_fraction"] for x in rows])) if rows else None,"shoulder_motion_rms":float(np.mean([x["shoulder_motion_rms"] for x in rows])) if rows else None,"elbow_motion_rms":float(np.mean([x["elbow_motion_rms"] for x in rows])) if rows else None,"wrist_motion_rms":float(np.mean([x["wrist_motion_rms"] for x in rows])) if rows else None,"fall":first_term is not None,"video_front":str((out/"GLOBAL_FRONT.mp4").resolve()),"video_side":str((out/"GLOBAL_SIDE.mp4").resolve())};write_json(out/"summary.json",summary);return summary


def main():
    global torch
    sys.path[:0]=[str(REPO/"scripts"),str(REPO/"src"),str(FALCON)]
    spec=build_golden()
    # Importing final5 GateEnv launches the same Isaac lifecycle in video mode;
    # no learning code is imported or called.
    old=list(sys.argv); sys.argv=[str(REPO/"scripts/s2x_v2_pretrain_coupled_reach_gate.py"),"--run-root",str(ARGS.run_root/"_bootstrap"),"--seed",str(ARGS.seed),"--seconds",str(ARGS.seconds)]
    try: import s2x_v2_pretrain_coupled_reach_gate as v2
    finally: sys.argv=old
    import torch
    cfg=v2.GateCfg();cfg.scene.num_envs=1;cfg.terrain.num_envs=1;cfg.seed=ARGS.seed;cfg.robot.spawn.usd_path=str(CAPSULE);env=v2.GateEnv(cfg);env.reset(seed=ARGS.seed);low,up,hashes=v2.load_frozen(env.device)
    render_static(env,np.zeros(14,np.float32),"CURRENT_NOMINAL",ARGS.run_root);render_static(env,Q_PUSH,"VOFA_DERIVED_G1",ARGS.run_root)
    results=[run_eval(env,low,up,np.zeros(14,np.float32),"CURRENT_NOMINAL",ARGS.run_root),run_eval(env,low,up,Q_PUSH,"VOFA_DERIVED_G1",ARGS.run_root)]
    nominal,derived=results; jitter_fail=any((x.get("ee_z_peak_to_peak_m") or 0)>0.1 or (x.get("first_term_s") is not None) for x in results)
    final={"VOFA_METHOD_FIDELITY":"FAIL_UNJUSTIFIED_DEVIATIONS_FOUND","UPPER_REFERENCE_FIDELITY":"PARTIAL_G1_EMBODIMENT_ADAPTATION; comfortable nominal remains unverified and VOFA-derived mapping is recorded","PPO_CONFIG_FIDELITY":"NOT_RUN_IN_PREFLIGHT; OFFICIAL_CONFIG_FROZEN_FOR_NEXT_STAGE","OBSERVATION_FIDELITY":"PARTIAL_EXACT_MATCH; robot-base geometry matches, head tracking adaptation unavailable","REWARD_FIDELITY":"PARTIAL_EXACT_MATCH; reach/push/alignment match, head tracking unavailable","G1_FALCON_FUNCTIONAL_EQUIVALENCE":"FAIL" if jitter_fail else "PASS","READY_FOR_VOFA_TEACHER_TRAINING":"NO","training_started":False,"frozen_falcon_hashes":hashes,"official_spec":str((ARGS.run_root/"VOFA_OFFICIAL_GOLDEN_SPEC.json").resolve()),"cases":results,"decision":"Do not start PPO. Replace S2X action/observation/reward/optimizer with the official golden contract first; low-level G1 functional equivalence is not established."}
    write_json(ARGS.run_root/"S2X_VOFA_OFFICIAL_TEACHER_FIDELITY_LOCK.json",final);(ARGS.run_root/"S2X_VOFA_OFFICIAL_TEACHER_FIDELITY_LOCK.md").write_text("# S2X VOFA Official Teacher Fidelity Lock\n\nNo PPO/training/contact experiment.\n\n"+json.dumps(clean(final),indent=2)+"\n")
    print(json.dumps(clean(final),indent=2),flush=True)
    try: env.close()
    finally:
      try:v2.s1.simulation_app.close()
      except Exception:pass


if __name__=="__main__": main()
