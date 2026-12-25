#!/usr/bin/env python3
"""Deterministic common evaluator for CP1.11 Isaac Lab G1 backbones."""
from __future__ import annotations
import argparse
from collections.abc import Mapping
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from types import MethodType
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RSL_SCRIPTS = REPO / "third_party/IsaacLab/scripts/reinforcement_learning/rsl_rl"
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(RSL_SCRIPTS))
from isaaclab.app import AppLauncher
import cli_args
parser = argparse.ArgumentParser(allow_abbrev=False)
parser.add_argument("--task", default="Isaac-Velocity-Flat-G1-v0")
parser.add_argument("--candidate-mode", choices=("native", "neutral_upper", "push_ready_upper"), required=True)
parser.add_argument("--cases", default="stage_s")
parser.add_argument("--num-envs", type=int, default=4)
parser.add_argument("--duration-s", type=float, default=2.0)
parser.add_argument("--exclude-prefix-s", type=float, default=0.5)
parser.add_argument("--seed", type=int, default=1110)
parser.add_argument("--run-root", type=Path, required=True)
parser.add_argument("--contract-path", type=Path, default=REPO / "reports/cp1_11/joint_action_contract.json")
parser.add_argument("--push-ready-reference", type=Path, default=REPO / "artifacts/cp1_5/precontact_reference.json")
parser.add_argument("--contract-only", action="store_true")
parser.add_argument("--status-path", type=Path)
cli_args.add_rsl_rl_args(parser); AppLauncher.add_app_launcher_args(parser)
ARGS, hydra_args = parser.parse_known_args(); sys.argv = [sys.argv[0]] + hydra_args
if not ARGS.checkpoint: raise ValueError("--checkpoint is required")
ARGS.checkpoint = Path(ARGS.checkpoint)
simulation_app = AppLauncher(ARGS).app

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner
from falcon_g1.cp1_10a_harness import COMMAND_TOLERANCE, FixedVelocityCommandInjector, TerminationMetrics, actor_command_slice, command_triplet_error
from falcon_g1.cp1_11_backbone import STAGE_F_CASES, STAGE_S_CASES, build_joint_contract, canonical_case_seed
from falcon_g1.cp1_policy import UPPER_JOINTS as FALCON_UPPER_JOINTS
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config

EXPECTED_CHECKPOINT_SHA = "fdf0f242bb8f3bcfc1aa9b7ff2761af4c014cf1cdc7e49242c9b92f3581720e7"
EXPECTED_PUSH_SHA = "a35910aef1023e8795c3a3443782f9e2a3dbbc47a3e47b9da3415dc73edab96b"

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""): h.update(block)
    return h.hexdigest()

def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"); tmp.replace(path)

def to_np(value) -> np.ndarray:
    return value.detach().cpu().numpy().copy() if isinstance(value, torch.Tensor) else np.asarray(value)

def obs_policy(obs):
    return obs["policy"] if isinstance(obs, Mapping) else obs["policy"]

def expanded(value, count: int, device) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value[0].detach().clone() if value.ndim == 2 else value.detach().clone()
    return torch.full((count,), float(value), device=device)

def quat_roll_pitch_wxyz(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w, x, y, z = (q[..., i] for i in range(4))
    roll = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = np.arcsin(np.clip(2*(w*y - z*x), -1.0, 1.0))
    return roll, pitch

def stats(values: np.ndarray, absolute: bool = False) -> dict[str, float]:
    x = np.abs(values) if absolute else values
    return {"mean": float(np.mean(x)), "p50": float(np.percentile(x, 50)),
            "p95": float(np.percentile(x, 95)), "p99": float(np.percentile(x, 99)),
            "max": float(np.max(x)), "min": float(np.min(x))}

def state_hash(robot) -> str:
    h = hashlib.sha256()
    for tensor in (robot.data.root_state_w, robot.data.joint_pos, robot.data.joint_vel):
        h.update(to_np(tensor).astype(np.float32).tobytes())
    return h.hexdigest()

class PhysicsTelemetry:
    def __init__(self, bare, foot_ids, illegal_ids):
        self.bare, self.robot = bare, bare.scene["robot"]
        self.contact = bare.scene["contact_forces"]; self.foot_ids, self.illegal_ids = foot_ids, illegal_ids
        self.enabled = False; self.context = {}; self.records = {}; self.physics_index = 0
    def install(self):
        original, recorder = self.bare.scene.update, self
        def update_and_capture(_scene, dt):
            result = original(dt)
            if recorder.enabled: recorder.capture()
            return result
        self.bare.scene.update = MethodType(update_and_capture, self.bare.scene)
    def begin(self): self.records = {}; self.physics_index = 0; self.enabled = True
    def end(self): self.enabled = False; return {k: np.stack(v) for k, v in self.records.items()}
    def set_context(self, **values): self.context = {k: v.detach().clone() for k, v in values.items()}
    def add(self, name, value): self.records.setdefault(name, []).append(to_np(value).copy())
    def capture(self):
        self.add("physics_index", self.physics_index); self.physics_index += 1
        for name, value in self.context.items(): self.add(name, value)
        self.add("command_manager_actual_command", self.bare.command_manager.get_command("base_velocity"))
        self.add("root_lin_vel_b", self.robot.data.root_lin_vel_b); self.add("root_lin_vel_w", self.robot.data.root_lin_vel_w)
        self.add("root_ang_vel_b", self.robot.data.root_ang_vel_b); self.add("root_ang_vel_w", self.robot.data.root_ang_vel_w)
        self.add("root_pos_w", self.robot.data.root_pos_w); self.add("root_quat_w", self.robot.data.root_quat_w)
        self.add("heading_w", self.robot.data.heading_w); self.add("joint_pos", self.robot.data.joint_pos)
        self.add("joint_vel", self.robot.data.joint_vel); self.add("applied_torque", self.robot.data.applied_torque)
        self.add("foot_forces", self.contact.data.net_forces_w[:, self.foot_ids])
        self.add("illegal_forces", self.contact.data.net_forces_w[:, self.illegal_ids])

def summarize_window(data, desired, dt, sl, termination, effort_limits, upper_robot_ids, lower_action_ids, upper_action_ids):
    d = {k: v[sl] for k, v in data.items()}; command = np.asarray(desired, dtype=np.float64)
    vx, vy = d["root_lin_vel_b"][...,0], d["root_lin_vel_b"][...,1]; wz = d["root_ang_vel_b"][...,2]
    actual_components = {"vx": vx, "vy": vy, "wz": wz}; components = {}
    for key, requested in zip(("vx","vy","wz"), command):
        values = actual_components[key]; rmse = float(np.sqrt(np.mean((values-requested)**2)))
        components[key] = {"command": float(requested), "mean": float(values.mean()), "p50": float(np.percentile(values,50)),
            "p95": float(np.percentile(values,95)), "p99": float(np.percentile(values,99)), "rmse": rmse,
            "utilization": None if requested == 0 else float(values.mean()/requested),
            "wrong_sign_fraction": None if requested == 0 else float(np.mean(values*requested <= 0.0))}
    xy_norm = np.linalg.norm(d["root_lin_vel_b"][...,:2], axis=-1)
    if np.linalg.norm(command[:2]) > 0:
        direction = command[:2]/np.linalg.norm(command[:2]); cross_dir = np.array([-direction[1], direction[0]])
        along = np.sum(d["root_lin_vel_b"][...,:2]*direction, axis=-1); cross = np.sum(d["root_lin_vel_b"][...,:2]*cross_dir, axis=-1)
        along_rmse = float(np.sqrt(np.mean((along-np.linalg.norm(command[:2]))**2)))
        along_util = float(along.mean()/np.linalg.norm(command[:2])); cross_rms = float(np.sqrt(np.mean(cross**2)))
        cross_ratio = cross_rms/max(abs(float(along.mean())),1e-9)
    else:
        along_rmse = float(np.sqrt(np.mean((wz-command[2])**2))) if command[2] else float(np.sqrt(np.mean(xy_norm**2)))
        along_util = None if command[2] == 0 else float(wz.mean()/command[2])
        cross_rms = float(np.sqrt(np.mean(xy_norm**2))); cross_ratio = 0.0
    requested = d["requested_command"]; actual = d["command_manager_actual_command"]
    actor = d["actor_observation_command"]; reward = d["reward_command"]
    harness = {"requested_to_command_manager": float(np.max(np.abs(requested-actual))),
               "requested_to_actor_observation": float(np.max(np.abs(requested-actor))),
               "requested_to_reward_command": float(np.max(np.abs(requested-reward)))}
    root_pos, heading = d["root_pos_w"], np.unwrap(d["heading_w"], axis=0)
    elapsed = max((len(root_pos)-1)*dt, dt); displacement = root_pos[-1,:,:2]-root_pos[0,:,:2]
    yaw_change = heading[-1]-heading[0]
    integrated_error = np.abs(displacement-command[:2]*elapsed).sum(axis=-1)+np.abs(yaw_change-command[2]*elapsed)
    roll,pitch = quat_roll_pitch_wxyz(d["root_quat_w"])
    torque_ratio = np.abs(d["applied_torque"])/np.maximum(effort_limits[None,None,:],1e-9)
    foot_contact = np.linalg.norm(d["foot_forces"],axis=-1)>5.0
    illegal = np.linalg.norm(d["illegal_forces"],axis=-1)>10.0
    action = np.abs(d["executed_raw_action"]); lower_delta = np.abs(d["executed_raw_action"][...,lower_action_ids]-d["policy_raw_action"][...,lower_action_ids])
    target_error = np.abs(d["processed_joint_target"]-d["desired_joint_target"])
    robot_upper_pos_error = np.abs(d["joint_pos"][...,upper_robot_ids]-d["desired_joint_target"][...,upper_action_ids])
    upper_torque = torque_ratio[...,upper_robot_ids]
    nonfinite = sum(int(np.size(v)-np.isfinite(v).sum()) for k,v in d.items() if np.issubdtype(v.dtype,np.number))
    out = {"requested_command": list(desired), "actual_body_vx": stats(vx), "actual_body_vy": stats(vy),
        "actual_yaw_rate": stats(wz), "components": components, "along_axis_rmse": along_rmse,
        "along_axis_utilization": along_util, "cross_axis_drift": cross_rms,
        "cross_to_along_rms_ratio": cross_ratio, "yaw_drift": float(np.abs(yaw_change-command[2]*elapsed).mean()),
        "integrated_x": stats(displacement[:,0]), "integrated_y": stats(displacement[:,1]), "integrated_yaw": stats(yaw_change),
        "integrated_command_error": stats(integrated_error), "root_height": {"p01": float(np.percentile(root_pos[...,2],1)), "min": float(root_pos[...,2].min())},
        "root_height_hard_event_count": int(np.sum(root_pos[...,2]<0.5)), "roll_abs": stats(roll,True), "pitch_abs": stats(pitch,True),
        "termination_event_count": int(termination["termination_event_count"]), "unique_failure_count": int(termination["unique_envs_terminated"]),
        "termination_reason_counts": termination["termination_reason_counts"], "illegal_contact_count": int(illegal.sum()),
        "foot_contact": {"left_fraction": float(foot_contact[...,0].mean()), "right_fraction": float(foot_contact[...,1].mean())},
        "action_abs": {"p99": float(np.percentile(action,99)), "max": float(action.max())},
        "torque_ratio": {"p95": float(np.percentile(torque_ratio,95)), "p99": float(np.percentile(torque_ratio,99)), "max": float(torque_ratio.max())},
        "torque_saturation_count": int(np.sum(torque_ratio>=1.0)), "nonfinite_count": nonfinite,
        "command_harness_errors": harness, "command_harness_max_error": max(harness.values()),
        "horizontal_speed": stats(xy_norm), "abs_yaw_rate": stats(wz,True),
        "lower_action_delta_max_abs": float(lower_delta.max()) if lower_delta.size else 0.0,
        "upper_joint_target_error": {"p95": float(np.percentile(target_error[...,upper_action_ids],95)), "max": float(target_error[...,upper_action_ids].max())},
        "upper_joint_position_error": {"p95": float(np.percentile(robot_upper_pos_error,95)), "max": float(robot_upper_pos_error.max())},
        "upper_override_clipping_count": int(d["upper_override_clipped"].sum()),
        "upper_torque_ratio": {"p95": float(np.percentile(upper_torque,95)), "p99": float(np.percentile(upper_torque,99)), "max": float(upper_torque.max())}}
    return out

def parse_cases(value: str):
    if value == "stage_s": return STAGE_S_CASES, "S"
    if value == "stage_f": return STAGE_F_CASES, "F"
    lookup = dict(STAGE_S_CASES + STAGE_F_CASES); names = [x.strip() for x in value.split(",") if x.strip()]
    missing = [x for x in names if x not in lookup]
    if missing: raise ValueError(f"unknown cases: {missing}")
    return tuple((x,lookup[x]) for x in names), "CUSTOM"

@hydra_task_config(ARGS.task, "rsl_rl_cfg_entry_point")
def main(env_cfg, agent_cfg: RslRlBaseRunnerCfg):
    started = time.monotonic(); checkpoint_before = sha256(ARGS.checkpoint)
    if checkpoint_before != EXPECTED_CHECKPOINT_SHA: raise RuntimeError("official Isaac Lab checkpoint SHA mismatch")
    push = json.loads(ARGS.push_ready_reference.read_text()); push_sha = sha256(ARGS.push_ready_reference)
    if push_sha != EXPECTED_PUSH_SHA or push.get("qualification") != "PRECONTACT_REFERENCE_ONLY" or push.get("physical_qualification") != "NOT_PHYSICALLY_QUALIFIED" or push.get("box_spawned") is not False or push.get("virtual_contact_markers_only") is not True:
        raise RuntimeError("push-ready reference provenance/qualification mismatch")
    if ARGS.duration_s <= ARGS.exclude_prefix_s or ARGS.num_envs <= 0: raise ValueError("invalid evaluator duration/env count")
    env_cfg.scene.num_envs=ARGS.num_envs; env_cfg.seed=ARGS.seed; env_cfg.observations.policy.enable_corruption=False
    env_cfg.events.base_external_force_torque=None; env_cfg.events.push_robot=None
    env_cfg.commands.base_velocity.rel_standing_envs=0.0; env_cfg.commands.base_velocity.rel_heading_envs=0.0
    env_cfg.commands.base_velocity.heading_command=False; env_cfg.commands.base_velocity.resampling_time_range=(1e9,1e9)
    env_cfg.commands.base_velocity.debug_vis=False; agent_cfg.seed=ARGS.seed
    gym_env=gym.make(ARGS.task,cfg=env_cfg); env=RslRlVecEnvWrapper(gym_env,clip_actions=agent_cfg.clip_actions)
    runner=OnPolicyRunner(env,agent_cfg.to_dict(),log_dir=None,device=agent_cfg.device); runner.load(str(ARGS.checkpoint),load_optimizer=False)
    policy=runner.get_inference_policy(device=env.unwrapped.device); bare=env.unwrapped; robot=bare.scene["robot"]
    injector=FixedVelocityCommandInjector(bare.command_manager.get_term("base_velocity")); injector.install()
    command_slice=actor_command_slice(bare.observation_manager); action_term=bare.action_manager.get_term("joint_pos")
    action_names=list(action_term._joint_names); robot_names=list(robot.joint_names)
    lower_names=[n for n in action_names if n == "torso_joint" or any(token in n for token in ("_hip_", "_knee_", "_ankle_"))]
    upper_names=[n for n in action_names if n not in lower_names]
    lower_ids=[action_names.index(n) for n in lower_names]; upper_ids=[action_names.index(n) for n in upper_names]
    robot_upper_ids=[robot_names.index(n) for n in upper_names]
    scale=expanded(action_term._scale,len(action_names),bare.device); offset=expanded(action_term._offset,len(action_names),bare.device)
    default={n:float(robot.data.default_joint_pos[0,i]) for i,n in enumerate(robot_names)}
    limits_np=to_np(robot.data.joint_pos_limits[0]); limits={n:[float(limits_np[i,0]),float(limits_np[i,1])] for i,n in enumerate(robot_names)}
    neutral={n:default[n] for n in upper_names}
    source_target=dict(zip(FALCON_UPPER_JOINTS,push["upper_reference_official_order"]))
    aliases={"left_elbow_joint":"left_elbow_pitch_joint","right_elbow_joint":"right_elbow_pitch_joint",
             "left_wrist_roll_joint":"left_elbow_roll_joint","right_wrist_roll_joint":"right_elbow_roll_joint"}
    push_target={}
    mapped_source={}
    for source_name,value in source_target.items():
        target_name=source_name if source_name in upper_names else aliases.get(source_name)
        if target_name in upper_names:
            if target_name in push_target: raise RuntimeError(f"duplicate push-ready target mapping: {target_name}")
            push_target[target_name]=value; mapped_source[source_name]=target_name
    unmapped_source=sorted(set(source_target)-set(mapped_source))
    contract=build_joint_contract(policy_observation_dimension=int(obs_policy(env.get_observations()).shape[-1]),
        policy_action_dimension=len(action_names),robot_joint_names=robot_names,action_joint_names=action_names,
        lower_joint_names=lower_names,upper_joint_names=upper_names,default_joint_positions=default,
        neutral_upper_target=neutral,push_ready_upper_target=push_target,joint_limits=limits,
        action_scale={n:float(scale[i]) for i,n in enumerate(action_names)},action_offset={n:float(offset[i]) for i,n in enumerate(action_names)},
        push_ready_source={"path":str(ARGS.push_ready_reference.resolve()),"sha256":push_sha,"qualification":push["qualification"],"physical_qualification":push["physical_qualification"],"source_to_target_joint_mapping":mapped_source,"unmapped_source_joints":unmapped_source})
    atomic_json(ARGS.contract_path,contract)
    if contract["status"] != "PASS":
        env.close()
        raise RuntimeError(f"joint/action contract failed; see {ARGS.contract_path}")
    if ARGS.contract_only:
        atomic_json(ARGS.run_root/"contract_status.json",{"status":"PASS","TRAINING_STARTED":"NO","PPO_UPDATE_COUNT":0,"NEW_CHECKPOINT_CREATED":"NO","mapping_sha256":contract["mapping_sha256"]})
        env.close(); return
    cases, stage=parse_cases(ARGS.cases); contact=bare.scene["contact_forces"]
    foot_names=("left_ankle_roll_link","right_ankle_roll_link"); foot_ids=[contact.body_names.index(n) for n in foot_names]
    illegal_ids=[i for i,n in enumerate(contact.body_names) if n not in foot_names]
    telemetry=PhysicsTelemetry(bare,foot_ids,illegal_ids); telemetry.install(); effort=to_np(robot.data.joint_effort_limits[0])
    steps=int(round(ARGS.duration_s/bare.step_dt)); exclude_physics=int(round(ARGS.exclude_prefix_s/bare.physics_dt)); rows=[]
    try:
        for index,(name,command) in enumerate(cases):
            seed=canonical_case_seed(ARGS.seed,name)
            if ARGS.status_path: atomic_json(ARGS.status_path,{"status":"RUNNING","stage":f"STAGE_{stage}","candidate":ARGS.candidate_mode,"case":name,"case_index":index,"case_count":len(cases),"updated_unix":time.time()})
            injector.set(command); obs_dict,_=bare.reset(seed=seed); injector.write(); initial_hash=state_hash(robot); obs=obs_dict
            term=TerminationMetrics(ARGS.num_envs,bare.step_dt); telemetry.begin()
            for _ in range(steps):
                injector.write(); actor_obs=obs_policy(obs); actual=bare.command_manager.get_command("base_velocity").clone()
                requested=injector.fixed_command.clone(); actor_command=actor_obs[:,command_slice].clone(); reward_command=actual.clone()
                if command_triplet_error(requested,actual,actor_command,reward_command)>COMMAND_TOLERANCE: raise RuntimeError(f"command harness failed: {name}")
                with torch.inference_mode(): inference_action=policy(obs)
                native=torch.empty(inference_action.shape,device=inference_action.device,dtype=inference_action.dtype); native.copy_(inference_action)
                executed=native.clone(); desired=native*scale+offset; clipped=torch.zeros((ARGS.num_envs,1),device=bare.device)
                if ARGS.candidate_mode != "native":
                    target=neutral if ARGS.candidate_mode=="neutral_upper" else push_target
                    target_t=torch.tensor([target[n] for n in upper_names],device=bare.device,dtype=executed.dtype)
                    override=(target_t-offset[upper_ids])/scale[upper_ids]; clip=float(agent_cfg.clip_actions) if agent_cfg.clip_actions is not None else math.inf
                    clipped[:]=torch.any(torch.abs(override)>clip).float(); executed[:,upper_ids]=override
                    desired[:,upper_ids]=target_t
                processed=executed*scale+offset
                lower_delta=torch.max(torch.abs(executed[:,lower_ids]-native[:,lower_ids]),dim=1,keepdim=True).values
                telemetry.set_context(requested_command=requested,actor_observation_command=actor_command,reward_command=reward_command,
                    policy_raw_action=native,executed_raw_action=executed,processed_joint_target=processed,desired_joint_target=desired,
                    lower_action_delta=lower_delta,upper_override_clipped=clipped)
                obs,_,dones,_=env.step(executed)
                reasons={term_name:to_np(bare.termination_manager.get_term(term_name)) for term_name in bare.termination_manager.active_terms}
                term.update(to_np(dones).astype(bool),reasons)
            data=telemetry.end(); path=ARGS.run_root/"telemetry"/f"{name}_200hz.npz"; path.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(path,**data)
            term_summary=term.summary(ARGS.duration_s); full=summarize_window(data,command,bare.physics_dt,slice(None),term_summary,effort,robot_upper_ids,lower_ids,upper_ids)
            steady=summarize_window(data,command,bare.physics_dt,slice(exclude_physics,None),term_summary,effort,robot_upper_ids,lower_ids,upper_ids)
            rows.append({"case":name,"canonical_seed":seed,"initial_state_hash":initial_hash,"full":full,"steady":steady,"telemetry_path":str(path.resolve()),
                "upper_target_source":"policy_native" if ARGS.candidate_mode=="native" else ("official_asset_default" if ARGS.candidate_mode=="neutral_upper" else str(ARGS.push_ready_reference.resolve()))})
    finally:
        telemetry.enabled=False; env.close()
    checkpoint_after=sha256(ARGS.checkpoint)
    report={"status":"PASS","stage":stage,"candidate_mode":ARGS.candidate_mode,"checkpoint":str(ARGS.checkpoint.resolve()),
        "checkpoint_sha256_before":checkpoint_before,"checkpoint_sha256_after":checkpoint_after,"checkpoint_unchanged":checkpoint_before==checkpoint_after,
        "num_envs":ARGS.num_envs,"duration_s":ARGS.duration_s,"exclude_prefix_s":ARGS.exclude_prefix_s,"physics_hz":200.0,
        "deterministic_policy_mean":"YES","sample_count":0,"TRAINING_STARTED":"NO","PPO_UPDATE_COUNT":0,"NEW_CHECKPOINT_CREATED":"NO",
        "mapping_sha256":contract["mapping_sha256"],"architecture_mapping_leak":"NO" if all(r["steady"]["lower_action_delta_max_abs"]==0 for r in rows) else "YES",
        "case_count":len(rows),"cases":rows,"wall_time_s":time.monotonic()-started,"normal_close":True,
        "AGILE_IMPORTED":"NO","AGILE_ENV_USED":"NO","AGILE_CHECKPOINT_LOADED":"NO","BOX_USED":"NO","CP3_STARTED":"NO"}
    atomic_json(ARGS.run_root/f"{ARGS.candidate_mode}.json",report)

if __name__ == "__main__":
    try: main()
    finally: simulation_app.close()
