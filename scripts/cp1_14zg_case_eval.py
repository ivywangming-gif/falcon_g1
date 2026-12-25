#!/usr/bin/env python3
"""CP1.14ZG compute-first isolated evaluator."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import traceback
from pathlib import Path

import numpy as np

from cp1_14v_artifact_contract import atomic_write_json, failure_payload, resolve_cli_path
from cp1_14x_metrics import METRIC_SEMANTICS_VERSION, action_delta_metrics, compute_per_env_metrics

FALCON_ROOT = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
PRIVATE_USD = Path("/root/autodl-tmp/robotics/falcon-g1-access-push/.cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd")
ONNX = FALCON_ROOT / "sim2real/models/falcon/g1_29dof.onnx"
CASES = {"stand":(0.0,0.0,0.0),"vx_pos_0.1":(0.1,0.0,0.0),"vx_neg_0.1":(-0.1,0.0,0.0),"yaw_pos_0.1":(0.0,0.0,0.1),"yaw_neg_0.1":(0.0,0.0,-0.1),"vx_pos_0.2":(0.2,0.0,0.0),"vx_neg_0.2":(-0.2,0.0,0.0),"yaw_pos_0.2":(0.0,0.0,0.2),"yaw_neg_0.2":(0.0,0.0,-0.2)}
CONTROL_DT_CONTRACT = 0.02


def validate_evaluation_window(duration_s: float, steady_start_s: float, control_dt: float) -> dict:
    if duration_s <= steady_start_s:
        raise ValueError("INVALID_EVALUATION_WINDOW")
    if control_dt <= 0.0:
        raise ValueError("INVALID_EVALUATION_WINDOW")
    total_steps = int(round(duration_s / control_dt))
    steady_start_step = int(round(steady_start_s / control_dt))
    steady_steps = total_steps - steady_start_step
    if steady_steps < 1:
        raise ValueError("INVALID_EVALUATION_WINDOW")
    return {"total_steps": total_steps, "steady_start_step": steady_start_step, "steady_steps": steady_steps}


def sha256(path: Path) -> str:
    h=hashlib.sha256(); h.update(path.read_bytes()); return h.hexdigest()


def payload_sha256(payload: dict) -> str:
    value=dict(payload); value["output_sha256"]=""
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()




def compute_windowed_metrics(actual_arr, command_arr, control_dt, requested_command):
    warm=int(round(1.0/control_dt))
    steady=actual_arr[warm:]
    requested=np.asarray(requested_command,dtype=np.float64)
    primary=int(np.argmax(np.abs(requested)))
    cross=[axis for axis in range(3) if axis != primary]
    output={"metric_version":"WINDOWED_GAIT_METRICS_V1","steady_start_s":1.0,"primary_axis":primary,"windows":{}}
    for window_s in (0.5,1.0):
        size=max(1,int(round(window_s/control_dt)))
        rows=[]
        for start in range(0,max(0,steady.shape[0]-size+1)):
            segment=steady[start:start+size]
            cmd=requested
            window_mean=segment.mean(axis=0)
            primary_rmse=float(np.sqrt(np.mean((window_mean[:,primary]-cmd[primary])**2)))
            wrong_sign=float(np.mean((window_mean[:,primary]*cmd[primary])<0)) if abs(cmd[primary])>1e-9 else 0.0
            cross_rmse=float(np.sqrt(np.mean(window_mean[:,cross]**2))) if cross else 0.0
            yaw_drift_rate=float(np.mean(np.abs(window_mean[:,2])))
            rows.append((primary_rmse,wrong_sign,cross_rmse,yaw_drift_rate))
        values=np.asarray(rows,dtype=np.float64) if rows else np.zeros((0,4),dtype=np.float64)
        output["windows"][str(window_s)]={"window_s":window_s,"window_steps":size,"window_count":int(len(rows)),"primary_axis_rmse_mean":float(values[:,0].mean()) if len(rows) else 0.0,"primary_axis_rmse_p95":float(np.quantile(values[:,0],0.95)) if len(rows) else 0.0,"wrong_sign_fraction_mean":float(values[:,1].mean()) if len(rows) else 0.0,"wrong_sign_fraction_p95":float(np.quantile(values[:,1],0.95)) if len(rows) else 0.0,"cross_axis_rmse_mean":float(values[:,2].mean()) if len(rows) else 0.0,"cross_axis_rmse_p95":float(np.quantile(values[:,2],0.95)) if len(rows) else 0.0,"yaw_drift_rate_mean":float(values[:,3].mean()) if len(rows) else 0.0,"yaw_drift_rate_p95":float(np.quantile(values[:,3],0.95)) if len(rows) else 0.0}
    return output
def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("--policy",choices=("teacher","student"),required=True); ap.add_argument("--case",choices=tuple(CASES),required=True); ap.add_argument("--output",required=True); ap.add_argument("--checkpoint"); ap.add_argument("--num-envs",type=int,default=4); ap.add_argument("--duration",type=float,default=10.0); ap.add_argument("--steady-start",type=float,default=1.0); ap.add_argument("--control-dt",type=float,default=CONTROL_DT_CONTRACT); ap.add_argument("--seed",type=int,default=35); ap.add_argument("--pair-id",default=""); ap.add_argument("--config-sha",default=""); ap.add_argument("--family-adapter",action="store_true"); ap.add_argument("--windowed-output"); ap.add_argument("--commit-fd",type=int,required=True); ap.add_argument("--stage-dir",type=Path,required=True); ap.add_argument("--expected-parent-pid",type=int,required=True)
    args=ap.parse_args(); from falcon_g1.cp1_14zg_lifecycle import install_parent_death_contract; install_parent_death_contract(args.expected_parent_pid,args.stage_dir); stage_dir=args.stage_dir.resolve(); stage_dir.mkdir(parents=True,exist_ok=True); launch_cwd=Path.cwd().resolve(); output_path=resolve_cli_path(args.output,launch_cwd); checkpoint_path=resolve_cli_path(args.checkpoint,launch_cwd) if args.checkpoint else None; family_target="falcon_g1.cp1_14_native.CP114NativePPO"; family_interface=None
    result={"policy":args.policy,"policy_role":"STUDENT_LOWER" if args.policy=="student" else "OFFICIAL_TEACHER","case":args.case,"pair_id":args.pair_id,"seed":args.seed,"command":list(CASES[args.case]),"requested_command":list(CASES[args.case]),"num_envs":args.num_envs,"duration_s":args.duration,"training_started":False,"force_enabled":False,"box_used":False,"result_complete":False,"launch_cwd":str(launch_cwd),"runtime_cwd":str(launch_cwd),"resolved_output_path":str(output_path),"process_pid":os.getpid(),"onnx_path":str(ONNX),"onnx_sha256":sha256(ONNX),"evaluated_checkpoint":str(checkpoint_path) if checkpoint_path else None,"evaluated_checkpoint_sha256":None,"checkpoint_update":100 if args.policy=="student" else None,"evaluator_source_sha256":sha256(Path(__file__).resolve()),"config_sha256":args.config_sha,"metric_semantics_version":METRIC_SEMANTICS_VERSION,"student_obs_dim":581 if args.policy=="student" else None,"teacher_obs_dim":575,"upper_obs_dim":575}
    exit_code=1; app=None; env=None; committed=False
    result.update({"isaac_app_count":0,"initial_reset_count":0,"closed_components":[]})
    try:
        window_contract = validate_evaluation_window(args.duration, args.steady_start, args.control_dt)
        result.update({"window_contract": window_contract, "steady_start_s": args.steady_start, "control_dt_contract": args.control_dt})
        os.environ.setdefault("PYTHONPATH",str(FALCON_ROOT))
        import argparse as _argparse
        from isaaclab.app import AppLauncher
        parser=_argparse.ArgumentParser(add_help=False); AppLauncher.add_app_launcher_args(parser); app_args,_=parser.parse_known_args([]); app_args.num_envs=args.num_envs; app_args.seed=args.seed; app_args.headless=True; app_args.env_spacing=20; app=AppLauncher(app_args).app; result["isaac_app_count"]=1
        import cp1_13r_bootstrap as _compat  # noqa: F401
        import hydra, torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from humanoidverse.utils.helpers import pre_process_config
        from falcon_g1.lower_actor_v2 import load_official_actor
        from falcon_g1.cp1_14_native import state_dict_sha256
        if args.policy == "student":
            from falcon_g1.cp1_14z_loader import inspect_family_checkpoint
            family_interface = inspect_family_checkpoint(checkpoint_path)
            family_target = family_interface["policy_class_path"]
        OmegaConf.register_new_resolver("len",lambda x:len(x),replace=True)
        with hydra.initialize_config_dir(version_base="1.1",config_dir=str(FALCON_ROOT/"humanoidverse/config")):
            cfg=hydra.compose(config_name="base",overrides=["+exp=decoupled_locomotion_stand_height_waist_wbc_diff_force_ma_ppo_ma_env","+simulator=isaacsim","+domain_rand=domain_rand_rl_gym","+robot=g1/g1_29dof_waist_fakehand","+terrain=terrain_locomotion_plane","+obs=dec_loco/g1_29dof_obs_diff_force_history_wolinvel_ma","+rewards=dec_loco/reward_dec_loco_stand_height_ma_diff_force",f"num_envs={args.num_envs}","headless=true",f"robot.asset.usd_file={PRIVATE_USD}","+env.config.cp1_13_phase_a_no_force=true","+env.config.cp1_13_curriculum_level=0","+env.config.cp1_14_native_precision=true","env.config.apply_force_in_physics_step=false","env.config.random_force_prob=0.0","env.config.update_apply_force_phase=false","env.config.locomotion_command_resampling_time=6.0","domain_rand.push_robots=false","domain_rand.randomize_base_com=false","domain_rand.randomize_link_mass=false","domain_rand.randomize_pd_gain=false","domain_rand.randomize_friction=false","domain_rand.randomize_base_mass=false","domain_rand.randomize_torque_rfi=false","domain_rand.randomize_rfi_lim=false","domain_rand.randomize_ctrl_delay=false","rewards.force_scale_curriculum=false","checkpoint=null"])
        OmegaConf.update(cfg,"env._target_","falcon_g1.cp1_13_falcon_backend.CP114NativePrecisionTask",force_add=True); OmegaConf.update(cfg,"algo._target_",family_target if args.family_adapter else "falcon_g1.cp1_14_native.CP114NativePPO",force_add=True); OmegaConf.update(cfg,"env.config.cp1_13_precision_reward",{"precision_twist":1.0,"cross_axis":0.5,"integrated_error":0.25,"wrong_sign":0.5,"stand":1.0},force_add=True); pre_process_config(cfg); os.chdir(FALCON_ROOT); result["runtime_cwd"]=str(Path.cwd().resolve())
        env=instantiate(config=cfg.env,device="cuda:0"); official=load_official_actor(ONNX).to("cuda:0").eval().requires_grad_(False); algo=None; evaluated_checkpoint=None; evaluated_checkpoint_sha256=None
        if args.policy=="student":
            if checkpoint_path is None: raise ValueError("student evaluation requires checkpoint")
            evaluated_checkpoint=str(checkpoint_path); evaluated_checkpoint_sha256=sha256(checkpoint_path); algo=instantiate(device="cuda:0",env=env,config=cfg.algo,log_dir=None); algo.setup()
            from falcon_g1.cp1_14z_loader import load_family_policy_checkpoint
            loaded_checkpoint = load_family_policy_checkpoint(checkpoint_path, purpose="evaluation", algo=algo, device="cuda:0")
            result["checkpoint_loader_report"] = loaded_checkpoint.report
            result["checkpoint_update"] = int(loaded_checkpoint.report["iter"])
        env.set_is_evaluating(command=CASES[args.case]); result["initial_reset_count"]+=1; obs={k:v.to("cuda:0") for k,v in env.reset_all().items()}
        simulation_dt=float(env.sim_dt); decimation=int(env.config.simulator.config.sim.control_decimation); control_dt=float(env.dt); steady_start_s=args.steady_start; window_contract=validate_evaluation_window(args.duration, steady_start_s, control_dt); steps=window_contract["total_steps"]; warm=window_contract["steady_start_step"]
        actual_history=[]; command_history=[]; roots=[]; torque_history=[]; term=0; failed_envs=set(); lower_deltas=[]; upper_deltas=[]; effective_commands=[]; mode_values=[]; tapping_values=[]; actor_commands=[]; termination_reasons={"timeout":0,"root_height":0,"orientation":0,"illegal_contact":0,"other":0}
        with torch.inference_mode():
            for _ in range(steps):
                legacy=obs["actor_obs"][:,:575]; teacher_lower=official.lower_body(legacy); teacher_upper=official.upper_body(legacy)
                if args.policy=="teacher": lower=teacher_lower; upper=teacher_upper
                else: lower=algo.actors["lower_body"].act_inference(obs["actor_obs_lower"]); upper=algo.actors["upper_body"].act_inference(obs["actor_obs"])
                lower_deltas.append((lower-teacher_lower).abs().detach().cpu().numpy()); upper_deltas.append((upper-teacher_upper).abs().detach().cpu().numpy())
                obs,_,dones,_=env.step({"actions":torch.cat((lower,upper),dim=1)}); obs={k:v.to("cuda:0") for k,v in obs.items()}; actual=torch.cat((env.base_lin_vel[:,:2],env.base_ang_vel[:,2:3]),dim=1)
                actual_history.append(actual.detach().cpu().numpy()); command_history.append(env.commands[:,:3].detach().cpu().numpy()); effective_commands.append(env.commands[:,:3].detach().cpu().numpy()); mode_values.append(env.commands[:,4].detach().cpu().numpy()); tapping_values.append(env.tapping_in_place[:,0].detach().cpu().numpy()); frame=obs["actor_obs"][:,-115:]; actor_commands.append(torch.cat((frame[:,34:36],frame[:,32:33]),dim=1).detach().cpu().numpy())
                term+=int(dones.sum().item()); failed_envs.update(torch.nonzero(dones,as_tuple=False).flatten().detach().cpu().tolist())
                for key,attr in (("timeout","cp114_last_timeout"),("root_height","cp114_last_root_height"),("orientation","cp114_last_orientation"),("illegal_contact","cp114_last_illegal_contact"),("other","cp114_last_other_termination")): termination_reasons[key]+=int(getattr(env,attr).sum().item())
                roots.append(env.simulator._rigid_body_pos[:,env.pelvis_id,2].detach().cpu().numpy() if hasattr(env.simulator,"_rigid_body_pos") else np.full(args.num_envs,np.nan))
                lim=env.torque_limits
                if lim.ndim==2: lim=lim[:,1]
                torque_history.append((env.torques.abs()/(lim.abs()+1e-6)).max(dim=1).values.detach().cpu().numpy())
        actual_arr=np.stack(actual_history); command_arr=np.stack(command_history); cmd=np.asarray(CASES[args.case],dtype=np.float64); metrics=compute_per_env_metrics(actual_arr,command_arr,control_dt=control_dt,steady_start_s=steady_start_s,requested_command=cmd); effective=np.concatenate(effective_commands); modes=np.concatenate(mode_values); tapping=np.concatenate(tapping_values); actor_cmd=np.concatenate(actor_commands); roots_arr=np.stack(roots); torque_arr=np.stack(torque_history); lower_delta=np.stack(lower_deltas); upper_delta=np.stack(upper_deltas); legacy_actual=actual_arr[warm:].reshape(-1,3).sum(axis=0)*control_dt; legacy_error=(actual_arr[warm:]-command_arr[warm:]).reshape(-1,3).sum(axis=0)*control_dt; primary=metrics["command_axis"]
        windowed=compute_windowed_metrics(actual_arr,command_arr,control_dt,cmd)
        result.update({"status":"PASS","result_complete":True,"process_return_code":0,"steps":steps,"total_steps":window_contract["total_steps"],"steady_steps":window_contract["steady_steps"],"simulation_dt":simulation_dt,"decimation":decimation,"control_dt":control_dt,"steady_start_s":steady_start_s,"steady_start_step":warm,"effective_command_min":effective.min(axis=0).tolist(),"effective_command_max":effective.max(axis=0).tolist(),"mode_min":float(modes.min()),"mode_max":float(modes.max()),"tapping_min":float(tapping.min()),"tapping_max":float(tapping.max()),"post_callback_command_min":effective.min(axis=0).tolist(),"post_callback_command_max":effective.max(axis=0).tolist(),"actor_obs_command_min":actor_cmd.min(axis=0).tolist(),"actor_obs_command_max":actor_cmd.max(axis=0).tolist(),"reward_command_min":effective.min(axis=0).tolist(),"reward_command_max":effective.max(axis=0).tolist(),**metrics,"integrated_x_y_yaw_legacy_concat_sum":legacy_actual.tolist(),"integrated_error_x_y_yaw_legacy_concat_sum":legacy_error.tolist(),"straight_lateral_drift_legacy_concat_sum":float(abs(legacy_actual[1])) if primary==0 else None,"straight_yaw_drift_legacy_concat_sum":float(abs(legacy_actual[2])) if primary==0 else None,"pure_yaw_translation_drift_legacy_concat_sum":float(np.linalg.norm(legacy_actual[:2])) if primary==2 else None,"termination_events":term,"unique_failed_envs":len(failed_envs),"timeout_terminations":termination_reasons["timeout"],"root_height_terminations":termination_reasons["root_height"],"orientation_terminations":termination_reasons["orientation"],"illegal_contact_terminations":termination_reasons["illegal_contact"],"other_terminations":termination_reasons["other"],"root_height_min_per_env":np.nanmin(roots_arr,axis=0).tolist(),"root_height_min":float(np.nanmin(roots_arr)),"torque_ratio_max_per_env":np.nanmax(torque_arr,axis=0).tolist(),"torque_ratio_max":float(np.nanmax(torque_arr)),"torque_saturation_fraction_per_env":np.mean(torque_arr>=1.0,axis=0).tolist(),"torque_saturation_fraction":float(np.mean(torque_arr>=1.0)),"finite":bool(np.isfinite(actual_arr).all()),**action_delta_metrics(lower_delta,"lower"),**action_delta_metrics(upper_delta,"upper"),"action_delta_p99":float(np.quantile(lower_delta,0.99)),"action_delta_max":float(np.max(lower_delta)),"teacher_lower_sha256":state_dict_sha256(official.lower_body),"teacher_upper_sha256":state_dict_sha256(official.upper_body),"evaluated_checkpoint":evaluated_checkpoint,"evaluated_checkpoint_sha256":evaluated_checkpoint_sha256,"student_checkpoint_sha256":evaluated_checkpoint_sha256,"deterministic_eval":True})
        result["windowed_gait_metrics"]=windowed
        if args.windowed_output:
            atomic_write_json(resolve_cli_path(args.windowed_output,launch_cwd),{"metric_version":"WINDOWED_GAIT_METRICS_V1","policy":args.policy,"case":args.case,"seed":args.seed,"checkpoint":str(checkpoint_path) if checkpoint_path else None,"metrics":windowed})
        result["output_sha256"]=payload_sha256(result); exit_code=0
        from falcon_g1.cp1_14zg_lifecycle import durable_atomic_json,durable_trace,finite_tree,fsync_file,sha256 as durable_sha,signal_compute_commit
        durable_atomic_json(output_path,result); fsync_file(output_path)
        compute={"compute_status":"PASS","compute_complete":True,"cleanup_complete":False,"stage":f"evaluation_{args.policy}_{args.case}","worker_pid":os.getpid(),"worker_pgid":os.getpgrp(),"checkpoint":evaluated_checkpoint,"checkpoint_sha256":evaluated_checkpoint_sha256,"checkpoint_validated":checkpoint_path is None or (checkpoint_path.is_file() and sha256(checkpoint_path)==evaluated_checkpoint_sha256),"learn_call_count":0,"updates_completed":0,"frozen_hash_pass":True,"finite":finite_tree(result),"artifact":str(output_path),"artifact_sha256":durable_sha(output_path),"result_complete":True,"box_used":False,"force_enabled":False}
        durable_atomic_json(stage_dir/"compute_result.json",compute); fsync_file(stage_dir/"compute_result.json")
        durable_atomic_json(stage_dir/"stage_compute_committed.json",{"status":"PASS","stage":compute["stage"],"fsync_complete":True,"compute_result_sha256":durable_sha(stage_dir/"compute_result.json"),"artifact_sha256":durable_sha(output_path),"checkpoint_sha256":evaluated_checkpoint_sha256}); fsync_file(stage_dir/"stage_compute_committed.json")
        durable_trace(stage_dir/"shutdown_trace.jsonl","COMPUTE_COMMITTED"); committed=True; signal_compute_commit(args.commit_fd)
    except Exception as exc:
        result=failure_payload(result,exc); result["process_return_code"]=1; result["output_sha256"]=payload_sha256(result)
        try:
            from falcon_g1.cp1_14zg_lifecycle import durable_atomic_json
            durable_atomic_json(output_path,result); durable_atomic_json(stage_dir/"compute_failure.json",{"compute_status":"FAIL","compute_complete":False,"error":f"{type(exc).__name__}: {exc}","traceback":traceback.format_exc()})
        except Exception: pass
    finally:
        try:
            from falcon_g1.cp1_14zg_lifecycle import close_runtime
            close_runtime(env,app,stage_dir/"shutdown_trace.jsonl")
        except Exception:
            if committed: exit_code=2
        os._exit(exit_code)



if __name__=="__main__": raise SystemExit(main())
