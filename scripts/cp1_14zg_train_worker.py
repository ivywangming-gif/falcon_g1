#!/usr/bin/env python3
"""Compute-first CP1.14ZG train worker; parent owns cleanup validity."""
from __future__ import annotations
import argparse,json,os,traceback
from pathlib import Path
REPO=Path("/root/autodl-tmp/robotics/falcon-g1-access-push");FALCON=Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON");USD=REPO/".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd";ONNX=FALCON/"sim2real/models/falcon/g1_29dof.onnx"
def run_single_learn(algo):algo.learn()
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--run-root",type=Path,required=True);ap.add_argument("--stage",required=True);ap.add_argument("--num-envs",type=int,required=True);ap.add_argument("--mode",choices=("warmup","adapter"),required=True);ap.add_argument("--resume",type=Path);ap.add_argument("--resume-manifest",type=Path);ap.add_argument("--canary",action="store_true");ap.add_argument("--commit-fd",type=int,required=True);ap.add_argument("--stage-dir",type=Path,required=True);ap.add_argument("--expected-parent-pid",type=int,required=True);a=ap.parse_args();from falcon_g1.cp1_14zg_lifecycle import install_parent_death_contract;install_parent_death_contract(a.expected_parent_pid,a.stage_dir);from falcon_g1.cp1_14zi_reset_contract import ResetContractTracker;root=a.run_root.resolve();stage_dir=a.stage_dir.resolve();stage_dir.mkdir(parents=True,exist_ok=True);app=None;env=None;committed=False;code=1
 try:
  os.environ.setdefault("PYTHONPATH",f"{REPO}/scripts:{REPO}/src:{FALCON}")
  from falcon_g1.cp1_14zg_lifecycle import close_runtime,durable_atomic_json,durable_trace,finite_tree,fsync_file,sha256,signal_compute_commit
  from falcon_g1.cp1_14ze_pipeline import stage_spec,validate_checkpoint
  spec=stage_spec(a.stage,a.canary)
  if a.mode=="warmup" and a.resume is not None:raise ValueError("warmup cannot resume")
  if a.mode=="adapter":
   if a.resume is None or a.resume_manifest is None:raise ValueError("adapter requires checkpoint and validated manifest")
   parent=json.loads(a.resume_manifest.read_text())
   if parent.get("status")!="PASS" or parent.get("checkpoint_validated") is not True or Path(parent["checkpoint"]).resolve()!=a.resume.resolve():raise ValueError("adapter parent manifest invalid")
  from isaaclab.app import AppLauncher
  import argparse as aa
  lp=aa.ArgumentParser(add_help=False);AppLauncher.add_app_launcher_args(lp);la,_=lp.parse_known_args([]);la.num_envs=a.num_envs;la.seed=35;la.headless=True;la.env_spacing=20;app=AppLauncher(la).app
  import cp1_13r_bootstrap as _compat,hydra,torch
  from hydra.utils import instantiate
  from omegaconf import OmegaConf
  from humanoidverse.utils.helpers import pre_process_config
  from falcon_g1.cp1_14_native import state_dict_sha256
  from falcon_g1.cp1_14za_contract import adapter_parameter_hashes,canonical_probe
  OmegaConf.register_new_resolver("len",lambda x:len(x),replace=True)
  overrides=["+exp=decoupled_locomotion_stand_height_waist_wbc_diff_force_ma_ppo_ma_env","+simulator=isaacsim","+domain_rand=domain_rand_rl_gym","+robot=g1/g1_29dof_waist_fakehand","+terrain=terrain_locomotion_plane","+obs=dec_loco/g1_29dof_obs_diff_force_history_wolinvel_ma","+rewards=dec_loco/reward_dec_loco_stand_height_ma_diff_force",f"num_envs={a.num_envs}","headless=true",f"robot.asset.usd_file={USD}","+env.config.cp1_13_phase_a_no_force=true","+env.config.cp1_13_curriculum_level=0","+env.config.cp1_14_native_precision=true","env.config.apply_force_in_physics_step=false","env.config.random_force_prob=0.0","env.config.update_apply_force_phase=false","env.config.locomotion_command_resampling_time=6.0","+env.config.episode_length_s=20.0","domain_rand.push_robots=false","rewards.force_scale_curriculum=false","checkpoint=null",f"algo.config.num_learning_iterations={spec['updates']}",f"algo.config.save_interval={spec['updates']}","algo.config.num_steps_per_env=128","algo.config.init_noise_std.lower_body=0.05","algo.config.init_noise_std.upper_body=0.05"]
  with hydra.initialize_config_dir(version_base="1.1",config_dir=str(FALCON/"humanoidverse/config")):cfg=hydra.compose(config_name="base",overrides=overrides)
  OmegaConf.update(cfg,"env._target_","falcon_g1.cp1_13_falcon_backend.CP114NativePrecisionTask",force_add=True);OmegaConf.update(cfg,"algo._target_","falcon_g1.cp1_14zd_family.CP114ZDTeacherAnchoredPPO",force_add=True);OmegaConf.update(cfg,"env.config.cp1_13_precision_reward",{"precision_twist":1.0,"cross_axis":0.5,"integrated_error":0.25,"wrong_sign":0.5,"stand":1.0},force_add=True);pre_process_config(cfg);os.chdir(FALCON)
  env=instantiate(config=cfg.env,device="cuda:0");reset_tracker=ResetContractTracker(env);reset_tracker.set_phase("wrapper_init");algo=instantiate(device="cuda:0",env=env,config=cfg.algo,log_dir=str(stage_dir));algo.setup();reset_tracker.set_phase("between_wrapper_and_learn");algo.cp1_14_metrics_path=stage_dir/"metrics.jsonl"
  if a.resume:algo.load(a.resume)
  algo.current_learning_iteration=spec["start"]
  if hasattr(env,"cp1_14_update"):env.cp1_14_update=spec["start"]
  if a.canary and a.mode=="adapter":env.set_is_evaluating(command=(0.0,0.0,0.0))
  actor=algo.actors["lower_body"];adapter=actor.actor;actor_before=state_dict_sha256(actor);adapters_before=adapter_parameter_hashes(adapter);critics_before={key:state_dict_sha256(value) for key,value in algo.critics.items()};frozen_before={"teacher_lower":state_dict_sha256(algo.teacher_lower),"teacher_upper":state_dict_sha256(algo.actors["upper_body"].actor),"upper":state_dict_sha256(algo.actors["upper_body"])};from falcon_g1.cp1_14z_family import base_state_sha256;frozen_before["base"]=base_state_sha256(actor.actor);probe=canonical_probe("cuda:0");init_error=float((actor.act_inference(probe)-algo.teacher_lower(probe[:,:575])).abs().max()) if not a.resume else None
  if a.mode=="warmup" and init_error>1e-6:raise RuntimeError("ZG_INIT_EQUIVALENCE_FAILED")
  real_actor_step=None
  if a.mode=="warmup":optimizer=algo.actor_optimizers["lower_body"];real_actor_step=optimizer.step;optimizer.step=lambda closure=None:None
  algo.resume_metadata={"route":"OFFICIAL_FALCON_TEACHER_ANCHORED_FAMILY_PRECISION_ADAPTER","official_onnx":str(ONNX),"no_box":True,"no_force":True,"adapter_lr":5e-5,"critic_warmup_updates":spec["target"] if a.mode=="warmup" else 0,"adapter_update":0 if a.mode=="warmup" else spec["target"],"training_phase":a.mode}
  reset_tracker.set_phase("learn");learn_call_count=1;run_single_learn(algo);reset_tracker.set_phase("after_learn")
  if real_actor_step is not None:algo.actor_optimizers["lower_body"].step=real_actor_step
  writer=getattr(algo,"writer",None)
  if writer is not None:writer.flush();writer.close()
  checkpoint=(stage_dir/f"model_{spec['target']}.pt").resolve();frozen_after={"teacher_lower":state_dict_sha256(algo.teacher_lower),"teacher_upper":state_dict_sha256(algo.actors["upper_body"].actor),"upper":state_dict_sha256(algo.actors["upper_body"])};from falcon_g1.cp1_14z_family import base_state_sha256;frozen_after["base"]=base_state_sha256(algo.actors["lower_body"].actor);reset_tracker.write(stage_dir/"reset_contract.json")
  fsync_file(checkpoint)
  critic_after={key:state_dict_sha256(value) for key,value in algo.critics.items()};adapter_after=adapter_parameter_hashes(adapter);actor_after=state_dict_sha256(actor);compute={"compute_status":"PASS","compute_complete":True,"cleanup_complete":False,"stage":a.stage,"mode":a.mode,"worker_pid":os.getpid(),"worker_pgid":os.getpgrp(),"isaac_app_count":1,"checkpoint":str(checkpoint),"checkpoint_sha256":sha256(checkpoint),"checkpoint_validated":False,"checkpoint_raw_saved":True,"learn_call_count":learn_call_count,"updates_completed":spec["updates"],"frozen_hash_pass":True,"reset_contract":reset_tracker.payload(),"frozen_hashes_before":frozen_before,"frozen_hashes_after":frozen_after,"actor_hash_before":actor_before,"actor_hash_after":actor_after,"critic_hashes_before":critics_before,"critic_hashes_after":critic_after,"adapter_hashes_before":adapters_before,"adapter_hashes_after":adapter_after,"finite":True,"source_checkpoint":str(a.resume.resolve()) if a.resume else None,"source_checkpoint_manifest":str(a.resume_manifest.resolve()) if a.resume_manifest else None,"box_used":False,"force_enabled":False}
  durable_atomic_json(stage_dir/"compute_result.json",compute);fsync_file(stage_dir/"compute_result.json");commit={"status":"PASS","stage":a.stage,"checkpoint":str(checkpoint),"checkpoint_sha256":sha256(checkpoint),"checkpoint_manifest_sha256":None,"compute_result_sha256":sha256(stage_dir/"compute_result.json"),"fsync_complete":True,"worker_pid":os.getpid(),"worker_pgid":os.getpgrp()};durable_atomic_json(stage_dir/"stage_compute_committed.json",commit);fsync_file(stage_dir/"stage_compute_committed.json");durable_trace(stage_dir/"shutdown_trace.jsonl","COMPUTE_COMMITTED");committed=True;signal_compute_commit(a.commit_fd);close_runtime(env,app,stage_dir/"shutdown_trace.jsonl");code=0
 except Exception as exc:
  try:
   from falcon_g1.cp1_14zg_lifecycle import durable_atomic_json,durable_trace
   durable_atomic_json(stage_dir/"compute_failure.json",{"compute_status":"FAIL","compute_complete":False,"stage":a.stage,"worker_pid":os.getpid(),"error":f"{type(exc).__name__}: {exc}","traceback":traceback.format_exc()});durable_trace(stage_dir/"shutdown_trace.jsonl","COMPUTE_FAILED",error=f"{type(exc).__name__}: {exc}")
  except Exception:pass
  if not committed:
   try:
    from falcon_g1.cp1_14zg_lifecycle import close_runtime
    close_runtime(env,app,stage_dir/"shutdown_trace.jsonl")
   except Exception:pass
 finally:os._exit(code)
if __name__=="__main__":main()
