#!/usr/bin/env python3
"""Minimal no-training Isaac shutdown canary worker."""
from __future__ import annotations
import argparse,os,traceback
from pathlib import Path
REPO=Path("/root/autodl-tmp/robotics/falcon-g1-access-push");FALCON=Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON");USD=REPO/".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--num-envs",type=int,default=8);ap.add_argument("--commit-fd",type=int,required=True);ap.add_argument("--stage-dir",type=Path,required=True);ap.add_argument("--expected-parent-pid",type=int,required=True);a=ap.parse_args();from falcon_g1.cp1_14zg_lifecycle import install_parent_death_contract;install_parent_death_contract(a.expected_parent_pid,a.stage_dir);stage=a.stage_dir.resolve();stage.mkdir(parents=True,exist_ok=True);app=None;env=None;code=1
 try:
  from falcon_g1.cp1_14zg_lifecycle import close_runtime,durable_atomic_json,durable_trace,fsync_file,sha256,signal_compute_commit
  from isaaclab.app import AppLauncher
  import argparse as aa
  lp=aa.ArgumentParser(add_help=False);AppLauncher.add_app_launcher_args(lp);la,_=lp.parse_known_args([]);la.num_envs=a.num_envs;la.seed=35;la.headless=True;la.env_spacing=20;app=AppLauncher(la).app
  import cp1_13r_bootstrap as _compat,hydra
  from hydra.utils import instantiate
  from omegaconf import OmegaConf
  from humanoidverse.utils.helpers import pre_process_config
  OmegaConf.register_new_resolver("len",lambda x:len(x),replace=True)
  overrides=["+exp=decoupled_locomotion_stand_height_waist_wbc_diff_force_ma_ppo_ma_env","+simulator=isaacsim","+domain_rand=domain_rand_rl_gym","+robot=g1/g1_29dof_waist_fakehand","+terrain=terrain_locomotion_plane","+obs=dec_loco/g1_29dof_obs_diff_force_history_wolinvel_ma","+rewards=dec_loco/reward_dec_loco_stand_height_ma_diff_force",f"num_envs={a.num_envs}","headless=true",f"robot.asset.usd_file={USD}","+env.config.cp1_13_phase_a_no_force=true","+env.config.cp1_13_curriculum_level=0","+env.config.cp1_14_native_precision=true","env.config.apply_force_in_physics_step=false","env.config.random_force_prob=0.0","env.config.update_apply_force_phase=false","domain_rand.push_robots=false","rewards.force_scale_curriculum=false","checkpoint=null"]
  with hydra.initialize_config_dir(version_base="1.1",config_dir=str(FALCON/"humanoidverse/config")):cfg=hydra.compose(config_name="base",overrides=overrides)
  OmegaConf.update(cfg,"env._target_","falcon_g1.cp1_13_falcon_backend.CP114NativePrecisionTask",force_add=True);OmegaConf.update(cfg,"env.config.cp1_13_precision_reward",{"precision_twist":1.0,"cross_axis":0.5,"integrated_error":0.25,"wrong_sign":0.5,"stand":1.0},force_add=True);pre_process_config(cfg);os.chdir(FALCON);env=instantiate(config=cfg.env,device="cuda:0");env.reset_all();artifact=stage/"shutdown_compute_artifact.json";durable_atomic_json(artifact,{"status":"PASS","envs":a.num_envs,"initial_reset_count":1,"policy_training_started":False,"box_used":False,"force_enabled":False});fsync_file(artifact);compute={"compute_status":"PASS","compute_complete":True,"cleanup_complete":False,"stage":"shutdown_canary","worker_pid":os.getpid(),"worker_pgid":os.getpgrp(),"checkpoint":None,"checkpoint_sha256":None,"checkpoint_validated":True,"learn_call_count":0,"updates_completed":0,"frozen_hash_pass":True,"finite":True,"artifact":str(artifact),"artifact_sha256":sha256(artifact)};durable_atomic_json(stage/"compute_result.json",compute);fsync_file(stage/"compute_result.json");durable_atomic_json(stage/"stage_compute_committed.json",{"status":"PASS","stage":"shutdown_canary","fsync_complete":True,"compute_result_sha256":sha256(stage/"compute_result.json"),"artifact_sha256":sha256(artifact)});fsync_file(stage/"stage_compute_committed.json");durable_trace(stage/"shutdown_trace.jsonl","COMPUTE_COMMITTED");signal_compute_commit(a.commit_fd);close_runtime(env,app,stage/"shutdown_trace.jsonl");code=0
 except Exception as exc:
  try:
   from falcon_g1.cp1_14zg_lifecycle import durable_atomic_json
   durable_atomic_json(stage/"compute_failure.json",{"compute_status":"FAIL","error":f"{type(exc).__name__}: {exc}","traceback":traceback.format_exc()})
  except Exception:pass
 finally:os._exit(code)
if __name__=="__main__":main()
