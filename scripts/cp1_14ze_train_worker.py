#!/usr/bin/env python3
"""One-process, one-stage, one-learn CP1.14ZE worker."""
from __future__ import annotations
import argparse,json,os,traceback
from pathlib import Path
REPO=Path("/root/autodl-tmp/robotics/falcon-g1-access-push");FALCON=Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON");USD=REPO/".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd";ONNX=FALCON/"sim2real/models/falcon/g1_29dof.onnx"
def run_single_learn(algo):
    algo.learn()
def close_runtime(env,app,result):
    closed=[]
    try:
        method=getattr(env,"close",None)
        if callable(method):method();closed.append("env")
    except Exception as exc:result["env_close_error"]=f"{type(exc).__name__}: {exc}"
    try:
        if app is not None:app.close();closed.append("app")
    except Exception as exc:result["app_close_error"]=f"{type(exc).__name__}: {exc}"
    result["closed_components"]=closed

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--run-root",type=Path,required=True);ap.add_argument("--stage",required=True);ap.add_argument("--num-envs",type=int,required=True);ap.add_argument("--mode",choices=("warmup","adapter"),required=True);ap.add_argument("--resume",type=Path);ap.add_argument("--canary",action="store_true");a=ap.parse_args()
    root=a.run_root.resolve();stage_dir=root/a.stage;stage_dir.mkdir(parents=True,exist_ok=True)
    result={"stage":a.stage,"mode":a.mode,"pid":os.getpid(),"num_envs":a.num_envs,"training_started":False,"result_complete":False,"box_used":False,"force_enabled":False,"isaac_app_count":0,"initial_reset_count":0,"learn_call_count":0};code=1;app=None;env=None
    try:
        os.environ.setdefault("PYTHONPATH",f"{REPO}/scripts:{REPO}/src:{FALCON}")
        from falcon_g1.cp1_14ze_pipeline import atomic_json,sha256,stage_spec,validate_checkpoint
        spec=stage_spec(a.stage,a.canary);result["stage_spec"]=spec
        if a.mode=="warmup" and a.resume is not None:raise ValueError("warmup cannot resume")
        if a.mode=="adapter" and a.resume is None:raise ValueError("adapter requires validated warmup parent")
        from isaaclab.app import AppLauncher
        import argparse as aa
        lp=aa.ArgumentParser(add_help=False);AppLauncher.add_app_launcher_args(lp);la,_=lp.parse_known_args([]);la.num_envs=a.num_envs;la.seed=35;la.headless=True;la.env_spacing=20;app=AppLauncher(la).app;result["isaac_app_count"]=1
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
        env=instantiate(config=cfg.env,device="cuda:0");original_reset=env.reset_all
        def counted_initial_reset():result["initial_reset_count"]+=1;return original_reset()
        env.reset_all=counted_initial_reset
        algo=instantiate(device="cuda:0",env=env,config=cfg.algo,log_dir=str(stage_dir));algo.setup();algo.cp1_14_metrics_path=stage_dir/"metrics.jsonl"
        if a.resume:algo.load(a.resume)
        algo.current_learning_iteration=spec["start"]
        if hasattr(env,"cp1_14_update"):env.cp1_14_update=spec["start"]
        if a.canary and a.mode=="adapter":env.set_is_evaluating(command=(0.0,0.0,0.0))
        actor=algo.actors["lower_body"];adapter=actor.actor
        actor_before=state_dict_sha256(actor);adapters_before=adapter_parameter_hashes(adapter);critics_before={key:state_dict_sha256(value) for key,value in algo.critics.items()}
        frozen_before={"teacher_lower":state_dict_sha256(algo.teacher_lower),"teacher_upper":state_dict_sha256(algo.teacher_upper),"upper":state_dict_sha256(algo.actors["upper_body"]),"base":algo.contract_evidence()["model100_base_hash_unchanged"]}
        probe=canonical_probe("cuda:0");init_error=float((actor.act_inference(probe)-algo.teacher_lower(probe[:,:575])).abs().max()) if not a.resume else None
        if a.mode=="warmup" and init_error>1e-6:raise RuntimeError("ZE_INIT_EQUIVALENCE_FAILED")
        real_actor_step=None
        if a.mode=="warmup":
            optimizer=algo.actor_optimizers["lower_body"];real_actor_step=optimizer.step;optimizer.step=lambda closure=None:None
        algo.resume_metadata={"route":"OFFICIAL_FALCON_TEACHER_ANCHORED_FAMILY_PRECISION_ADAPTER","official_onnx":str(ONNX),"no_box":True,"no_force":True,"adapter_lr":5e-5,"critic_warmup_updates":spec["target"] if a.mode=="warmup" else 0,"adapter_update":0 if a.mode=="warmup" else spec["target"],"training_phase":a.mode}
        result["training_started"]=True;result["learn_call_count"]+=1;run_single_learn(algo)
        if real_actor_step is not None:algo.actor_optimizers["lower_body"].step=real_actor_step
        checkpoint=(stage_dir/f"model_{spec['target']}.pt").resolve()
        manifest=validate_checkpoint(checkpoint,stage=a.stage,actor_hash_before=actor_before,adapter_hashes_before=adapters_before,critic_hashes_before=critics_before,warmup=a.mode=="warmup")
        frozen_after={"teacher_lower":state_dict_sha256(algo.teacher_lower),"teacher_upper":state_dict_sha256(algo.teacher_upper),"upper":state_dict_sha256(algo.actors["upper_body"]),"base":algo.contract_evidence()["model100_base_hash_unchanged"]}
        manifest["frozen_hashes_unchanged"]={key:frozen_before[key]==frozen_after[key] for key in ("teacher_lower","teacher_upper","upper")};manifest["base_unchanged"]=bool(frozen_after["base"])
        if a.canary and a.mode=="adapter":manifest["canary_stand_only_adapter_change"]=manifest["adapter_changed"]=={"stand":True,"translation":False,"yaw":False};manifest["checkpoint_validated"]=manifest["checkpoint_validated"] and manifest["canary_stand_only_adapter_change"]
        manifest["status"]="PASS" if manifest["checkpoint_validated"] and all(manifest["frozen_hashes_unchanged"].values()) and manifest["base_unchanged"] else "FAIL"
        atomic_json(stage_dir/"checkpoint_manifest.json",manifest)
        if manifest["status"]!="PASS":raise RuntimeError("ZE_CHECKPOINT_VALIDATION_FAILED")
        if result["initial_reset_count"]!=1:raise RuntimeError(f"ZE_RESET_COUNT_INVALID:{result['initial_reset_count']}")
        result.update({"result_complete":True,"checkpoint":str(checkpoint),"checkpoint_sha256":sha256(checkpoint),"checkpoint_manifest":str((stage_dir/"checkpoint_manifest.json").resolve()),"checkpoint_roundtrip_max_abs_error":manifest["checkpoint_roundtrip_max_abs_error"],"adapter_changed":manifest["adapter_changed"],"critic_changed":manifest["critic_changed"],"frozen_hashes_unchanged":manifest["frozen_hashes_unchanged"],"init_equivalence_max_abs_error":init_error});code=0
    except Exception as exc:result.update({"error":f"{type(exc).__name__}: {exc}","traceback":traceback.format_exc()})
    finally:
        close_runtime(env,app,result)
        try:
            from falcon_g1.cp1_14ze_pipeline import atomic_json
            atomic_json(stage_dir/"worker_result.json",result)
        except Exception:(stage_dir/"worker_result.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
        os._exit(code)
if __name__=="__main__":main()
