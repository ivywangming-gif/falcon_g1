#!/usr/bin/env python3
"""CP1.14Z family-isolated adapter training worker."""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, time, traceback
from pathlib import Path
REPO=Path('/root/autodl-tmp/robotics/falcon-g1-access-push')
FALCON=Path('/root/autodl-tmp/robotics/falcon_sandbox/FALCON')
USD=REPO/'.cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd'
ONNX=FALCON/'sim2real/models/falcon/g1_29dof.onnx'
PARENT=REPO/'runs/cp1_14s_native_precision_logger_repaired_20260803_053843/formal/model_100.pt'

def sha256(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
    return h.hexdigest()

def atomic(path,payload):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.tmp.{os.getpid()}')
    tmp.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n')
    os.replace(tmp,path)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--run-root",type=Path,required=True); ap.add_argument("--stage",required=True); ap.add_argument("--num-envs",type=int,required=True); ap.add_argument("--updates",type=int,required=True); ap.add_argument("--checkpoint-interval",type=int,required=True); ap.add_argument("--resume",type=Path,required=True); ap.add_argument("--load-mode",choices=("ADAPTER_RESUME",),default="ADAPTER_RESUME"); ap.add_argument("--authorized-resume-root",type=Path,required=True); ap.add_argument("--branch-start",type=int,required=True); ap.add_argument("--source-adapter-update",type=int,default=50); ap.add_argument("--reset-adapter-moments",action="store_true"); ap.add_argument("--adapter-lr",type=float,default=2.5e-5); a=ap.parse_args()
    root=a.run_root.resolve(); stage=root/a.stage; stage.mkdir(parents=True,exist_ok=True); source_adapter_update=int(a.source_adapter_update); branch_start=int(a.branch_start); result={"stage":a.stage,"load_mode":"ADAPTER_RESUME","num_envs":a.num_envs,"adapter_updates":a.updates,"branch_start":branch_start,"source_adapter_update":source_adapter_update,"adapter_lr":float(a.adapter_lr),"reset_adapter_moments":bool(a.reset_adapter_moments),"low_lr_branch":True,"training_started":False,"completed":False,"box_used":False,"force_enabled":False,"parent_checkpoint":str(PARENT),"parent_checkpoint_sha256":sha256(PARENT),"resume_checkpoint":str(a.resume.resolve()),"resume_checkpoint_sha256":sha256(a.resume)}
    try:
        os.environ.setdefault("PYTHONPATH",f"{REPO}/scripts:{REPO}/src:{FALCON}")
        from isaaclab.app import AppLauncher
        lp=argparse.ArgumentParser(add_help=False); AppLauncher.add_app_launcher_args(lp); la,_=lp.parse_known_args([]); la.num_envs=a.num_envs; la.seed=35; la.headless=True; la.env_spacing=20; app=AppLauncher(la).app
        import cp1_13r_bootstrap as _compat, hydra, torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from humanoidverse.utils.helpers import pre_process_config
        from falcon_g1.cp1_14z_family import MODEL100_SHA, base_state_sha256
        from falcon_g1.cp1_14za_contract import action_fingerprint, adapter_parameter_hashes, build_actor_from_payload, canonical_probe, compare_optimizer_state, optimizer_step_state, payload_adapter_hashes, validate_adapter_payload
        from falcon_g1.cp1_14_native import optimizer_group_metadata, state_dict_sha256
        if sha256(PARENT)!=MODEL100_SHA: raise ValueError("MODEL100_SHA_MISMATCH")
        if a.authorized_resume_root.resolve() not in a.resume.resolve().parents: raise ValueError("RESUME_ROOT_NOT_AUTHORIZED")
        resume_sha=sha256(a.resume); resume_payload=torch.load(a.resume,map_location="cpu",weights_only=False); payload_is_branch=bool(resume_payload.get("low_lr_branch")); expected_update=branch_start if payload_is_branch else source_adapter_update
        if payload_is_branch and int(resume_payload.get("branch_update",-1))!=branch_start: raise ValueError("LOW_LR_BRANCH_UPDATE_MISMATCH")
        if not payload_is_branch and source_adapter_update!=50: raise ValueError("SOURCE_ADAPTER_UPDATE_MISMATCH")
        resume_contract=validate_adapter_payload(resume_payload,resume_sha,expected_update=expected_update)
        OmegaConf.register_new_resolver("len",lambda x:len(x),replace=True)
        with hydra.initialize_config_dir(version_base="1.1",config_dir=str(FALCON/"humanoidverse/config")):
            cfg=hydra.compose(config_name="base",overrides=["+exp=decoupled_locomotion_stand_height_waist_wbc_diff_force_ma_ppo_ma_env","+simulator=isaacsim","+domain_rand=domain_rand_rl_gym","+robot=g1/g1_29dof_waist_fakehand","+terrain=terrain_locomotion_plane","+obs=dec_loco/g1_29dof_obs_diff_force_history_wolinvel_ma","+rewards=dec_loco/reward_dec_loco_stand_height_ma_diff_force",f"num_envs={a.num_envs}","headless=true",f"robot.asset.usd_file={USD}","+env.config.cp1_13_phase_a_no_force=true","+env.config.cp1_13_curriculum_level=0","+env.config.cp1_14_native_precision=true","env.config.apply_force_in_physics_step=false","env.config.random_force_prob=0.0","env.config.update_apply_force_phase=false","env.config.locomotion_command_resampling_time=6.0","+env.config.episode_length_s=20.0","domain_rand.push_robots=false","rewards.force_scale_curriculum=false","checkpoint=null",f"algo.config.num_learning_iterations={a.updates}",f"algo.config.save_interval={a.checkpoint_interval}","algo.config.num_steps_per_env=128","algo.config.init_noise_std.lower_body=0.05","algo.config.init_noise_std.upper_body=0.05"])
        OmegaConf.update(cfg,"env._target_","falcon_g1.cp1_13_falcon_backend.CP114NativePrecisionTask",force_add=True); OmegaConf.update(cfg,"algo._target_","falcon_g1.cp1_14z_family.CP114ZFamilyPPO",force_add=True); OmegaConf.update(cfg,"env.config.cp1_13_precision_reward",{"precision_twist":1.0,"cross_axis":0.5,"integrated_error":0.25,"wrong_sign":0.5,"stand":1.0},force_add=True); pre_process_config(cfg); os.chdir(FALCON); OmegaConf.save(cfg,stage/"resolved_config.yaml",resolve=True); atomic(stage/"resolved_config.json",OmegaConf.to_container(cfg,resolve=True))
        env=instantiate(config=cfg.env,device="cuda:0"); algo=instantiate(device="cuda:0",env=env,config=cfg.algo,log_dir=str(stage)); algo.setup(); algo.cp1_14_metrics_path=root/"metrics.jsonl"; actor=algo.actors["lower_body"]
        def make_low_optimizer():
            net=actor.actor; return torch.optim.AdamW([{"params":net.stand_adapter.parameters(),"lr":a.adapter_lr,"name":"stand_adapter"},{"params":net.translation_adapter.parameters(),"lr":a.adapter_lr,"name":"translation_adapter"},{"params":net.yaw_adapter.parameters(),"lr":a.adapter_lr,"name":"yaw_adapter"}],weight_decay=0.0)
        def set_low_metadata(opt):
            algo.actor_learning_rates["lower_body"]=a.adapter_lr; algo._module_metadata["lower_body"]["adapter_lr"]=a.adapter_lr; algo._module_metadata["lower_body"]["param_groups"]=optimizer_group_metadata(opt); algo._module_metadata["lower_body"]["low_lr_branch"]=True
        if payload_is_branch: algo.actor_optimizers["lower_body"]=make_low_optimizer(); set_low_metadata(algo.actor_optimizers["lower_body"])
        algo.load(a.resume); loaded_update=int(algo.current_learning_iteration)
        probe=canonical_probe("cuda:0"); reference=build_actor_from_payload(resume_payload,"cuda:0"); reference_sha,reference_actions=action_fingerprint(reference,probe); loaded_sha,loaded_actions=action_fingerprint(actor,probe); resume_error=float((loaded_actions-reference_actions).abs().max());
        if loaded_update!=expected_update or resume_error>1e-6 or loaded_sha!=reference_sha or adapter_parameter_hashes(actor.actor)!=payload_adapter_hashes(resume_payload): raise RuntimeError("LOW_LR_RESUME_ACTION_OR_UPDATE_FAILURE")
        parent=torch.load(PARENT,map_location="cpu",weights_only=False); std_equal=bool(torch.equal(actor.std.detach().cpu(),parent["action_std"]["lower_body"])); frozen_hash_pass=base_state_sha256(actor.actor)==resume_contract["base_state_sha256"] and state_dict_sha256(algo.teacher_lower)==resume_contract["teacher_lower_sha256"] and state_dict_sha256(algo.teacher_upper)==resume_contract["teacher_upper_sha256"] and state_dict_sha256(algo.actors["upper_body"])==resume_contract["upper_actor_sha256"]; critic_resume_pass=all(compare_optimizer_state(algo.critic_optimizers[key].state_dict(),resume_payload["critic_optimizer_state_dict"][key]) for key in algo.keys)
        old_optimizer_state=algo.actor_optimizers["lower_body"].state_dict(); old_optimizer_steps=optimizer_step_state(old_optimizer_state)
        if a.reset_adapter_moments: adapter_optimizer=make_low_optimizer(); adapter_optimizer_state_empty=not bool(adapter_optimizer.state); algo.actor_optimizers["lower_body"]=adapter_optimizer
        else: adapter_optimizer=algo.actor_optimizers["lower_body"]; [group.update(lr=a.adapter_lr) for group in adapter_optimizer.param_groups]; adapter_optimizer_state_empty=not bool(adapter_optimizer.state)
        set_low_metadata(adapter_optimizer); algo.current_learning_iteration=0;
        if hasattr(env,"cp1_14_update"): env.cp1_14_update=branch_start
        result.update({"source_loaded_update":loaded_update,"resume_action_equivalence_pass":resume_error<=1e-6,"resume_action_equivalence_max_abs_error":resume_error,"resume_action_fingerprint":loaded_sha,"adapter_hash_pass":True,"optimizer_resume_pass":bool(not a.reset_adapter_moments or old_optimizer_state.get("state")),"critic_resume_pass":critic_resume_pass,"frozen_hash_pass":frozen_hash_pass,"action_std_parent_equal":std_equal,"action_std_frozen":not actor.std.requires_grad,"adapter_optimizer_state_initial_empty":adapter_optimizer_state_empty,"old_adapter_optimizer_steps":old_optimizer_steps,"initial_adapter_update":source_adapter_update,"observation_schema":algo.observation_schema.to_dict(),"contract_before":algo.contract_evidence()})
        algo.resume_metadata={"route":"CP1_14ZC_LOW_LR_ADAPTER50_BRANCH","parent_checkpoint":str(PARENT),"parent_sha256":MODEL100_SHA,"parent_update":100,"source_adapter_update":source_adapter_update,"branch_update_start":branch_start,"adapter_lr":a.adapter_lr,"adapter_optimizer_moments_reset":bool(a.reset_adapter_moments),"source_checkpoint":str(a.resume.resolve()),"source_checkpoint_sha256":resume_sha,"official_onnx":str(ONNX),"official_onnx_sha256":sha256(ONNX),"source_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip(),"usd_sha256":sha256(USD),"no_box":True,"no_force":True}
        result["training_started"]=True; result["started_at"]=time.time(); algo.learn(); relative_final=int(algo.current_learning_iteration); branch_end=branch_start+a.updates; raw_checkpoint=stage/f"model_{relative_final}.pt"; checkpoint=stage/f"low_lr_{branch_end:03d}.pt"; evidence=algo.contract_evidence(); payload=torch.load(raw_checkpoint,map_location="cpu",weights_only=False); payload.update({"iter":branch_end,"adapter_update":branch_end,"curriculum_stage":branch_end,"low_lr_branch":True,"branch_update":branch_end,"source_adapter_update":source_adapter_update}); payload["adapter_metadata"].update({"lr":a.adapter_lr,"branch_update":branch_end,"source_adapter_update":source_adapter_update,"optimizer_moments_reset":bool(a.reset_adapter_moments),"lineage":"CP1_14ZC_LOW_LR_BRANCH_V1"}); payload["provenance"]=algo.resume_metadata; payload["module_metadata"]=algo.module_metadata(); temporary=checkpoint.with_name(checkpoint.name+f".tmp.{os.getpid()}"); torch.save(payload,temporary); os.replace(temporary,checkpoint); result.update({"completed":True,"result_complete":True,"final_adapter_update":branch_end,"final_branch_update":branch_end,"relative_final_update":relative_final,"final_checkpoint":str(checkpoint),"final_checkpoint_sha256":sha256(checkpoint),"checkpoint_reload_pass":False,"contract_after":evidence,"finished_at":time.time(),"adapter_optimizer_state_post_step_nonempty":bool(adapter_optimizer.state)}); algo.load(checkpoint); result["checkpoint_reload_pass"]=int(algo.current_learning_iteration)==branch_end; atomic(root/"family_signal_summary.json",algo.family_signal_summary()); result["family_signal_summary_path"]=str((root/"family_signal_summary.json").resolve());
        if not result["checkpoint_reload_pass"]: raise RuntimeError("LOW_LR_BRANCH_CHECKPOINT_RELOAD_FAILED")
    except Exception as exc:
        result.update({"completed":False,"result_complete":False,"error":type(exc).__name__+": "+str(exc),"traceback":traceback.format_exc(),"finished_at":time.time()})
    finally:
        atomic(stage/"worker_result.json",result); os._exit(0 if result.get("completed") else 1)
if __name__=="__main__": main()
