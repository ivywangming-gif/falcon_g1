#!/usr/bin/env python3
"""CP1.14Z family-isolated adapter training worker."""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, time, traceback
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
    ap=argparse.ArgumentParser()
    ap.add_argument('--run-root',type=Path,required=True); ap.add_argument('--stage',required=True)
    ap.add_argument('--num-envs',type=int,required=True); ap.add_argument('--updates',type=int,required=True)
    ap.add_argument('--checkpoint-interval',type=int,required=True); ap.add_argument('--resume',type=Path); ap.add_argument('--load-mode',choices=('PARENT_INITIALIZATION','ADAPTER_RESUME')); ap.add_argument('--resume-update',type=int); ap.add_argument('--authorized-resume-root',type=Path)
    a=ap.parse_args(); load_mode=a.load_mode or ('ADAPTER_RESUME' if a.resume else 'PARENT_INITIALIZATION'); expected_resume_update=int(a.resume_update if a.resume_update is not None else 25); root=a.run_root.resolve(); stage=root/a.stage; stage.mkdir(parents=True,exist_ok=True)
    result={'stage':a.stage,'load_mode':load_mode,'num_envs':a.num_envs,'adapter_updates':a.updates,'resume_update':expected_resume_update if a.resume else None,'training_started':False,'completed':False,'parent_checkpoint':str(PARENT),'parent_checkpoint_sha256':sha256(PARENT),'resume_checkpoint':str(a.resume.resolve()) if a.resume else None,'box_used':False,'force_enabled':False}
    try:
        os.environ.setdefault('PYTHONPATH',f'{REPO}/scripts:{REPO}/src:{FALCON}')
        from isaaclab.app import AppLauncher
        import argparse as _argparse
        lp=_argparse.ArgumentParser(add_help=False); AppLauncher.add_app_launcher_args(lp)
        la,_=lp.parse_known_args([]); la.num_envs=a.num_envs; la.seed=35; la.headless=True; la.env_spacing=20
        app=AppLauncher(la).app
        import cp1_13r_bootstrap as _compat
        import hydra, torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from humanoidverse.utils.helpers import pre_process_config
        from falcon_g1.cp1_14z_family import MODEL100_SHA, base_state_sha256
        from falcon_g1.cp1_14za_contract import LOAD_MODE_PARENT_INITIALIZATION, LOAD_MODE_ADAPTER_RESUME, action_fingerprint, adapter_parameter_hashes, build_actor_from_payload, canonical_probe, compare_optimizer_state, optimizer_step_state, validate_adapter_payload
        from falcon_g1.cp1_14_native import state_dict_sha256
        if sha256(PARENT)!=MODEL100_SHA: raise ValueError('MODEL100_SHA_MISMATCH')
        OmegaConf.register_new_resolver('len',lambda x:len(x),replace=True)
        with hydra.initialize_config_dir(version_base='1.1',config_dir=str(FALCON/'humanoidverse/config')):
            cfg=hydra.compose(config_name='base',overrides=[
                '+exp=decoupled_locomotion_stand_height_waist_wbc_diff_force_ma_ppo_ma_env',
                '+simulator=isaacsim','+domain_rand=domain_rand_rl_gym',
                '+robot=g1/g1_29dof_waist_fakehand','+terrain=terrain_locomotion_plane',
                '+obs=dec_loco/g1_29dof_obs_diff_force_history_wolinvel_ma',
                '+rewards=dec_loco/reward_dec_loco_stand_height_ma_diff_force',
                f'num_envs={a.num_envs}','headless=true',f'robot.asset.usd_file={USD}',
                '+env.config.cp1_13_phase_a_no_force=true','+env.config.cp1_13_curriculum_level=0',
                '+env.config.cp1_14_native_precision=true','env.config.apply_force_in_physics_step=false',
                'env.config.random_force_prob=0.0','env.config.update_apply_force_phase=false',
                'env.config.locomotion_command_resampling_time=6.0','+env.config.episode_length_s=20.0',
                'domain_rand.push_robots=false','rewards.force_scale_curriculum=false','checkpoint=null',
                f'algo.config.num_learning_iterations={a.updates}',f'algo.config.save_interval={a.checkpoint_interval}',
                'algo.config.num_steps_per_env=128','algo.config.init_noise_std.lower_body=0.05',
                'algo.config.init_noise_std.upper_body=0.05'])
        OmegaConf.update(cfg,'env._target_','falcon_g1.cp1_13_falcon_backend.CP114NativePrecisionTask',force_add=True)
        OmegaConf.update(cfg,'algo._target_','falcon_g1.cp1_14z_family.CP114ZFamilyPPO',force_add=True)
        OmegaConf.update(cfg,'env.config.cp1_13_precision_reward',{'precision_twist':1.0,'cross_axis':0.5,'integrated_error':0.25,'wrong_sign':0.5,'stand':1.0},force_add=True)
        pre_process_config(cfg); os.chdir(FALCON)
        OmegaConf.save(cfg,stage/'resolved_config.yaml',resolve=True); atomic(stage/'resolved_config.json',OmegaConf.to_container(cfg,resolve=True))
        env=instantiate(config=cfg.env,device='cuda:0')
        algo=instantiate(device='cuda:0',env=env,config=cfg.algo,log_dir=str(stage))
        algo.setup(); algo.cp1_14_metrics_path=root/'metrics.jsonl'
        resume_payload=None; resume_contract={}; resume_sha=None
        if load_mode == LOAD_MODE_ADAPTER_RESUME:
            if not a.resume: raise ValueError("ADAPTER_RESUME_REQUIRES_CHECKPOINT")
            authorized_adapter_root=(a.authorized_resume_root.resolve() if a.authorized_resume_root else REPO/'runs/cp1_14z_family_adapter_20260803_132901')
            if authorized_adapter_root not in a.resume.resolve().parents: raise ValueError('ADAPTER_RESUME_MUST_BE_AUTHORIZED_SOURCE_ROOT')
            resume_sha=sha256(a.resume); resume_payload=torch.load(a.resume,map_location='cpu',weights_only=False)
            resume_contract=validate_adapter_payload(resume_payload,resume_sha,expected_update=expected_resume_update)
            algo.load(a.resume)
            if int(algo.current_learning_iteration) != expected_resume_update: raise ValueError('RESUME_ITERATION_COUNTER_MISMATCH')
        elif load_mode == LOAD_MODE_PARENT_INITIALIZATION:
            if a.resume: raise ValueError("PARENT_INITIALIZATION_CANNOT_RESUME")
            algo.initialize_from_model100(PARENT)
        else:
            raise ValueError("UNKNOWN_CP1_14ZA_LOAD_MODE")
        actor=algo.actors['lower_body']
        parent=torch.load(PARENT,map_location='cpu',weights_only=False)
        probe=canonical_probe("cuda:0"); net=actor.actor
        with torch.inference_mode():
            adapted=actor.act_inference(probe); legacy=probe[:,:575]; extra=probe[:,575:]; first=net.legacy_projection[0](legacy)+net.precision_projection(extra); base=net.legacy_projection[1](first)
            for layer in net.legacy_projection[2:]: base=layer(base)
            init_error=float((adapted-base).abs().max()); finite=bool(torch.isfinite(adapted).all()); base_delta=init_error
        std_equal=bool(torch.equal(actor.std.detach().cpu(),parent['action_std']['lower_body']))
        evidence=algo.contract_evidence(); resume_pass=True; resume_error=0.0; fingerprint_sha=None; optimizer_resume_pass=True; adapter_hash_pass=True; critic_resume_pass=True; resume_steps={}
        if load_mode == LOAD_MODE_PARENT_INITIALIZATION:
            init_pass=init_error<=1e-6
            if not (init_pass and std_equal and finite and evidence['model100_base_hash_unchanged'] and evidence['base_requires_grad_all_false'] and not evidence['base_optimizer_member'] and evidence['action_std_frozen']): raise RuntimeError('CP1.14Z_INITIALIZATION_CONTRACT_FAILED')
        else:
            reference=build_actor_from_payload(resume_payload,"cuda:0"); reference_sha,reference_actions=action_fingerprint(reference,probe); loaded_sha,loaded_actions=action_fingerprint(actor,probe); resume_error=float((loaded_actions-reference_actions).abs().max()); fingerprint_sha=loaded_sha; resume_pass=resume_error<=1e-6 and loaded_sha==reference_sha; optimizer_resume_pass=compare_optimizer_state(algo.actor_optimizers['lower_body'].state_dict(),resume_payload['actor_optimizer_state_dict']['lower_body']); adapter_hash_pass=adapter_parameter_hashes(actor.actor)==resume_contract['adapter_parameter_hashes']; resume_steps=optimizer_step_state(algo.actor_optimizers['lower_body'].state_dict());
            frozen_hash_pass=(base_state_sha256(actor.actor)==resume_contract['base_state_sha256'] and state_dict_sha256(algo.teacher_lower)==resume_contract['teacher_lower_sha256'] and state_dict_sha256(algo.teacher_upper)==resume_contract['teacher_upper_sha256'] and state_dict_sha256(algo.actors['upper_body'])==resume_contract['upper_actor_sha256']); critic_resume_pass=all(compare_optimizer_state(algo.critic_optimizers[key].state_dict(),resume_payload['critic_optimizer_state_dict'][key]) and all(torch.equal(value.detach().cpu(),resume_payload['critic_model_state_dict'][key][name].detach().cpu()) for name,value in algo.critics[key].state_dict().items()) for key in algo.keys)
            if not (resume_pass and optimizer_resume_pass and adapter_hash_pass and critic_resume_pass and frozen_hash_pass and std_equal and finite and int(algo.current_learning_iteration)==expected_resume_update): raise RuntimeError('CP1.14ZA_RESUME_CONTRACT_FAILED')
            init_pass=True
        result.update({'initial_adapter_update':int(algo.current_learning_iteration),'load_mode':load_mode,'resume_checkpoint_sha256':resume_sha,'init_equivalence_max_abs_error':init_error,'init_equivalence_pass':init_pass,'resume_action_equivalence_max_abs_error':resume_error,'resume_action_equivalence_pass':resume_pass,'adapter25_to_base_action_delta':base_delta,'resume_action_fingerprint':fingerprint_sha,'optimizer_resume_pass':optimizer_resume_pass,'critic_resume_pass':critic_resume_pass,'adapter_hash_pass':adapter_hash_pass,'frozen_hash_pass':locals().get('frozen_hash_pass',True),'resume_optimizer_steps':resume_steps,'action_std_parent_equal':std_equal,'action_std_values':actor.std.detach().cpu().tolist(),'hidden_output_finite':finite,'base_state_sha256':base_state_sha256(actor.actor),'teacher_lower_sha256':state_dict_sha256(algo.teacher_lower),'teacher_upper_sha256':state_dict_sha256(algo.teacher_upper),'upper_actor_sha256':state_dict_sha256(algo.actors['upper_body']),'observation_schema':algo.observation_schema.to_dict(),'contract_before':evidence})
        algo.resume_metadata={'route':'FALCON_ONNX_INITIALIZED_NATIVE_LOWER_WITH_FAMILY_ISOLATED_PRECISION_ADAPTERS','parent_checkpoint':str(PARENT),'parent_sha256':MODEL100_SHA,'parent_update':100,'adapter_start_update':int(algo.current_learning_iteration),'original_shared_policy_continuation':'REJECTED','official_onnx':str(ONNX),'official_onnx_sha256':sha256(ONNX),'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),'usd_sha256':sha256(USD),'no_box':True,'no_force':True}
        result['training_started']=True; result['started_at']=time.time(); algo.learn()
        final=int(algo.current_learning_iteration); checkpoint=stage/f'model_{final}.pt'; evidence=algo.contract_evidence()
        result.update({'completed':True,'result_complete':True,'final_adapter_update':final,'final_checkpoint':str(checkpoint),'final_checkpoint_sha256':sha256(checkpoint),'checkpoint_reload_pass':False,'contract_after':evidence,'finished_at':time.time()})
        algo.load(checkpoint); result["checkpoint_reload_pass"]=int(algo.current_learning_iteration)==final; atomic(root/"family_signal_summary.json",algo.family_signal_summary()); result["family_signal_summary_path"]=str((root/"family_signal_summary.json").resolve())
        if not result['checkpoint_reload_pass']: raise RuntimeError('ADAPTER_CHECKPOINT_RELOAD_FAILED')
    except Exception as exc:
        result.update({'completed':False,'result_complete':False,'error':type(exc).__name__+': '+str(exc),'traceback':traceback.format_exc(),'finished_at':time.time()})
    finally:
        atomic(stage/'worker_result.json',result)
        os._exit(0 if result.get('completed') else 1)
if __name__=='__main__': main()
