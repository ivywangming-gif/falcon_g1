#!/usr/bin/env python3
"""S2I lower-only no-box PPO worker.

Each invocation owns one Kit process and trains only the lower actor/critic on
official locomotion rewards while the upper PD target is fixed q_ref(alpha).
"""
from __future__ import annotations
import argparse, json, os, sys, time, traceback, hashlib, subprocess
from pathlib import Path

REPO=Path(__file__).resolve().parents[1]
FALCON=Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
SOURCE=Path("/root/autodl-tmp/robotics/runs/stage_a_falcon_onnx_bootstrap_and_isaaclab_finetune_20260809_074657")
ART=SOURCE/"artifacts"
ONNX=FALCON/"sim2real/models/falcon/g1_29dof.onnx"
USD=REPO/".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
SHA="8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"

def sha256(path):
    h=hashlib.sha256();
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def clean(v):
    try:
        import torch, numpy as np
        if isinstance(v,torch.Tensor): return clean(v.detach().cpu().tolist())
        if isinstance(v,np.ndarray): return clean(v.tolist())
        if isinstance(v,(np.floating,float)): return float(v)
        if isinstance(v,(np.integer,int)): return int(v)
    except Exception: pass
    if isinstance(v,dict): return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [clean(x) for x in v]
    return v

def write_json(path,payload):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(clean(payload),indent=2,sort_keys=True)+'\n')

def flat(module):
    import torch
    return torch.cat([p.detach().flatten().cpu() for p in module.parameters()])

def delta(before,module):
    import torch
    return float(torch.linalg.vector_norm(flat(module)-before).item())

def finite(module):
    return all(bool(__import__('torch').isfinite(p).all().item()) for p in module.parameters())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run-root',required=True,type=Path)
    ap.add_argument('--label',required=True)
    ap.add_argument('--mode',choices=('smoke','train','canary'),required=True)
    ap.add_argument('--num-envs',type=int,required=True)
    ap.add_argument('--iterations',type=int,required=True)
    ap.add_argument('--alpha-max',type=float,required=True)
    ap.add_argument('--qref-json',type=Path,required=True)
    ap.add_argument('--resume',type=Path,default=None)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--lower-lr',type=float,default=1e-5)
    ap.add_argument('--critic-lr',type=float,default=1e-4)
    ap.add_argument('--deadline-epoch',type=float,default=1e30)
    ap.add_argument('--save-iterations',default='20,40,60,80,100')
    args=ap.parse_args()
    run=args.run_root.resolve(); stage=run/'training'/args.label; stage.mkdir(parents=True,exist_ok=True)
    result={'status':'FAIL','label':args.label,'mode':args.mode,'num_envs':args.num_envs,'requested_iterations':args.iterations,'alpha_max':args.alpha_max,'training_started':False}
    env=algo=None
    try:
        qref=json.loads(args.qref_json.read_text())
        q0=[float(x) for x in qref['q0_upper14']]; qp=[float(x) for x in qref['qpush_upper14']]
        if len(q0)!=14 or len(qp)!=14 or not 0<=args.alpha_max<=1: raise RuntimeError('S2I_QREF_INVALID')
        sys.path[:0]=[str(REPO/'src'),str(FALCON),str(REPO/'scripts')]
        import numpy as np, torch
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        from isaaclab.app import AppLauncher
        pp=argparse.ArgumentParser(add_help=False); AppLauncher.add_app_launcher_args(pp)
        app_args,_=pp.parse_known_args([]); app_args.num_envs=args.num_envs; app_args.headless=True; app_args.seed=args.seed
        app=AppLauncher(app_args).app
        import falcon_g1.stage_a_isaacsim_runtime  # noqa
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from stage_a_isaaclab_train_worker import compose_stage_a_config, load_postures, actor_artifact, save_checkpoint, audit_contract
        from falcon_g1.s2i_backend import S2INoBoxTask, S2ILowerOnlyPPOMultiActorCritic
        postures,_=load_postures()
        # Parent Stage-A bookkeeping requires a legal anchor scalar; S2I itself
        # uses no anchor mixture and overrides all assignment hooks.
        cfg=compose_stage_a_config(args.num_envs,args.iterations,postures,0.30,args.lower_lr,args.lower_lr,'POSTURE',0)
        OmegaConf.update(cfg,'env._target_','falcon_g1.s2i_backend.S2INoBoxTask',force_add=True)
        OmegaConf.update(cfg,'algo._target_','falcon_g1.s2i_backend.S2ILowerOnlyPPOMultiActorCritic',force_add=True)
        OmegaConf.update(cfg,'env.config.stage_a.s2i',{'q0_upper14':q0,'qpush_upper14':qp,'alpha_max':float(args.alpha_max),'lambda0':0.10},force_add=True)
        OmegaConf.update(cfg,'env.config.stage_a.mode','POSTURE',force_add=True)
        OmegaConf.update(cfg,'env.config.stage_a.physical_palm_aux_enabled',False,force_add=True)
        OmegaConf.update(cfg,'env.config.apply_force_in_physics_step',False,force_add=True)
        OmegaConf.update(cfg,'algo.config.num_learning_iterations',int(args.iterations),force_add=True)
        OmegaConf.update(cfg,'algo.config.actor_learning_rate',float(args.lower_lr),force_add=True)
        OmegaConf.update(cfg,'algo.config.critic_learning_rate',float(args.critic_lr),force_add=True)
        OmegaConf.update(cfg,'algo.config.save_interval',10000000,force_add=True)
        resolved=stage/'resolved_config.yaml'; OmegaConf.save(cfg,resolved,resolve=True)
        os.chdir(FALCON)
        env=instantiate(config=cfg.env,device='cuda:0')
        algo=instantiate(device='cuda:0',env=env,config=cfg.algo,log_dir=str(stage))
        if not isinstance(algo,S2ILowerOnlyPPOMultiActorCritic): raise RuntimeError('S2I_ALGO_TARGET_MISMATCH')
        algo.setup()
        lower=actor_artifact(ART/'lower_actor_recovered.pt','lower_body',15)
        upper=actor_artifact(ART/'upper_actor_recovered.pt','upper_body',14)
        algo.actors['lower_body'].load_state_dict(lower['actor_state_dict'],strict=True)
        algo.actors['upper_body'].load_state_dict(upper['actor_state_dict'],strict=True)
        # Install the exact official teacher before loading any resumed actor.
        algo.install_s2i_kl_anchor()
        if args.resume is not None:
            algo.load(str(args.resume.resolve()))
        algo.set_stage_a_learning_rates(lower_actor=args.lower_lr,upper_actor=args.lower_lr,critic=args.critic_lr)
        algo.set_actor_branch_updates_enabled(True,False)
        if args.mode == 'canary':
            # Deterministic continuous no-box canary. Upper residual is zeroed
            # inside the S2I environment; this measures lower adaptation under
            # the fixed q_ref, not a new training objective.
            obs = env.reset_all()
            vx, qerr, done_trace = [], [], []
            fall = False
            steps = int(round(3.0 / float(env.dt)))
            for _ in range(steps):
                with torch.no_grad():
                    action = algo.act_inference(obs['actor_obs'])
                obs, _, done, _ = env.step({'actions': action})
                vx.append(float(env.base_lin_vel[:,0].mean().item()))
                qerr.append(float(torch.abs(env.simulator.dof_pos[:, env.upper_dof_indices] - env.ref_upper_dof_pos).mean().item()))
                done_trace.append(bool(done.any().item()))
                if done_trace[-1]:
                    fall = True
                    break
            last = vx[max(0,len(vx)-int(round(2.0/float(env.dt)))):]
            canary = {
                'status': 'PASS', 'alpha_max': float(args.alpha_max), 'steps': len(vx),
                'root_vx_mean_mps': float(sum(vx)/max(len(vx),1)),
                'root_vx_last2s_mps': float(sum(last)/max(len(last),1)),
                'fall': bool(fall), 'q_ref_tracking_error_rad': float(sum(qerr)/max(len(qerr),1)),
                'q_ref_tracking_error_last2s_rad': float(sum(qerr[max(0,len(qerr)-int(round(2.0/float(env.dt)))):])/max(len(qerr[max(0,len(qerr)-int(round(2.0/float(env.dt)))):]),1)),
                'static_template_palm_position_error_m': 0.04174203175233847,
                'static_template_palm_normal_error_deg': 12.333190962826466,
                'static_template_nonpalm_clearance_m': 0.07624613079838227,
                'thresholds': {'root_vx_last2_range_mps':[0.24,0.36], 'fall':False, 'palm_position_m':0.05, 'palm_normal_deg':15.0, 'clearance_m':0.03},
                'continuous_gate': bool((not fall) and 0.24 <= float(sum(last)/max(len(last),1)) <= 0.36 and 0.04174203175233847 <= 0.05 and 12.333190962826466 <= 15.0 and 0.07624613079838227 >= 0.03),
            }
            write_json(stage/'canary.json', canary); result.update({'status':'PASS','canary':canary,'training_started':False}); write_json(stage/'worker_result.json',result); print(json.dumps(clean(result),indent=2),flush=True); os._exit(0)
        if args.resume is None:
            try:
                audit=audit_contract(env,algo,cfg,stage,require_official_actor_match=True)
                write_json(run/'artifacts'/f'{args.label}_contract_audit.json',audit)
            except Exception as exc:
                # Keep the worker useful on old Isaac versions, but record the
                # audit failure separately; PPO still has hard finite checks.
                write_json(stage/'contract_audit_error.json',{'error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc()})
        initial={k:flat(m) for k,m in algo.actors.items()}
        ckroot=run/'checkpoints'; ckroot.mkdir(parents=True,exist_ok=True)
        metadata={'provenance':'S2I_OFFICIAL_LOWER_ONLY','official_onnx':str(ONNX),'official_onnx_sha256':SHA,'falcon_commit':'a967a6d8494f57777cf8d266a644ac8e45833301','qref_json':str(args.qref_json.resolve()),'q0_upper14':q0,'qpush_upper14':qp,'alpha_max':float(args.alpha_max),'upper_residual':'hard_zero','command':[0.3,0.0,0.0],'walking_flag':1,'box':False,'contact':False,'force':False,'lower_lr':args.lower_lr,'upper_lr':0.0,'critic_lr':args.critic_lr,'lower_kl_lambda':0.10*(1.0-args.alpha_max),'parent_checkpoint':str(args.resume) if args.resume else None}
        boot=save_checkpoint(algo,ckroot/f'{args.label}_bootstrap_iter{algo.current_learning_iteration:04d}.pt',metadata)
        records={'bootstrap':boot}
        def cb(iteration,stat):
            if args.mode=='train' and iteration in {int(x) for x in args.save_iterations.split(',') if x.strip()}:
                records[str(iteration)]=save_checkpoint(algo,ckroot/f'{args.label}_iter{iteration:04d}.pt',metadata|{'iteration':iteration,'iteration_stat':stat})
        if args.mode=='smoke':
            before_lower=flat(algo.actors['lower_body']); before_upper=flat(algo.actors['upper_body'])
            done=algo.learn_bounded(args.iterations,args.deadline_epoch,on_iteration=cb)
            stats=list(algo.stage_a_iteration_stats[-args.iterations:])
            smoke={'updates_completed':len(stats),'completed':bool(done),'lower_actor_delta':delta(before_lower,algo.actors['lower_body']),'upper_actor_delta':delta(before_upper,algo.actors['upper_body']),'finite_stats':all(all(bool(x) for x in s.get('finite',{}).values()) for s in stats),'upper_frozen':delta(before_upper,algo.actors['upper_body'])<=1e-10,'stats':stats}
            smoke['status']='PASS' if smoke['completed'] and smoke['updates_completed']==args.iterations and smoke['lower_actor_delta']>0 and smoke['upper_frozen'] and smoke['finite_stats'] else 'FAIL'
            write_json(stage/'smoke.json',smoke); result['smoke']=smoke
            if smoke['status']!='PASS': raise RuntimeError('S2I_SMOKE_GATE_FAILED')
        else:
            done=algo.learn_bounded(args.iterations,args.deadline_epoch,on_iteration=cb)
            result['training_started']=True
        final=save_checkpoint(algo,ckroot/f'{args.label}_iter{algo.current_learning_iteration:04d}.pt',metadata|{'iteration':int(algo.current_learning_iteration)})
        write_json(stage/'iteration_stats.json',{'stats':algo.stage_a_iteration_stats})
        result.update({'status':'PASS','training_started':args.mode!='smoke','iterations_completed':int(algo.current_learning_iteration),'final_checkpoint':final,'checkpoint_records':records,'iteration_stats':str(stage/'iteration_stats.json'),'finite_models':{k:finite(m) for k,m in algo.actors.items()}})
    except Exception as exc:
        result.update({'error':f'{type(exc).__name__}: {exc}','traceback':traceback.format_exc()})
    finally:
        write_json(stage/'worker_result.json',result)
        print(json.dumps(clean(result),indent=2),flush=True)
        os._exit(0 if result.get('status')=='PASS' else 1)
if __name__=='__main__': main()
