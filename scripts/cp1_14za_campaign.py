#!/usr/bin/env python3
"""CP1.14ZA adapter25->50 resume, canonical gate, decision, and robot reel."""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, threading, time
from pathlib import Path
from cp1_14z_campaign import Campaign, PARENT, PARENT_SHA, PYTHON, REPO, TEACHER, ONNX, ONNX_SHA

OLD_RUN=REPO/'runs/cp1_14z_family_adapter_20260803_132901'
OLD_WORKER=OLD_RUN/'formal_25/worker_result.json'


def atomic(path,payload):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(path.name+f'.tmp.{os.getpid()}'); tmp.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n'); os.replace(tmp,path)

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--run-root',type=Path,required=True); ap.add_argument('--video-root',type=Path,required=True); a=ap.parse_args()
    root=a.run_root.resolve(); video=a.video_root.resolve(); c=Campaign(root,video); root.mkdir(parents=True,exist_ok=True); video.mkdir(parents=True,exist_ok=True); (root/'worker_results').mkdir(exist_ok=True); (root/'checkpoints').mkdir(exist_ok=True); (root/'evaluations').mkdir(exist_ok=True); (root/'videos').mkdir(exist_ok=True)
    heartbeat_stop=threading.Event()
    def heartbeat():
        while not heartbeat_stop.is_set():
            try: gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader'],capture_output=True,text=True,check=False,timeout=10).stdout.strip()
            except Exception as exc: gpu=f'query_error:{type(exc).__name__}'
            atomic(root/'heartbeat.json',{'driver_pid':os.getpid(),'timestamp':time.time(),'elapsed_s':time.time()-c.started,'gpu_compute':gpu,'stage':'RESUME_TO_ADAPTER50'})
            heartbeat_stop.wait(30)
    threading.Thread(target=heartbeat,daemon=True).start()
    atomic(root/'status.json',{'stage':'RESUME_TO_ADAPTER50','status':'RUNNING','detail':'adapter25 forensic resume; no adapter100','training_started':True,'formal_training_started':True,'overnight_started':False,'updated_at':time.time()})
    try:
        worker=json.loads(OLD_WORKER.read_text()); adapter25=Path(worker['final_checkpoint']).resolve(); adapter25_sha=sha(adapter25)
        if adapter25_sha != worker['final_checkpoint_sha256'] or adapter25_sha != 'f465d9bb36637b17722645cd7e750c6d9c52d78a231498c48204b512737cabc1': raise RuntimeError('ADAPTER25_SHA_PROVENANCE_FAILURE')
        preflight=root/'adapter25_resume_contract.json'
        c.run([str(PYTHON),str(REPO/'scripts/cp1_14za_preflight.py'),'--old-run',str(OLD_RUN),'--output',str(preflight)],180,'adapter25_resume_preflight')
        contract=json.loads(preflight.read_text())
        atomic(root/"adapter25_checkpoint_manifest.json",{"worker_checkpoint_path":str(adapter25),"evaluation_checkpoint_path":contract["gate_checkpoint_path"],"checkpoint_sha256":adapter25_sha,"worker_result":str(OLD_WORKER),"evaluation_gate":str(OLD_RUN/"evaluations/adapter_25/family_gate.json"),"content_identity_pass":True})
        atomic(root/'provenance.json',{'stage':'CP1_14ZA_ADAPTER_RESUME_CONTRACT_REPAIR_AND_UPDATE50_DECISION_GATE','load_mode':'ADAPTER_RESUME','parent_model100':str(PARENT),'parent_model100_sha256':PARENT_SHA,'adapter25_path':str(adapter25),'adapter25_sha256':adapter25_sha,'official_onnx':str(ONNX),'official_onnx_sha256':ONNX_SHA,'adapter25_source_run':str(OLD_RUN),'forbidden_checkpoints':['model150','model200','trace_model102','smoke','capacity'],'resume_contract':str(preflight),'policy_modified':False,'reward_changed':False,'lr_changed':False,'command_sampler_changed':False,'physics_changed':False,'video_root':str(video)})
        stage=root/'resume_to_50'; args=[str(PYTHON),str(REPO/'scripts/cp1_14z_train_worker.py'),'--run-root',str(root),'--stage','resume_to_50','--num-envs','2048','--updates','25','--checkpoint-interval','25','--resume',str(adapter25),'--load-mode','ADAPTER_RESUME']
        try: c.run(args,27000,'resume_to_adapter50')
        except RuntimeError as exc:
            evidence=str(exc)+(stage/'worker_result.json').read_text() if (stage/'worker_result.json').is_file() else str(exc)
            if not any(x in evidence.lower() for x in ('out of memory','outofmemoryerror','cublas_status_alloc_failed')): raise
            stage=root/'resume_to_50_1024'; c.run([str(PYTHON),str(REPO/'scripts/cp1_14z_train_worker.py'),'--run-root',str(root),'--stage','resume_to_50_1024','--num-envs','1024','--updates','25','--checkpoint-interval','25','--resume',str(adapter25),'--load-mode','ADAPTER_RESUME'],27000,'resume_to_adapter50_1024_fallback')
        result=json.loads((stage/'worker_result.json').read_text())
        if not result.get('completed'): raise RuntimeError(result.get('error','ADAPTER50_WORKER_INCOMPLETE'))
        adapter50=stage/'model_50.pt'
        if not adapter50.is_file(): raise RuntimeError('ADAPTER50_CHECKPOINT_MISSING')
        adapter50_dst=root/'checkpoints/adapter_50.pt'; shutil.copy2(adapter50,adapter50_dst); shutil.copy2(stage/'worker_result.json',root/'worker_results/resume_to_50.json')
        if (root/"family_signal_summary.json").is_file():
            shutil.copy2(root/"family_signal_summary.json",root/"evaluations/adapter_50_family_signal_summary.json")
            (root/"evaluations/adapter_50").mkdir(parents=True,exist_ok=True)
            shutil.copy2(root/"family_signal_summary.json",root/"evaluations/adapter_50/family_signal_summary.json")
        gate=c.eval_gate(50,adapter50_dst,False); gate_data=json.loads(gate.read_text())
        signal=json.loads((root/'family_signal_summary.json').read_text()) if (root/'family_signal_summary.json').is_file() else {}
        trans=float(gate_data.get('translation_score_ratio',99)); yaw=float(gate_data.get('yaw_score_ratio',99)); ratios=signal.get('ratios',{})
        yaw_data=signal.get("yaw",{}); yaw_coverage=int(yaw_data.get("assignment_count",0))>0 and int(yaw_data.get("steady_sample_count",0))>0; yaw_finite=all(float(yaw_data.get(key,float("nan")))==float(yaw_data.get(key,float("nan"))) for key in ("advantage_mean","advantage_std","adapter_gradient_norm","adapter_parameter_delta")); yaw_active=float(yaw_data.get("adapter_gradient_norm",0))>0 and float(yaw_data.get("adapter_parameter_delta",0))>0; yaw_weak=float(ratios.get("translation_yaw_advantage_std",99))>=2.0 or float(ratios.get("translation_yaw_gradient_norm",99))>=2.0
        after=result.get("contract_after",{}); frozen_pass=bool(after.get("model100_base_hash_unchanged") and after.get("teacher_lower_hash_unchanged") and after.get("teacher_upper_hash_unchanged") and after.get("upper_actor_hash_unchanged")); healthy=bool(gate_data.get("finite") and gate_data.get("command_route_and_artifact_pass") and gate_data.get("non_timeout_termination_count")==0 and gate_data.get("core_direction_pass_count")==4 and gate_data.get("lower_action_delta_p99",99)<=.25 and gate_data.get("upper_action_delta_max",99)<1e-6 and frozen_pass and trans<=.90 and yaw<=1.05)
        if healthy: classification='FAMILY_ADAPTER_HEALTHY_CONTINUE_TO_100'; recommendation='REPORT_ONLY_NO_AUTOMATIC_ADAPTER100'
        elif trans<=.90 and yaw>1.05 and yaw_coverage and yaw_finite and yaw_weak: classification='YAW_TRAINING_SIGNAL_UNDERWEIGHTED'; recommendation='FREEZE_TRANSLATION_AND_BALANCE_YAW_SIGNAL_IN_SEPARATE_RUN'
        elif trans<=.90 and yaw>1.05 and yaw_coverage and yaw_finite and yaw_active and not yaw_weak: classification='FIRST_LAYER_YAW_ADAPTER_REPRESENTATION_BOTTLENECK'; recommendation='EVALUATE_LOW_RANK_LAST_HIDDEN_YAW_ADAPTER_IN_SEPARATE_RUN'
        else: classification='FAMILY_ADAPTER_REGRESSION'; recommendation='STOP_NO_FURTHER_RESUME'
        decision={'stage':'CP1_14ZA','adapter_update':50,'translation_ratio':trans,'yaw_ratio':yaw,'healthy_continue':healthy,'classification':classification,'recommendation':recommendation,'auto_adapter100':False,'frozen_hash_pass':frozen_pass,'yaw_coverage_pass':yaw_coverage,'yaw_signal_finite':yaw_finite,'yaw_adapter_active':yaw_active,'gate':gate_data,'family_signal_summary':signal,'resume_contract':contract}
        atomic(root/'adapter50_decision.json',decision)
        c.video("adapter",adapter50_dst,"robot_core_reel_adapter_50.mp4")
        parent_video=Path("/root/autodl-tmp/robotics/videos/cp1_14z_family_adapter_20260803_132901/robot_core_reel_parent_model100.mp4"); adapter25_video=Path("/root/autodl-tmp/robotics/videos/cp1_14z_family_adapter_20260803_132901/robot_core_reel_adapter_25.mp4"); comparison_video=video/"robot_core_reel_model100_adapter25_adapter50.mp4"; comparison_report=root/"videos/robot_core_reel_model100_adapter25_adapter50.mp4.json"
        c.run([str(PYTHON),str(REPO/"scripts/cp1_14za_video_compare.py"),"--model100",str(parent_video),"--adapter25",str(adapter25_video),"--adapter50",str(video/"robot_core_reel_adapter_50.mp4"),"--output",str(comparison_video),"--report",str(comparison_report)],900,"video_model100_adapter25_adapter50_sequence")
        atomic(root/"video_manifest.json",{"video_root":str(video),"adapter50_video":str((video/"robot_core_reel_adapter_50.mp4").resolve()),"adapter50_video_sha256":sha(video/"robot_core_reel_adapter_50.mp4"),"parent_video_existing":str(parent_video),"adapter25_video_existing":str(adapter25_video),"comparison_video":str(comparison_video.resolve()),"comparison_video_sha256":sha(comparison_video),"comparison_report":str(comparison_report.resolve())})
        atomic(root/'final_summary.json',{'status':'COMPLETED','classification':classification,'recommendation':recommendation,'auto_adapter100':False,'adapter50_checkpoint':str(adapter50_dst),'adapter50_checkpoint_sha256':sha(adapter50_dst),'gate_path':str(gate),'decision_path':str((root/'adapter50_decision.json').resolve())})
        atomic(root/'status.json',{'stage':'COMPLETED','status':'COMPLETED','detail':classification,'training_started':True,'formal_training_started':True,'overnight_started':False,'updated_at':time.time()}); heartbeat_stop.set(); return 0
    except Exception as exc:
        atomic(root/'final_summary.json',{'status':'BLOCKED','error':type(exc).__name__+': '+str(exc),'auto_adapter100':False}); atomic(root/'status.json',{'stage':'FAILED','status':'FAILED','detail':type(exc).__name__+': '+str(exc),'training_started':True,'formal_training_started':True,'overnight_started':False,'updated_at':time.time()}); heartbeat_stop.set(); return 1
if __name__=='__main__': raise SystemExit(main())
