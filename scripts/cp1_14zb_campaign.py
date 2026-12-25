#!/usr/bin/env python3
"""CP1.14ZB stable adapter50->75->100 trend coordinator."""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, threading, time
from pathlib import Path
from cp1_14z_campaign import CASES, CORE, PARENT, PARENT_SHA, PYTHON, REPO, FALCON, TEACHER, TEACHER_MANIFEST, PAIRED_PROTOCOL, PARENT_BASELINE

SOURCE_RUN=REPO/"runs/cp1_14za_adapter50_20260803_143726"
SOURCE_WORKER=SOURCE_RUN/"worker_results/resume_to_50.json"
SOURCE_GATE=SOURCE_RUN/"evaluations/adapter_50/family_gate.json"
SOURCE_MANIFEST=SOURCE_RUN/"evaluations/adapter_50/student_manifest.json"
FORBIDDEN=("model150","model200","model102","smoke","capacity")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path: Path, payload: dict) -> None:
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f".tmp.{os.getpid()}")
    temp.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
    os.replace(temp,path)


class Coordinator:
    def __init__(self, root: Path, video: Path):
        self.root=root.resolve(); self.video_root=video.resolve(); self.started=time.time(); self.stop=threading.Event(); self.training_started=False; self.stage="PREFLIGHT"
        self.log_path=self.root/"campaign.log"; self.root.mkdir(parents=True,exist_ok=True); self.video_root.mkdir(parents=True,exist_ok=True)
        for path in (self.root/"checkpoints",self.root/"evaluations",self.root/"worker_results",self.root/"videos"): path.mkdir(parents=True,exist_ok=True)

    def log(self,message):
        with self.log_path.open("a") as stream: stream.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())} {message}\n")

    def status(self,stage,state,detail):
        self.stage=stage
        atomic(self.root/"status.json",{"stage":stage,"status":state,"detail":detail,"training_started":self.training_started,"formal_training_started":self.training_started,"overnight_started":False,"updated_at":time.time()})

    def heartbeat(self):
        while not self.stop.is_set():
            try:
                out=subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader"],capture_output=True,text=True,check=False,timeout=10).stdout.strip()
            except Exception as exc:
                out=f"query_error:{type(exc).__name__}"
            atomic(self.root/"heartbeat.json",{"driver_pid":os.getpid(),"timestamp":time.time(),"elapsed_s":time.time()-self.started,"stage":self.stage,"gpu_compute":out})
            self.stop.wait(30)

    def run(self,args,timeout,label):
        self.log("START "+label+": "+" ".join(map(str,args)))
        env=os.environ.copy(); env["PYTHONPATH"]=f"{REPO}/scripts:{REPO}/src:{FALCON}"
        with self.log_path.open("a") as stream:
            done=subprocess.run([str(x) for x in args],cwd=REPO,env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=timeout,check=False)
        self.log("END "+label+": rc="+str(done.returncode))
        if done.returncode: raise RuntimeError(f"{label} failed rc={done.returncode}")

    def authoritative_preflight(self):
        if not (self.root/"adapter50_resume_preflight.json").is_file(): raise RuntimeError("PRELAUNCH_ADAPTER50_PREFLIGHT_REQUIRED")
        data=json.loads((self.root/"adapter50_resume_preflight.json").read_text())
        if data.get("status")!="PASS" or not data.get("prelaunch_resource_pass"): raise RuntimeError("ADAPTER50_PREFLIGHT_FAILED")
        atomic(self.root/"adapter50_checkpoint_manifest.json",{"checkpoint_path":data["checkpoint_path"],"gate_checkpoint_path":data["gate_checkpoint_path"],"summary_checkpoint_path":data["summary_checkpoint_path"],"checkpoint_sha256":data["checkpoint_sha256"],"source_worker_result":data["source_worker_result"],"source_gate":data["source_gate"],"source_checkpoint_manifest":data["source_checkpoint_manifest"],"source_student_manifest":data["source_student_manifest"],"content_identity_pass":True})
        return Path(data["checkpoint_path"]).resolve(),data

    def train(self,stage,start,end,resume,source_root):
        self.training_started=True; self.status(f"TRAIN_TO_ADAPTER{end}","RUNNING",f"adapter{start}->{end},2048 env")
        args=[PYTHON,REPO/"scripts/cp1_14z_train_worker.py","--run-root",self.root,"--stage",stage,"--num-envs",2048,"--updates",25,"--checkpoint-interval",25,"--resume",resume,"--load-mode","ADAPTER_RESUME","--resume-update",start,"--authorized-resume-root",source_root]
        try:
            self.run(args,27000,"train_"+stage)
            actual_envs=2048
        except RuntimeError as exc:
            evidence=str(exc)
            result_path=self.root/stage/"worker_result.json"
            if result_path.is_file(): evidence+=result_path.read_text()
            if not any(token in evidence.lower() for token in ("out of memory","outofmemoryerror","cublas_status_alloc_failed")): raise
            stage=stage+"_1024"; self.status(f"TRAIN_TO_ADAPTER{end}","RUNNING","real OOM fallback1024")
            args=[PYTHON,REPO/"scripts/cp1_14z_train_worker.py","--run-root",self.root,"--stage",stage,"--num-envs",1024,"--updates",25,"--checkpoint-interval",25,"--resume",resume,"--load-mode","ADAPTER_RESUME","--resume-update",start,"--authorized-resume-root",source_root]
            self.run(args,27000,"train_"+stage); actual_envs=1024
        result=json.loads((self.root/stage/"worker_result.json").read_text())
        if not result.get("completed"): raise RuntimeError(result.get("error",f"{stage} incomplete"))
        source=Path(result["final_checkpoint"]).resolve()
        checkpoint=self.root/"checkpoints"/f"adapter_{end}.pt"; shutil.copy2(source,checkpoint)
        shutil.copy2(self.root/stage/"worker_result.json",self.root/"worker_results"/f"{stage}.json")
        summary=self.root/"family_signal_summary.json"
        if summary.is_file():
            target=self.root/"evaluations"/f"adapter_{end}"/"family_signal_summary.json"; target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(summary,target)
        result["actual_envs"]=actual_envs; result["checkpoint_copy"]=str(checkpoint); atomic(self.root/"worker_results"/f"{stage}.json",result)
        return checkpoint,result,stage

    def copy_teacher(self,target):
        target.mkdir(parents=True,exist_ok=True)
        for case in CASES: shutil.copy2(TEACHER/f"{case}.json",target/f"{case}.json")

    def eval_gate(self,update,checkpoint,quick,windowed=False):
        eval_root=self.root/"evaluations"/f"adapter_{update}"; student=eval_root/"student"; teacher=eval_root/"teacher"; student.mkdir(parents=True,exist_ok=True); self.copy_teacher(teacher)
        cases=CORE+("stand",) if quick else CASES; config_sha=json.loads(PAIRED_PROTOCOL.read_text())["config_sha"]
        for case in cases:
            output=student/f"{case}.json"; args=[PYTHON,REPO/"scripts/cp1_14zb_case_eval.py","--policy","student","--family-adapter","--case",case,"--output",output,"--checkpoint",checkpoint,"--num-envs",4,"--duration",10.0,"--seed",35,"--pair-id",json.loads((teacher/f"{case}.json").read_text())["pair_id"],"--config-sha",config_sha]
            if windowed: args += ["--windowed-output",eval_root/"windowed_student"/f"{case}.json"]
            self.status(f"EVAL_ADAPTER{update}","RUNNING",case); self.run(args,180,f"eval_{update}_{case}")
        if not quick:
            process=eval_root/"student_process_results.jsonl"
            process.write_text("".join(json.dumps({"case":case,"return_code":0})+"\n" for case in cases))
            self.run([PYTHON,REPO/"scripts/cp1_14x_manifest.py","--policy","student","--input-dir",student,"--process-results",process,"--output",eval_root/"student_manifest.json","--checkpoint-sha",sha(checkpoint),"--config-sha",config_sha],180,f"manifest_{update}")
            shutil.copy2(TEACHER_MANIFEST,eval_root/"teacher_manifest.json")
            self.run([PYTHON,REPO/"scripts/cp1_14x_compare.py","--teacher-dir",teacher,"--student-dir",student,"--run-root",eval_root],180,f"compare_{update}")
        gate=eval_root/"family_gate.json"; gate_args=[PYTHON,REPO/"scripts/cp1_14z_gate.py","--student-dir",student,"--teacher-dir",teacher,"--output",gate,"--update",update,"--checkpoint",checkpoint,"--parent-baseline",PARENT_BASELINE]
        if quick: gate_args.append("--quick")
        try: self.run(gate_args,180,f"gate_{update}")
        except RuntimeError:
            if not gate.is_file(): raise
        if windowed:
            wteacher=eval_root/"windowed_teacher"; wteacher.mkdir(parents=True,exist_ok=True)
            for case in cases:
                args=[PYTHON,REPO/"scripts/cp1_14zb_case_eval.py","--policy","teacher","--case",case,"--output",wteacher/f"{case}.raw.json","--num-envs",4,"--duration",10.0,"--seed",35,"--pair-id",json.loads((teacher/f"{case}.json").read_text())["pair_id"],"--config-sha",config_sha,"--windowed-output",wteacher/f"{case}.json"]
                self.status(f"WINDOWED_TEACHER_ADAPTER{update}","RUNNING",case); self.run(args,180,f"windowed_teacher_{update}_{case}")
            self.aggregate_windowed(eval_root,cases,"canonical_seed_35")
        return gate

    def aggregate_windowed(self,eval_root,cases,label):
        out={"metric_version":"WINDOWED_GAIT_METRICS_V1","label":label,"cases":{}}
        for case in cases:
            def read(kind):
                path=eval_root/"windowed_"+kind/f"{case}.json"
                return json.loads(path.read_text()) if path.is_file() else None
            out["cases"][case]={"teacher":read("teacher"),"student":read("student")}
        atomic(eval_root/"windowed_gait_metrics.json",out)

    def independent(self,checkpoint,seed=145):
        eval_root=self.root/"independent_seed"; student=eval_root/"student"; teacher=eval_root/"teacher"; student.mkdir(parents=True,exist_ok=True); teacher.mkdir(parents=True,exist_ok=True)
        config_sha=json.loads(PAIRED_PROTOCOL.read_text())["config_sha"]
        for case in CASES:
            pair=f"cp1_14zb_seed{seed}_{case}"
            self.run([PYTHON,REPO/"scripts/cp1_14zb_case_eval.py","--policy","teacher","--case",case,"--output",teacher/f"{case}.json","--num-envs",4,"--duration",10.0,"--seed",seed,"--pair-id",pair,"--config-sha",config_sha],180,f"independent_teacher_{case}")
            self.run([PYTHON,REPO/"scripts/cp1_14zb_case_eval.py","--policy","student","--family-adapter","--case",case,"--output",student/f"{case}.json","--checkpoint",checkpoint,"--num-envs",4,"--duration",10.0,"--seed",seed,"--pair-id",pair,"--config-sha",config_sha],180,f"independent_student_{case}")
        process=eval_root/"student_process_results.jsonl"; process.write_text("".join(json.dumps({"case":case,"return_code":0})+"\n" for case in CASES))
        self.run([PYTHON,REPO/"scripts/cp1_14x_manifest.py","--policy","student","--input-dir",student,"--process-results",process,"--output",eval_root/"student_manifest.json","--checkpoint-sha",sha(checkpoint),"--config-sha",config_sha],180,"independent_manifest")
        self.run([PYTHON,REPO/"scripts/cp1_14x_compare.py","--teacher-dir",teacher,"--student-dir",student,"--run-root",eval_root],180,"independent_compare")
        gate=eval_root/"family_gate.json"; 
        try: self.run([PYTHON,REPO/"scripts/cp1_14z_gate.py","--student-dir",student,"--teacher-dir",teacher,"--output",gate,"--update",100,"--checkpoint",checkpoint,"--parent-baseline",PARENT_BASELINE],180,"independent_gate")
        except RuntimeError:
            if not gate.is_file(): raise
        return gate

    def video(self,checkpoint,name):
        output=self.video_root/name; report=self.root/"videos"/f"{name}.json"; self.status("RENDER","RUNNING",name)
        self.run([PYTHON,REPO/"scripts/cp1_14zb_video_worker.py","--policy","adapter","--checkpoint",checkpoint,"--output",output,"--report",report,"--num-envs",1,"--duration","6.0"],900,"video_"+name)
        data=json.loads(report.read_text())
        if not (data.get("result_complete") and data.get("decode_first_frame") and data.get("decode_middle_frame") and data.get("decode_last_frame")): raise RuntimeError("VIDEO_CONTENT_CONTRACT_FAILED")
        return output

    @staticmethod
    def gate_hard(g):
        return bool(g and g.get("valid") and g.get("finite") and g.get("non_timeout_termination_count")==0 and g.get("core_direction_pass_count")==4 and g.get("lower_action_delta_p99",99)<=.20 and g.get("upper_action_delta_max",99)<1e-6 and g.get("command_route_and_artifact_pass"))

    @staticmethod
    def worker_hard(result):
        after=result.get("contract_after",{}); schema=result.get("observation_schema",{})
        return bool(result.get("completed") and result.get("checkpoint_reload_pass") and result.get("resume_action_equivalence_pass") and result.get("optimizer_resume_pass") and result.get("critic_resume_pass") and result.get("action_std_parent_equal") and result.get("frozen_hash_pass") and after.get("model100_base_hash_unchanged") and after.get("teacher_lower_hash_unchanged") and after.get("teacher_upper_hash_unchanged") and after.get("upper_actor_hash_unchanged") and (schema.get("legacy_actor_dim"),schema.get("student_lower_dim"),schema.get("critic_dim"))==(575,581,128))

    def decision(self,g75,g100,gind,r75,r100,canonical_contract_pass):
        signal=json.loads((self.root/"family_signal_summary.json").read_text()) if (self.root/"family_signal_summary.json").is_file() else {}
        h100=self.gate_hard(g100) and canonical_contract_pass
        trans50=float(r75["translation50"]); yaw50=float(r75["yaw50"]); comb50=float(r75["combined50"]); trans100=float(g100.get("translation_score_ratio",99)); yaw100=float(g100.get("yaw_score_ratio",99)); comb100=float(g100.get("combined_score_ratio",99))
        independent_ratio_pass=bool(gind and float(gind.get("translation_score_ratio",99))<=trans100*1.15 and float(gind.get("yaw_score_ratio",99))<=yaw100*1.15)
        hind=self.gate_hard(gind) and independent_ratio_pass
        trend=(trans100<=trans50*1.05 and yaw100<=yaw50*1.05); family_improve=(trans100<trans50 or yaw100<yaw50)
        parent=g100; drift=(g100.get("stand_translation_drift",99)<=1.10*parent.get("parent_stand_translation_drift",1) and g100.get("stand_yaw_drift",99)<=1.10*parent.get("parent_stand_yaw_drift",1) and g100.get("vx_pos_01_yaw_drift",99)<=1.10*parent.get("parent_vx_pos_01_yaw_drift",1))
        if not h100: classification="ADAPTER100_CANONICAL_GATE_FAILED"
        elif not hind: classification="CANONICAL_GAIN_NOT_ROBUST_ACROSS_INITIAL_CONDITIONS"
        elif trend and family_improve and trans100<=.80 and yaw100<=.90 and comb100<=.85 and drift: classification="ADAPTER100_ROBUST_CONTINUE_TO_BOUNDED300"
        elif trans100<=trans50*.95 and yaw100>yaw50*1.05: classification="TRANSLATION_GAIN_YAW_DEGRADATION"
        else:
            both_plateau=abs(trans100/trans50-1.0)<.05 and abs(yaw100/yaw50-1.0)<.05; yaw_data=signal.get("yaw",{}); ratios=signal.get("ratios",{})
            signal_ok=int(yaw_data.get("assignment_count",0))>0 and float(yaw_data.get("adapter_gradient_norm",0))>0 and float(yaw_data.get("adapter_parameter_delta",0))>0 and float(ratios.get("translation_yaw_gradient_norm",99))<2.0
            classification="YAW_ADAPTER_REPRESENTATION_BOTTLENECK" if signal_ok and not family_improve else ("ADAPTER100_STABLE_PLATEAU" if both_plateau else "ADAPTER100_STABLE_NONPROMOTIONAL")
        return {"classification":classification,"canonical_hard_pass":h100,"canonical_contract_pass":canonical_contract_pass,"independent_hard_pass":hind,"independent_ratio_pass":independent_ratio_pass,"translation100_ratio":trans100,"yaw100_ratio":yaw100,"combined100_ratio":comb100,"translation50_ratio":trans50,"yaw50_ratio":yaw50,"combined50_ratio":comb50,"trend_pass":trend,"family_improvement_pass":family_improve,"drift_pass":drift,"canonical_gate":g100,"independent_gate":gind,"adapter75_quick_gate":g75,"family_signal_summary":signal,"auto_adapter300":False}

    def execute(self):
        self.status("PREFLIGHT","RUNNING","adapter50 authoritative preflight")
        adapter50,preflight=self.authoritative_preflight()
        atomic(self.root/"provenance.json",{"stage":"CP1_14ZB_STABLE_ADAPTER50_TO100_TREND_CONFIRMATION","source_run":str(SOURCE_RUN),"adapter50_path":str(adapter50),"adapter50_sha256":preflight["checkpoint_sha256"],"parent_model100":str(PARENT),"parent_model100_sha256":PARENT_SHA,"policy_architecture_changed":False,"reward_changed":False,"lr_changed":False,"command_sampler_changed":False,"critic_architecture_changed":False,"action_std_changed":False,"forbidden_routes":list(FORBIDDEN)})
        c75,r75,stage75=self.train("resume_to_75",50,75,adapter50,SOURCE_RUN)
        g75=self.eval_gate(75,c75,True,False); gd75=json.loads(g75.read_text()); g50=json.loads(SOURCE_GATE.read_text())
        trans75=float(gd75.get("translation_score_ratio",99)); yaw75=float(gd75.get("yaw_score_ratio",99)); comb75=float(gd75.get("combined_score_ratio",99)); trans50=float(g50["translation_score_ratio"]); yaw50=float(g50["yaw_score_ratio"]); comb50=float(g50["combined_score_ratio"])
        r75={"translation50":trans50,"yaw50":yaw50,"combined50":comb50}
        result75=json.loads((self.root/stage75/"worker_result.json").read_text())
        valid_files=all((self.root/"evaluations/adapter_75/student"/f"{case}.json").is_file() and json.loads((self.root/"evaluations/adapter_75/student"/f"{case}.json").read_text()).get("result_complete") for case in CORE+("stand",))
        hard75=self.gate_hard(gd75) and valid_files and self.worker_hard(result75)
        trend75=trans75<=trans50*1.05 and yaw75<=yaw50*1.05 and comb75<=comb50*1.03
        worsen75=trans75>trans50*1.05 or yaw75>yaw50*1.05
        improve75=trans75<=trans50*.98 or yaw75<=yaw50*.98 or comb75<=comb50*.98
        quick={"status":"PASS" if hard75 and trend75 else "FAIL","hard_pass":hard75,"trend_pass":trend75,"worsen_over_5pct":worsen75,"improvement_over_2pct":improve75,"plateau_warning":not improve75,"translation75_ratio":trans75,"yaw75_ratio":yaw75,"combined75_ratio":comb75,"translation50_ratio":trans50,"yaw50_ratio":yaw50,"combined50_ratio":comb50,"gate":gd75,"worker_result":result75,"artifact_5_of_5":valid_files}
        atomic(self.root/"adapter75_quick_decision.json",quick)
        if not (hard75 and trend75):
            atomic(self.root/"final_summary.json",{"status":"BLOCKED","classification":"ADAPTER75_QUICK_GATE_FAILED","adapter75_quick_decision":str(self.root/"adapter75_quick_decision.json"),"auto_adapter300":False}); self.status("STOPPED","BLOCKED","adapter75 quick gate failed"); self.stop.set(); return
        if improve75: self.video(c75,"robot_core_reel_adapter_75.mp4")
        c100,r100,stage100=self.train("resume_to_100",75,100,c75,self.root)
        g100=self.eval_gate(100,c100,False,True); gd100=json.loads(g100.read_text())
        manifest100=json.loads((self.root/"evaluations/adapter_100/student_manifest.json").read_text())
        canonical_contract_pass=self.worker_hard(r100) and bool(manifest100.get("result_complete_all")) and manifest100.get("valid_cases")==9
        if self.gate_hard(gd100) and canonical_contract_pass:
            gind=self.independent(c100); gdind=json.loads(gind.read_text())
        else: gdind={}
        decision=self.decision(gd75,gd100,gdind,r75,r100,canonical_contract_pass)
        decision.update({"adapter75_checkpoint":str(c75),"adapter75_checkpoint_sha256":sha(c75),"adapter100_checkpoint":str(c100),"adapter100_checkpoint_sha256":sha(c100),"independent_seed":145}); atomic(self.root/"adapter100_decision.json",decision)
        self.video(c100,"robot_core_reel_adapter_100.mp4")
        parent_video=Path("/root/autodl-tmp/robotics/videos/cp1_14z_family_adapter_20260803_132901/robot_core_reel_parent_model100.mp4"); adapter50_video=Path("/root/autodl-tmp/robotics/videos/cp1_14za_adapter50_20260803_143726/robot_core_reel_adapter_50.mp4"); comparison=self.video_root/"robot_core_reel_model100_adapter50_adapter100.mp4"; comparison_report=self.root/"videos/robot_core_reel_model100_adapter50_adapter100.mp4.json"; self.run([PYTHON,REPO/"scripts/cp1_14zb_video_compare.py","--model100",parent_video,"--adapter50",adapter50_video,"--adapter100",self.video_root/"robot_core_reel_adapter_100.mp4","--output",comparison,"--report",comparison_report],900,"video_comparison")
        atomic(self.root/"video_manifest.json",{"adapter75_video":str((self.video_root/"robot_core_reel_adapter_75.mp4").resolve()) if (self.video_root/"robot_core_reel_adapter_75.mp4").is_file() else None,"adapter100_video":str((self.video_root/"robot_core_reel_adapter_100.mp4").resolve()),"comparison_video":str(comparison.resolve()),"adapter100_checkpoint_sha256":sha(c100),"adapter100_video_sha256":sha(self.video_root/"robot_core_reel_adapter_100.mp4"),"comparison_video_sha256":sha(comparison),"adapter50_video_sha256":sha(adapter50_video),"parent_video_sha256":sha(parent_video)})
        shutil.copy2(self.root/"video_manifest.json",self.root/"evaluations/adapter_100/video_manifest.json")
        atomic(self.root/"final_summary.json",{"status":"COMPLETED","classification":decision["classification"],"adapter75_quick_gate":str(self.root/"adapter75_quick_decision.json"),"adapter100_decision":str(self.root/"adapter100_decision.json"),"adapter100_checkpoint":str(c100),"adapter100_checkpoint_sha256":sha(c100),"auto_adapter300":False})
        self.status("COMPLETED","COMPLETED",decision["classification"]); self.stop.set()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--run-root",type=Path,required=True); ap.add_argument("--video-root",type=Path,required=True); a=ap.parse_args(); c=Coordinator(a.run_root,a.video_root); threading.Thread(target=c.heartbeat,daemon=True).start()
    try: c.execute()
    except Exception as exc:
        atomic(c.root/"final_summary.json",{"status":"BLOCKED","error":type(exc).__name__+": "+str(exc),"auto_adapter300":False}); c.status("FAILED","BLOCKED",type(exc).__name__+": "+str(exc)); c.stop.set(); raise
    return 0

if __name__=="__main__": raise SystemExit(main())
