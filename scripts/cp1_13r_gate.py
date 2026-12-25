#!/usr/bin/env python3
"""CP1.13R update-100 case-isolated gate orchestrator."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path
CASES=[("stand",(0,0,0)),("vx_pos_0.2",(0.2,0,0)),("vx_neg_0.2",(-0.2,0,0)),("yaw_pos_0.2",(0,0,0.2)),("yaw_neg_0.2",(0,0,-0.2)),("vy_pos_0.2",(0,0.2,0)),("vy_neg_0.2",(0,-0.2,0)),("arc_pos_0.2",(0.2,0,0.2)),("arc_neg_0.2",(0.2,0,-0.2))]
def eval_checkpoint(script,ckpt,outdir,prefix):
    outdir.mkdir(parents=True,exist_ok=True); records=[]
    for name,cmd in CASES:
        out=outdir/f"{prefix}_{name}.json"
        command_arg = ",".join(map(str, cmd))
        c=[sys.executable, str(script), "--checkpoint",str(ckpt),"--case",name,f"--command={command_arg}","--output",str(out),"--num-envs","2","--duration","3.0"]
        eval_env = os.environ.copy()
        repo = Path(__file__).resolve().parents[1]
        eval_env["PYTHONPATH"] = ":".join((str(repo / "scripts"), str(repo / "src"), "/root/autodl-tmp/robotics/falcon_sandbox/FALCON", eval_env.get("PYTHONPATH", "")))
        try: subprocess.run(["timeout","180s"]+c,check=False,env=eval_env)
        except Exception: pass
        if out.exists(): records.append(json.loads(out.read_text()))
        else: records.append({"case":name,"status":"FAIL","error":"missing_result"})
    return records
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--formal-root",required=True); ap.add_argument("--eval-script",required=True); ap.add_argument("--output",required=True); args=ap.parse_args()
    root=Path(args.formal_root); out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True); result={"status":"FAIL","training_started":False}
    try:
        baseline=root/"model_0.pt"; update=root/"model_100.pt"
        if not baseline.exists() or not update.exists(): raise FileNotFoundError(f"baseline/update checkpoint missing: {baseline} {update}")
        b=eval_checkpoint(Path(args.eval_script),baseline,root/"gate_eval","baseline")
        u=eval_checkpoint(Path(args.eval_script),update,root/"gate_eval","update100")
        bm={r.get("case"):r for r in b}; um={r.get("case"):r for r in u}
        nonzero=[n for n,c in CASES if n!="stand"]
        valid=[n for n in nonzero if um.get(n,{}).get("status")=="PASS"]
        direction=[]
        for n in nonzero:
            r=um.get(n,{})
            a=r.get("actual_mean",[0,0,0]); c=dict(CASES)[n]
            direction.append(float(sum(x*y for x,y in zip(a,c)))>0.0)
        improvements=[]
        for n in nonzero:
            if n in bm and n in um and bm[n].get("command_error_norm",0)>1e-6:
                improvements.append(1.0-um[n].get("command_error_norm",1e9)/bm[n]["command_error_norm"])
        median_improvement=sorted(improvements)[len(improvements)//2] if improvements else -1.0
        stand_safe=um.get("stand",{}).get("termination_events",999)==0
        direction_count=sum(direction)
        pass_gate=(len(valid)==8 and direction_count>=6 and median_improvement>=0.10 and sum(i>=0 for i in improvements)>=5 and stand_safe and all(r.get("finite",False) for r in u))
        result.update({"status":"PASS" if pass_gate else "FAIL", "classification":"FRESH_FALCON_100_PROMISING" if pass_gate else "FRESH_FALCON_100_NO_CLEAR_LEARNING", "baseline":b,"update100":u,"direction_correct_nonzero":direction_count,"median_command_error_improvement":median_improvement,"cases_improved_ge_0":sum(i>=0 for i in improvements),"stand_safe":stand_safe,"gate_pass":pass_gate})
    except Exception as exc:
        result.update({"classification":"FRESH_FALCON_100_SAFETY_FAILURE","error":type(exc).__name__+": "+str(exc)})
    out.write_text(json.dumps(result,indent=2)+"\n"); return 0 if result.get("gate_pass") else 1
if __name__=="__main__": raise SystemExit(main())
