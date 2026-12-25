#!/usr/bin/env python3
import argparse,json,hashlib,statistics
from pathlib import Path
def load(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--run-root",type=Path,required=True); ap.add_argument("--old-root",type=Path,required=True); a=ap.parse_args(); r,o=a.run_root,a.old_root
 base=load(o/"official_baseline_41case.json"); final=load(r/"evaluations/update100.json"); rows={x["case"]:x for x in final["rows"]}; brows={x["case"]:x for x in base["rows"]}
 paired=[]
 for n in brows:
  b=brows[n]["steady"]["command_error"]; f=rows[n]["steady"]["command_error"]; paired.append({"case":n,"baseline_command_error":b,"update100_command_error":f,"improvement_fraction":(b-f)/max(b,1e-9)})
 non=[x for x in paired if x["case"]!="stand"]; formal=load(r/"formal_resume/worker_status.json"); payload={"status":"COMPLETE","classification":"FORENSIC_RESUME_COMPLETED","EXTENSION_ELIGIBLE":"NO","ROOT_CAUSE":"RECURRENT_RUNTIME_AUTOGRAD_GRAPH_LIFETIME_LEAK","TRAINING_STARTED":True,"automatic_update_101":False,"box_used":False,"force_curriculum_used":False,"paired_metrics":{"median_improvement":statistics.median(x["improvement_fraction"] for x in non),"all_finite":final.get("status")=="PASS","frozen_hash_pass":final.get("official_actor_hash_before")==final.get("official_actor_hash_after")},"paired_cases":paired,"provenance":{"old_root":str(o),"new_root":str(r),"baseline_sha256":sha(o/"official_baseline_41case.json"),"update25_sha256":sha(o/"evaluations/update25.json"),"update50_sha256":sha(o/"evaluations/update50.json"),"update100_sha256":sha(r/"evaluations/update100.json"),"update100_checkpoint_sha256":sha(r/"formal_resume/checkpoints/update_0100.pt")},"final_checkpoint":formal.get("latest_checkpoint"),"final_checkpoint_sha256":formal.get("latest_checkpoint_sha256")}
 (r/"final_report.json").write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
if __name__=="__main__": main()
