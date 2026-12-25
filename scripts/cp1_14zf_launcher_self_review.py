#!/usr/bin/env python3
from __future__ import annotations
import argparse,ast,hashlib,json,os
from pathlib import Path
REPO=Path("/root/autodl-tmp/robotics/falcon-g1-access-push").resolve();EXPECTED={"src/falcon_g1/cp1_14zd_family.py":"4d6346777f8d609f89a5eb76b4411b183c4bd4051fbf890c53168f0215fbb293","src/falcon_g1/cp1_14ze_pipeline.py":"3e227abb8da9794fc66c97d90d6fa8f107a1c772cf3b464c84939d47c5b91729","scripts/cp1_14ze_train_worker.py":"b8364c17d5d4bea0169f4ab6afc6039c1fbc99c5c39bc4cbf17821242967588e","scripts/cp1_14ze_campaign.py":"4008e653d672394fabe10e7a455fe942378b406e0c90c64d642eee05a52687d4","scripts/cp1_14zd_case_eval.py":"44be9ac9538322c9c55c601cbeadd21f409d1e8b25d00958faab4d2db9b0d5c5"}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def atomic(path,payload):path=Path(path);tmp=path.with_name(path.name+f".tmp.{os.getpid()}");tmp.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n");os.replace(tmp,path)
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,required=True);ap.add_argument("--probe-report",type=Path,required=True);a=ap.parse_args();launcher=REPO/"scripts/cp1_14_tmux_launcher.py";driver=REPO/"scripts/cp1_14ze_driver.sh";boot=REPO/"scripts/cp1_14zf_driver_bootstrap.py";ls=launcher.read_text();ds=driver.read_text();bs=boot.read_text();probe=json.loads(a.probe_report.read_text())
 production=[]
 for folder in (REPO/"scripts",REPO/"src/falcon_g1"):
  production.extend(p for p in folder.glob("cp1_14*") if p.suffix in (".py",".sh") and p.name!="cp1_14zf_launcher_self_review.py")
 texts={str(p.relative_to(REPO)):p.read_text() for p in production};new_session_files=[name for name,text in texts.items() if '"new-session"' in text or "'new-session'" in text or "tmux new-session" in text]
 forbidden=[]
 for name,text in texts.items():
  if "shell=True" in text or "os.system(" in text or "launch_"+"command" in text:forbidden.append(name)
  if name.endswith(".py"):
   tree=ast.parse(text)
   if any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="eval" for n in ast.walk(tree)):forbidden.append(name+":builtin_eval")
 checks={"old_launch_string_absent":not any("launch_"+"command" in text for text in texts.values()),"shell_true_absent":not any("shell=True" in text for text in texts.values()),"direct_tmux_only_unified_launcher":new_session_files==["scripts/cp1_14_tmux_launcher.py"],"forbidden_dynamic_launch_absent":not forbidden,"driver_argc_exact_two":'if [[ "$#" -ne 2 ]]' in ds,"startup_barrier_present":'tmux wait-for -S "$startup_channel"' in ds,"run_root_absolute_resolution":'realpath -m -- "$1"' in ds,"status_heartbeat_before_barrier":ds.index('cp1_14zf_driver_bootstrap.py\" init')<ds.index('tmux wait-for -S "$startup_channel"') and ds.index("cp1_14_driver_heartbeat.py")<ds.index('tmux wait-for -S "$startup_channel"'),"gpu_after_barrier":ds.index('tmux wait-for -S "$startup_channel"')<ds.index("cp1_14zg_campaign.py"),"argv_probe_pass":probe.get("status")=="PASS" and probe.get("session_residual") is False,"space_path_probe_pass":" " in probe.get("expected_run_root","") and probe.get("run_root_argument_preserved"),"old_run_not_overwritten":sha(REPO/"runs/cp1_14ze_lifecycle_20260804_014147/driver.log")=="786420e0029df2ed5c916c24801e62702f33f2cb6283cadf36148fd70afc6a7c","science_and_lifecycle_sha_unchanged":all(sha(REPO/name)==value for name,value in EXPECTED.items()),"launcher_list_shell_false":"subprocess.run(argv_list,shell=False,check=True)" in ls,"bootstrap_validates_inputs":"pipeline_preflight.json" in bs and "pipeline_self_review.json" in bs}
 out={"status":"PASS" if all(checks.values()) else "FAIL","checks":checks,"new_session_files":new_session_files,"forbidden_files":sorted(set(forbidden)),"science_sha256":{name:sha(REPO/name) for name in EXPECTED},"probe_report":str(a.probe_report.resolve())};a.output.parent.mkdir(parents=True,exist_ok=True);atomic(a.output,out);return 0 if out["status"]=="PASS" else 1
if __name__=="__main__":raise SystemExit(main())
