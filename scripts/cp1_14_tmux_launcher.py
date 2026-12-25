#!/usr/bin/env python3
"""The only authoritative direct-argv tmux entry point for CP1.14."""
from __future__ import annotations
import argparse,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
REPO=Path("/root/autodl-tmp/robotics/falcon-g1-access-push").resolve();OLD_FAILURES={(REPO/"runs/cp1_14ze_lifecycle_20260804_014147").resolve(),(REPO/"runs/cp1_14zf_lifecycle_20260804_020123").resolve(),(REPO/"runs/cp1_14zg_lifecycle_20260804_023835").resolve()}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def atomic(path,payload):
 path=Path(path).resolve();path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f".tmp.{os.getpid()}");tmp.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n");os.replace(tmp,path)
def tool(name):
 value=shutil.which(name)
 if not value:raise RuntimeError(f"missing executable: {name}")
 return str(Path(value).resolve())
def tmux_version(tmux):return subprocess.run([tmux,"-V"],shell=False,check=True,capture_output=True,text=True).stdout.strip()
def bash_version(bash):return subprocess.run([bash,"--version"],shell=False,check=True,capture_output=True,text=True).stdout.splitlines()[0]
def ensure_session_absent(tmux,session):
 result=subprocess.run([tmux,"has-session","-t",session],shell=False,check=False,capture_output=True,text=True)
 if result.returncode==0:raise RuntimeError(f"tmux session already exists: {session}")
def cleanup_session(tmux,session):subprocess.run([tmux,"kill-session","-t",session],shell=False,check=False,capture_output=True,text=True)
def run_probe(args):
 tmux=tool("tmux");python=str(Path(sys.executable).resolve());probe=(REPO/"scripts/cp1_14_tmux_argv_probe.py").resolve();output=Path(args.output).resolve();expected=Path(args.expected_run_root).resolve();ensure_session_absent(tmux,args.session)
 argv_list=[tmux,"new-session","-d","-s",args.session,"-e","CP114_CANONICAL_LAUNCHER=1",python,str(probe),str(output),str(expected),args.completion_channel]
 subprocess.run(argv_list,shell=False,check=True)
 try:subprocess.run([tmux,"wait-for",args.completion_channel],shell=False,check=True,timeout=30)
 except Exception:cleanup_session(tmux,args.session);raise
 report=json.loads(output.read_text())
 residual=subprocess.run([tmux,"has-session","-t",args.session],shell=False,check=False,capture_output=True,text=True).returncode==0
 if residual:cleanup_session(tmux,args.session);raise RuntimeError("argv probe left residual tmux session")
 if report.get("status")!="PASS" or not report.get("run_root_argument_preserved"):raise RuntimeError("argv probe report failed")
 report.update({"tmux_argv":argv_list,"tmux_path":tmux,"tmux_version":tmux_version(tmux),"probe_script_sha256":sha(probe),"shell":False,"command_construction_method":"DIRECT_ARGV_NO_SHELL","session_residual":False});atomic(output,report);return 0
def validate_launch_root(root):
 if not root.is_absolute():raise ValueError("run root must be absolute")
 if root in OLD_FAILURES:raise ValueError("old failure run is forensic and cannot be reused")
 if not root.name.startswith(("cp1_14zf_lifecycle_","cp1_14zg_lifecycle_","cp1_14zh_shutdown_","cp1_14zh_lifecycle_","cp1_14zi_warmup_")):raise ValueError("new run root must use authorized CP1.14 timestamp prefix")
def run_launch(args):
 tmux=tool("tmux");bash=tool("bash");driver=Path(args.driver).resolve();root=Path(args.run_root).resolve();probe=Path(args.probe_report).resolve();validate_launch_root(root);ensure_session_absent(tmux,args.session)
 if not driver.is_file() or not probe.is_file():raise FileNotFoundError("driver or probe report missing")
 probe_data=json.loads(probe.read_text())
 if probe_data.get("status")!="PASS" or probe_data.get("session_residual"):raise RuntimeError("authorized argv probe required")
 paths={name:str((root/name).resolve()) for name in ("driver.log","status.json","heartbeat.json","startup_ready.json","startup_argv.json")};launcher=Path(__file__).resolve()
 argv_list=[tmux,"new-session","-d","-s",args.session,"-e","CP114_CANONICAL_LAUNCHER=1",bash,str(driver),str(root),args.startup_channel]
 manifest={"status":"STARTING","tmux_argv":argv_list,"tmux_path":tmux,"tmux_sha256":sha(tmux),"tmux_version":tmux_version(tmux),"bash_path":bash,"bash_sha256":sha(bash),"bash_version":bash_version(bash),"driver_path":str(driver),"driver_sha256":sha(driver),"launcher_path":str(launcher),"launcher_sha256":sha(launcher),"run_root":str(root),"session":args.session,"startup_channel":args.startup_channel,"probe_report_path":str(probe),"probe_report_sha256":sha(probe),"command_construction_method":"DIRECT_ARGV_NO_SHELL","shell":False,**paths};atomic(root/"launch_manifest.json",manifest)
 subprocess.run(argv_list,shell=False,check=True)
 try:subprocess.run([tmux,"wait-for",args.startup_channel],shell=False,check=True,timeout=30)
 except Exception as exc:
  cleanup_session(tmux,args.session);manifest.update({"status":"STARTUP_BARRIER_FAILED","return_code":1,"error":f"{type(exc).__name__}: {exc}"});atomic(root/"launch_manifest.json",manifest);raise
 ready=json.loads((root/"startup_ready.json").read_text());received=json.loads((root/"startup_argv.json").read_text())
 if ready.get("status")!="PASS" or not ready.get("argv_contract_pass"):cleanup_session(tmux,args.session);raise RuntimeError("driver startup barrier report failed")
 if received.get("argc")!=2 or received.get("resolved_run_root")!=str(root):cleanup_session(tmux,args.session);raise RuntimeError("driver argv contract failed")
 manifest.update({"status":"LAUNCHED","return_code":0,"driver_pid":ready["driver_pid"],"startup_ready_path":str((root/"startup_ready.json").resolve()),"startup_ready_sha256":sha(root/"startup_ready.json"),"startup_argv_path":str((root/"startup_argv.json").resolve()),"startup_argv_sha256":sha(root/"startup_argv.json")});atomic(root/"launch_manifest.json",manifest);print(json.dumps(manifest,sort_keys=True));return 0
def parser():
 ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest="mode",required=True);p=sub.add_parser("probe");p.add_argument("--output",required=True);p.add_argument("--expected-run-root",required=True);p.add_argument("--session",required=True);p.add_argument("--completion-channel",required=True);p.set_defaults(func=run_probe);p=sub.add_parser("launch");p.add_argument("--driver",required=True);p.add_argument("--run-root",required=True);p.add_argument("--session",required=True);p.add_argument("--startup-channel",required=True);p.add_argument("--probe-report",required=True);p.set_defaults(func=run_launch);return ap
if __name__=="__main__":
 a=parser().parse_args();raise SystemExit(a.func(a))
