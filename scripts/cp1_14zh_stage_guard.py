#!/usr/bin/env python3
"""Single synchronous owner of every CP1.14 Isaac worker process."""
from __future__ import annotations
import json,os,select,signal,subprocess,threading,time,traceback
from pathlib import Path
from falcon_g1.cp1_14zg_lifecycle import durable_atomic_json,gpu_processes,last_trace_event,process_group_members,validate_compute_commit
SHUTDOWN_GRACE_TIMEOUT_S=45
SIGTERM_TIMEOUT_S=10
SIGKILL_TIMEOUT_S=10
class StageGuardError(RuntimeError):pass
class GuardSignal(BaseException):pass
def _wait_group_empty(pgid,timeout):
 deadline=time.monotonic()+timeout
 while time.monotonic()<deadline:
  rows=process_group_members(pgid)
  if not rows:return []
  time.sleep(.05)
 return process_group_members(pgid)
def _ensure_group_gone(proc,pgid,sigterm_timeout_s,sigkill_timeout_s):
 sigterm=False;sigkill=False;mode="GRACEFUL"
 if proc.poll() is None:
  os.killpg(pgid,signal.SIGTERM);sigterm=True
  try:proc.wait(timeout=sigterm_timeout_s);mode="FORCED_SIGTERM"
  except subprocess.TimeoutExpired:os.killpg(pgid,signal.SIGKILL);sigkill=True;proc.wait(timeout=sigkill_timeout_s);mode="FORCED_SIGKILL"
 group=_wait_group_empty(pgid,sigkill_timeout_s)
 if group:
  try:os.killpg(pgid,signal.SIGKILL);sigkill=True
  except ProcessLookupError:pass
  group=_wait_group_empty(pgid,sigkill_timeout_s)
 return mode,sigterm,sigkill,group
def run_stage_guard(worker_argv,stage_dir,compute_timeout_s,resolved_env,status_callback=None,active_guard_path=None,injected_failure=None,shutdown_grace_timeout_s=SHUTDOWN_GRACE_TIMEOUT_S,sigterm_timeout_s=SIGTERM_TIMEOUT_S,sigkill_timeout_s=SIGKILL_TIMEOUT_S):
 if threading.current_thread() is not threading.main_thread():raise StageGuardError("STAGE_GUARD_MUST_RUN_ON_MAIN_THREAD")
 stage_dir=Path(stage_dir).resolve();stage_dir.mkdir(parents=True,exist_ok=True);stdout_path=stage_dir/"worker.stdout.log";stderr_path=stage_dir/"worker.stderr.log";proc=None;pgid=None;primary_exception=None;committed=False;compute_valid=False;compute=None;commit=None;cleanup_mode=None;sigterm=False;sigkill=False;group=[];read_fd=None;write_fd=None;old_handlers={}
 def handle_signal(signum,frame):raise GuardSignal(f"stage guard signal {signum}")
 for signum in (signal.SIGTERM,signal.SIGINT):old_handlers[signum]=signal.signal(signum,handle_signal)
 try:
  read_fd,write_fd=os.pipe();args=[str(x) for x in worker_argv]+["--commit-fd",str(write_fd),"--stage-dir",str(stage_dir),"--expected-parent-pid",str(os.getpid())]
  with stdout_path.open("ab",buffering=0) as stdout_file,stderr_path.open("ab",buffering=0) as stderr_file:
   proc=subprocess.Popen(args,shell=False,start_new_session=True,stdout=stdout_file,stderr=stderr_file,close_fds=True,pass_fds=(write_fd,),env=resolved_env);os.close(write_fd);write_fd=None;pgid=os.getpgid(proc.pid);started={"supervisor_pid":os.getpid(),"supervisor_ppid":os.getppid(),"worker_pid":proc.pid,"worker_pgid":pgid,"worker_argv":args,"stdout_path":str(stdout_path),"stderr_path":str(stderr_path),"start_time":time.time(),"compute_timeout_s":compute_timeout_s,"shutdown_grace_timeout_s":shutdown_grace_timeout_s};durable_atomic_json(stage_dir/"supervisor_started.json",started)
   if active_guard_path:durable_atomic_json(active_guard_path,{"stage_guard_pid":os.getpid(),"worker_pid":proc.pid,"worker_pgid":pgid,"stage_dir":str(stage_dir),"active":True})
   if status_callback:status_callback("PROCESS_STARTED",proc.pid,False,False)
   if injected_failure=="raise_after_spawn":raise RuntimeError("INJECTED_SUPERVISOR_RAISE")
   if injected_failure=="system_exit_after_spawn":raise SystemExit("INJECTED_SUPERVISOR_SYSTEM_EXIT")
   if injected_failure=="keyboard_interrupt_after_spawn":raise KeyboardInterrupt("INJECTED_SUPERVISOR_KEYBOARD_INTERRUPT")
   if injected_failure=="sigterm_after_spawn":os.kill(os.getpid(),signal.SIGTERM)
   ready,_,_=select.select([read_fd],[],[],compute_timeout_s)
   if ready:committed=os.read(read_fd,1)==b"C"
   if not committed:raise StageGuardError("COMPUTE_FAILED" if proc.poll() is not None else "COMPUTE_TIMEOUT")
   compute_valid,compute,commit=validate_compute_commit(stage_dir)
   if not compute_valid:raise StageGuardError("COMPUTE_COMMIT_INVALID")
   if status_callback:status_callback("COMPUTE_COMMITTED",proc.pid,True,False)
   try:proc.wait(timeout=shutdown_grace_timeout_s);cleanup_mode="GRACEFUL"
   except subprocess.TimeoutExpired:
    os.killpg(pgid,signal.SIGTERM);sigterm=True
    try:proc.wait(timeout=sigterm_timeout_s);cleanup_mode="FORCED_SIGTERM"
    except subprocess.TimeoutExpired:os.killpg(pgid,signal.SIGKILL);sigkill=True;proc.wait(timeout=sigkill_timeout_s);cleanup_mode="FORCED_SIGKILL"
 except BaseException as exc:
  primary_exception=exc
  try:durable_atomic_json(stage_dir/"supervisor_exception.json",{"exception_type":type(exc).__name__,"error":str(exc),"traceback":traceback.format_exc(),"supervisor_pid":os.getpid(),"worker_pid":proc.pid if proc else None})
  except BaseException:
   with stderr_path.open("a") as stream:traceback.print_exc(file=stream);stream.flush();os.fsync(stream.fileno())
 finally:
  if write_fd is not None:
   try:os.close(write_fd)
   except OSError:pass
  if read_fd is not None:
   try:os.close(read_fd)
   except OSError:pass
  if proc is not None:
   forced_mode,term2,kill2,group=_ensure_group_gone(proc,pgid,sigterm_timeout_s,sigkill_timeout_s);sigterm=sigterm or term2;sigkill=sigkill or kill2
   if cleanup_mode is None or forced_mode!="GRACEFUL":cleanup_mode=forced_mode
  gpu=gpu_processes();trace=last_trace_event(stage_dir/"shutdown_trace.jsonl");returncode=proc.returncode if proc else None;process_exit=proc is not None and returncode is not None;cleanup_valid=proc is not None and committed and compute_valid and process_exit and not group and not gpu and (cleanup_mode!="GRACEFUL" or returncode==0) and primary_exception is None
  cleanup={"cleanup_mode":cleanup_mode,"grace_timeout_s":shutdown_grace_timeout_s,"sigterm_sent":sigterm,"sigkill_sent":sigkill,"return_code":returncode,"process_exit_observed":process_exit,"process_group_empty":not group,"process_group_members":group,"gpu_process_empty":not gpu,"gpu_processes":gpu,"orphan_count":len(group),"shutdown_trace_last_event":trace,"compute_committed":committed,"compute_valid":compute_valid,"cleanup_valid":cleanup_valid,"supervisor_pid":os.getpid(),"worker_pid":proc.pid if proc else None,"worker_pgid":pgid,"primary_exception":type(primary_exception).__name__ if primary_exception else None}
  try:
   durable_atomic_json(stage_dir/"cleanup_result.json",cleanup);stage_pass=cleanup_valid;stage_result={"stage_status":"PASS_GRACEFUL_CLEANUP" if stage_pass and cleanup_mode=="GRACEFUL" else "PASS_FORCED_CLEANUP_AFTER_VALID_COMPUTE_COMMIT" if stage_pass else "STAGE_GUARD_FAILED","compute_status":"PASS" if compute_valid else "FAIL","checkpoint_status":"PASS" if compute_valid else "FAIL","cleanup_status":"PASS" if cleanup_valid else "FAIL","cleanup_mode":cleanup_mode,"process_return_code":returncode,"process_group_empty":not group,"gpu_empty":not gpu,"next_stage_authorized":stage_pass,"worker_pid":proc.pid if proc else None,"worker_pgid":pgid};durable_atomic_json(stage_dir/"stage_result.json",stage_result)
   if active_guard_path:durable_atomic_json(active_guard_path,{"stage_guard_pid":os.getpid(),"worker_pid":proc.pid if proc else None,"worker_pgid":pgid,"stage_dir":str(stage_dir),"active":False,"cleanup_complete":True})
   if status_callback and proc:status_callback("CLEANUP_COMMITTED",proc.pid,committed,cleanup_valid)
  except BaseException:
   with stderr_path.open("a") as stream:traceback.print_exc(file=stream);stream.flush();os.fsync(stream.fileno())
  for signum,handler in old_handlers.items():signal.signal(signum,handler)
 if not cleanup_valid:raise StageGuardError(f"ZH_STAGE_FAILED:{type(primary_exception).__name__ if primary_exception else 'CLEANUP'}")
 return stage_result,compute,cleanup
