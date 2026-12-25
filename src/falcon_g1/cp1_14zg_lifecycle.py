"""Durable compute commits and bounded process-group supervision for CP1.14ZG."""
from __future__ import annotations
import hashlib,json,math,os,select,signal,subprocess,time
from pathlib import Path
SHUTDOWN_GRACE_TIMEOUT_S=45
SIGTERM_TIMEOUT_S=10
SIGKILL_TIMEOUT_S=10
def sha256(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as stream:
  for chunk in iter(lambda:stream.read(1024*1024),b""):h.update(chunk)
 return h.hexdigest()
def durable_atomic_json(path,payload):
 path=Path(path).resolve();path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+f".tmp.{os.getpid()}")
 with tmp.open("w") as stream:json.dump(payload,stream,indent=2,sort_keys=True);stream.write("\n");stream.flush();os.fsync(stream.fileno())
 os.replace(tmp,path);fd=os.open(path.parent,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
def durable_trace(path,event,**fields):
 path=Path(path).resolve();path.parent.mkdir(parents=True,exist_ok=True);record={"event":event,"pid":os.getpid(),"timestamp":time.time(),**fields}
 with path.open("a") as stream:stream.write(json.dumps(record,sort_keys=True)+"\n");stream.flush();os.fsync(stream.fileno())
def fsync_file(path):
 path=Path(path).resolve();fd=os.open(path,os.O_RDONLY);os.fsync(fd);os.close(fd);dfd=os.open(path.parent,os.O_DIRECTORY);os.fsync(dfd);os.close(dfd)
def signal_compute_commit(fd):
 if fd is None:return
 os.write(int(fd),b"C");os.close(int(fd))
def finite_tree(value):
 if isinstance(value,float):return math.isfinite(value)
 if isinstance(value,dict):return all(finite_tree(v) for v in value.values())
 if isinstance(value,(list,tuple)):return all(finite_tree(v) for v in value)
 return True
def install_parent_death_contract(expected_parent_pid,stage_dir):
 import ctypes
 expected=int(expected_parent_pid);observed_before=os.getppid();libc=ctypes.CDLL(None,use_errno=True);rc=libc.prctl(1,signal.SIGKILL);observed_after=os.getppid();passed=rc==0 and observed_before==expected and observed_after==expected
 durable_atomic_json(Path(stage_dir)/"parent_death_contract.json",{"worker_pid":os.getpid(),"expected_parent_pid":expected,"observed_parent_pid":observed_after,"observed_parent_pid_before_prctl":observed_before,"pdeathsig":"SIGKILL","prctl_return_code":rc,"contract_pass":passed})
 if not passed:raise RuntimeError("PARENT_DEATH_CONTRACT_FAILED")
def close_runtime(env,app,trace_path):
 durable_trace(trace_path,"BEFORE_ENV_CLOSE")
 if env is not None:
  close=getattr(env,"close",None)
  if callable(close):close()
 durable_trace(trace_path,"AFTER_ENV_CLOSE");durable_trace(trace_path,"BEFORE_APP_CLOSE")
 if app is not None:app.close(wait_for_replicator=False,skip_cleanup=True)
 durable_trace(trace_path,"AFTER_APP_CLOSE");durable_trace(trace_path,"PROCESS_EXIT_REQUESTED")
def process_group_members(pgid):
 output=subprocess.run(["ps","-eo","pid=,pgid=,ppid=,sid=,stat=,cmd="],shell=False,check=False,capture_output=True,text=True).stdout;rows=[]
 for line in output.splitlines():
  fields=line.strip().split(None,5)
  if len(fields)>=5 and int(fields[1])==int(pgid):rows.append(line.strip())
 return rows
def wait_process_group_empty(pgid,timeout_s):
 rows=process_group_members(pgid);pids=[row.split(None,1)[0] for row in rows]
 if pids:
  argv=["timeout",str(timeout_s),"tail"]+[f"--pid={pid}" for pid in pids]+["-f","/dev/null"]
  subprocess.run(argv,shell=False,check=False,capture_output=True,text=True)
 return process_group_members(pgid)
def gpu_processes():return subprocess.run(["nvidia-smi","--query-compute-apps=pid,process_name,used_memory","--format=csv,noheader"],shell=False,check=False,capture_output=True,text=True).stdout.strip()
def last_trace_event(path):
 path=Path(path)
 if not path.is_file():return None
 rows=[line for line in path.read_text().splitlines() if line.strip()]
 return json.loads(rows[-1])["event"] if rows else None
def validate_compute_commit(stage_dir):
 import torch
 stage_dir=Path(stage_dir).resolve();compute=json.loads((stage_dir/"compute_result.json").read_text());commit=json.loads((stage_dir/"stage_compute_committed.json").read_text());checkpoint=Path(compute["checkpoint"]).resolve() if compute.get("checkpoint") else None
 valid=compute.get("compute_status")=="PASS" and compute.get("compute_complete") is True and compute.get("cleanup_complete") is False and (compute.get("checkpoint_validated") is True or compute.get("checkpoint_raw_saved") is True) and compute.get("learn_call_count") in (0,1) and compute.get("finite") is True and commit.get("status")=="PASS" and commit.get("fsync_complete") is True
 if checkpoint:
  valid=valid and checkpoint.is_file() and sha256(checkpoint)==compute.get("checkpoint_sha256");payload=torch.load(checkpoint,map_location="cpu",weights_only=False);valid=valid and all(key in payload for key in ("critic_model_state_dict","critic_optimizer_state_dict","student_lower_actor_state_dict"))
 return valid,compute,commit
def supervise_stage(*args,**kwargs):
 raise RuntimeError("NESTED_SUPERVISOR_DISABLED_USE_CP1_14ZH_STAGE_GUARD")
