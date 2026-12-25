#!/usr/bin/env python3
"""No-GPU direct-argv tmux probe for CP1.14 launches."""
from __future__ import annotations
import json,os,subprocess,sys,tempfile
from pathlib import Path
def atomic(path,payload):
 path=Path(path).resolve();path.parent.mkdir(parents=True,exist_ok=True);fd,tmp=tempfile.mkstemp(prefix=path.name+".",dir=path.parent);os.close(fd);Path(tmp).write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n");os.replace(tmp,path)
def main():
 if len(sys.argv)!=4:return 64
 output=Path(sys.argv[1]).resolve();expected=Path(sys.argv[2]).resolve();channel=sys.argv[3]
 received=list(sys.argv);valid=bool(channel) and Path(sys.argv[2]).resolve()==expected and len(received)==4
 atomic(output,{"status":"PASS" if valid else "FAIL","argc":len(sys.argv)-1,"sys_argv":received,"output":str(output),"expected_run_root":str(expected),"run_root_argument":sys.argv[2],"run_root_argument_preserved":str(expected)==sys.argv[2],"cwd":os.getcwd(),"pid":os.getpid(),"parent_pid":os.getppid(),"completion_channel":channel,"gpu_started":False})
 if not valid:return 65
 subprocess.run(["tmux","wait-for","-S",channel],shell=False,check=True)
 return 0
if __name__=="__main__":raise SystemExit(main())
