#!/usr/bin/env python3
import argparse, json, time, types
from pathlib import Path
import importlib.util
_spec=importlib.util.spec_from_file_location("v12runner", Path(__file__).with_name("s2x_vofa_g1_v12_acquisition_rebuild.py")); _mod=importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)
load_v11, build_env = _mod.load_v11, _mod.build_env

def main():
    p=argparse.ArgumentParser(); p.add_argument('--num-envs',type=int,required=True); p.add_argument('--run-root',type=Path,required=True); a=p.parse_args(); a.run_root.mkdir(parents=True,exist_ok=True)
    t=time.time(); v11=load_v11(); args=types.SimpleNamespace(num_envs=a.num_envs,seed=42); env=build_env(args,'train',a.run_root,v11)
    (a.run_root/'SETUP_COMPLETE').write_text(json.dumps({'num_envs':a.num_envs,'setup_s':time.time()-t}))
    import torch
    obs=env._get_observations(); act=torch.zeros((a.num_envs,11),device=env.device); obs,*_=env.step(act)
    free,total=torch.cuda.mem_get_info()
    payload={'num_envs':a.num_envs,'pass':True,'elapsed_s':time.time()-t,'transitions_per_update':a.num_envs*32,'gpu_memory_free_bytes':int(free),'gpu_memory_total_bytes':int(total),'gpu_memory_allocated_bytes':int(torch.cuda.memory_allocated()),'gpu_memory_reserved_bytes':int(torch.cuda.memory_reserved()),'gpu_memory_max_allocated_bytes':int(torch.cuda.max_memory_allocated())}
    (a.run_root/'RESULT.json').write_text(json.dumps(payload,indent=2))
    print(json.dumps(payload),flush=True)
    # deliberately avoid explicit Kit close; process exit owns this isolated app
if __name__=='__main__': main()
