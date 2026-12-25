from __future__ import annotations
import json,traceback
from pathlib import Path
class ResetContractTracker:
    """Classify global wrapper resets separately from learn/sub-environment resets."""
    def __init__(self,env):
        self.env=env;self.phase="before_wrapper";self.events=[];self.wrapper_calls=0;self.wrapper_initial_reset_count=0;self.wrapper_duplicate_initial_reset_count=0;self.worker_explicit_global_reset_count=0;self.learn_global_reset_count=0;self.automatic_subenv_reset_count=0
        self._reset_all=env.reset_all;self._reset_envs_idx=getattr(env,"reset_envs_idx",None)
        env.reset_all=self._tracked_reset_all
        if callable(self._reset_envs_idx):env.reset_envs_idx=self._tracked_reset_envs_idx
    def _event(self,kind,source,**extra):
        self.events.append({"kind":kind,"source":source,"phase":self.phase,"stack":[f"{x.filename}:{x.lineno} {x.name}" for x in traceback.extract_stack(limit=10)][:-1],**extra})
    def _tracked_reset_all(self,*args,**kwargs):
        self.wrapper_calls+=1
        source="wrapper_constructor_reset" if self.phase=="wrapper_init" else "learn_reset_all" if self.phase=="learn" else "worker_explicit_reset_all" if self.phase=="worker_explicit" else "other_reset_all"
        if self.phase=="wrapper_init":
            if self.wrapper_initial_reset_count==0:self.wrapper_initial_reset_count=1
            else:self.wrapper_duplicate_initial_reset_count+=1
        elif self.phase=="learn":self.learn_global_reset_count+=1
        elif self.phase=="worker_explicit":self.worker_explicit_global_reset_count+=1
        self._event("GLOBAL_RESET_ALL",source,call_index=self.wrapper_calls)
        return self._reset_all(*args,**kwargs)
    def _tracked_reset_envs_idx(self,env_ids,*args,**kwargs):
        try:count=int(env_ids.numel())
        except Exception:
            try:count=len(env_ids)
            except Exception:count=-1
        total=int(getattr(self.env,"num_envs",-2))
        if self.phase=="learn" and count>=0 and count!=total:self.automatic_subenv_reset_count+=1;kind="AUTOMATIC_SUBENV_RESET"
        else:kind="RESET_ENVS_IDX"
        self._event(kind,"env.reset_envs_idx",env_count=count,total_envs=total)
        return self._reset_envs_idx(env_ids,*args,**kwargs)
    def set_phase(self,phase):self.phase=phase
    def payload(self):
        return {"wrapper_initial_reset_count":self.wrapper_initial_reset_count,"wrapper_reset_all_calls":self.wrapper_calls,"wrapper_duplicate_initial_reset_count":self.wrapper_duplicate_initial_reset_count,"worker_explicit_global_reset_count":self.worker_explicit_global_reset_count,"learn_global_reset_count":self.learn_global_reset_count,"automatic_subenv_reset_count":self.automatic_subenv_reset_count,"global_initial_reset_owner":"wrapper" if self.wrapper_initial_reset_count else "worker","reset_contract_pass":self.wrapper_initial_reset_count==1 and self.worker_explicit_global_reset_count==0,"events":self.events}
    def write(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_name(path.name+".tmp");tmp.write_text(json.dumps(self.payload(),indent=2,sort_keys=True)+"\n");tmp.replace(path)
