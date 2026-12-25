#!/usr/bin/env python3
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); rows=[json.loads(x) for x in p.read_text().splitlines() if x.strip()]
mem=[r.get("memory",{}) for r in rows]
checks={"updates":len(rows)==12,"finite":all(r.get("hard_stop")==[] and r.get("runtime_state_detached") and r.get("actor_grad_norm",0)>0 and r.get("critic_grad_norm",0)>0 for r in rows),"memory_fields":all(all(k in m for k in ("allocated","reserved","max_allocated","max_reserved")) for m in mem)}
alloc=[m["allocated"] for m in mem]
checks["plateau"] = len(alloc)==12 and alloc[-1] <= alloc[1] + 512*1024*1024 and not all(alloc[i] > alloc[i-1] for i in range(2,len(alloc)))
out={"status":"PASS" if all(checks.values()) else "FAIL","checks":checks,"allocated":alloc,"reserved":[m.get("reserved") for m in mem],"max_allocated":[m.get("max_allocated") for m in mem],"max_reserved":[m.get("max_reserved") for m in mem]}
Path(sys.argv[2]).write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
if out["status"]!="PASS": sys.exit(1)
