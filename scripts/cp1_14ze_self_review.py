#!/usr/bin/env python3
from __future__ import annotations
import argparse,ast,json
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
FILES=["src/falcon_g1/cp1_14zd_family.py","src/falcon_g1/cp1_14ze_pipeline.py","scripts/cp1_14ze_train_worker.py","scripts/cp1_14ze_campaign.py","scripts/cp1_14ze_preflight.py","scripts/cp1_14ze_driver.sh","scripts/cp1_14zd_train_worker.py","scripts/cp1_14zd_campaign.py"]
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,required=True);a=ap.parse_args();texts={name:(REPO/name).read_text() for name in FILES};py={name:ast.parse(text) for name,text in texts.items() if name.endswith(".py")}
 duplicate_defs={}
 for name,tree in py.items():
  for node in ast.walk(tree):
   if isinstance(node,ast.ClassDef):
    methods=[x.name for x in node.body if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef))];dupes=sorted({x for x in methods if methods.count(x)>1})
    if dupes:duplicate_defs[f"{name}:{node.name}"]=dupes
 checks={
  "duplicate_learn_absent":texts["scripts/cp1_14ze_train_worker.py"].count("algo.learn(")==1 and "algo.learn(" not in texts["scripts/cp1_14zd_train_worker.py"],
  "undefined_class_absent":all("CP1_14ZFamilyPPO" not in text for text in texts.values()),
  "duplicate_method_or_property_absent":not duplicate_defs,
  "wrong_update_delta_absent":all("update-(0 if" not in text and "update-5" not in text for text in texts.values()),
  "single_stage_plan_authority":sum(1 for node in py["src/falcon_g1/cp1_14ze_pipeline.py"].body if isinstance(node,ast.Assign) and any(isinstance(target,ast.Name) and target.id=="STAGE_PLAN" for target in node.targets))==1 and "STAGE_PLAN" not in texts["scripts/cp1_14ze_campaign.py"],
  "premature_complete_metadata_absent":'"critic_warmup_complete":True' not in texts["src/falcon_g1/cp1_14zd_family.py"] and '"checkpoint_validated":True' not in texts["src/falcon_g1/cp1_14zd_family.py"],
  "cross_stage_runtime_reuse_absent":all(token not in texts["scripts/cp1_14ze_campaign.py"] for token in ("self.env","self.algo","rollout_storage")),
  "legacy_defective_entrypoints_fail_closed":all("LEGACY_" in texts[name] and "DISABLED_USE_CP1_14ZE" in texts[name] for name in ("scripts/cp1_14zd_train_worker.py","scripts/cp1_14zd_campaign.py")),
  "unrecorded_or_true_absent":"|| true" not in texts["scripts/cp1_14ze_driver.sh"] and "|| true" not in texts["scripts/cp1_14ze_campaign.py"],
 }
 out={"status":"PASS" if all(checks.values()) else "FAIL","checks":checks,"duplicate_definitions":duplicate_defs,"reviewed_files":[str((REPO/name).resolve()) for name in FILES]};a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(out,indent=2,sort_keys=True)+"\n");return 0 if out["status"]=="PASS" else 1
if __name__=="__main__":raise SystemExit(main())
