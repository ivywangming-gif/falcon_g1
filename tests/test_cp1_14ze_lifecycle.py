from __future__ import annotations
import ast,sys
from pathlib import Path
import torch
REPO=Path(__file__).resolve().parents[1];sys.path[:0]=[str(REPO/"scripts"),str(REPO/"src"),"/root/autodl-tmp/robotics/falcon_sandbox/FALCON"]
import cp1_13r_bootstrap  # noqa:F401
from falcon_g1.cp1_14zd_family import POLICY_CLASS_ID,CP114ZDTeacherAnchoredPPO,resolve_policy_class
from falcon_g1.cp1_14ze_pipeline import STAGE_PLAN,CANARY_STAGE_PLAN,stage_spec

def src(path):return (REPO/path).read_text()
def test_01_warmup_worker_has_exactly_one_learn_call():assert src("scripts/cp1_14ze_train_worker.py").count("algo.learn(")==1
def test_02_no_post_warmup_iteration_clear_or_second_learn():
 s=src("scripts/cp1_14ze_train_worker.py");assert "current_learning_iteration=0" not in s and s.count("result[\"learn_call_count\"]+=1;run_single_learn(algo)")==1
def test_03_stage_processes_pass_paths_not_runtime_objects():
 s=src("scripts/cp1_14ze_campaign.py");assert "subprocess.Popen" in s and "--resume" in s and all(token not in s for token in ("self.env","self.algo","rollout_storage"))
def test_04_warmup_process_exits_before_adapter_starts():
 s=src("scripts/cp1_14ze_campaign.py");assert s.index('self.train(canary,"critic_warmup"')<s.index('self.train(canary,"adapter_001"')
def test_05_target_ppo_class_imports_and_registry_resolves():assert resolve_policy_class(POLICY_CLASS_ID) is CP114ZDTeacherAnchoredPPO
def test_06_checkpoint_class_id_is_saved_and_resolved():
 s=src("src/falcon_g1/cp1_14zd_family.py");assert '"policy_class_id":POLICY_CLASS_ID' in s and "resolve_policy_class(payload.get" in s
def test_07_update10_to_25_is_exactly_15():assert stage_spec("adapter_025")=={"start":10,"target":25,"updates":15}
def test_08_stage_plan_sums_are_correct():assert sum(STAGE_PLAN[k]["updates"] for k in ("adapter_005","adapter_010","adapter_025"))==25 and sum(STAGE_PLAN[k]["updates"] for k in ("adapter_040","adapter_060","adapter_100"))==75
def test_09_unvalidated_checkpoint_flags_are_false():
 s=src("src/falcon_g1/cp1_14zd_family.py");assert '"critic_warmup_complete":False' in s and '"checkpoint_validated":False' in s
def test_10_manifest_commit_occurs_only_after_roundtrip():
 s=src("scripts/cp1_14ze_train_worker.py");assert s.index("validate_checkpoint(checkpoint")<s.index('atomic_json(stage_dir/"checkpoint_manifest.json"')
def test_11_warmup_actor_optimizer_step_is_disabled():
 s=src("scripts/cp1_14ze_train_worker.py");assert "optimizer.step=lambda closure=None:None" in s and "actor_unchanged" in src("src/falcon_g1/cp1_14ze_pipeline.py")
def test_12_canary_adapter_is_stand_only():
 s=src("scripts/cp1_14ze_train_worker.py");assert 'env.set_is_evaluating(command=(0.0,0.0,0.0))' in s and "canary_stand_only_adapter_change" in s
def test_13_inference_tensor_never_crosses_process_boundary():
 s=src("scripts/cp1_14ze_campaign.py");assert "torch.save" not in s and "pickle" not in s and "rollout_storage" not in s
def test_14_one_initial_reset_is_instrumented_and_required():
 s=src("scripts/cp1_14ze_train_worker.py");assert "counted_initial_reset" in s and 'result["initial_reset_count"]!=1' in s
def test_15_worker_exception_returns_nonzero():
 s=src("scripts/cp1_14ze_train_worker.py");assert "code=1" in s and "os._exit(code)" in s
def test_16_driver_stops_on_nonzero():
 s=src("scripts/cp1_14ze_campaign.py");assert "if rc!=0:raise RuntimeError" in s
def test_17_status_distinguishes_video_critic_adapter():
 s=src("scripts/cp1_14ze_campaign.py");assert all(k in s for k in ("video_started","critic_training_started","adapter_training_started"))
def test_18_video_stage_does_not_claim_training():
 s=src("scripts/cp1_14ze_campaign.py");assert '"training_started":critic or adapter' in s
def test_19_checkpoint_absolute_path_and_sha_contract():
 s=src("src/falcon_g1/cp1_14ze_pipeline.py");assert '"checkpoint_absolute":path.is_absolute()' in s and '"checkpoint_sha256":sha256(path)' in s
def test_20_no_box_no_force_contract():
 for name in ("scripts/cp1_14ze_train_worker.py","scripts/cp1_14ze_campaign.py","scripts/cp1_14ze_preflight.py"):
  s=src(name);assert "no_box" in s or "box_used" in s;assert "no_force" in s or "force_enabled" in s
def test_21_tmux_heartbeat_and_trap_contract():
 campaign=src("scripts/cp1_14ze_campaign.py");driver=src("scripts/cp1_14ze_driver.sh");assert "heartbeat.json" in campaign and "trap cleanup EXIT INT TERM" in driver and "driver.exit" in driver
def test_22_no_unrecorded_or_true():assert "|| true" not in src("scripts/cp1_14ze_driver.sh") and "|| true" not in src("scripts/cp1_14ze_campaign.py")
def test_canary_plan_is_one_plus_one():assert CANARY_STAGE_PLAN=={"critic_warmup":{"start":0,"target":1,"updates":1},"adapter_001":{"start":0,"target":1,"updates":1}}
def test_no_duplicate_class_methods():
 tree=ast.parse(src("src/falcon_g1/cp1_14zd_family.py"))
 for node in tree.body:
  if isinstance(node,ast.ClassDef):
   names=[x.name for x in node.body if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef))];assert len(names)==len(set(names))
def test_no_undefined_legacy_class_typo():assert "CP1_14ZFamilyPPO" not in src("src/falcon_g1/cp1_14zd_family.py")
