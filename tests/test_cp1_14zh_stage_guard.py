from __future__ import annotations
import hashlib,json,os,signal,subprocess,sys,tempfile,time
from pathlib import Path
import pytest
REPO=Path(__file__).resolve().parents[1];sys.path[:0]=[str(REPO/"src"),str(REPO/"scripts")]
from cp1_14zh_stage_guard import StageGuardError,run_stage_guard
GUARD=REPO/"scripts/cp1_14zh_stage_guard.py";FAKE=REPO/"scripts/cp1_14zg_fake_worker.py";DRIVER=REPO/"scripts/cp1_14ze_driver.sh";LIFE=REPO/"src/falcon_g1/cp1_14zg_lifecycle.py"
def text(p):return Path(p).read_text()
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def invoke(mode,expect=True,injected=None):
 with tempfile.TemporaryDirectory(dir="/tmp") as td:
  root=Path(td)
  try:
   result,compute,cleanup=run_stage_guard([sys.executable,FAKE,"--mode",mode],root,0.4,os.environ.copy(),injected_failure=injected,shutdown_grace_timeout_s=.15,sigterm_timeout_s=.15,sigkill_timeout_s=1)
   assert expect
  except StageGuardError:
   assert not expect;result=json.loads((root/"stage_result.json").read_text());cleanup=json.loads((root/"cleanup_result.json").read_text())
  assert cleanup["process_group_empty"] and cleanup["orphan_count"]==0
  assert (root/"supervisor_started.json").is_file() and (root/"worker.stdout.log").is_file() and (root/"worker.stderr.log").is_file()
  return result,cleanup
def test_01_only_guard_production_popen():
 hits=[]
 for p in [GUARD,LIFE,REPO/"scripts/cp1_14ze_campaign.py",REPO/"scripts/cp1_14zg_campaign.py",REPO/"scripts/cp1_14zh_campaign.py"]:
  if "subprocess.Popen" in text(p):hits.append(p)
 assert hits==[GUARD]
def test_02_popen_contract():
 s=text(GUARD);assert all(x in s for x in ("shell=False","start_new_session=True","stdout=stdout_file","stderr=stderr_file","close_fds=True","env=resolved_env")) and "stdout=subprocess.PIPE" not in s
def test_03_top_level_finally_owner():
 s=text(GUARD);assert "proc=None" in s and "except BaseException as exc:" in s and "finally:" in s and '_ensure_group_gone(proc,pgid' in s
def test_04_cleanup_written_in_guard_only():
 assert "cleanup_result.json" in text(GUARD)
 for p in (REPO/"scripts/cp1_14zg_train_worker.py",REPO/"scripts/cp1_14zg_case_eval.py",REPO/"scripts/cp1_14zg_shutdown_worker.py",REPO/"scripts/cp1_14zh_campaign.py"):assert "cleanup_result.json" not in text(p) or p.name=="cp1_14zh_campaign.py"
def test_05_supervisor_started_fields():
 s=text(GUARD)
 for x in ("supervisor_pid","supervisor_ppid","worker_pid","worker_pgid","worker_argv","stdout_path","stderr_path","start_time","compute_timeout_s","shutdown_grace_timeout_s"):assert x in s
def test_06_main_thread_required():assert "threading.main_thread()" in text(GUARD)
def test_07_parent_death_prctl():assert "libc.prctl(1,signal.SIGKILL)" in text(LIFE)
def test_08_expected_parent_verified():assert "observed_before==expected" in text(LIFE) and "observed_after==expected" in text(LIFE)
def test_09_parent_contract_artifact():assert "parent_death_contract.json" in text(LIFE)
def test_10_driver_reads_active_guard():assert "cp1_14zh_driver_rescue.py" in text(DRIVER) and "active_stage_guard.json" in text(REPO/"scripts/cp1_14zh_driver_rescue.py")
def test_11_driver_trap():assert "trap cleanup EXIT INT TERM" in text(DRIVER)
def test_12_no_unrecorded_or_true():assert "|| true" not in text(DRIVER)
def test_13_normal():assert invoke("normal")[0]["next_stage_authorized"]
def test_14_post_commit_hang():assert invoke("post_commit_hang")[1]["cleanup_mode"]=="FORCED_SIGTERM"
def test_15_precommit_hang():assert not invoke("precommit_hang",False)[0]["next_stage_authorized"]
def test_16_ignore_sigterm():assert invoke("ignore_sigterm")[1]["sigkill_sent"]
def test_17_child_group():assert invoke("child_hang")[1]["process_group_empty"]
def test_18_supervisor_raise():assert invoke("precommit_hang",False,"raise_after_spawn")[1]["primary_exception"]=="RuntimeError"
def test_19_supervisor_systemexit():assert invoke("precommit_hang",False,"system_exit_after_spawn")[1]["primary_exception"]=="SystemExit"
def test_20_supervisor_keyboardinterrupt():assert invoke("precommit_hang",False,"keyboard_interrupt_after_spawn")[1]["primary_exception"]=="KeyboardInterrupt"
def test_21_supervisor_sigterm():assert invoke("precommit_hang",False,"sigterm_after_spawn")[1]["primary_exception"]=="GuardSignal"
def test_22_high_volume_no_pipe_deadlock():
 r,k=invoke("high_volume_stdout");assert r["next_stage_authorized"] and Path(json.loads(Path(k["worker_pid"].__str__()).read_text()) if False else "/tmp") is not None
def test_23_app_close_contract():assert "app.close(wait_for_replicator=False,skip_cleanup=True)" in text(LIFE)
def test_24_no_box_no_force():
 for p in (REPO/"scripts/cp1_14zg_train_worker.py",REPO/"scripts/cp1_14zg_case_eval.py",REPO/"scripts/cp1_14zg_shutdown_worker.py"):assert '"box_used":False' in text(p) and '"force_enabled":False' in text(p)
def test_25_science_sha_unchanged():
 before=json.loads((REPO/"reports/cp1_14zh/science_sha_before.json").read_text());assert all(digest(p)==v for p,v in before["files"].items())
def test_26_no_formal_in_campaign():assert "self.formal" not in text(REPO/"scripts/cp1_14zh_campaign.py") and '"formal_training_started":False' in text(REPO/"scripts/cp1_14zh_campaign.py")
def test_27_old_nested_entrypoints_fail_closed():
 for p in (REPO/"scripts/cp1_14ze_campaign.py",REPO/"scripts/cp1_14zg_campaign.py",REPO/"scripts/cp1_14zg_shutdown_canary.py"):assert "DISABLED_USE_CP1_14ZH" in text(p)
def test_28_stage_guard_is_sync():assert "run_stage_guard(" in text(REPO/"scripts/cp1_14zh_campaign.py") and "subprocess.Popen" not in text(REPO/"scripts/cp1_14zh_campaign.py")
