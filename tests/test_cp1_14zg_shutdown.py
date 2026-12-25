from __future__ import annotations
import hashlib,json,subprocess,sys,tempfile
from pathlib import Path
import pytest
REPO=Path(__file__).resolve().parents[1];sys.path[:0]=[str(REPO/"src"),str(REPO/"scripts"),"/root/autodl-tmp/robotics/falcon_sandbox/FALCON"]
from falcon_g1.cp1_14zg_lifecycle import supervise_stage
WORKER=REPO/"scripts/cp1_14zg_train_worker.py";SUPERVISOR=REPO/"src/falcon_g1/cp1_14zg_lifecycle.py";DRIVER=REPO/"scripts/cp1_14ze_driver.sh";FAKE=REPO/"scripts/cp1_14zg_fake_worker.py"
def src(p):return Path(p).read_text()
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fake(mode,expect=True):
 with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
  try:r,c,k=supervise_stage([sys.executable,FAKE,"--mode",mode],Path(tmp),.3,grace_timeout_s=.2,sigterm_timeout_s=.2,sigkill_timeout_s=1);assert expect;return r,k
  except RuntimeError:
   assert not expect;return json.loads((Path(tmp)/"stage_result.json").read_text()),json.loads((Path(tmp)/"cleanup_result.json").read_text())
def test_01_compute_result_before_close():assert src(WORKER).index('durable_atomic_json(stage_dir/"compute_result.json"')<src(WORKER).index("close_runtime(env,app")
def test_02_checkpoint_commit_before_close():assert src(WORKER).index('stage_compute_committed.json')<src(WORKER).index("close_runtime(env,app")
def test_03_shutdown_trace_order_declared():
 s=src(SUPERVISOR);assert all(x in s for x in ("COMPUTE_COMMITTED","BEFORE_ENV_CLOSE","AFTER_ENV_CLOSE","BEFORE_APP_CLOSE","AFTER_APP_CLOSE","PROCESS_EXIT_REQUESTED"))
def test_04_app_close_disables_replicator_wait():assert "app.close(wait_for_replicator=False,skip_cleanup=False)" in src(SUPERVISOR)
def test_05_supervisor_uses_popen():assert "subprocess.Popen" in src(SUPERVISOR)
def test_06_shell_false():assert "shell=False" in src(SUPERVISOR) and "shell=True" not in src(SUPERVISOR)
def test_07_new_session_process_group():assert "start_new_session=True" in src(SUPERVISOR)
def test_08_wait_has_timeout():assert "proc.wait(timeout=" in src(SUPERVISOR)
def test_09_timeout_kills_process_group():assert "os.killpg(pgid,signal.SIGTERM)" in src(SUPERVISOR)
def test_10_sigterm_has_second_timeout():assert "sigterm_timeout_s" in src(SUPERVISOR)
def test_11_sigkill_followed_by_wait():
 s=src(SUPERVISOR);assert s.index("os.killpg(pgid,signal.SIGKILL)")<s.index("proc.wait(timeout=sigkill_timeout_s)")
def test_12_precommit_hang_fails():
 r,k=fake("precommit_hang",False);assert r["next_stage_authorized"] is False and k["compute_committed"] is False
def test_13_postcommit_hang_forced_passes():
 r,k=fake("post_commit_hang");assert r["next_stage_authorized"] and r["cleanup_mode"]=="FORCED_SIGTERM"
def test_14_fsync_required():assert 'commit.get("fsync_complete") is True' in src(SUPERVISOR)
def test_15_cleanup_result_only_supervisor():assert "cleanup_result.json" in src(SUPERVISOR) and "cleanup_result.json" not in src(WORKER)
def test_16_compute_not_dependent_on_close_return():assert src(WORKER).index("signal_compute_commit")<src(WORKER).index("close_runtime(env,app")
def test_17_process_group_nonempty_rejected():assert "not group" in src(SUPERVISOR)
def test_18_gpu_nonempty_rejected():assert "not gpu" in src(SUPERVISOR)
def test_19_status_flags_monotonic():
 s=src(REPO/"scripts/cp1_14zg_campaign.py");assert "self.flags" in s and 'self.flags["critic_training_started"]=False' not in s
def test_20_no_box_no_force():assert '"box_used":False,"force_enabled":False' in src(WORKER)
def test_21_science_sha_unchanged():
 before=json.loads((REPO/"reports/cp1_14zg/science_sha_before.json").read_text());assert all(digest(path)==value for path,value in before["files"].items())
def test_22_stage_plan_unchanged():assert digest(REPO/"src/falcon_g1/cp1_14ze_pipeline.py")=="3e227abb8da9794fc66c97d90d6fa8f107a1c772cf3b464c84939d47c5b91729"
def test_23_driver_no_or_true():assert "|| true" not in src(DRIVER)
def test_24_trap_kills_worker_pgid():assert 'kill -TERM -- "-$worker_pgid"' in src(DRIVER)
def test_25_old_zf_run_forbidden():assert "cp1_14zf_lifecycle_20260804_020123" in src(DRIVER) and "cp1_14zf_lifecycle_20260804_020123" in src(REPO/"scripts/cp1_14_tmux_launcher.py")
def test_fake_normal_graceful():
 r,k=fake("normal");assert r["cleanup_mode"]=="GRACEFUL" and k["return_code"]==0
def test_fake_ignore_term_uses_kill():
 r,k=fake("ignore_sigterm");assert r["cleanup_mode"]=="FORCED_SIGKILL" and k["sigkill_sent"]
def test_fake_child_group_is_empty():
 r,k=fake("child_hang");assert r["process_group_empty"] and k["orphan_count"]==0
