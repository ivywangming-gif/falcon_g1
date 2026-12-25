from __future__ import annotations
import ast,hashlib,json,subprocess,sys
from pathlib import Path
REPO=Path(__file__).resolve().parents[1];LAUNCHER=REPO/"scripts/cp1_14_tmux_launcher.py";DRIVER=REPO/"scripts/cp1_14ze_driver.sh";PROBE=Path("/tmp/cp1 14 argv probe/argv_probe.json")
def text(path):return Path(path).read_text()
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def test_01_launcher_uses_list_argv():
 s=text(LAUNCHER);assert "argv_list=[" in s and "subprocess.run(argv_list" in s
def test_02_launcher_is_shell_false():assert "subprocess.run(argv_list,shell=False,check=True)" in text(LAUNCHER) and "shell=True" not in text(LAUNCHER)
def test_03_driver_and_root_are_distinct_elements():
 tree=ast.parse(text(LAUNCHER));lists=[n for n in ast.walk(tree) if isinstance(n,ast.List)];assert any(any(isinstance(x,ast.Call) and getattr(x.func,"id",None)=="str" for x in n.elts) and len(n.elts)>=8 for n in lists)
def test_04_space_path_probe_passed():
 d=json.loads(PROBE.read_text());assert d["status"]=="PASS" and d["run_root_argument_preserved"] and " " in d["expected_run_root"] and d["session_residual"] is False
def test_05_driver_requires_exact_argc_two():assert 'if [[ "$#" -ne 2 ]]' in text(DRIVER) and "EXPECTED_EXACTLY_2_ARGUMENTS" in text(DRIVER)
def test_06_startup_barrier_exists():
 s=text(DRIVER);assert 'tmux wait-for -S "$startup_channel"' in s and "startup_ready.json" in text(REPO/"scripts/cp1_14zf_driver_bootstrap.py")
def test_07_barrier_precedes_gpu_campaign():
 s=text(DRIVER);assert s.index('tmux wait-for -S "$startup_channel"')<s.index('cp1_14zg_campaign.py')
def test_08_status_and_heartbeat_precede_barrier():
 s=text(DRIVER);bar=s.index('tmux wait-for -S "$startup_channel"');assert s.index('cp1_14zf_driver_bootstrap.py\" init')<bar and s.index("cp1_14_driver_heartbeat.py")<bar
def test_09_startup_argv_contract_fields():
 s=text(REPO/"scripts/cp1_14zf_driver_bootstrap.py");assert all(x in s for x in ('"argc":2','"argv0"','"argv1"','"resolved_run_root"','"startup_channel"','"driver_pid"','"parent_pid"','"cwd"'))
def test_10_failed_driver_is_not_launched():
 r=subprocess.run([str(DRIVER)],capture_output=True,text=True);assert r.returncode==64 and "EXPECTED_EXACTLY_2_ARGUMENTS" in r.stderr
def test_11_old_failure_run_is_forbidden():assert "cp1_14ze_lifecycle_20260804_014147" in text(LAUNCHER) and "old failure run is forensic" in text(LAUNCHER)
def test_12_new_run_requires_zf_timestamp_prefix():assert "cp1_14zf_lifecycle_" in text(LAUNCHER)
def test_13_probe_has_no_residual_session():assert json.loads(PROBE.read_text())["session_residual"] is False
def test_14_launcher_exception_is_nonzero():
 r=subprocess.run([sys.executable,str(LAUNCHER),"launch","--driver",str(DRIVER),"--run-root",str(REPO/"runs/cp1_14ze_lifecycle_20260804_014147"),"--session","forbidden","--startup-channel","forbidden","--probe-report",str(PROBE)],capture_output=True,text=True);assert r.returncode!=0
def test_15_no_unrecorded_or_true():assert "|| true" not in text(DRIVER) and "|| true" not in text(LAUNCHER)
def test_16_trap_cleans_heartbeat_and_campaign():
 s=text(DRIVER);assert "trap cleanup EXIT INT TERM" in s and 'kill -TERM "$campaign_pid"' in s and 'kill -TERM "$heartbeat_pid"' in s
def test_17_lifecycle_stage_plan_unchanged():
 assert digest(REPO/"src/falcon_g1/cp1_14ze_pipeline.py")=="3e227abb8da9794fc66c97d90d6fa8f107a1c772cf3b464c84939d47c5b91729"
def test_18_policy_reward_lr_sources_unchanged():
 expected={"src/falcon_g1/cp1_14zd_family.py":"4d6346777f8d609f89a5eb76b4411b183c4bd4051fbf890c53168f0215fbb293","scripts/cp1_14ze_train_worker.py":"b8364c17d5d4bea0169f4ab6afc6039c1fbc99c5c39bc4cbf17821242967588e","scripts/cp1_14ze_campaign.py":"4008e653d672394fabe10e7a455fe942378b406e0c90c64d642eee05a52687d4","scripts/cp1_14zd_case_eval.py":"44be9ac9538322c9c55c601cbeadd21f409d1e8b25d00958faab4d2db9b0d5c5"};assert {k:digest(REPO/k) for k in expected}==expected
