from __future__ import annotations
import hashlib,json,subprocess,sys
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/"src"),str(REPO/"scripts")]
from falcon_g1.cp1_14zi_reset_contract import ResetContractTracker
class FakeEnv:
    num_envs=4
    def reset_all(self): return self.reset_envs_idx(list(range(self.num_envs)))
    def reset_envs_idx(self,ids): return {"ids":ids}
def test_wrapper_reset_owner_and_no_worker_explicit_reset():
    e=FakeEnv();t=ResetContractTracker(e);t.set_phase("wrapper_init");e.reset_all();e.reset_all();t.set_phase("learn");e.reset_all();e.reset_envs_idx([1]);d=t.payload()
    assert d["wrapper_initial_reset_count"]==1
    assert d["wrapper_duplicate_initial_reset_count"]==1
    assert d["worker_explicit_global_reset_count"]==0
    assert d["learn_global_reset_count"]==1
    assert d["automatic_subenv_reset_count"]==1
    assert d["reset_contract_pass"]
def test_manifest_and_reset_errors_are_distinct():
    worker=(REPO/"scripts/cp1_14zg_train_worker.py").read_text();validator=(REPO/"scripts/cp1_14zi_checkpoint_validator.py").read_text()
    assert "CHECKPOINT_MANIFEST_VALIDATION_FAILED" in validator
    assert "GLOBAL_RESET_OWNERSHIP_CONTRACT_FAILED" not in worker
    assert "ZG_CHECKPOINT_OR_RESET_VALIDATION_FAILED" not in worker
def test_independent_validator_contract_fields():
    s=(REPO/"scripts/cp1_14zi_checkpoint_validator.py").read_text()
    for k in ("MODEL_STATE_LOAD_PASS","CRITIC_STATE_LOAD_PASS","CRITIC_OPTIMIZER_LOAD_PASS","UPDATE_COUNTER_PASS","FROZEN_HASH_PASS","ADAPTER_ZERO_PASS","SCHEMA_PASS","CHECKPOINT_RELOAD_PASS"): assert k in s
def test_raw_commit_is_separate_from_manifest():
    s=(REPO/"scripts/cp1_14zg_train_worker.py").read_text();assert '"checkpoint_raw_saved":True' in s and 'checkpoint_manifest.json' not in s
    assert 'checkpoint_raw_saved' in (REPO/"src/falcon_g1/cp1_14zg_lifecycle.py").read_text()
def test_science_sha_unchanged():
    before=json.loads((REPO/"reports/cp1_14zh/science_sha_before.json").read_text())
    for path,expected in before["files"].items(): assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected

def test_shutdown_guard_source_unchanged_contract():
    s=(REPO/"scripts/cp1_14zh_stage_guard.py").read_text();assert all(x in s for x in ("subprocess.Popen","shell=False","start_new_session=True","stdout=stdout_file","stderr=stderr_file","finally:","cleanup_result.json"))
