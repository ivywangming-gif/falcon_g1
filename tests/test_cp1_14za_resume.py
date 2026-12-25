from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import pytest
import torch
REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/'scripts'),str(REPO/'src'),'/root/autodl-tmp/robotics/falcon_sandbox/FALCON']
import cp1_13r_bootstrap  # noqa:F401
from falcon_g1.cp1_14za_contract import (LOAD_MODE_ADAPTER_RESUME, LOAD_MODE_PARENT_INITIALIZATION,
    MODEL100_SHA, action_fingerprint, adapter_parameter_hashes, build_actor_from_payload,
    canonical_probe, optimizer_step_state, payload_adapter_hashes, validate_adapter_payload)

OLD=REPO/'runs/cp1_14z_family_adapter_20260803_132901'
WORKER=json.loads((OLD/'formal_25/worker_result.json').read_text()); CKPT=Path(WORKER['final_checkpoint']).resolve(); GATE=json.loads((OLD/'evaluations/adapter_25/family_gate.json').read_text())

def payload(): return torch.load(CKPT,map_location='cpu',weights_only=False)

def test_authoritative_adapter25_path_and_sha():
    gate_path=Path(GATE['checkpoint']).resolve(); digest=hashlib.sha256(CKPT.read_bytes()).hexdigest(); assert CKPT.is_file() and gate_path.is_file(); assert digest==WORKER['final_checkpoint_sha256']==GATE['checkpoint_sha256']==hashlib.sha256(gate_path.read_bytes()).hexdigest()

def test_resume_payload_role_parent_and_update():
    c=validate_adapter_payload(payload(),hashlib.sha256(CKPT.read_bytes()).hexdigest()); assert c['checkpoint_role']=='FAMILY_ADAPTER'; assert c['adapter_update']==25; assert c['parent_sha256']==MODEL100_SHA

def test_resume_action_roundtrip_and_nonzero_delta_allowed():
    d=payload(); a=build_actor_from_payload(d); p=canonical_probe(); digest,actions=action_fingerprint(a,p); assert digest; assert torch.isfinite(actions).all(); assert any(torch.count_nonzero(module.weight) for module in a.actor.adapters().values()); assert float(actions.abs().max())>0

def test_adapter_hashes_and_optimizer_steps_restore():
    d=payload(); a=build_actor_from_payload(d); assert adapter_parameter_hashes(a.actor)==payload_adapter_hashes(d); steps=optimizer_step_state(d['adapter_optimizer_state_dict']); assert steps and all(v==500.0 for v in steps.values()); assert d['adapter_update']==25

def test_action_std_and_frozen_hash_metadata():
    d=payload(); assert len(d['action_std']['lower_body'])==15; assert d['adapter_metadata']['base_frozen'] is True; assert d['adapter_metadata']['action_std_frozen'] is True; assert d['base_state_sha256']

def test_parent_checkpoint_cannot_resume_as_adapter():
    parent=torch.load(REPO/'runs/cp1_14s_native_precision_logger_repaired_20260803_053843/formal/model_100.pt',map_location='cpu',weights_only=False)
    with pytest.raises(ValueError): validate_adapter_payload(parent,'parent')

def test_worker_has_distinct_load_modes_and_no_resume_base_gate():
    source=(REPO/'scripts/cp1_14z_train_worker.py').read_text(); assert LOAD_MODE_PARENT_INITIALIZATION in source and LOAD_MODE_ADAPTER_RESUME in source; assert 'resume_action_equivalence_max_abs_error' in source; assert 'CP1.14ZA_RESUME_CONTRACT_FAILED' in source

def test_resume_is_not_ordinary_evaluator_route():
    source=(REPO/'scripts/cp1_14za_campaign.py').read_text(); assert '--load-mode' in source and '--family-adapter' in (REPO/'scripts/cp1_14z_campaign.py').read_text(); assert 'adapter100' in source.lower() and 'auto_adapter100' in source

def test_atomic_absolute_status_contracts_present():
    source=(REPO/'scripts/cp1_14za_campaign.py').read_text(); driver=(REPO/'scripts/cp1_14za_driver.sh').read_text(); assert 'atomic(' in source and 'status.json' in source and 'heartbeat.json' in source; assert 'realpath -m' in driver and '|| true' not in driver


def _base_actions(actor, probe):
    net=actor.actor
    legacy=probe[:,:575]; extra=probe[:,575:]
    with torch.inference_mode():
        first=net.legacy_projection[0](legacy)+net.precision_projection(extra)
        value=net.legacy_projection[1](first)
        for layer in net.legacy_projection[2:]:
            value=layer(value)
    return value


def test_parent_initialization_gate_remains_scoped_and_thresholded():
    source=(REPO/"scripts/cp1_14z_train_worker.py").read_text()
    start=source.rindex("if load_mode == LOAD_MODE_PARENT_INITIALIZATION")
    branch=source[start:source.index("else:",start)]
    assert "init_error<=1e-6" in branch and "CP1.14Z_INITIALIZATION_CONTRACT_FAILED" in branch


def test_nonzero_adapter_is_rejected_by_parent_initialization_threshold():
    actor=build_actor_from_payload(payload()); probe=canonical_probe()
    _,adapted=action_fingerprint(actor,probe)
    assert float((adapted-_base_actions(actor,probe)).abs().max())>1e-6


def test_resume_frozen_hashes_and_parent_path_match_saved_contract():
    from falcon_g1.cp1_14z_family import base_state_sha256
    d=payload(); actor=build_actor_from_payload(d)
    assert base_state_sha256(actor.actor)==d["base_state_sha256"]
    assert d["provenance"]["parent_checkpoint"]==str(REPO/"runs/cp1_14s_native_precision_logger_repaired_20260803_053843/formal/model_100.pt")
    assert all(d[key] for key in ("teacher_lower_sha256","teacher_upper_sha256","upper_actor_sha256"))


def test_resume_critic_state_and_optimizer_are_present_for_both_roles():
    d=payload()
    assert set(d["critic_model_state_dict"])=={"lower_body","upper_body"}
    assert set(d["critic_optimizer_state_dict"])=={"lower_body","upper_body"}
    assert all(d["critic_optimizer_state_dict"][key]["state"] for key in d["critic_optimizer_state_dict"])


def test_only_three_adapters_and_critics_are_trainable_contract():
    d=payload(); actor=build_actor_from_payload(d)
    assert all(not p.requires_grad for p in actor.actor.base_parameters())
    assert all(p.requires_grad for p in actor.actor.adapter_parameters())
    assert not actor.std.requires_grad
    assert d["module_metadata"]["optimizer_registry"]["actor"]==["stand_adapter","translation_adapter","yaw_adapter"]
    assert set(d["module_metadata"]["optimizer_registry"]["critic"])=={"lower_body","upper_body"}


def test_missing_resume_metadata_hard_fails():
    import copy
    for missing in ("family_contract_version","adapter_metadata","critic_optimizer_state_dict"):
        damaged=copy.deepcopy(payload()); damaged.pop(missing)
        with pytest.raises(ValueError):
            validate_adapter_payload(damaged,hashlib.sha256(CKPT.read_bytes()).hexdigest())


def test_detached_telemetry_does_not_change_next_adapter_update():
    def one_update(enabled):
        actor=build_actor_from_payload(payload()); adapter=actor.actor
        optimizer=torch.optim.AdamW([
            {"params":adapter.stand_adapter.parameters(),"lr":1e-4,"name":"stand_adapter"},
            {"params":adapter.translation_adapter.parameters(),"lr":1e-4,"name":"translation_adapter"},
            {"params":adapter.yaw_adapter.parameters(),"lr":1e-4,"name":"yaw_adapter"}],weight_decay=0.0)
        optimizer.load_state_dict(payload()["adapter_optimizer_state_dict"])
        output=adapter(canonical_probe()); loss=output.square().mean(); optimizer.zero_grad(); loss.backward()
        if enabled:
            detached=output.detach()
            _=(float(detached.mean()),float(torch.quantile(detached.abs(),0.99)),float(loss.detach()))
        optimizer.step()
        return adapter_parameter_hashes(adapter)
    assert one_update(False)==one_update(True)
