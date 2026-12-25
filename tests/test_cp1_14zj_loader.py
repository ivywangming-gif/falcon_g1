from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
import sys
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]
import cp1_13r_bootstrap  # noqa: F401,E402

from falcon_g1.cp1_14z_family import CP114ZFamilyStudentActor
from falcon_g1.cp1_14z_loader import inspect_family_checkpoint, load_family_policy_checkpoint


RAW = REPO / "runs/cp1_14zh_lifecycle_20260804_065919/lifecycle_canary/adapter_001/model_1.pt"
WARMUP = REPO / "runs/cp1_14zh_lifecycle_20260804_065919/lifecycle_canary/critic_warmup/model_1.pt"


def test_real_actor_exposes_authoritative_adapter_interface():
    source = (REPO / "src/falcon_g1/cp1_14z_family.py").read_text()
    assert "def family_adapter_modules" in source
    assert "actor.adapters" not in (REPO / "scripts/cp1_14zi_adapter_validator.py").read_text()


@pytest.mark.skipif(not RAW.is_file(), reason="canary raw checkpoint unavailable")
def test_interface_reports_real_modules_and_state_keys():
    report = inspect_family_checkpoint(RAW)
    assert report["adapter_module_names"] == ["stand", "translation", "yaw"]
    assert "actor.stand_adapter.weight" in report["actor_state_dict_keys"]
    assert "actor.translation_adapter.weight" in report["actor_state_dict_keys"]
    assert "actor.yaw_adapter.weight" in report["actor_state_dict_keys"]


@pytest.mark.skipif(not RAW.is_file(), reason="canary raw checkpoint unavailable")
def test_validator_loader_strict_load_and_fingerprint():
    first = load_family_policy_checkpoint(RAW, purpose="validator")
    second = load_family_policy_checkpoint(RAW, purpose="evaluation")
    assert first.report["strict_actor_load_pass"]
    assert first.report["critic_state_load_pass"]
    assert first.report["critic_optimizer_load_pass"]
    torch.manual_seed(1401)
    probe = torch.randn(16, 581) * 0.1
    with torch.inference_mode():
        assert float((first.actor.act_inference(probe) - second.actor.act_inference(probe)).abs().max()) <= 1e-6


@pytest.mark.skipif(not RAW.is_file(), reason="canary raw checkpoint unavailable")
def test_class_id_and_architecture_mismatch_hard_fail(tmp_path):
    payload = torch.load(RAW, map_location="cpu", weights_only=False)
    bad_class = tmp_path / "bad_class.pt"
    payload["policy_class_id"] = "WRONG"
    torch.save(payload, bad_class)
    with pytest.raises(Exception, match="unknown policy class|CLASS_ID"):
        load_family_policy_checkpoint(bad_class, purpose="validator")
    payload = torch.load(RAW, map_location="cpu", weights_only=False)
    payload["architecture_version"] = "WRONG"
    bad_arch = tmp_path / "bad_arch.pt"
    torch.save(payload, bad_arch)
    with pytest.raises(ValueError, match="ARCHITECTURE_VERSION"):
        load_family_policy_checkpoint(bad_arch, purpose="validator")


def test_fail_closed_campaign_and_evaluator_use_loader():
    campaign = (REPO / "scripts/cp1_14zj_campaign.py").read_text()
    evaluator = (REPO / "scripts/cp1_14zg_case_eval.py").read_text()
    assert "CHECKPOINT_VALIDATOR_FAILED" in campaign
    assert "if proc.returncode != 0 or not output.is_file()" in campaign
    assert "evaluation" in campaign
    assert "load_family_policy_checkpoint" in evaluator
    assert "low_lr_branch" not in evaluator


@pytest.mark.skipif(not WARMUP.is_file(), reason="warmup checkpoint unavailable")
def test_warmup_checkpoint_uses_same_loader():
    result = load_family_policy_checkpoint(WARMUP, purpose="validator")
    assert result.report["strict_actor_load_pass"]
    assert result.report["checkpoint_sha256"]
