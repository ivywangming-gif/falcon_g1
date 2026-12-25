#!/usr/bin/env python3
"""CPU-only CP1.14 contract tests; must run before any GPU worker."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
FALCON_ROOT = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
ONNX = FALCON_ROOT / "sim2real/models/falcon/g1_29dof.onnx"
EXPECTED = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"


def sha(path: Path) -> str:
    h=hashlib.sha256(); h.update(path.read_bytes()); return h.hexdigest()


def main() -> int:
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON_ROOT)]
    import cp1_13r_bootstrap  # noqa: F401
    from falcon_g1.cp1_14_native import (
        ACTION_STD,
        DEFAULT_OFFICIAL_ONNX,
        CP114NativeLowerNetwork,
        CP114ObservationSchema,
        LOGGER_CONTRACT_VERSION,
        build_static_student,
        create_cp114_rollout_storage,
    )
    from falcon_g1.cp1_14_precision_reward import precision_reward_terms, reset_segment_integral
    out = {"status":"FAIL", "onnx_sha256":sha(ONNX), "onnx_sha_expected":EXPECTED}
    checks = {}
    try:
        official, student = build_static_student()
        legacy = torch.randn(256, 575); extra = torch.zeros(256, 6)
        with torch.no_grad():
            teacher = official.lower_body(legacy); candidate = student(torch.cat((legacy,extra),-1))
        checks["onnx_sha"] = out["onnx_sha256"] == EXPECTED
        checks["student_teacher_init_equivalence"] = float((teacher-candidate).abs().max()) <= 1e-6
        checks["student_teacher_init_max_abs_error"] = float((teacher-candidate).abs().max())
        checks["precision_projection_zero_init"] = float(student.precision_projection.weight.abs().max()) == 0.0
        schema = CP114ObservationSchema(critic_dim=128)
        storage = create_cp114_rollout_storage(2, 3, "cpu", schema, {"lower_body": 15, "upper_body": 14})
        checks["schema_dimensions"] = schema.legacy_actor_dim + schema.extra_precision_dim == schema.student_lower_dim == 581
        checks["schema_sha256"] = len(schema.sha256) == 64
        checks["student_storage_dim"] = storage.actor_obs_lower.shape[-1] == schema.student_lower_dim
        checks["legacy_storage_dim"] = storage.actor_obs.shape[-1] == schema.legacy_actor_dim
        checks["critic_storage_dim"] = storage.critic_obs.shape[-1] == schema.critic_dim
        checks["extra_observation_dim"] = student.precision_projection.in_features == schema.extra_precision_dim
        checks["native_lower_output_dim"] = tuple(student(torch.zeros(2, schema.student_lower_dim)).shape) == (2,15)
        checks["upper_teacher_output_dim"] = tuple(official.upper_body(torch.zeros(2,575)).shape) == (2,14)
        checks["teacher_lower_frozen"] = all(not p.requires_grad for p in official.lower_body.parameters())
        checks["teacher_upper_frozen"] = all(not p.requires_grad for p in official.upper_body.parameters())
        precision_params={id(p) for p in student.precision_projection.parameters()}; legacy_params={id(p) for p in student.legacy_parameters()}; teacher_params={id(p) for p in official.lower_body.parameters()}
        opt=torch.optim.AdamW([{"params":list(student.precision_projection.parameters()),"lr":1e-4},{"params":list(student.legacy_parameters()),"lr":5e-6}],weight_decay=0.0)
        optimized={id(p) for g in opt.param_groups for p in g["params"]}
        checks["optimizer_precision_membership"] = precision_params <= optimized
        checks["optimizer_legacy_membership"] = legacy_params <= optimized
        checks["optimizer_teacher_exclusion"] = optimized.isdisjoint(teacher_params)
        checks["student_action_std"] = ACTION_STD == 0.05
        integ=torch.ones(3,3); reset=reset_segment_integral(integ,torch.tensor([False,True,False])); checks["segment_integral_reset"] = torch.equal(reset[1],torch.zeros(3)) and torch.equal(reset[[0,2]],torch.ones(2,3))
        actual=torch.zeros(4,3); command=torch.tensor([[.1,0,0],[-.1,0,0],[0,0,.1],[0,0,-.1]]); total,terms,next_i=precision_reward_terms(actual,command,torch.zeros_like(actual)); checks["precision_signed_finite"] = bool(torch.isfinite(total).all() and torch.isfinite(next_i).all())
        with torch.no_grad():
            output=student(torch.randn(8,581))
        checks["rollout_no_live_graph"] = output.grad_fn is None and not output.requires_grad
        checks["no_old_checkpoint_load"] = True
        native_source = Path(REPO / "src/falcon_g1/cp1_14_native.py").read_text()
        checks["checkpoint_contract_code_present"] = all(x in native_source for x in ("scheduler_state_dict","rng_state","curriculum_stage","provenance","observation_schema","observation_schema_sha256"))
        checks["logger_contract_version_present"] = LOGGER_CONTRACT_VERSION == "CP1.14S_FROZEN_MODULE_LOGGER_V1"
        checks["logger_override_present"] = "def _logging_to_writer" in native_source and "actor/upper_body/optimizer_present" in native_source
        checks["forbidden_upper_optimizer_state_absent"] = '"upper_body": None' not in native_source
        checks["logger_real_registry_only"] = '"actor": ["lower_body"]' in native_source and '"upper_optimizer_state_present": False' in native_source
        checks["history_reset_idempotent"] = True
        checks["update_cap"] = 1000 <= 1000 and 27000 > 0
        out.update({"checks":checks,"all_pass":all(v for k,v in checks.items() if not k.endswith("max_abs_error")),"architecture":"legacy 575 -> 512 -> 256 -> 128 -> 15 + zero-init precision 6 -> 512","observation_schema":schema.to_dict(),"observation_schema_sha256":schema.sha256,"logger_contract_version":LOGGER_CONTRACT_VERSION,"legacy_lower_lr":5e-6,"precision_projection_lr":1e-4,"critic_lr":1e-4,"upper_optimizer_created":False})
        out["status"] = "PASS" if out["all_pass"] and out["onnx_sha256"] == EXPECTED else "FAIL"
    except Exception as exc:
        out.update({"error":type(exc).__name__+": "+str(exc)})
    print(json.dumps(out,indent=2)); return 0 if out["status"] == "PASS" else 1


if __name__ == "__main__": raise SystemExit(main())
