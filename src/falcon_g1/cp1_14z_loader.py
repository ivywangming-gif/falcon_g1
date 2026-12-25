"""Authoritative CP1.14Z family-adapter checkpoint loader.

The validator, evaluator, and resume paths all use this module so checkpoint
metadata and actor construction cannot drift between processes.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

REPO = Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
ARCHITECTURE_VERSION = "three Linear(6,512,bias=False) additive first-layer family adapters"
PURPOSES = {"validator", "evaluation", "resume"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _finite(value: Any) -> bool:
    if torch.is_tensor(value):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite(item) for item in value)
    return True


def _state_hash(module: torch.nn.Module) -> str:
    from falcon_g1.cp1_14_native import state_dict_sha256
    return state_dict_sha256(module)


def _resolve_architecture(payload: dict) -> tuple[str, str]:
    explicit = payload.get("architecture_version")
    derived = (payload.get("adapter_metadata") or {}).get("architecture")
    resolved = explicit or derived or payload.get("family_contract_version")
    if resolved != ARCHITECTURE_VERSION:
        raise ValueError(f"FAMILY_ARCHITECTURE_VERSION_MISMATCH: {resolved!r}")
    return str(resolved), "payload.architecture_version" if explicit else "adapter_metadata.architecture"


def _required_payload_fields(payload: dict) -> list[str]:
    required = (
        "student_lower_actor_state_dict", "upper_actor_state_dict",
        "teacher_lower_state_dict", "teacher_upper_state_dict",
        "critic_model_state_dict", "critic_optimizer_state_dict",
        "actor_optimizer_state_dict", "action_std", "iter",
        "observation_schema", "observation_schema_sha256", "module_metadata",
        "logger_contract_version", "policy_class_id", "family_contract_version",
        "adapter_metadata", "adapter_state_dict", "adapter_optimizer_state_dict",
    )
    return [key for key in required if key not in payload]


def _validate_common_metadata(payload: dict) -> tuple[type, dict]:
    from falcon_g1.cp1_14_native import LOGGER_CONTRACT_VERSION
    from falcon_g1.cp1_14zd_family import (
        POLICY_CLASS_ID, TEACHER_ANCHORED_VERSION, resolve_policy_class,
    )

    missing = _required_payload_fields(payload)
    if missing:
        raise ValueError("FAMILY_CHECKPOINT_FIELDS_MISSING: " + ",".join(missing))
    policy_class = resolve_policy_class(payload.get("policy_class_id"))
    if payload.get("policy_class_id") != POLICY_CLASS_ID:
        raise ValueError("FAMILY_POLICY_CLASS_ID_MISMATCH")
    if payload.get("family_contract_version") != TEACHER_ANCHORED_VERSION:
        raise ValueError("FAMILY_CONTRACT_VERSION_MISMATCH")
    if payload.get("checkpoint_role") != "TEACHER_ANCHORED_FAMILY_ADAPTER":
        raise ValueError("FAMILY_CHECKPOINT_ROLE_MISMATCH")
    if payload.get("logger_contract_version") != LOGGER_CONTRACT_VERSION:
        raise ValueError("FAMILY_LOGGER_CONTRACT_VERSION_MISMATCH")
    architecture, source = _resolve_architecture(payload)
    metadata = payload.get("module_metadata") or {}
    if metadata.get("logger_contract_version") != LOGGER_CONTRACT_VERSION:
        raise ValueError("FAMILY_MODULE_LOGGER_METADATA_MISMATCH")
    if metadata.get("family_contract_version") != TEACHER_ANCHORED_VERSION:
        raise ValueError("FAMILY_MODULE_CONTRACT_METADATA_MISMATCH")
    adapter_metadata = payload.get("adapter_metadata") or {}
    if adapter_metadata.get("architecture") != architecture:
        raise ValueError("FAMILY_ADAPTER_ARCHITECTURE_METADATA_MISMATCH")
    if set(adapter_metadata.get("names", ())) != {"stand_adapter", "translation_adapter", "yaw_adapter"}:
        raise ValueError("FAMILY_ADAPTER_NAMES_MISMATCH")
    return policy_class, {"architecture_version": architecture, "architecture_source": source}


def _build_cpu_actor(payload: dict, device: str | torch.device = "cpu"):
    from falcon_g1.cp1_14_native import (
        CP114NativeLowerNetwork, DEFAULT_OFFICIAL_ONNX, load_official_actor,
    )
    from falcon_g1.cp1_14z_family import CP114ZFamilyStudentActor

    official = load_official_actor(DEFAULT_OFFICIAL_ONNX).to(device).eval()
    base = CP114NativeLowerNetwork(official.lower_body).to(device)
    actor = CP114ZFamilyStudentActor(base).to(device).eval()
    actor.load_state_dict(payload["student_lower_actor_state_dict"], strict=True)
    return actor


def _build_critic_models(payload: dict) -> dict[str, torch.nn.Module]:
    from humanoidverse.agents.modules.ppo_modules import PPOCritic
    from omegaconf import OmegaConf

    models = {}
    for key, state in payload["critic_model_state_dict"].items():
        weights = [value for name, value in state.items() if name.endswith(".weight")]
        if len(weights) < 2:
            raise ValueError(f"FAMILY_CRITIC_STATE_INVALID: {key}")
        hidden_dims = [int(value.shape[0]) for value in weights[:-1]]
        output_dim = int(weights[-1].shape[0])
        input_dim = int(weights[0].shape[1])
        config = OmegaConf.create({
            "input_dim": ["critic_obs"],
            "history_length": {"critic_obs": 1},
            "output_dim": [output_dim],
            "layer_config": {"type": "MLP", "hidden_dims": hidden_dims, "activation": "ELU"},
        })
        model = PPOCritic({"critic_obs": input_dim}, config).to("cpu").eval()
        model.load_state_dict(state, strict=True)
        models[key] = model
    return models


def _build_optimizer(actor, payload: dict) -> torch.optim.Optimizer:
    metadata = payload["module_metadata"]["lower_body"]["param_groups"]
    modules = actor.family_adapter_modules()
    groups = []
    for name in ("stand", "translation", "yaw"):
        group_name = f"{name}_adapter"
        groups.append({
            "params": list(modules[name].parameters()),
            "lr": float(metadata[group_name]["lr"]),
            "name": group_name,
        })
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    optimizer.load_state_dict(payload["actor_optimizer_state_dict"]["lower_body"])
    return optimizer


def _validate_frozen_hashes(actor, payload: dict) -> dict[str, bool]:
    from falcon_g1.cp1_14z_family import base_state_sha256

    official = actor
    # The checkpoint contains the authoritative frozen tensors; compare their
    # loaded hashes to the metadata and then compare the family base hash.
    actual = {
        "teacher_lower": _tensor_map_hash(payload["teacher_lower_state_dict"]),
        "teacher_upper": _tensor_map_hash(payload["teacher_upper_state_dict"]),
        "upper": _tensor_map_hash(payload["upper_actor_state_dict"]),
        "base": base_state_sha256(actor.actor),
    }
    expected = {
        "teacher_lower": payload.get("teacher_lower_sha256"),
        "teacher_upper": payload.get("teacher_upper_sha256"),
        "upper": payload.get("upper_actor_sha256"),
        "base": payload.get("base_state_sha256"),
    }
    return {name: actual[name] == expected[name] for name in actual}


def _tensor_map_hash(state: dict) -> str:
    digest = hashlib.sha256()
    for name, value in state.items():
        digest.update(name.encode())
        if torch.is_tensor(value):
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        else:
            digest.update(repr(value).encode())
    return digest.hexdigest()


def inspect_family_checkpoint(checkpoint_path: Path) -> dict:
    path = Path(checkpoint_path).resolve()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    policy_class, architecture = _validate_common_metadata(payload)
    actor = _build_cpu_actor(payload)
    modules = actor.family_adapter_modules()
    return {
        "checkpoint": str(path),
        "checkpoint_sha256": file_sha256(path),
        "checkpoint_size_bytes": path.stat().st_size,
        "payload_keys": sorted(payload),
        "policy_class_id": payload["policy_class_id"],
        "policy_class_path": f"{policy_class.__module__}.{policy_class.__name__}",
        "architecture_version": architecture["architecture_version"],
        "architecture_version_source": architecture["architecture_source"],
        "family_contract_version": payload["family_contract_version"],
        "logger_contract_version": payload["logger_contract_version"],
        "actor_named_modules": [name for name, _ in actor.named_modules()],
        "actor_state_dict_keys": sorted(actor.state_dict()),
        "adapter_module_names": sorted(modules),
        "adapter_state_dict_keys": {name: sorted(module.state_dict()) for name, module in modules.items()},
        "adapter_metadata": payload["adapter_metadata"],
        "module_metadata": payload["module_metadata"],
        "action_std": {name: value.detach().cpu().tolist() for name, value in payload["action_std"].items()},
        "optimizer_param_group_metadata": payload["lower_optimizer_param_groups"],
        "frozen_metadata": {
            key: payload.get(key) for key in (
                "upper_actor_frozen", "upper_optimizer_present", "teacher_lower_frozen",
                "teacher_lower_optimizer_present", "student_lower_optimizer_present",
                "critic_optimizer_present",
            )
        },
    }


@dataclass
class FamilyLoadResult:
    checkpoint_path: Path
    checkpoint_sha256: str
    payload: dict
    actor: Any
    policy_class: type
    purpose: str
    report: dict
    algo: Any = None
    critic_models: dict[str, torch.nn.Module] | None = None
    actor_optimizer: torch.optim.Optimizer | None = None
    critic_optimizers: dict[str, torch.optim.Optimizer] | None = None


def load_family_policy_checkpoint(
    checkpoint_path: Path,
    purpose: str = "validator",
    *,
    algo: Any = None,
    device: str | torch.device = "cpu",
) -> FamilyLoadResult:
    if purpose not in PURPOSES:
        raise ValueError(f"FAMILY_LOAD_PURPOSE_INVALID: {purpose}")
    path = Path(checkpoint_path).resolve()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    policy_class, architecture = _validate_common_metadata(payload)

    if algo is None:
        actor = _build_cpu_actor(payload, device=device)
    else:
        if type(algo) is not policy_class:
            raise TypeError(f"FAMILY_POLICY_CLASS_INSTANCE_MISMATCH: {type(algo).__name__}")
        if algo.module_metadata() != payload["module_metadata"]:
            raise ValueError("FAMILY_MODULE_METADATA_INSTANCE_MISMATCH")
        actor = algo.actors["lower_body"]
        actor.load_state_dict(payload["student_lower_actor_state_dict"], strict=True)
        algo.actors["upper_body"].load_state_dict(payload["upper_actor_state_dict"], strict=True)
        algo.teacher_lower.load_state_dict(payload["teacher_lower_state_dict"], strict=True)
        algo.teacher_upper.load_state_dict(payload["teacher_upper_state_dict"], strict=True)
        if hasattr(algo, "current_learning_iteration"):
            algo.current_learning_iteration = int(payload["iter"])
        if hasattr(algo.env, "cp1_14_update"):
            algo.env.cp1_14_update = int(payload.get("curriculum_stage", payload["iter"]))

    modules = actor.family_adapter_modules()
    if set(modules) != {"stand", "translation", "yaw"}:
        raise ValueError("FAMILY_ADAPTER_MODULE_INTERFACE_MISMATCH")
    if not _finite(payload):
        raise ValueError("FAMILY_CHECKPOINT_NONFINITE")
    if purpose in {"validator", "resume"}:
        actor_optimizer = _build_optimizer(actor, payload)
        critic_models = _build_critic_models(payload)
        critic_optimizers = {}
        rates = payload["module_metadata"]["critic"]["learning_rates"]
        for key, model in critic_models.items():
            optimizer = torch.optim.AdamW(model.parameters(), lr=float(rates[key]), weight_decay=0.0)
            optimizer.load_state_dict(payload["critic_optimizer_state_dict"][key])
            critic_optimizers[key] = optimizer
    else:
        actor_optimizer = None
        critic_models = None
        critic_optimizers = None

    action_std_pass = True
    for key, value in payload["action_std"].items():
        if key not in ("lower_body", "upper_body"):
            action_std_pass = False
            continue
        loaded = actor.std if key == "lower_body" else (algo.actors["upper_body"].std if algo is not None else None)
        if loaded is not None and not torch.equal(loaded.detach().cpu(), value.detach().cpu()):
            action_std_pass = False
    frozen = _validate_frozen_hashes(actor, payload)
    report = {
        "status": "PASS",
        "purpose": purpose,
        "checkpoint": str(path),
        "checkpoint_sha256": file_sha256(path),
        "policy_class_id": payload["policy_class_id"],
        "policy_class_path": f"{policy_class.__module__}.{policy_class.__name__}",
        "architecture_version": architecture["architecture_version"],
        "strict_actor_load_pass": True,
        "action_std_load_pass": action_std_pass,
        "critic_state_load_pass": purpose in {"validator", "resume"},
        "critic_optimizer_load_pass": purpose in {"validator", "resume"},
        "actor_optimizer_load_pass": purpose in {"validator", "resume"},
        "frozen_hashes": frozen,
        "frozen_hash_pass": all(frozen.values()),
        "adapter_module_names": sorted(modules),
        "iter": int(payload["iter"]),
        "adapter_update": int(payload.get("adapter_update", payload["iter"])),
        "logger_contract_version": payload["logger_contract_version"],
        "module_metadata_match": algo is None or algo.module_metadata() == payload["module_metadata"],
    }
    if not action_std_pass or not all(frozen.values()):
        report["status"] = "FAIL"
        raise ValueError("FAMILY_CHECKPOINT_FROZEN_OR_STD_VALIDATION_FAILED")
    return FamilyLoadResult(
        checkpoint_path=path,
        checkpoint_sha256=report["checkpoint_sha256"],
        payload=payload,
        actor=actor,
        policy_class=policy_class,
        purpose=purpose,
        report=report,
        algo=algo,
        critic_models=critic_models,
        actor_optimizer=actor_optimizer,
        critic_optimizers=critic_optimizers,
    )
