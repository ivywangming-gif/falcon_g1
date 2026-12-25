"""CP1.14ZA adapter-resume contract helpers."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import torch

LOAD_MODE_PARENT_INITIALIZATION = "PARENT_INITIALIZATION"
LOAD_MODE_ADAPTER_RESUME = "ADAPTER_RESUME"
CHECKPOINT_ROLE = "FAMILY_ADAPTER"
ADAPTER_UPDATE = 25
MODEL100_SHA = "c7eb3c581bf750f1d23a6c55fb664c3f45af1518fa8b717a363a345435d687e5"
FAMILY_VERSION = "CP1_14Z_FAMILY_ISOLATED_ADAPTER_V1"
MODEL100_PATH = "/root/autodl-tmp/robotics/falcon-g1-access-push/runs/cp1_14s_native_precision_logger_repaired_20260803_053843/formal/model_100.pt"


def tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def state_dict_sha256_local(state: dict) -> str:
    h = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        h.update(name.encode())
        if torch.is_tensor(value):
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
        else:
            h.update(repr(value).encode())
    return h.hexdigest()


def canonical_probe(device: str | torch.device = "cpu") -> torch.Tensor:
    torch.manual_seed(1400)
    probe = torch.randn(1024, 581, device=device) * 0.1
    commands = ((0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (-0.1, 0.0, 0.0),
                (0.0, 0.0, 0.1), (0.0, 0.0, -0.1), (0.2, 0.0, 0.0),
                (-0.2, 0.0, 0.0), (0.0, 0.0, 0.2), (0.0, 0.0, -0.2))
    for index in range(probe.shape[0]):
        vx, vy, wz = commands[index % len(commands)]
        probe[index, 575 - 115 + 34] = vx
        probe[index, 575 - 115 + 35] = vy
        probe[index, 575 - 115 + 32] = wz
    return probe


def adapter_parameter_hashes(actor) -> dict[str, str]:
    return {name: state_dict_sha256_local(module.state_dict()) for name, module in actor.adapters().items()}


def payload_adapter_hashes(payload: dict) -> dict[str, str]:
    return {name: state_dict_sha256_local(state) for name, state in payload["adapter_state_dict"].items()}


def optimizer_step_state(optimizer_state: dict) -> dict[str, float]:
    return {str(key): float(value["step"].detach().cpu())
            for key, value in optimizer_state.get("state", {}).items() if "step" in value}


def action_fingerprint(actor, probe: torch.Tensor) -> tuple[str, torch.Tensor]:
    with torch.inference_mode():
        actions = actor.act_inference(probe)
    return tensor_sha256(actions), actions.detach().cpu()


def compare_optimizer_state(actual: dict, expected: dict) -> bool:
    return json.dumps(actual, sort_keys=True, default=lambda x: x.tolist() if torch.is_tensor(x) else repr(x)) == json.dumps(expected, sort_keys=True, default=lambda x: x.tolist() if torch.is_tensor(x) else repr(x))


def validate_adapter_payload(payload: dict, checkpoint_sha: str, *, expected_update: int = ADAPTER_UPDATE) -> dict:
    if payload.get("family_contract_version") != FAMILY_VERSION:
        raise ValueError("RESUME_FAMILY_CONTRACT_VERSION_MISMATCH")
    metadata = payload.get("adapter_metadata") or {}
    if metadata.get("architecture") != "three Linear(6,512,bias=False) additive first-layer family adapters":
        raise ValueError("RESUME_ADAPTER_ARCHITECTURE_MISMATCH")
    provenance = payload.get("provenance") or {}
    if provenance.get("parent_checkpoint") != MODEL100_PATH:
        raise ValueError("RESUME_PARENT_PATH_MISMATCH")
    if payload.get("checkpoint_role", CHECKPOINT_ROLE) != CHECKPOINT_ROLE:
        raise ValueError("RESUME_CHECKPOINT_ROLE_MISMATCH")
    if metadata.get("parent_sha256") != MODEL100_SHA:
        raise ValueError("RESUME_PARENT_SHA_MISMATCH")
    if int(payload.get("iter", -1)) != expected_update:
        raise ValueError("RESUME_ADAPTER_UPDATE_MISMATCH")
    if payload.get("adapter_optimizer_state_dict") is None:
        raise ValueError("RESUME_ADAPTER_OPTIMIZER_MISSING")
    if set(payload.get("adapter_state_dict", {})) != {"stand", "translation", "yaw"}:
        raise ValueError("RESUME_ADAPTER_STATE_MISSING")
    if payload.get("base_state_sha256") is None or payload.get("teacher_lower_sha256") is None or payload.get("teacher_upper_sha256") is None or payload.get("upper_actor_sha256") is None:
        raise ValueError("RESUME_FROZEN_HASH_METADATA_MISSING")
    if payload.get("critic_model_state_dict") is None or payload.get("critic_optimizer_state_dict") is None:
        raise ValueError("RESUME_CRITIC_STATE_OR_OPTIMIZER_MISSING")
    if payload.get("checkpoint_sha256") not in (None, checkpoint_sha):
        raise ValueError("RESUME_CHECKPOINT_SHA_MISMATCH")
    return {"checkpoint_role": CHECKPOINT_ROLE, "checkpoint_sha256": checkpoint_sha,
            "parent_sha256": metadata["parent_sha256"], "adapter_update": int(payload["iter"]),
            "adapter_parameter_hashes": payload_adapter_hashes(payload),
            "optimizer_steps": optimizer_step_state(payload["adapter_optimizer_state_dict"]),
            "base_state_sha256": payload["base_state_sha256"],
            "teacher_lower_sha256": payload["teacher_lower_sha256"],
            "teacher_upper_sha256": payload["teacher_upper_sha256"],
            "upper_actor_sha256": payload["upper_actor_sha256"]}

def build_actor_from_payload(payload: dict, device: str | torch.device = "cpu"):
    from falcon_g1.cp1_14_native import CP114NativeLowerNetwork, DEFAULT_OFFICIAL_ONNX, load_official_actor
    from falcon_g1.cp1_14z_family import CP114ZFamilyStudentActor
    official = load_official_actor(DEFAULT_OFFICIAL_ONNX).to(device).eval()
    actor = CP114ZFamilyStudentActor(CP114NativeLowerNetwork(official.lower_body)).to(device).eval()
    actor.load_state_dict(payload["student_lower_actor_state_dict"])
    actor.std.requires_grad_(False)
    return actor
