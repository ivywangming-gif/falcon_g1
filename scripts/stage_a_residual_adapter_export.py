#!/usr/bin/env python3
"""Export a residual-adapter checkpoint as a new 575 -> 29 ONNX policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--validation-obs", type=Path, default=None)
    parser.add_argument(
        "--freeze-upper-custom-reference-output", action="store_true",
        help="V4 deployment contract: custom upper reference uses exact PD target with zero adapter residual.",
    )
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    output = args.output.resolve()
    report = args.report.resolve()
    if not checkpoint.is_file():
        raise RuntimeError("CHECKPOINT_MISSING")

    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import onnx
    import torch
    from onnx.reference import ReferenceEvaluator
    from stage_a_onnx_actor_recovery import make_official_actor
    from falcon_g1.stage_a_residual_adapter import FrozenBaseResidualAdapterActor, CombinedResidualAdapterPolicy

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    actor_state = payload.get("actor_model_state_dict")
    if not isinstance(actor_state, dict) or set(actor_state) != {"lower_body", "upper_body"}:
        raise RuntimeError("CHECKPOINT_ACTOR_BRANCHES_INVALID")
    lower_std = float(actor_state["lower_body"].get("custom_action_std", 0.20))
    upper_std = float(actor_state["upper_body"].get("custom_action_std", 0.20))

    lower_base = make_official_actor(15, 0.8)
    upper_base = make_official_actor(14, 0.8)
    lower = FrozenBaseResidualAdapterActor(
        lower_base, 15, (0, 3, 4, 6, 9, 10, 14), custom_action_std=lower_std,
        cancel_base_reference_channels=True,
    )
    upper = FrozenBaseResidualAdapterActor(
        upper_base, 14, tuple(range(14)), custom_action_std=upper_std,
        cancel_base_reference_channels=True,
        freeze_custom_reference_output=bool(args.freeze_upper_custom_reference_output),
    )
    lower.load_state_dict(actor_state["lower_body"], strict=True)
    upper.load_state_dict(actor_state["upper_body"], strict=True)
    policy = CombinedResidualAdapterPolicy(lower, upper).eval()
    lower_indices = torch.nonzero(lower.adapter.output_mask > 0.5, as_tuple=False).flatten().tolist()
    upper_indices = torch.nonzero(upper.adapter.output_mask > 0.5, as_tuple=False).flatten().tolist()

    output.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 575, dtype=torch.float32)
    with torch.no_grad():
        _ = policy(dummy)
    torch.onnx.export(
        policy,
        dummy,
        str(output),
        input_names=["actor_obs"],
        output_names=["action"],
        opset_version=17,
        do_constant_folding=True,
    )

    model = onnx.load(str(output), load_external_data=False)
    io = {
        "inputs": [(item.name, [int(dim.dim_value) for dim in item.type.tensor_type.shape.dim]) for item in model.graph.input],
        "outputs": [(item.name, [int(dim.dim_value) for dim in item.type.tensor_type.shape.dim]) for item in model.graph.output],
    }
    if io != {"inputs": [("actor_obs", [1, 575])], "outputs": [("action", [1, 29])]}:
        raise RuntimeError(f"EXPORTED_ONNX_IO_CONTRACT_FAILED:{io}")

    if args.validation_obs is not None:
        loaded = np.load(args.validation_obs)
        if "actor_obs" not in loaded:
            raise RuntimeError("VALIDATION_OBS_KEY_MISSING")
        observations = np.asarray(loaded["actor_obs"], dtype=np.float32)
        observations = observations[: min(len(observations), 64)]
    else:
        rng = np.random.default_rng(35)
        observations = (0.1 * rng.standard_normal((16, 575))).astype(np.float32)
        # Include both q0/anchor and custom-reference observations in the
        # export check without changing the deployment schema.
        observations[0, 4 * 115 + 39] = 0.1047197551
        observations[0, 4 * 115 + 101:4 * 115 + 115] = np.asarray([
            -0.65781214, 0.01493957, 0.88026395, 1.07577544,
            -0.9443534, 0.27969618, 0.92026982, -0.66130543,
            -0.01574948, -0.88507308, 1.08023655, 0.93746581,
            0.2922923, -0.91661042,
        ], dtype=np.float32)

    with torch.no_grad():
        pytorch_action = policy(torch.from_numpy(observations)).cpu().numpy().astype(np.float32)
    evaluator = ReferenceEvaluator(model)
    onnx_action = np.concatenate(
        [
            np.asarray(evaluator.run(["action"], {"actor_obs": observations[index:index + 1]})[0], dtype=np.float32)
            for index in range(len(observations))
        ],
        axis=0,
    )
    delta = pytorch_action - onnx_action
    denom = float(np.linalg.norm(pytorch_action.reshape(-1)) * np.linalg.norm(onnx_action.reshape(-1)))
    numeric = {
        "MAE": float(np.mean(np.abs(delta))),
        "max_abs": float(np.max(np.abs(delta))),
        "cosine_similarity": float(np.dot(pytorch_action.reshape(-1), onnx_action.reshape(-1)) / denom) if denom else 1.0,
    }
    passed = numeric["MAE"] <= 1.0e-5 and numeric["max_abs"] <= 1.0e-4 and numeric["cosine_similarity"] >= 0.99999
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(clean({
        "status": "PASS" if passed else "FAIL",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_iteration": int(payload.get("iter", -1)),
        "onnx": str(output),
        "onnx_sha256": sha256(output),
        "io": io,
        "numeric_pytorch_vs_exported_onnx": numeric,
        "validation_observations": int(len(observations)),
        "official_onnx_unchanged": True,
        "contract": {
            "actor_obs": 575,
            "actions": 29,
            "lower_adapter_indices": [int(value) for value in lower_indices],
            "upper_adapter_indices": [int(value) for value in upper_indices],
            "lower_adapter_action_bounds": [float(value) for value in lower.adapter.max_action.tolist()],
            "upper_adapter_action_bounds": [float(value) for value in upper.adapter.max_action.tolist()],
            "custom_reference_base_cancellation": True,
            "freeze_upper_custom_reference_output": bool(args.freeze_upper_custom_reference_output),
            "custom_action_std": {"lower": lower_std, "upper": upper_std},
        },
    }), indent=2, sort_keys=True) + "\n")
    print(report.read_text(), flush=True)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
