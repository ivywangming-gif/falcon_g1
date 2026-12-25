#!/usr/bin/env python3
"""Export a Stage-A campaign checkpoint's two recovered FALCON actors.

The resulting ONNX has precisely the deployment interface ``actor_obs:575``
to ``action:29``.  Critics and optimizers remain checkpoint-only training
state and are deliberately absent from the export.
"""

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
    args = parser.parse_args()
    checkpoint, output, report = args.checkpoint.resolve(), args.output.resolve(), args.report.resolve()
    if not checkpoint.is_file():
        raise RuntimeError("CHECKPOINT_MISSING")
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import onnx
    import torch
    from onnx.reference import ReferenceEvaluator
    from stage_a_onnx_actor_recovery import collect_observations, export_bootstrap, make_official_actor, metrics

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    actor_state = payload.get("actor_model_state_dict")
    if not isinstance(actor_state, dict) or set(actor_state) != {"lower_body", "upper_body"}:
        raise RuntimeError("CHECKPOINT_ACTOR_BRANCHES_INVALID")
    lower, upper = make_official_actor(15, 0.8), make_official_actor(14, 0.6)
    lower.load_state_dict(actor_state["lower_body"], strict=True)
    upper.load_state_dict(actor_state["upper_body"], strict=True)
    lower.eval(); upper.eval()
    export_bootstrap(lower, upper, output, torch)
    model = onnx.load(str(output), load_external_data=False)
    io = {
        "inputs": [(item.name, [int(dim.dim_value) for dim in item.type.tensor_type.shape.dim]) for item in model.graph.input],
        "outputs": [(item.name, [int(dim.dim_value) for dim in item.type.tensor_type.shape.dim]) for item in model.graph.output],
    }
    if io != {"inputs": [("actor_obs", [1, 575])], "outputs": [("action", [1, 29])]}:
        raise RuntimeError(f"EXPORTED_ONNX_IO_CONTRACT_FAILED:{io}")
    real, sample_info = collect_observations()
    # The helper retains a raw perturbation matrix for recovery training;
    # export provenance needs only its documented count and generation method.
    sample_info.pop("neighbor", None)
    with torch.no_grad():
        tensor = torch.from_numpy(real)
        pytorch_action = torch.cat((lower.act_inference(tensor), upper.act_inference(tensor)), dim=-1).cpu().numpy().astype(np.float32)
    onnx_action = np.asarray(ReferenceEvaluator(model).run(["action"], {"actor_obs": real})[0], dtype=np.float32)
    numeric = metrics(pytorch_action, onnx_action)
    passed = numeric["MAE"] <= 1.0e-6 and numeric["max_abs"] <= 1.0e-5 and numeric["cosine_similarity"] >= 0.999999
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
        "real_observation_validation": sample_info,
        "critics_exported": False,
        "optimizer_exported": False,
    }), indent=2, sort_keys=True) + "\n")
    print(report.read_text(), flush=True)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
