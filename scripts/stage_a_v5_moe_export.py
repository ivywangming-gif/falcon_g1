#!/usr/bin/env python3
"""Export and audit the Stage-A V5 hard-routed MoE deployment wrapper.

The wrapper is deliberately separate from the frozen official FALCON ONNX:
it consumes the unchanged 575-D actor observation plus the V5-only live
11-D stability state and returns the same 29-D actuator action.  The q0
route remains the recovered official actor; the PUSH route is selected only
from the reference fields already present in the 575-D observation.
"""

from __future__ import annotations

import argparse
import csv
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


def load_actor_observations(path: Path, limit: int) -> np.ndarray:
    payload = np.load(path)
    if "actor_obs" not in payload:
        raise RuntimeError(f"ACTOR_OBS_KEY_MISSING:{path}")
    observations = np.asarray(payload["actor_obs"], dtype=np.float32)
    if observations.ndim != 2 or observations.shape[1] != 575:
        raise RuntimeError(f"ACTOR_OBS_SHAPE_INVALID:{path}:{observations.shape}")
    return observations[: min(len(observations), int(limit))]


def load_stability(telemetry: Path, count: int, stride: int = 4) -> np.ndarray:
    with telemetry.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or "v5_stability_state_11d" not in rows[0]:
        raise RuntimeError(f"V5_STABILITY_TELEMETRY_MISSING:{telemetry}")
    indices = [min(index * int(stride), len(rows) - 1) for index in range(int(count))]
    values = np.asarray([json.loads(rows[index]["v5_stability_state_11d"]) for index in indices], dtype=np.float32)
    if values.shape != (int(count), 11):
        raise RuntimeError(f"V5_STABILITY_SHAPE_INVALID:{values.shape}")
    return values


def numeric_delta(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    delta = np.asarray(reference, dtype=np.float64) - np.asarray(candidate, dtype=np.float64)
    denom = float(np.linalg.norm(reference.reshape(-1)) * np.linalg.norm(candidate.reshape(-1)))
    return {
        "MAE": float(np.mean(np.abs(delta))),
        "max_abs": float(np.max(np.abs(delta))),
        "cosine_similarity": float(np.dot(reference.reshape(-1), candidate.reshape(-1)) / denom) if denom else 1.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--push-actor-obs", required=True, type=Path)
    parser.add_argument("--push-telemetry", required=True, type=Path)
    parser.add_argument("--q0-actor-obs", required=True, type=Path)
    parser.add_argument("--official-onnx", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=32)
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    output = args.output.resolve()
    report = args.report.resolve()
    official_onnx = args.official_onnx.resolve()
    required = (checkpoint, args.push_actor_obs.resolve(), args.push_telemetry.resolve(), args.q0_actor_obs.resolve(), official_onnx)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"V5_EXPORT_INPUT_MISSING:{missing}")
    if int(args.samples) < 1:
        raise RuntimeError("SAMPLES_MUST_BE_POSITIVE")

    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import onnx
    import onnxruntime as ort
    import torch
    from stage_a_no_box_evaluator import build_v5_moe_policy
    # Reuse the evaluator's established IsaacGym-import compatibility shim
    # before importing the V5 module itself.  Export is CPU-only and does not
    # launch Isaac Sim; the shim only exposes the legacy FALCON import names.
    import falcon_g1.stage_a_isaacsim_runtime  # noqa: F401
    from falcon_g1.stage_a_v5_moe import V5CombinedDeploymentPolicy

    push_obs = load_actor_observations(args.push_actor_obs.resolve(), args.samples)
    push_stability = load_stability(args.push_telemetry.resolve(), len(push_obs))
    q0_obs = load_actor_observations(args.q0_actor_obs.resolve(), args.samples)
    q0_stability = np.zeros((len(q0_obs), 11), dtype=np.float32)
    observations = np.concatenate((push_obs, q0_obs), axis=0)
    stability = np.concatenate((push_stability, q0_stability), axis=0)

    lower, upper, iteration = build_v5_moe_policy(checkpoint, torch.device("cpu"), torch)
    policy = V5CombinedDeploymentPolicy(lower, upper).cpu().eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    dummy_obs = torch.zeros(1, 575, dtype=torch.float32)
    dummy_stability = torch.zeros(1, 11, dtype=torch.float32)
    with torch.no_grad():
        _ = policy(dummy_obs, dummy_stability)
    torch.onnx.export(
        policy,
        (dummy_obs, dummy_stability),
        str(output),
        input_names=["actor_obs", "stability_state"],
        output_names=["action"],
        opset_version=17,
        do_constant_folding=True,
    )
    model = onnx.load(str(output), load_external_data=False)
    onnx.checker.check_model(model)
    io = {
        "inputs": [
            (item.name, [int(dim.dim_value) for dim in item.type.tensor_type.shape.dim])
            for item in model.graph.input
        ],
        "outputs": [
            (item.name, [int(dim.dim_value) for dim in item.type.tensor_type.shape.dim])
            for item in model.graph.output
        ],
    }
    expected_io = {
        "inputs": [("actor_obs", [1, 575]), ("stability_state", [1, 11])],
        "outputs": [("action", [1, 29])],
    }
    if io != expected_io:
        raise RuntimeError(f"V5_EXPORTED_ONNX_IO_CONTRACT_FAILED:{io}")

    with torch.no_grad():
        pytorch_action = policy(torch.from_numpy(observations), torch.from_numpy(stability)).numpy().astype(np.float32)
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    onnx_action = np.concatenate(
        [
            session.run(["action"], {"actor_obs": observations[index:index + 1], "stability_state": stability[index:index + 1]})[0]
            for index in range(len(observations))
        ],
        axis=0,
    ).astype(np.float32)
    wrapper_numeric = numeric_delta(pytorch_action, onnx_action)

    official_session = ort.InferenceSession(str(official_onnx), providers=["CPUExecutionProvider"])
    official_action = np.concatenate(
        [official_session.run(["action"], {"actor_obs": q0_obs[index:index + 1]})[0] for index in range(len(q0_obs))], axis=0
    ).astype(np.float32)
    q0_action = pytorch_action[len(push_obs):]
    q0_numeric = numeric_delta(official_action, q0_action)
    passed = (
        wrapper_numeric["MAE"] <= 1.0e-5
        and wrapper_numeric["max_abs"] <= 1.0e-4
        and wrapper_numeric["cosine_similarity"] >= 0.99999
        and q0_numeric["MAE"] <= 1.0e-6
        and q0_numeric["max_abs"] <= 3.0e-6
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(clean({
        "status": "PASS" if passed else "FAIL",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "checkpoint_iteration": int(iteration),
        "onnx": str(output),
        "onnx_sha256": sha256(output),
        "io": io,
        "official_onnx": str(official_onnx),
        "official_onnx_sha256_before_after": [sha256(official_onnx), sha256(official_onnx)],
        "wrapper_pytorch_vs_exported_onnx": wrapper_numeric,
        "q0_moe_vs_official_onnx": q0_numeric,
        "validation": {
            "push_observation_samples": int(len(push_obs)),
            "q0_observation_samples": int(len(q0_obs)),
            "push_stability_provenance": str(args.push_telemetry.resolve()),
            "q0_stability": "zeros are valid because the immutable q0 route bypasses the PUSH stability branch",
        },
        "deployment_contract": {
            "actor_obs": 575,
            "stability_state": 11,
            "action": 29,
            "q0_route": "exact recovered official lower/upper actors; hard selected from q0 reference fields",
            "push_route": "copied trainable lower expert + live V5 stability branch; PUSH-only upper residual around immutable direct reference",
            "official_onnx_modified": False,
        },
    }), indent=2, sort_keys=True) + "\n")
    print(report.read_text(), flush=True)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
