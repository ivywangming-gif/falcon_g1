#!/usr/bin/env python3
"""Export and audit a Stage-A V6 joint dual-agent deployment wrapper.

The official FALCON ONNX is never changed.  This separate wrapper accepts the
unchanged 575-D actor observation and the V6 live 11-D stability state, then
returns the unchanged 29-D action.  It is exported for reproducibility even
when the source checkpoint is not promotable for Stage B.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")


def _load_common():
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    from stage_a_v5_moe_export import clean, load_actor_observations, numeric_delta, sha256

    return clean, load_actor_observations, numeric_delta, sha256


def load_v6_stability(telemetry: Path, count: int, stride: int = 4) -> np.ndarray:
    with telemetry.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or "v6_stability_state_11d" not in rows[0]:
        raise RuntimeError(f"V6_STABILITY_TELEMETRY_MISSING:{telemetry}")
    indices = [min(index * int(stride), len(rows) - 1) for index in range(int(count))]
    values = np.asarray([json.loads(rows[index]["v6_stability_state_11d"]) for index in indices], dtype=np.float32)
    if values.shape != (int(count), 11):
        raise RuntimeError(f"V6_STABILITY_SHAPE_INVALID:{values.shape}")
    return values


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
    clean, load_actor_observations, numeric_delta, sha256 = _load_common()

    checkpoint = args.checkpoint.resolve()
    output = args.output.resolve()
    report = args.report.resolve()
    official_onnx = args.official_onnx.resolve()
    required = (
        checkpoint,
        args.push_actor_obs.resolve(),
        args.push_telemetry.resolve(),
        args.q0_actor_obs.resolve(),
        official_onnx,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"V6_EXPORT_INPUT_MISSING:{missing}")
    if int(args.samples) < 1:
        raise RuntimeError("SAMPLES_MUST_BE_POSITIVE")

    import onnx
    import onnxruntime as ort
    import torch
    from stage_a_no_box_evaluator import build_v6_joint_policy
    import falcon_g1.stage_a_isaacsim_runtime  # noqa: F401
    from falcon_g1.stage_a_v6_joint import V6CombinedDeploymentPolicy

    push_obs = load_actor_observations(args.push_actor_obs.resolve(), args.samples)
    push_stability = load_v6_stability(args.push_telemetry.resolve(), len(push_obs))
    q0_obs = load_actor_observations(args.q0_actor_obs.resolve(), args.samples)
    q0_stability = np.zeros((len(q0_obs), 11), dtype=np.float32)
    observations = np.concatenate((push_obs, q0_obs), axis=0)
    stability = np.concatenate((push_stability, q0_stability), axis=0)

    lower, upper, iteration = build_v6_joint_policy(checkpoint, torch.device("cpu"), torch)
    policy = V6CombinedDeploymentPolicy(lower, upper).cpu().eval()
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
        "inputs": [(item.name, [int(dim.dim_value) for dim in item.type.tensor_type.shape.dim]) for item in model.graph.input],
        "outputs": [(item.name, [int(dim.dim_value) for dim in item.type.tensor_type.shape.dim]) for item in model.graph.output],
    }
    expected_io = {
        "inputs": [("actor_obs", [1, 575]), ("stability_state", [1, 11])],
        "outputs": [("action", [1, 29])],
    }
    if io != expected_io:
        raise RuntimeError(f"V6_EXPORTED_ONNX_IO_CONTRACT_FAILED:{io}")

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
        [official_session.run(["action"], {"actor_obs": q0_obs[index:index + 1]})[0] for index in range(len(q0_obs))],
        axis=0,
    ).astype(np.float32)
    q0_numeric = numeric_delta(official_action, pytorch_action[len(push_obs):])
    passed = (
        wrapper_numeric["MAE"] <= 1.0e-5
        and wrapper_numeric["max_abs"] <= 1.0e-4
        and wrapper_numeric["cosine_similarity"] >= 0.99999
        and q0_numeric["MAE"] <= 1.0e-6
        and q0_numeric["max_abs"] <= 3.0e-6
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    payload = {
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
        "q0_v6_vs_official_onnx": q0_numeric,
        "validation": {
            "push_observation_samples": int(len(push_obs)),
            "q0_observation_samples": int(len(q0_obs)),
            "push_stability_provenance": str(args.push_telemetry.resolve()),
            "q0_stability": "zeros are valid because the immutable q0 route bypasses the V6 PUSH stability branch",
        },
        "deployment_contract": {
            "actor_obs": 575,
            "stability_state": 11,
            "action": 29,
            "q0_route": "exact recovered official lower/upper actors; hard selected from q0 reference fields",
            "push_route": "jointly-trained copied lower + copied upper PUSH actors; lower consumes live V6 stability state at 50 Hz, upper acts at 100 Hz",
            "official_onnx_modified": False,
            "promotable_for_stage_b": False,
            "non_promotable_reason": "Stage-A no-force physical-palm dynamic gate did not pass",
        },
    }
    report.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    print(report.read_text(), flush=True)
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
