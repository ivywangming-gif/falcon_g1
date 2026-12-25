#!/usr/bin/env python3
"""Recover the two official FALCON actors directly from the frozen ONNX graph.

This is intentionally an actor-only bootstrap artifact.  It does not claim an
official critic, optimizer, or training iteration, and it never writes the
source ONNX.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
OFFICIAL_ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
EXPECTED_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
SOURCE_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
OBS_SOURCES = (
    REPO / "runs/cp1_6_preprocessing_isaaclab/forward025_seed101/isaaclab_observations.npz",
    REPO / "runs/cp1_6_preprocessing_isaaclab/forward025_seed202/isaaclab_observations.npz",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_safe(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def node_attributes(node, onnx) -> dict[str, Any]:
    return {item.name: onnx.helper.get_attribute_value(item) for item in node.attribute}


def recover_branch(final_tensor: str, producers: dict[str, Any], initializers: dict[str, Any], onnx) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Walk backwards from one concat input and validate Gemm/ELU connectivity."""
    backwards: list[dict[str, Any]] = []
    tensor = final_tensor
    expected = ("Gemm", "Elu", "Gemm", "Elu", "Gemm", "Elu", "Gemm")
    for op in expected:
        if tensor not in producers:
            raise RuntimeError(f"ONNX_TOPOLOGY_MISSING_PRODUCER:{op}:{tensor}")
        node = producers[tensor]
        if node.op_type != op:
            raise RuntimeError(f"ONNX_TOPOLOGY_EXPECTED_{op}_GOT_{node.op_type}:{node.name}")
        backwards.append({"op": node.op_type, "name": node.name, "inputs": list(node.input), "output": tensor})
        tensor = node.input[0]
    if tensor != "actor_obs":
        raise RuntimeError(f"ONNX_BRANCH_DOES_NOT_START_AT_ACTOR_OBS:{tensor}")
    forward = list(reversed(backwards))
    linear_specs: list[dict[str, Any]] = []
    for index, item in enumerate(forward):
        if item["op"] != "Gemm":
            continue
        inputs = item["inputs"]
        if len(inputs) != 3 or inputs[1] not in initializers or inputs[2] not in initializers:
            raise RuntimeError(f"ONNX_GEMM_PARAMETER_CONNECTIVITY_INVALID:{item['name']}")
        node = producers[item["output"]]
        attrs = node_attributes(node, onnx)
        if int(attrs.get("transB", 0)) != 1:
            raise RuntimeError(f"ONNX_GEMM_TRANSPOSE_CONTRACT_INVALID:{item['name']}")
        linear_specs.append({
            "linear_index": len(linear_specs),
            "node": item["name"],
            "weight": inputs[1],
            "bias": inputs[2],
            "weight_shape": list(initializers[inputs[1]].shape),
            "bias_shape": list(initializers[inputs[2]].shape),
            "transB": 1,
        })
    if len(linear_specs) != 4:
        raise RuntimeError(f"ONNX_BRANCH_LINEAR_COUNT_INVALID:{len(linear_specs)}")
    return forward, linear_specs


def make_official_actor(action_dim: int, init_noise_std: float):
    from omegaconf import OmegaConf
    from humanoidverse.agents.modules.ppo_modules import PPOActor

    module_config = OmegaConf.create({
        "input_dim": ["actor_obs"],
        "history_length": {"actor_obs": 5},
        "output_dim": [int(action_dim)],
        "layer_config": {
            "type": "MLP",
            "hidden_dims": [512, 256, 128],
            "activation": "ELU",
        },
    })
    actor = PPOActor({"actor_obs": 115}, module_config, int(action_dim), float(init_noise_std))
    if actor.actor.input_dim != 575 or actor.actor.output_dim != action_dim:
        raise RuntimeError(f"OFFICIAL_PPOACTOR_DIMENSION_MISMATCH:{actor.actor.input_dim}:{actor.actor.output_dim}")
    return actor


def copy_branch_weights(actor, linear_specs: list[dict[str, Any]], initializers: dict[str, Any], torch) -> list[dict[str, Any]]:
    target_layers = [layer for layer in actor.actor.module if isinstance(layer, torch.nn.Linear)]
    if len(target_layers) != 4:
        raise RuntimeError(f"OFFICIAL_PPOACTOR_LINEAR_COUNT_INVALID:{len(target_layers)}")
    copied: list[dict[str, Any]] = []
    for layer, spec in zip(target_layers, linear_specs):
        weight = torch.from_numpy(np.asarray(initializers[spec["weight"]]).copy())
        bias = torch.from_numpy(np.asarray(initializers[spec["bias"]]).copy())
        if tuple(layer.weight.shape) != tuple(weight.shape) or tuple(layer.bias.shape) != tuple(bias.shape):
            raise RuntimeError(f"ONNX_TORCH_LAYER_SHAPE_MISMATCH:{spec['node']}")
        with torch.no_grad():
            layer.weight.copy_(weight)
            layer.bias.copy_(bias)
        copied.append({
            **spec,
            "torch_weight": f"actor_module.module.{2 * spec['linear_index']}.weight",
            "torch_bias": f"actor_module.module.{2 * spec['linear_index']}.bias",
        })
    return copied


def metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    delta = np.asarray(candidate, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    absolute = np.abs(delta)
    left = np.asarray(reference, dtype=np.float64).reshape(-1)
    right = np.asarray(candidate, dtype=np.float64).reshape(-1)
    denom = max(float(np.linalg.norm(left) * np.linalg.norm(right)), 1.0e-30)
    return {
        "MAE": float(np.mean(absolute)),
        "RMSE": float(np.sqrt(np.mean(np.square(delta)))),
        "max_abs": float(np.max(absolute)),
        "cosine_similarity": float(np.dot(left, right) / denom),
        "per_action_max_abs": [float(x) for x in np.max(absolute, axis=0)],
    }


def collect_observations() -> tuple[np.ndarray, dict[str, Any]]:
    chunks = []
    sources = []
    for path in OBS_SOURCES:
        if not path.is_file():
            raise RuntimeError(f"REAL_OBSERVATION_CAPTURE_MISSING:{path}")
        with np.load(path, allow_pickle=False) as capture:
            if "actor_obs" not in capture:
                raise RuntimeError(f"ACTOR_OBS_KEY_MISSING:{path}")
            value = np.asarray(capture["actor_obs"], dtype=np.float32)
        if value.ndim != 2 or value.shape[1] != 575 or not np.isfinite(value).all():
            raise RuntimeError(f"REAL_OBSERVATION_SHAPE_OR_FINITE_INVALID:{path}:{value.shape}")
        chunks.append(value)
        sources.append({"path": str(path), "sha256": sha256(path), "shape": list(value.shape)})
    real = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
    if real.shape[0] < 1000:
        raise RuntimeError(f"REAL_OBSERVATION_COUNT_TOO_LOW:{real.shape[0]}")
    real = real[:1000]
    rng = np.random.default_rng(20260809)
    selected = real[rng.choice(len(real), size=min(256, len(real)), replace=False)].copy()
    scale = np.maximum(np.abs(selected), 1.0).astype(np.float32)
    neighbor = selected + rng.uniform(-1.0e-3, 1.0e-3, size=selected.shape).astype(np.float32) * scale
    return real, {
        "real_observation_count": int(real.shape[0]),
        "real_sources": sources,
        "neighbor_observation_count": int(neighbor.shape[0]),
        "neighbor_generation": "small uniform +/-1e-3 relative perturbation of sampled real 575-D observations; not a primary random-Gaussian dataset",
        "neighbor": neighbor,
    }


def export_bootstrap(lower, upper, path: Path, torch) -> None:
    class Combined(torch.nn.Module):
        def __init__(self, lower_actor, upper_actor):
            super().__init__()
            self.lower_body = lower_actor
            self.upper_body = upper_actor

        def forward(self, actor_obs):
            return torch.cat((self.lower_body.act_inference(actor_obs), self.upper_body.act_inference(actor_obs)), dim=-1)

    path.parent.mkdir(parents=True, exist_ok=True)
    model = Combined(lower.cpu().eval(), upper.cpu().eval()).eval()
    example = torch.zeros((1, 575), dtype=torch.float32)
    torch.onnx.export(model, example, str(path), input_names=["actor_obs"], output_names=["action"], opset_version=13)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    artifacts = run_root / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)

    import onnx
    import torch
    from onnx import numpy_helper
    from onnx.reference import ReferenceEvaluator

    if sha256(OFFICIAL_ONNX) != EXPECTED_SHA256:
        raise RuntimeError("FROZEN_OFFICIAL_ONNX_SHA_MISMATCH")
    model = onnx.load(str(OFFICIAL_ONNX), load_external_data=False)
    graph = model.graph
    inputs = [(item.name, [int(dim.dim_value) for dim in item.type.tensor_type.shape.dim]) for item in graph.input]
    outputs = [(item.name, [int(dim.dim_value) for dim in item.type.tensor_type.shape.dim]) for item in graph.output]
    if inputs != [("actor_obs", [1, 575])] or outputs != [("action", [1, 29])]:
        raise RuntimeError(f"OFFICIAL_ONNX_IO_CONTRACT_MISMATCH:{inputs}:{outputs}")
    initializers = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    producers = {output: node for node in graph.node for output in node.output}
    final = producers.get("action")
    if final is None or final.op_type != "Concat" or len(final.input) != 2:
        raise RuntimeError("OFFICIAL_ONNX_FINAL_CONCAT_MISSING")
    lower_topology, lower_specs = recover_branch(final.input[0], producers, initializers, onnx)
    upper_topology, upper_specs = recover_branch(final.input[1], producers, initializers, onnx)
    if lower_specs[-1]["weight_shape"][0] != 15 or upper_specs[-1]["weight_shape"][0] != 14:
        raise RuntimeError(f"OFFICIAL_ONNX_CONCAT_ACTION_SPLIT_INVALID:{lower_specs[-1]['weight_shape']}:{upper_specs[-1]['weight_shape']}")

    lower = make_official_actor(15, 0.8)
    upper = make_official_actor(14, 0.6)
    lower_mapping = copy_branch_weights(lower, lower_specs, initializers, torch)
    upper_mapping = copy_branch_weights(upper, upper_specs, initializers, torch)
    lower.eval(); upper.eval()

    real, sample_info = collect_observations()
    neighbor = sample_info.pop("neighbor")
    reference_evaluator = ReferenceEvaluator(model)

    def recovered(value: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            tensor = torch.from_numpy(value)
            return torch.cat((lower.act_inference(tensor), upper.act_inference(tensor)), dim=-1).cpu().numpy().astype(np.float32)

    reference_real = np.asarray(reference_evaluator.run(["action"], {"actor_obs": real})[0], dtype=np.float32)
    recovered_real = recovered(real)
    reference_neighbor = np.asarray(reference_evaluator.run(["action"], {"actor_obs": neighbor})[0], dtype=np.float32)
    recovered_neighbor = recovered(neighbor)
    real_metrics = metrics(reference_real, recovered_real)
    neighbor_metrics = metrics(reference_neighbor, recovered_neighbor)

    lower_path = artifacts / "lower_actor_recovered.pt"
    upper_path = artifacts / "upper_actor_recovered.pt"
    common = {
        "stage": "STAGE_A_FALCON_ONNX_BOOTSTRAP_AND_ISAACLAB_FINETUNE",
        "provenance": "RECOVERED_DIRECTLY_FROM_FROZEN_OFFICIAL_ONNX",
        "official_onnx": str(OFFICIAL_ONNX),
        "official_onnx_sha256": EXPECTED_SHA256,
        "official_falcon_commit": SOURCE_COMMIT,
        "iteration": "BOOTSTRAP_FROM_ONNX",
        "critic_present": False,
        "optimizer_present": False,
        "actor_observation_dim": 575,
    }
    torch.save({**common, "body_key": "lower_body", "action_dim": 15, "actor_state_dict": lower.state_dict()}, lower_path)
    torch.save({**common, "body_key": "upper_body", "action_dim": 14, "actor_state_dict": upper.state_dict()}, upper_path)

    bootstrap_path = artifacts / "bootstrap_actor.onnx"
    export_bootstrap(lower, upper, bootstrap_path, torch)
    bootstrap_model = onnx.load(str(bootstrap_path), load_external_data=False)
    bootstrap_inputs = [(item.name, [int(dim.dim_value) for dim in item.type.tensor_type.shape.dim]) for item in bootstrap_model.graph.input]
    bootstrap_outputs = [(item.name, [int(dim.dim_value) for dim in item.type.tensor_type.shape.dim]) for item in bootstrap_model.graph.output]
    bootstrap_reference = np.asarray(ReferenceEvaluator(bootstrap_model).run(["action"], {"actor_obs": real})[0], dtype=np.float32)
    export_metrics = metrics(reference_real, bootstrap_reference)

    exact = (
        real_metrics["MAE"] <= 1.0e-6
        and real_metrics["max_abs"] <= 1.0e-5
        and real_metrics["cosine_similarity"] >= 0.999999
        and neighbor_metrics["MAE"] <= 1.0e-6
        and neighbor_metrics["max_abs"] <= 1.0e-5
        and neighbor_metrics["cosine_similarity"] >= 0.999999
        and export_metrics["MAE"] <= 1.0e-6
        and export_metrics["max_abs"] <= 1.0e-5
        and export_metrics["cosine_similarity"] >= 0.999999
        and bootstrap_inputs == [("actor_obs", [1, 575])]
        and bootstrap_outputs == [("action", [1, 29])]
    )
    manifest = {
        "stage": common["stage"],
        "ACTOR_RECOVERY": "EXACT_NUMERIC_MATCH" if exact else "FAIL",
        "method": "A1_DIRECT_ONNX_GRAPH_CONNECTIVITY_AND_INITIALIZER_RECOVERY",
        "official": {"onnx": str(OFFICIAL_ONNX), "sha256": EXPECTED_SHA256, "commit": SOURCE_COMMIT},
        "graph": {
            "inputs": inputs,
            "outputs": outputs,
            "initializer_count": len(graph.initializer),
            "node_count": len(graph.node),
            "final_concat": {"node": final.name, "inputs": list(final.input), "axis": int(node_attributes(final, onnx).get("axis", -1))},
            "lower_topology": lower_topology,
            "upper_topology": upper_topology,
            "lower_parameter_mapping": lower_mapping,
            "upper_parameter_mapping": upper_mapping,
        },
        "official_actor_structure": {
            "class": "humanoidverse.agents.modules.ppo_modules.PPOActor",
            "actor_obs_history": "5 x 115 = 575",
            "lower": [575, 512, 256, 128, 15],
            "upper": [575, 512, 256, 128, 14],
            "activation": "ELU(alpha=1)",
            "concat_order": ["lower_body", "upper_body"],
            "initial_exploration_std": {"lower_body": 0.8, "upper_body": 0.6},
        },
        "validation": {"real_observations": sample_info, "real_metrics": real_metrics, "neighbor_metrics": neighbor_metrics, "export_metrics": export_metrics},
        "artifacts": {
            "lower_actor_recovered": str(lower_path),
            "lower_actor_recovered_sha256": sha256(lower_path),
            "upper_actor_recovered": str(upper_path),
            "upper_actor_recovered_sha256": sha256(upper_path),
            "bootstrap_actor_onnx": str(bootstrap_path),
            "bootstrap_actor_onnx_sha256": sha256(bootstrap_path),
            "bootstrap_onnx_io": {"inputs": bootstrap_inputs, "outputs": bootstrap_outputs},
        },
        "training_claim": "No critic, optimizer, or official training iteration was recovered or claimed.",
    }
    manifest_path = artifacts / "actor_recovery_manifest.json"
    atomic_json(manifest_path, manifest)
    print(json.dumps({"ACTOR_RECOVERY": manifest["ACTOR_RECOVERY"], "real": real_metrics, "neighbor": neighbor_metrics, "export": export_metrics, "manifest": str(manifest_path)}, indent=2), flush=True)
    return 0 if exact else 2


if __name__ == "__main__":
    raise SystemExit(main())
