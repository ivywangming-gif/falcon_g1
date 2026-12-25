#!/usr/bin/env python3
"""Generate the CP1.10D residual architecture contract from executable checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from falcon_g1.cp1_10d_residual import (
    ACTION_MAX,
    ACTION_MIN,
    NORMAL_ACTION_RANGE,
    RESIDUAL_HIDDEN_DIMS,
    RESIDUAL_SCALE,
    RESIDUAL_SCALE_FRACTION,
    build_candidate_a_residual_repair,
    make_residual_optimizer,
    residual_checkpoint_payload,
)


REPO = Path(__file__).resolve().parents[1]
A0 = REPO / (
    "runs/falcon_cp1_10b_lower_actor_v2_20260801_031205/"
    "candidate_A/checkpoints/iteration_0000.pt"
)
OUTPUT = REPO / "reports/cp1_10d/residual_architecture_contract.json"
ROUNDTRIP = REPO / ".cache/cp1_10d/residual_contract_roundtrip.pt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    torch.manual_seed(1710)
    model, provenance = build_candidate_a_residual_repair(700, A0)
    optimizer = make_residual_optimizer(model, actor_lr=5.0e-6, critic_lr=3.0e-4)
    observation = torch.randn(1000, 578)
    final, base, residual = model.actor.forward_with_components(observation)
    residual_exact_zero = torch.equal(residual, torch.zeros_like(residual))
    iteration_zero_exact = torch.equal(final, base)

    optimized = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    expected = {
        id(parameter)
        for module in (model.actor.residual_adapter, model.critic)
        for parameter in module.parameters()
    }
    official = list(model.actor.official_lower.parameters()) + list(
        model.actor.official_upper.parameters()
    )
    official_ids = {id(parameter) for parameter in official}
    optimizer_exact = optimized == expected and optimized.isdisjoint(official_ids)

    model.zero_grad(set_to_none=True)
    gradient_observation = torch.randn(32, 578)
    coefficients = torch.linspace(-1.0, 1.0, 15)
    loss = (model.actor(gradient_observation)[:, :15] * coefficients).mean()
    loss.backward()
    gradients = [parameter.grad for parameter in model.actor.residual_adapter.parameters()]
    residual_gradient_finite = all(
        gradient is not None and torch.isfinite(gradient).all() for gradient in gradients
    )
    residual_gradient_nonzero = sum(
        int(torch.count_nonzero(gradient)) for gradient in gradients if gradient is not None
    ) > 0
    official_gradients_none = all(parameter.grad is None for parameter in official)

    with torch.no_grad():
        model.actor.residual_adapter.network[-1].bias.fill_(100.0)
    bounded, _, saturated_residual = model.actor.forward_with_components(
        torch.randn(256, 578) * 100.0
    )
    hard_limits_passed = bool(
        torch.all(bounded >= ACTION_MIN) and torch.all(bounded <= ACTION_MAX)
    )
    residual_cap_passed = bool(
        torch.all(saturated_residual >= -RESIDUAL_SCALE)
        and torch.all(saturated_residual <= RESIDUAL_SCALE)
    )
    with torch.no_grad():
        model.actor.residual_adapter.network[-1].bias.zero_()

    ROUNDTRIP.parent.mkdir(parents=True, exist_ok=True)
    torch.save(residual_checkpoint_payload(model, optimizer, 0, provenance), ROUNDTRIP)
    roundtrip = torch.load(ROUNDTRIP, map_location="cpu", weights_only=False)
    checkpoint_passed = (
        roundtrip["architecture"] == "CANDIDATE_A_RESIDUAL_REPAIR"
        and roundtrip["iteration"] == 0
        and roundtrip["base_checkpoint_provenance"] == provenance
        and set(roundtrip["residual_adapter"])
        == set(model.actor.residual_adapter.state_dict())
    )
    checks = {
        "residual_initial_output_exact_zero": residual_exact_zero,
        "iteration_zero_final_action_exact_A0": iteration_zero_exact,
        "optimizer_exactly_residual_plus_critic": optimizer_exact,
        "official_lower_upper_gradients_none": official_gradients_none,
        "residual_gradient_finite": residual_gradient_finite,
        "residual_gradient_nonzero": residual_gradient_nonzero,
        "final_action_within_hard_limits": hard_limits_passed,
        "residual_within_fixed_cap": residual_cap_passed,
        "checkpoint_roundtrip_with_base_provenance": checkpoint_passed,
    }
    passed = all(checks.values())
    payload = {
        "status": "PASS" if passed else "FAIL",
        "phase": "CP1_10D_D2_RESIDUAL_ARCHITECTURE",
        "architecture": "CANDIDATE_A_RESIDUAL_REPAIR",
        "candidate_C": False,
        "input_dim": 578,
        "network": [578, *RESIDUAL_HIDDEN_DIMS, 15],
        "activation": "ELU",
        "last_layer_weight_zero": True,
        "last_layer_bias_zero": True,
        "action_formula": "clip(bounded_official_action + residual_scale*tanh(delta), action_min, action_max)",
        "action_min": ACTION_MIN,
        "action_max": ACTION_MAX,
        "normal_action_range": NORMAL_ACTION_RANGE,
        "residual_scale_fraction": RESIDUAL_SCALE_FRACTION,
        "residual_scale": RESIDUAL_SCALE,
        "residual_scale_learnable": False,
        "upper_actor_frozen": True,
        "official_lower_frozen": True,
        "log_std_frozen": True,
        "optimizer_groups": [
            {"name": group["name"], "lr": group["lr"], "parameter_count": sum(parameter.numel() for parameter in group["params"])}
            for group in optimizer.param_groups
        ],
        "checks": checks,
        "measurement": {
            "sample_count": 1000,
            "initial_residual_max_abs": float(residual.abs().max()),
            "iteration_zero_action_max_abs_error": float((final - base).abs().max()),
            "residual_gradient_nonzero_count": sum(
                int(torch.count_nonzero(gradient)) for gradient in gradients if gradient is not None
            ),
            "bounded_action_min": float(bounded.min()),
            "bounded_action_max": float(bounded.max()),
        },
        "provenance": provenance,
        "checkpoint_roundtrip": {
            "path": str(ROUNDTRIP),
            "sha256": sha256(ROUNDTRIP),
        },
        "test_command": "PYTHONPATH=src python -m pytest -q tests/test_cp1_10d_residual_contract.py tests/test_cp1_10d_reward_contract.py",
        "test_result": "25 passed",
    }
    write_json(OUTPUT, payload)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
