"""General-SE2 ONNX inference and the unchanged physical command map."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class RateLimitedCommand:
    requested: np.ndarray
    effective: np.ndarray
    rate_limited: bool


class GeneralSE2Actor:
    """10-Hz deterministic U300 actor.

    The ONNX graph owns the frozen observation normalization.  This class
    deliberately does not import torch or any training code.
    """

    def __init__(self, model_path: str | Path):
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - deployment dependency
            raise RuntimeError("onnxruntime is required for deployment inference") from exc
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("General-SE2 actor must have exactly one input and one output")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        self.input_shape = list(inputs[0].shape)
        self.output_shape = list(outputs[0].shape)
        if self.input_shape[-1] != 320 or self.output_shape[-1] != 3:
            raise ValueError(f"unexpected General-SE2 ONNX shape: {self.input_shape}->{self.output_shape}")

    def __call__(self, raw_observation: np.ndarray) -> np.ndarray:
        value = np.asarray(raw_observation, dtype=np.float32)
        if value.ndim == 1:
            value = value[None, :]
        if value.ndim != 2 or value.shape[1] != 320 or not np.isfinite(value).all():
            raise ValueError("raw General-SE2 observation must be finite shape (batch,320)")
        output = np.asarray(self.session.run([self.output_name], {self.input_name: value})[0], dtype=np.float32)
        if output.shape != (value.shape[0], 3) or not np.isfinite(output).all():
            raise FloatingPointError("invalid General-SE2 ONNX output")
        return output


def map_raw_actor_mean(raw_action: np.ndarray) -> np.ndarray:
    """Exact Isaac map, before the existing high-level rate limiter."""
    value = np.asarray(raw_action, dtype=np.float64)
    if value.ndim == 1:
        value = value[None, :]
    if value.ndim != 2 or value.shape[1] != 3 or not np.isfinite(value).all():
        raise ValueError("raw actor mean must be finite shape (batch,3)")
    tanh_value = np.tanh(value)
    return np.stack(
        (
            np.clip(0.30 + 0.06 * tanh_value[:, 0], 0.24, 0.36),
            0.12 * tanh_value[:, 1],
            0.30 * tanh_value[:, 2],
        ),
        axis=-1,
    ).astype(np.float32)


class HighLevelCommandLimiter:
    """The single 0.1-s limiter used by the validated Isaac executor."""

    LIMITS = np.asarray((0.03, 0.04, 0.08), dtype=np.float32)

    def __init__(self, initial: np.ndarray | None = None):
        self.previous = np.zeros(3, dtype=np.float32) if initial is None else np.asarray(initial, dtype=np.float32).copy()

    def apply(self, requested: np.ndarray, *, push: bool) -> RateLimitedCommand:
        value = np.asarray(requested, dtype=np.float32).reshape(3)
        if not np.isfinite(value).all():
            raise FloatingPointError("high-level command is not finite")
        bounds = np.asarray((0.24, -0.12, -0.30), dtype=np.float32) if push else np.asarray((-0.36, -0.12, -0.30), dtype=np.float32)
        upper = np.asarray((0.36, 0.12, 0.30), dtype=np.float32)
        value = np.clip(value, bounds, upper)
        effective = self.previous + np.clip(value - self.previous, -self.LIMITS, self.LIMITS)
        if push:
            effective[0] = np.clip(effective[0], 0.24, 0.36)
        else:
            effective[0] = np.clip(effective[0], -0.36, 0.36)
        limited = bool(np.any(np.abs(effective - value) > 1.0e-6))
        self.previous = effective.copy()
        return RateLimitedCommand(value, effective, limited)

    def zero(self) -> np.ndarray:
        return self.apply(np.zeros(3, dtype=np.float32), push=False).effective


class ActionPipeline:
    """The one actor_mean -> tanh -> clip -> rate-limit implementation."""

    def __init__(self, actor: GeneralSE2Actor, limiter: HighLevelCommandLimiter | None = None):
        self.actor = actor
        self.limiter = limiter or HighLevelCommandLimiter()

    def push(self, raw_observation: np.ndarray) -> dict[str, np.ndarray | float]:
        raw_actor_output = self.actor(raw_observation)[0]
        requested = map_raw_actor_mean(raw_actor_output)[0]
        limited = self.limiter.apply(requested, push=True)
        return {"raw_actor_output": raw_actor_output, "mapped_command": requested, "final_body_command": limited.effective, "walking_flag": 1.0}

    def safe_zero(self) -> np.ndarray:
        return self.limiter.zero()
