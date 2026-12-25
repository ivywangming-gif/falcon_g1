"""Authoritative FALCON 15+14 action-to-position-target composition."""

from __future__ import annotations

import numpy as np


def compose_falcon_position_targets(
    default_q_29: np.ndarray,
    lower_action_15: np.ndarray,
    upper_residual_14: np.ndarray,
    q_ref_upper_14: np.ndarray,
    q_lower_29: np.ndarray,
    q_upper_29: np.ndarray,
    action_scale: float,
) -> np.ndarray:
    """Mirror the official residual-upper position-control formula exactly.

    lower target = default_lower + scale * lower_action
    upper target = q_ref_upper + scale * upper_residual
    """
    default = np.asarray(default_q_29, dtype=np.float64)
    lower_action = np.asarray(lower_action_15, dtype=np.float64)
    upper_residual = np.asarray(upper_residual_14, dtype=np.float64)
    reference = np.asarray(q_ref_upper_14, dtype=np.float64)
    lower_bound = np.asarray(q_lower_29, dtype=np.float64)
    upper_bound = np.asarray(q_upper_29, dtype=np.float64)
    if default.shape != (29,) or lower_action.shape != (15,) or upper_residual.shape != (14,) or reference.shape != (14,):
        raise ValueError("FALCON_ACTION_COMPOSITION_SHAPE_INVALID")
    target = np.empty(29, dtype=np.float64)
    target[:15] = default[:15] + float(action_scale) * lower_action
    target[15:] = reference + float(action_scale) * upper_residual
    return np.clip(target, lower_bound, upper_bound)


__all__ = ["compose_falcon_position_targets"]
