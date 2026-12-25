"""S2X V21 template-conditioned random SE(2) push contract.

This module is intentionally simulator-independent.  It is the narrow
boundary used by the V21 audit and (only after the audit passes) by the fresh
teacher.  The frozen downstream controller remains the recovered official
G1 FALCON 29-D ONNX policy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
from .vofa_v21_geometry import finite_face_metrics

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore


PHYSICS_HZ = 200
FALCON_HZ = 50
HIGH_LEVEL_HZ = 50
FALCON_HISTORY_LENGTH = 5
FALCON_ACTION_DIM = 29
LOWER_DIM = 15
UPPER_DIM = 14
HIGH_ACTION_DIM = 17
BOX_DIMS_M = (1.40, 0.70, 0.80)
BOX_MASS_KG = 5.0
BOX_FRICTION = 0.15
ROOT_HEIGHT_M = 0.75
WALKING_FLAG = 1.0
WAIST_COMMAND = (0.0, 0.0, 0.0)
DT_HIGH = 1.0 / HIGH_LEVEL_HZ
PRIMITIVE_DT = 0.5

TEMPLATES = ("rear", "front", "right", "left")
TEMPLATE_ONE_HOT = {name: np.eye(len(TEMPLATES), dtype=np.float32)[i] for i, name in enumerate(TEMPLATES)}

# The official command ranges are [-1, 1] in all three dimensions.  V21 uses
# a conservative operational subset justified by the successful FRONT/LEFT/
# RIGHT oracle telemetry; these are not new low-level semantics.
OFFICIAL_COMMAND_BOUNDS = {
    "vx": (-1.0, 1.0), "vy": (-1.0, 1.0), "wz": (-1.0, 1.0),
}
ORACLE_OPERATIONAL_BOUNDS = {
    "vx": (-0.50, 0.50),  # oracle reached +0.4943; symmetric negative authority retained
    "vy": (-0.25, 0.25),  # symmetric conservative subset of official range
    "wz": (-1.00, 1.00),  # oracle exercised both signs at the official bound
}

P0_TWISTS = {
    "rear": ((0.1, 0.0, 0.0), (0.2, 0.0, 0.0),
             (0.1, 0.0, 0.1), (0.1, 0.0, -0.1),
             (0.2, 0.0, 0.2), (0.2, 0.0, -0.2)),
    "front": ((-0.1, 0.0, 0.0), (-0.2, 0.0, 0.0)),
    "right": ((0.0, 0.1, 0.0), (0.0, 0.2, 0.0)),
    "left": ((0.0, -0.1, 0.0), (0.0, -0.2, 0.0)),
}


def _as_float_array(value: Any, size: int, name: str) -> np.ndarray:
    out = np.asarray(value, dtype=np.float32).reshape(-1)
    if out.shape != (size,) or not np.isfinite(out).all():
        raise ValueError(f"{name}: expected finite shape ({size},), got {out.shape}")
    return out


def wrap_angle(value: float) -> float:
    return (float(value) + math.pi) % (2.0 * math.pi) - math.pi


def se2_exp_twist(twist_b: Sequence[float], duration_s: float = PRIMITIVE_DT) -> tuple[float, float, float]:
    """Integrate a constant body-frame twist using the SE(2) exponential."""
    vx, vy, wz = map(float, twist_b)
    theta = wz * duration_s
    if abs(wz) < 1.0e-9:
        return vx * duration_s, vy * duration_s, theta
    s, c = math.sin(theta), math.cos(theta)
    return ((s * vx + (c - 1.0) * vy) / wz,
            ((1.0 - c) * vx + s * vy) / wz,
            theta)


def sample_primitive_goal(template: str, twist: Sequence[float], duration_s: float = PRIMITIVE_DT) -> dict[str, Any]:
    if template not in P0_TWISTS:
        raise ValueError(f"unknown template {template}")
    allowed = [tuple(float(x) for x in item) for item in P0_TWISTS[template]]
    target = tuple(float(x) for x in twist)
    if not any(np.allclose(target, item, atol=1e-9) for item in allowed):
        raise ValueError(f"twist {target} is not registered P0 family A_lambda for {template}")
    dx, dy, dyaw = se2_exp_twist(target, duration_s)
    return {
        "template": template,
        "uB": list(target),
        "duration_s": float(duration_s),
        "delta_se2_box_body": [dx, dy, dyaw],
        "source": "configs/contact_primitives/primitive_contract.yaml:P0; SE(2) exponential reconstruction",
        "planner_eq49_status": "RECONSTRUCTED_FROM_REGISTERED_P0_CONTRACT",
    }


def face_patch_distance(pusher_xy: np.ndarray, *, template: str, box_center_xy: np.ndarray,
                       box_yaw: float = 0.0, margin_m: float = 0.05) -> np.ndarray:
    """Compatibility wrapper over the shared finite 3-D rectangle contract.

    Legacy callers provide only XY; their z is explicitly zero.  New runtime
    code should call ``finite_face_metrics`` directly with the capsule support
    point so vertical overflow and signed normal gap are retained.
    """
    p2 = np.asarray(pusher_xy, dtype=np.float64).reshape(-1, 2)
    c2 = np.asarray(box_center_xy, dtype=np.float64).reshape(2)
    p3 = np.column_stack((p2, np.zeros(len(p2), dtype=np.float64)))
    c3 = np.array([c2[0], c2[1], 0.0], dtype=np.float64)
    q = np.array([math.cos(box_yaw / 2.0), 0.0, 0.0, math.sin(box_yaw / 2.0)])
    result = finite_face_metrics(p3, template, legal_margin_m=float(margin_m),
                                 box_center_w=c3, box_quat_w=q)
    return np.asarray(result["legal_patch_distance"], dtype=np.float64)


def harmonic_reach(distances_m: Sequence[float], sigma_m: float = 0.30) -> float:
    d = np.asarray(distances_m, dtype=np.float64).reshape(2)
    scores = np.exp(-np.square(d / float(sigma_m)))
    return float(2.0 * scores[0] * scores[1] / max(scores.sum(), 1.0e-12))


def goal_reward(error_xy_m: Sequence[float], error_yaw_rad: float, kp: float = 1.0, ktheta: float = 1.0) -> float:
    e = np.asarray(error_xy_m, dtype=np.float64).reshape(2)
    return float(math.exp(-kp * float(np.dot(e, e)) - ktheta * (1.0 - math.cos(float(error_yaw_rad)))))


def build_actor_observation(fields: Mapping[str, Any]) -> Any:
    """V21 actor schema: 80-D, all goal/template quantities explicit."""
    names = ("base_linear_velocity_b", "base_angular_velocity_b", "projected_gravity_b",
             "previous_high_level_action", "upper_q", "upper_dq",
             "left_right_ee_object_relative_position_b", "object_rotation_matrix_b",
             "goal_se2_b", "nominal_uB", "template_one_hot")
    dims = (3, 3, 3, 17, 14, 14, 6, 9, 4, 3, 4)
    vals = []
    for name, dim in zip(names, dims):
        v = fields[name]
        if torch is not None and isinstance(v, torch.Tensor):
            if v.shape[-1] != dim or not torch.isfinite(v).all():
                raise ValueError(f"{name} shape/finite mismatch {tuple(v.shape)}")
            vals.append(v)
        else:
            a = _as_float_array(v, dim, name)
            vals.append(a)
    if torch is not None and isinstance(vals[0], torch.Tensor):
        out = torch.cat(vals, dim=-1)
    else:
        out = np.concatenate(vals).astype(np.float32)
    if out.shape[-1] != 80:
        raise AssertionError(out.shape)
    return out


if nn is not None:
    class V21Actor(nn.Module):
        def __init__(self, logstd: float = -2.9):
            super().__init__()
            self.network = nn.Sequential(nn.Linear(80, 256), nn.ELU(),
                                         nn.Linear(256, 128), nn.ELU(),
                                         nn.Linear(128, 128), nn.ELU(),
                                         nn.Linear(128, 17))
            self.log_std = nn.Parameter(torch.full((17,), float(logstd)))

        def forward(self, obs):
            return self.network(obs)

        def distribution(self, obs):
            return torch.distributions.Normal(self(obs), self.log_std.exp().expand_as(self(obs)))

        @staticmethod
        def squash_log_prob(dist, z):
            a = torch.tanh(z)
            lp = dist.log_prob(z) - torch.log(1.0 - a.square() + 1.0e-6)
            return a, lp.sum(dim=-1)

        def sample(self, obs):
            dist = self.distribution(obs)
            return self.squash_log_prob(dist, dist.rsample())

        def deterministic(self, obs):
            return torch.tanh(self(obs))

        def log_prob(self, obs, bounded_action):
            a = bounded_action.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            z = 0.5 * (torch.log1p(a) - torch.log1p(-a))
            dist = self.distribution(obs)
            lp = dist.log_prob(z) - torch.log(1.0 - a.square() + 1.0e-6)
            return lp.sum(dim=-1)

    class V21Critic(nn.Module):
        def __init__(self):
            super().__init__()
            self.network = nn.Sequential(nn.Linear(94, 256), nn.ELU(),
                                         nn.Linear(256, 256), nn.ELU(),
                                         nn.Linear(256, 128), nn.ELU(),
                                         nn.Linear(128, 1))

        def forward(self, obs):
            return self.network(obs).squeeze(-1)
else:  # pragma: no cover
    V21Actor = V21Critic = None


@dataclass(frozen=True)
class V21PPOConfig:
    actor_lr: float = 2.0e-5
    critic_lr: float = 2.0e-5
    gamma: float = 0.995
    gae_lambda: float = 0.95
    entropy_coef: float = 0.0
    initial_logstd: float = -2.9
    horizon: int = 32
    mini_epochs: int = 10
    mini_batches: int = 4
    clip_param: float = 0.2

    def as_dict(self):
        return asdict(self)


def action_mapping(bounded: Any, nominal_upper: Any, q_lower: Any, q_upper: Any,
                   upper_delta_bound: Any = 0.25) -> dict[str, Any]:
    """Map tanh-bounded action to physical command and q_ref.

    The returned bounded action is exactly the one used by the PPO log
    probability.  Physical clipping is an explicit, auditable affine map.
    """
    if torch is not None and isinstance(bounded, torch.Tensor):
        a = bounded.clamp(-1.0, 1.0)
        lo = a.new_tensor([ORACLE_OPERATIONAL_BOUNDS[k][0] for k in ("vx", "vy", "wz")])
        hi = a.new_tensor([ORACLE_OPERATIONAL_BOUNDS[k][1] for k in ("vx", "vy", "wz")])
        cmd = (lo + hi) / 2.0 + a[..., :3] * (hi - lo) / 2.0
        scale = a.new_tensor(upper_delta_bound) if not isinstance(upper_delta_bound, torch.Tensor) else upper_delta_bound
        delta = a[..., 3:] * scale
        qraw = nominal_upper + delta
        qref = torch.maximum(torch.minimum(qraw, q_upper), q_lower)
        return {"bounded_action": a, "physical_command": cmd, "delta_upper": qref - nominal_upper,
                "raw_delta_upper": delta, "q_ref_upper": qref,
                "q_ref_clipped": torch.any(qraw != qref, dim=-1)}
    a = np.clip(np.asarray(bounded, dtype=np.float32), -1.0, 1.0)
    lo = np.asarray([ORACLE_OPERATIONAL_BOUNDS[k][0] for k in ("vx", "vy", "wz")], dtype=np.float32)
    hi = np.asarray([ORACLE_OPERATIONAL_BOUNDS[k][1] for k in ("vx", "vy", "wz")], dtype=np.float32)
    cmd = (lo + hi) / 2.0 + a[:3] * (hi - lo) / 2.0
    delta = a[3:] * np.asarray(upper_delta_bound, dtype=np.float32)
    qraw = np.asarray(nominal_upper, dtype=np.float32) + delta
    qref = np.clip(qraw, np.asarray(q_lower), np.asarray(q_upper))
    return {"bounded_action": a, "physical_command": cmd, "delta_upper": qref - nominal_upper,
            "raw_delta_upper": delta, "q_ref_upper": qref, "q_ref_clipped": bool(np.any(qraw != qref))}


def contract_snapshot() -> dict[str, Any]:
    return {
        "schema": "S2X_VOFA_G1_V21_TEMPLATE_CONDITIONED_RANDOM_SE2_PUSH",
        "actor": {"obs_dim": 80, "mlp": [80, 256, 128, 128, 17], "action_dim": 17,
                  "fields": ["vx_cmd", "vy_cmd", "wz_cmd", "delta_q_upper14"]},
        "critic": {"obs_dim": 94, "mlp": [94, 256, 256, 128, 1], "privileged_extra_dim": 14},
        "timing": {"physics_hz": 200, "falcon_hz": 50, "high_level_hz": 50,
                   "falcon_history": 5, "high_level_hold_falcon_steps": 1},
        "low_level": {"frozen": True, "composition": "lower15+upper14=29D", "pd": "official",
                       "walking_flag": 1, "root_height_m": .75, "waist": [0., 0., 0.]},
        "command_authority": {"official": OFFICIAL_COMMAND_BOUNDS, "operational": ORACLE_OPERATIONAL_BOUNDS,
                               "mapping": "bounded_tanh_affine; physical command is logged and executed"},
        "upper_semantics": "q_ref_upper=q_nominal+delta_q_upper14; single-joint sign probes required",
        "templates": list(TEMPLATES), "primitive_dt_s": PRIMITIVE_DT,
        "contact": {"asset": "realistic capsule pusher; no fixed contact points", "patch_margin_m": .05},
        "reward": {"face_reach": "harmonic exp(-d_patch^2/.30^2)", "goal": "exp(-kp||e_xy||^2-ktheta(1-cos(e_yaw)))",
                   "safety": ["illegal/fall", "box_tilt", "high_level_action_smoothness"],
                   "removed": ["fixed contact point", "old alignment", "head/torso track", "p_pre", "force balance"]},
        "ppo": V21PPOConfig().as_dict(),
        "randomization": "fixed 5kg / friction .15; template and P0 goal randomized",
    }


__all__ = ["V21Actor", "V21Critic", "V21PPOConfig", "build_actor_observation", "action_mapping",
           "sample_primitive_goal", "face_patch_distance", "harmonic_reach", "goal_reward",
           "contract_snapshot", "TEMPLATES", "P0_TWISTS", "ORACLE_OPERATIONAL_BOUNDS",
           "finite_face_metrics"]
