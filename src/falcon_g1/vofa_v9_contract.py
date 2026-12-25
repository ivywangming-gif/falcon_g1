"""S2X VOFA G1 V9 paper-teacher contract.

This module is simulator-independent.  It intentionally keeps the verified
G1 FALCON low-level controller opaque and defines only the 53D/11D privileged
teacher boundary and the paper/config alignment reconstruction.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
from typing import Any, Mapping
import numpy as np
try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

ACTOR_DIM = 53
CRITIC_DIM = 67
ACTION_DIM = 11
PRIVILEGED_DIM = 14
PHYSICS_HZ = 200
FALCON_HZ = 50
HORIZON = 32
CONTROL_DT = 0.02
PENALTY_COEF = 0.2
PENALTY_SCHEDULE = (0.2, 1.0, 1000, 10000)
PROXIMAL_ARM_UPPER_INDICES = (0, 1, 2, 3, 7, 8, 9, 10)
WRIST_UPPER_INDICES = (4, 5, 6, 11, 12, 13)
FALCON_COMMAND_MIN = (-1.0, -1.0, -1.0)
FALCON_COMMAND_MAX = (1.0, 1.0, 1.0)

# V9 order is deliberate and differs from the older V6 geometry-first schema.
ACTOR_FIELDS = (
    ("base_linear_velocity_b", 3),
    ("base_angular_velocity_b", 3),
    ("projected_gravity_b", 3),
    ("previous_raw_high_level_action", 11),
    ("proximal_arm_q", 8),
    ("proximal_arm_dq", 8),
    ("left_right_ee_object_relative_position_b", 6),
    ("object_rotation_matrix_b", 9),
    ("relative_goal_xy_b", 2),
)
PRIVILEGED_FIELDS = (
    ("object_contact_flag", 1),
    ("object_com_b", 3),
    ("object_mass_kg", 1),
    ("object_dimensions_m", 3),
    ("object_linear_velocity_b", 3),
    ("object_angular_velocity_b", 3),
)

def _cat(xs, dim=-1):
    if torch is not None and isinstance(xs[0], torch.Tensor):
        return torch.cat(xs, dim=dim)
    return np.concatenate([np.asarray(x, dtype=np.float32) for x in xs], axis=dim).astype(np.float32)

def _shape(x, n, name):
    if not hasattr(x, "shape") or x.shape[-1] != n:
        raise ValueError(f"{name}: expected {n}, got {getattr(x, 'shape', None)}")
    if torch is not None and isinstance(x, torch.Tensor):
        if not bool(torch.isfinite(x).all()): raise ValueError(f"{name}: nonfinite")
    elif not np.isfinite(np.asarray(x)).all(): raise ValueError(f"{name}: nonfinite")

def build_v9_actor_observation(fields: Mapping[str, Any]) -> Any:
    expected = {n for n, _ in ACTOR_FIELDS}
    if set(fields) != expected:
        raise ValueError(f"V9 actor fields mismatch missing={expected-set(fields)} extra={set(fields)-expected}")
    vals=[]
    for n,d in ACTOR_FIELDS:
        _shape(fields[n],d,n); vals.append(fields[n])
    out=_cat(vals)
    if out.shape[-1] != ACTOR_DIM: raise AssertionError(out.shape)
    return out

def build_v9_critic_observation(actor_observation: Any, fields: Mapping[str, Any]) -> Any:
    if actor_observation.shape[-1] != ACTOR_DIM: raise ValueError(actor_observation.shape)
    expected={n for n,_ in PRIVILEGED_FIELDS}
    if set(fields) != expected: raise ValueError(f"V9 critic fields mismatch missing={expected-set(fields)} extra={set(fields)-expected}")
    vals=[]
    for n,d in PRIVILEGED_FIELDS:
        _shape(fields[n],d,n); vals.append(fields[n])
    out=_cat([actor_observation,*vals])
    if out.shape[-1] != CRITIC_DIM: raise AssertionError(out.shape)
    return out


def adapt_v9_action(raw_action: Any, nominal_upper: Any, *, joint_lower: Any | None = None,
                    joint_upper: Any | None = None) -> dict[str, Any]:
    """Apply the frozen reconstructed V9 high-level adapter.

    ``raw_action`` is the actor's normalized 11-D output.  The first three
    channels become the G1 FALCON locomotion command via the released-config
    reconstruction ``(.7*a0, 0*a1, 1.6*a2)`` and are clipped only to the
    trusted G1 normalized command envelope ``[-1,1]^3``.  Channels 3:11 are
    proximal-arm offsets in radians after the native action scale ``.25``;
    wrist reference values are copied unchanged from ``nominal_upper``.

    The function returns raw, clipped, and physical values separately so a
    runner cannot conflate normalized policy actions with m/s/rad commands.
    Official high-level source code is not public; callers must retain the
    ``RECONSTRUCTED_FROM_RELEASED_CONFIG_NOT_EXACT_SOURCE`` provenance.
    """
    if torch is not None and isinstance(raw_action, torch.Tensor):
        if raw_action.shape[-1] != ACTION_DIM or nominal_upper.shape[-1] != 14:
            raise ValueError("V9 action/reference shape mismatch")
        command_raw = torch.stack((.7 * raw_action[..., 0], torch.zeros_like(raw_action[..., 1]),
                                   1.6 * raw_action[..., 2]), dim=-1)
        lo = torch.as_tensor(FALCON_COMMAND_MIN, dtype=raw_action.dtype, device=raw_action.device)
        hi = torch.as_tensor(FALCON_COMMAND_MAX, dtype=raw_action.dtype, device=raw_action.device)
        command = torch.maximum(torch.minimum(command_raw, hi), lo)
        delta_raw = .25 * raw_action[..., 3:]
        qref_raw = nominal_upper.clone()
        idx = torch.as_tensor(PROXIMAL_ARM_UPPER_INDICES, dtype=torch.long, device=raw_action.device)
        qref_raw[..., idx] = qref_raw[..., idx] + delta_raw
        qref = qref_raw
        if joint_lower is not None or joint_upper is not None:
            if joint_lower is None or joint_upper is None:
                raise ValueError("joint bounds must be supplied together")
            qref = torch.maximum(torch.minimum(qref_raw, joint_upper), joint_lower)
        clip = torch.any(command_raw != command, dim=-1)
        qclip = torch.any(qref_raw != qref, dim=-1)
        physical = torch.cat((command, delta_raw), dim=-1)
        return {"raw_action": raw_action, "raw_command": command_raw,
                "physical_command": command, "raw_proximal_delta": raw_action[..., 3:],
                "physical_proximal_delta": delta_raw, "q_ref_raw": qref_raw,
                "q_ref_upper": qref, "command_clipped": clip,
                "q_ref_clipped": qclip, "wrist_reference_immutable": True,
                "walking_flag": 1.0, "root_height_m": .75, "waist": (0., 0., 0.)}
    raw = np.asarray(raw_action, dtype=np.float32)
    nominal = np.asarray(nominal_upper, dtype=np.float32)
    if raw.shape[-1] != ACTION_DIM or nominal.shape[-1] != 14:
        raise ValueError("V9 action/reference shape mismatch")
    command_raw = np.stack((.7 * raw[..., 0], np.zeros_like(raw[..., 1]), 1.6 * raw[..., 2]), axis=-1)
    command = np.clip(command_raw, np.asarray(FALCON_COMMAND_MIN), np.asarray(FALCON_COMMAND_MAX)).astype(np.float32)
    delta_raw = .25 * raw[..., 3:]
    qref_raw = nominal.copy()
    qref_raw[..., list(PROXIMAL_ARM_UPPER_INDICES)] += delta_raw
    qref = qref_raw
    if joint_lower is not None or joint_upper is not None:
        if joint_lower is None or joint_upper is None:
            raise ValueError("joint bounds must be supplied together")
        qref = np.maximum(np.minimum(qref_raw, np.asarray(joint_upper)), np.asarray(joint_lower))
    return {"raw_action": raw, "raw_command": command_raw,
            "physical_command": command, "raw_proximal_delta": raw[..., 3:],
            "physical_proximal_delta": delta_raw, "q_ref_raw": qref_raw,
            "q_ref_upper": qref, "command_clipped": np.any(command_raw != command, axis=-1),
            "q_ref_clipped": np.any(qref_raw != qref, axis=-1),
            "wrist_reference_immutable": True, "walking_flag": 1.0,
            "root_height_m": .75, "waist": (0., 0., 0.)}

def v9_alignment_raw(robot_xy, object_xy, goal_xy):
    """Paper Eq.(5) plus explicitly labeled config-semantic reconstruction."""
    if torch is not None and isinstance(robot_xy, torch.Tensor):
        obj_to_robot = robot_xy - object_xy
        obj_to_goal = goal_xy - object_xy
        nr = torch.linalg.vector_norm(obj_to_robot, dim=-1).clamp_min(1e-8)
        ng = torch.linalg.vector_norm(obj_to_goal, dim=-1).clamp_min(1e-8)
        c=(obj_to_robot*obj_to_goal).sum(-1)/(nr*ng)
        angle=torch.acos(c.clamp(-1,1)); theta=angle/math.pi; err=1-theta
        base=torch.exp(-(err.square())/(0.25**2))
        close=nr <= 1.15
        aligned=err <= 0.2
        return torch.where(close & aligned, torch.ones_like(base), base), angle, theta, err
    robot_xy=np.asarray(robot_xy); object_xy=np.asarray(object_xy); goal_xy=np.asarray(goal_xy)
    a=robot_xy-object_xy; b=goal_xy-object_xy
    nr=np.maximum(np.linalg.norm(a,axis=-1),1e-8); ng=np.maximum(np.linalg.norm(b,axis=-1),1e-8)
    angle=np.arccos(np.clip(np.sum(a*b,axis=-1)/(nr*ng),-1,1)); theta=angle/math.pi; err=1-theta
    base=np.exp(-(err**2)/(0.25**2)); raw=np.where((nr<=1.15)&(err<=0.2),1.0,base)
    return raw,angle,theta,err

def v9_reward_terms_numpy(*, ee_distances, robot_xy, object_xy, goal_xy,
                          lower_command, previous_lower_command,
                          upper_delta, previous_upper_delta, object_tilt,
                          penalty_coef=PENALTY_COEF):
    d=np.asarray(ee_distances,dtype=np.float64)
    each=np.exp(-(d*d)/(2.0**2)); reach=2*each[...,0]*each[...,1]/np.maximum(each.sum(-1),1e-12)
    gd=np.linalg.norm(np.asarray(goal_xy)-np.asarray(object_xy),axis=-1); push=np.exp(-(gd*gd)/(10.0**2))
    align,angle,theta,err=v9_alignment_raw(robot_xy,object_xy,goal_xy)
    lc=np.asarray(lower_command)-np.asarray(previous_lower_command); uc=np.asarray(upper_delta)-np.asarray(previous_upper_delta)
    rate=2*np.sum(lc*lc,axis=-1)+.5*np.sum(uc*uc,axis=-1)
    tilt=np.sum(np.asarray(object_tilt)**2,axis=-1); upper=np.sum(np.asarray(upper_delta)**2,axis=-1)
    out={"reach_raw":reach,"reach_weighted":1.25*reach,"push_raw":push,"push_weighted":2.5*push,
         "alignment_angle_rad":angle,"alignment_theta":theta,"alignment_error":err,"alignment_raw":align,"alignment_weighted":2*align,
         "command_smoothness_raw":rate,"command_smoothness_penalty":-penalty_coef*rate,
         "object_balance_raw":tilt,"object_balance_penalty":-.5*penalty_coef*tilt,
         "upper_action_raw":upper,"upper_action_penalty":-.5*penalty_coef*upper,"penalty_coef":np.full_like(reach,penalty_coef)}
    out["total"]=out["reach_weighted"]+out["push_weighted"]+out["alignment_weighted"]+out["command_smoothness_penalty"]+out["object_balance_penalty"]+out["upper_action_penalty"]
    return out

@dataclass(frozen=True)
class V9PPOConfig:
    actor_lr: float=2e-5
    critic_lr: float=2e-5
    gamma: float=.995
    gae_lambda: float=.95
    entropy_coef: float=0.0
    initial_logstd: float=-2.9
    horizon: int=32
    mini_epochs: int=10
    mini_batches: int=4
    bound_coef: float=1.0
    clip_param: float=.2
    def as_dict(self): return asdict(self)

if nn is not None:
    class V9Actor(nn.Module):
        def __init__(self):
            super().__init__(); self.network=nn.Sequential(nn.Linear(53,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,11)); self.log_std=nn.Parameter(torch.full((11,),-2.9))
        def forward(self,x): return self.network(x)
        def distribution(self,x):
            m=self(x); return torch.distributions.Normal(m,self.log_std.exp().expand_as(m))
        def deterministic(self,x): return self(x)
    class V9Critic(nn.Module):
        def __init__(self):
            super().__init__(); self.network=nn.Sequential(nn.Linear(67,256),nn.ELU(),nn.Linear(256,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,1))
        def forward(self,x): return self.network(x).squeeze(-1)
else:
    V9Actor=V9Critic=None

def v9_contract_snapshot():
    return {"schema":"S2X_VOFA_G1_V9_PAPER_TEACHER_REPRODUCTION","actor":{"obs_dim":53,"mlp":[53,256,128,128,11],"fields":[{"name":n,"dim":d} for n,d in ACTOR_FIELDS]},"critic":{"obs_dim":67,"mlp":[67,256,256,128,1],"privileged_fields":[{"name":n,"dim":d} for n,d in PRIVILEGED_FIELDS]},"action":{"dim":11,"fields":["vx_norm","vy_norm","wz_norm","proximal_arm8"],"adapter":"vx=.7*a0; vy=0*a1; wz=1.6*a2; delta_q=.25*a[3:11]; wrists_fixed; no_tanh_slew","command_envelope":[-1.0,1.0],"provenance":"RECONSTRUCTED_FROM_RELEASED_CONFIG_NOT_EXACT_SOURCE"},"ppo":V9PPOConfig().as_dict(),"timing":{"physics_hz":200,"falcon_hz":50,"history":5,"dt":.005,"control_dt":.02},"low_level":{"role":"FORCE_ADAPTIVE_WBC_NOT_GOAL_CONTROLLER","walking_flag":1,"root_height_m":.75,"waist":0},"reward":{"reach_sigma":2.0,"reach_weight":1.25,"push_sigma":10.0,"push_weight":2.5,"alignment_sigma":.25,"alignment_weight":2.0,"alignment_extra_semantics":"PAPER_INTENT_PLUS_CONFIG_RECONSTRUCTION","close_obj_dist":1.15,"misaligned_error":.2,"object_goal_velocity_weight":0.0,"head":"REMOVED_AS_VISION_COUPLED_COMPONENT","action_rate_lower":2.0,"action_rate_upper":.5,"penalty_coef":.2,"penalty_schedule":list(PENALTY_SCHEDULE)},"distribution":{"object_distance_m":[1.8,2.2],"object_angle_deg":[-60,60],"goal_radius_m":[2.5,3.5],"goal_angle_deg":[-180,180],"box_mass_kg":[1,8],"box_friction":[.1,1.0],"box_yaw":"fixed"}}
