"""Frozen Candidate A repair-pilot configuration for CP1.10C."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

from .cp1_10c_census import CENSUS_CASES


CONTROL_STEP_DT = 0.02
EPISODE_DURATION_S = 10.0
LINEAR_TRACKING_WEIGHT = 0.75
YAW_TRACKING_WEIGHT = 0.75
UPRIGHT_WEIGHT = 0.50
MOVING_UPRIGHT_SCALE = 0.35
MAX_MOVING_POSITIVE_REWARD_RATE = (
    LINEAR_TRACKING_WEIGHT
    + YAW_TRACKING_WEIGHT
    + UPRIGHT_WEIGHT * MOVING_UPRIGHT_SCALE
)
MAX_SAFE_FULL_EPISODE_RETURN = MAX_MOVING_POSITIVE_REWARD_RATE * EPISODE_DURATION_S
TERMINATION_SAFETY_FACTOR = 1.10
TERMINATION_WEIGHT = math.ceil(
    MAX_SAFE_FULL_EPISODE_RETURN * TERMINATION_SAFETY_FACTOR / CONTROL_STEP_DT
)


@dataclass(frozen=True)
class RepairPilotConfig:
    num_envs: int = 512
    iterations: int = 250
    checkpoint_interval: int = 50
    eval_interval: int = 50
    candidate: str = "A"
    candidate_b_enabled: bool = False
    upper_actor_frozen: bool = True
    actor_lr: float = 5.0e-6
    critic_lr: float = 3.0e-4
    desired_kl: float = 0.01
    seed: int = 1701
    external_force_n: float = 0.0
    push_ready_probability: float = 0.0
    box_used: bool = False
    cp3_started: bool = False
    agile_imported: bool = False

    def resolved(self) -> dict:
        return asdict(self)


REPAIR_COMMANDS = CENSUS_CASES

REWARD_WEIGHTS = {
    "linear_velocity_tracking": LINEAR_TRACKING_WEIGHT,
    "yaw_rate_tracking": YAW_TRACKING_WEIGHT,
    "stand_horizontal_speed_penalty": 1.0,
    "stand_yaw_rate_penalty": 1.0,
    "upright": UPRIGHT_WEIGHT,
    "height": 0.25,
    "action_rate": 0.01,
    "feet_air_time": 0.02,
    "contact_foot_slip": 0.10,
    "support_alternation": 0.05,
    "symmetry": 0.05,
    "vertical_velocity": 0.10,
    "roll_pitch_rate": 0.05,
    "torque_ratio": 0.01,
    "joint_velocity": 1.0e-5,
    "joint_acceleration": 1.0e-8,
    "illegal_contact": 1.0,
    "upper_body_tracking": 0.2,
    "termination": float(TERMINATION_WEIGHT),
}


def validate_repair_config(config: RepairPilotConfig = RepairPilotConfig()) -> None:
    if config.resolved() != RepairPilotConfig().resolved():
        raise ValueError("CP1.10C repair configuration is frozen")
    if len(REPAIR_COMMANDS) != 41:
        raise ValueError("CP1.10C repair requires the audited 41-case catalog")
    if config.candidate != "A" or config.candidate_b_enabled:
        raise ValueError("only Candidate A is enabled")
    if config.iterations >= 1000:
        raise ValueError("1000-iteration training is forbidden")
    if REWARD_WEIGHTS["termination"] * CONTROL_STEP_DT <= MAX_SAFE_FULL_EPISODE_RETURN:
        raise ValueError("termination penalty does not dominate a full safe episode return")


validate_repair_config()
