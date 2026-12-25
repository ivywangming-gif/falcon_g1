"""Frozen training configuration and movement-first curriculum for CP1.10B."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class PilotConfig:
    num_envs: int = 512
    iterations_per_candidate: int = 1000
    checkpoint_interval: int = 250
    candidate_order: tuple[str, str] = ("A", "B")
    concurrent_training: bool = False
    actor_lr: float = 5.0e-6
    critic_lr: float = 3.0e-4
    desired_kl: float = 0.01
    seed: int = 1701
    critic_seed: int = 2701
    lower_seed: int = 1701
    external_force_n: float = 0.0
    push_ready_probability: float = 0.0
    upper_reference: str = "FIXED_SAFE_NEUTRAL"
    upper_actor_frozen: bool = True
    box_used: bool = False
    agile_imported: bool = False

    def resolved(self) -> dict:
        result = asdict(self)
        result["candidate_order"] = list(self.candidate_order)
        return result


EARLY_COMMANDS = (
    ("stand", (0.0, 0.0, 0.0), 0),
    ("forward_050", (0.5, 0.0, 0.0), 1),
    ("lateral_left_020", (0.0, 0.2, 0.0), 3),
    ("lateral_right_020", (0.0, -0.2, 0.0), 4),
    ("yaw_left_025", (0.0, 0.0, 0.25), 6),
    ("yaw_right_025", (0.0, 0.0, -0.25), 6),
)

LATE_COMMANDS = (
    ("stand", (0.0, 0.0, 0.0), 0),
    *((f"forward_{speed:03d}", (speed / 100.0, 0.0, 0.0), 1) for speed in (10, 20, 30, 40, 50)),
    *((f"yaw_left_{rate:03d}", (0.0, 0.0, rate / 100.0), 6) for rate in (10, 25)),
    *((f"yaw_right_{rate:03d}", (0.0, 0.0, -rate / 100.0), 6) for rate in (10, 25)),
    *((f"lateral_left_{speed:03d}", (0.0, speed / 100.0, 0.0), 3) for speed in (10, 20)),
    *((f"lateral_right_{speed:03d}", (0.0, -speed / 100.0, 0.0), 4) for speed in (10, 20)),
)

EVALUATION_CASES = tuple(
    item
    for item in LATE_COMMANDS
    if item[0] not in {"forward_030", "forward_040"}
)


def command_catalog(iteration: int):
    if not 0 <= iteration <= 1000:
        raise ValueError("iteration outside CP1.10B pilot")
    return EARLY_COMMANDS if iteration <= 399 else LATE_COMMANDS


def validate_command_catalog(catalog) -> None:
    names = set()
    for name, command, _mode in catalog:
        if name in names:
            raise ValueError(f"duplicate command case: {name}")
        names.add(name)
        if sum(abs(value) > 0.0 for value in command) > 1:
            raise ValueError(f"multi-axis command forbidden: {name}")
        for value in command:
            if 0.0 < abs(value) < 0.1 - 1e-9:
                raise ValueError(f"command below fixed nonzero floor: {name}")


validate_command_catalog(EARLY_COMMANDS)
validate_command_catalog(LATE_COMMANDS)


