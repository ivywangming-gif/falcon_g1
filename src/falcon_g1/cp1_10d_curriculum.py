"""Frozen sequential command curriculum for CP1.10D."""

from __future__ import annotations

import math

from .cp1_10c_census import CENSUS_CASES


STAGES = ("R0", "R1", "R2", "R3")
ANCHOR_CASES = (
    "vx_pos_0.2",
    "vx_pos_0.4",
    "vy_neg_0.4",
    "vy_pos_0.5",
    "vy_neg_0.5",
    "arc_neg_0.2",
    "arc_pos_0.3",
    "arc_neg_0.3",
    "arc_pos_0.4",
)
CASE_BY_NAME = {case[0]: case for case in CENSUS_CASES}


def _names(prefixes: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(case[0] for case in CENSUS_CASES if case[0].startswith(prefixes))


VX_CASES = _names(("vx_pos_", "vx_neg_"))
YAW_CASES = _names(("yaw_pos_", "yaw_neg_"))
VY_CASES = _names(("vy_pos_", "vy_neg_"))
ARC_CASES = _names(("arc_pos_", "arc_neg_"))


def enabled_case_names(stage: str) -> tuple[str, ...]:
    if stage not in STAGES:
        raise ValueError(f"unknown CP1.10D stage: {stage}")
    names = ["stand", *ANCHOR_CASES]
    if stage in ("R1", "R2", "R3"):
        names.extend((*VX_CASES, *YAW_CASES))
    if stage in ("R2", "R3"):
        names.extend(VY_CASES)
    if stage == "R3":
        names.extend(ARC_CASES)
    return tuple(dict.fromkeys(names))


def enabled_cases(stage: str):
    return tuple(CASE_BY_NAME[name] for name in enabled_case_names(stage))


def sampling_cases(stage: str):
    unique = enabled_cases(stage)
    nonstand = tuple(case for case in unique if case[0] != "stand")
    if stage == "R0":
        stand_copies = len(nonstand)
    else:
        stand_copies = math.ceil(len(nonstand) / 3.0)
    return (CASE_BY_NAME["stand"],) * stand_copies + nonstand


def stand_probability(stage: str) -> float:
    catalog = sampling_cases(stage)
    return sum(case[0] == "stand" for case in catalog) / len(catalog)


def validate_curriculum() -> None:
    if stand_probability("R0") != 0.5:
        raise ValueError("R0 requires exactly 50 percent stand")
    if any(stand_probability(stage) < 0.25 for stage in STAGES[1:]):
        raise ValueError("R1-R3 require at least 25 percent stand")
    for previous, current in zip(STAGES, STAGES[1:]):
        if not set(enabled_case_names(previous)) < set(enabled_case_names(current)):
            raise ValueError("curriculum stage case sets must grow strictly")
    expected_arcs = {
        f"arc_{sign}_{speed:.1f}"
        for speed in (0.1, 0.2, 0.3, 0.4, 0.5)
        for sign in ("pos", "neg")
    }
    if set(ARC_CASES) != expected_arcs:
        raise ValueError("R3 arcs must be the paired ten-case catalog")


validate_curriculum()
