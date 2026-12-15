"""Loader and assertions for the single canonical 29-joint mapping."""

from __future__ import annotations

import json
from pathlib import Path


EXPECTED = ["left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint", "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]


def load_joint_contract(path: str | Path) -> dict:
    contract = json.loads(Path(path).read_text())
    if contract.get("schema") != "G1_29DOF_CANONICAL_JOINT_CONTRACT.v1":
        raise ValueError("unsupported canonical joint contract")
    entries = contract.get("entries", [])
    names = contract.get("canonical_joint_names", [])
    if names != EXPECTED or len(entries) != 29:
        raise ValueError("canonical G1 joint list must contain the expected 29 names")
    for index, entry in enumerate(entries):
        if entry.get("name") != EXPECTED[index] or entry.get("unitree_motor_index") != index or entry.get("falcon_vector_index") != index or entry.get("kp_index") != index or entry.get("kd_index") != index:
            raise ValueError(f"non-identity canonical mapping at joint {index}")
        expected_upper = index - 15 if index >= 15 else None
        if entry.get("q_upper_index") != expected_upper:
            raise ValueError(f"q_upper mapping mismatch at joint {index}")
    if contract.get("active_motor_count") != 29 or contract.get("official_hg_lowcmd_slot_count") != 35:
        raise ValueError("G1/official HG slot counts changed")
    return contract
