import numpy as np
import pytest

from falcon_g1.vofa_v6_contract import (
    ACTOR_DIM,
    CRITIC_DIM,
    HIGH_LEVEL_ACTION_DIM,
    PROXIMAL_ARM_UPPER_INDICES,
    WRIST_UPPER_INDICES,
    OfficialCommandRanges,
    V6PhysicalCommandAdapter,
    build_actor_observation,
    build_privileged_critic_observation,
)


def _actor_fields():
    return {
        "left_right_ee_object_relative_position_b": np.zeros(6, np.float32),
        "object_rotation_matrix_b": np.zeros(9, np.float32),
        "controlled_proximal_arm_q": np.zeros(8, np.float32),
        "controlled_proximal_arm_dq": np.zeros(8, np.float32),
        "base_linear_velocity_b": np.zeros(3, np.float32),
        "base_angular_velocity_b": np.zeros(3, np.float32),
        "projected_gravity_b": np.zeros(3, np.float32),
        "relative_goal_xy_b": np.zeros(2, np.float32),
        "previous_physical_high_level_action": np.zeros(11, np.float32),
    }


def _privileged_fields():
    return {
        "object_contact_flag": np.zeros(1, np.float32),
        "object_com_b": np.zeros(3, np.float32),
        "object_mass_kg": np.ones(1, np.float32),
        "object_dimensions_m": np.ones(3, np.float32),
        "object_linear_velocity_b": np.zeros(3, np.float32),
        "object_angular_velocity_b": np.zeros(3, np.float32),
    }


def test_v6_dimensions():
    actor = build_actor_observation(_actor_fields())
    critic = build_privileged_critic_observation(actor, _privileged_fields())
    assert actor.shape == (ACTOR_DIM,)
    assert critic.shape == (CRITIC_DIM,)


def test_proximal_action_does_not_move_wrists():
    adapter = V6PhysicalCommandAdapter(OfficialCommandRanges((-1, -1, -1), (1, 1, 1), "test"))
    old = np.arange(14, dtype=np.float32)
    raw = np.zeros(HIGH_LEVEL_ACTION_DIM, dtype=np.float32)
    raw[3:] = np.arange(1, 9, dtype=np.float32)
    out = adapter.adapt(raw, old)
    np.testing.assert_allclose(out["final_q_ref_upper"][list(WRIST_UPPER_INDICES)], old[list(WRIST_UPPER_INDICES)])
    np.testing.assert_allclose(out["final_q_ref_upper"][list(PROXIMAL_ARM_UPPER_INDICES)], old[list(PROXIMAL_ARM_UPPER_INDICES)] + raw[3:])


def test_identity_rejects_wrist_channel():
    adapter = V6PhysicalCommandAdapter(OfficialCommandRanges((-1, -1, -1), (1, 1, 1), "test"))
    with pytest.raises(ValueError, match="proximal-arm"):
        adapter.identity_test(np.zeros(14, np.float32), joint_index=WRIST_UPPER_INDICES[0])
