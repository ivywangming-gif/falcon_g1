import numpy as np

from falcon_g1.cp1_policy import DEFAULT_JOINT_POS, ObservationHistory
from falcon_g1.vofa_g1_local_executor import (
    HIGH_ACTION_DIM,
    PRIVILEGED_CRITIC_DIM,
    TEACHER_ACTOR_DIM,
    TEMPLATE_REAR_BIMANUAL,
    adapt_high_action,
    build_falcon_fields,
    build_falcon_history_frame,
    build_privileged_critic_observation,
    build_teacher_actor_observation,
    compose_falcon_pd_target,
    interface_schema,
    rear_bimanual_template_one_hot,
    termination_flags,
    vofa_reward_terms,
)


def actor_fields():
    return {
        "base_linear_velocity_b": np.zeros(3),
        "base_angular_velocity_b": np.zeros(3),
        "projected_gravity_b": [0.0, 0.0, -1.0],
        "upper_q_official": np.zeros(14),
        "upper_qd_official": np.zeros(14),
        "previous_high_action": np.zeros(HIGH_ACTION_DIM),
        "left_legal_hand_relative_box_b": np.zeros(3),
        "right_legal_hand_relative_box_b": np.zeros(3),
        "box_orientation_rpy_b": np.zeros(3),
        "local_goal_box": np.zeros(3),
        "template_id_one_hot": rear_bimanual_template_one_hot(TEMPLATE_REAR_BIMANUAL),
    }


def critic_fields():
    return {
        "legal_hand_contact_flags": np.zeros(2),
        "box_position_b": np.zeros(3),
        "box_linear_velocity_b": np.zeros(3),
        "box_angular_velocity_b": np.zeros(3),
        "box_mass_kg": [5.0],
        "box_dimensions_m": [1.4, 0.7, 0.8],
        "legal_hand_contact_forces_b": np.zeros(6),
        "box_collision_flags": np.zeros(3),
    }


def test_privileged_observation_dimensions_are_explicit():
    assert build_teacher_actor_observation(actor_fields()).shape == (TEACHER_ACTOR_DIM,)
    assert build_privileged_critic_observation(actor_fields(), critic_fields()).shape == (PRIVILEGED_CRITIC_DIM,)
    assert interface_schema()["vision_or_depth_student"] is False


def test_high_action_preserves_default_falcon_fields_and_575_contract():
    high = np.zeros(HIGH_ACTION_DIM)
    adapted = adapt_high_action(high, np.zeros(14))
    assert np.allclose(adapted["locomotion_command_vx_vy_wz"], [0.3, 0.0, 0.0])
    assert np.allclose(adapted["waist_command_rad"], 0.0)
    fields = build_falcon_fields(
        q29_official=DEFAULT_JOINT_POS,
        dq29_official=np.zeros(29),
        base_ang_vel_b=np.zeros(3),
        projected_gravity_b=[0.0, 0.0, -1.0],
        previous_falcon_action=np.zeros(29),
        adapted_high_action=adapted,
    )
    assert build_falcon_history_frame(fields, ObservationHistory.zeros()).shape == (1, 575)
    target = compose_falcon_pd_target(np.zeros(29), adapted["upper_reference_q"], -np.ones(29), np.ones(29))
    assert target.shape == (29,)


def test_reward_and_termination_interfaces_are_finite_and_owned():
    terms = vofa_reward_terms(
        hand_position_error_m=[0.01, 0.02],
        object_goal_error_m=[0.1, 0.0],
        high_action_delta=np.zeros(HIGH_ACTION_DIM),
        object_roll_pitch_rad=[0.0, 0.0],
        upper_action=np.zeros(14),
    )
    assert np.isfinite(list(terms.values())).all()
    flags = termination_flags(fallen=False, illegal_nonhand_box_collision=True, numerical_invalid=False, timeout=False)
    assert flags["terminated"] is True
