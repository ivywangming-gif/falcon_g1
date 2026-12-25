import math

import torch

from falcon_g1.cp1_7_training import ACTOR_OBSERVATION_SCHEMA, build_actor_frame_torch
from falcon_g1.cp1_policy import OBSERVATION_DIMS, OBSERVATION_ORDER, OBSERVATION_SCALES
from falcon_g1.lower_actor_v2 import build_lower_observation, rotate_world_to_body_wxyz


def test_legacy_575_contract_and_lower_ordering():
    assert ACTOR_OBSERVATION_SCHEMA["actor_observation_dim"] == 575
    assert ACTOR_OBSERVATION_SCHEMA["history_length"] == 5
    assert ACTOR_OBSERVATION_SCHEMA["history_order"] == "oldest_to_newest"
    assert ACTOR_OBSERVATION_SCHEMA["field_order"] == list(OBSERVATION_ORDER)
    fields = {
        name: torch.full((2, OBSERVATION_DIMS[name]), index + 1.0)
        for index, name in enumerate(OBSERVATION_ORDER)
    }
    frame = build_actor_frame_torch(fields)
    offset = 0
    for index, name in enumerate(OBSERVATION_ORDER):
        width = OBSERVATION_DIMS[name]
        expected = (index + 1.0) * OBSERVATION_SCALES[name]
        assert torch.allclose(frame[:, offset:offset + width], torch.full((2, width), expected))
        offset += width
    legacy = torch.arange(575, dtype=torch.float32).repeat(2, 1)
    world = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, -1.0]])
    identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1)
    lower = build_lower_observation(legacy, world, identity)
    assert torch.equal(lower[:, :575], legacy)
    assert torch.equal(lower[:, 575:578], world)


def test_world_to_body_rotation_wxyz_analytic():
    half = math.sqrt(0.5)
    yaw_plus_90 = torch.tensor([[half, 0.0, 0.0, half]])
    world_x = torch.tensor([[1.0, 0.0, 0.0]])
    body = rotate_world_to_body_wxyz(world_x, yaw_plus_90)
    assert torch.allclose(body, torch.tensor([[0.0, -1.0, 0.0]]), atol=1e-6)
    identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    assert torch.equal(rotate_world_to_body_wxyz(world_x, identity), world_x)
