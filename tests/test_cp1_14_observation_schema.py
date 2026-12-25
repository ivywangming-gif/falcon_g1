from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), "/root/autodl-tmp/robotics/falcon_sandbox/FALCON"]
import cp1_13r_bootstrap  # noqa: F401,E402

from falcon_g1.cp1_14_native import (  # noqa: E402
    CP114_BASE_SCHEMA,
    CP114FrozenUpperActor,
    CP114NativePPO,
    CP114ObservationSchema,
    CP114StudentLowerActor,
    LOGGER_CONTRACT_VERSION,
    build_precision_extra_observation,
    build_static_student,
    build_student_lower_observation,
    build_cp114_module_metadata,
    checkpoint_schema_fields,
    create_cp114_rollout_storage,
    insert_cp114_multi_transitions,
    state_dict_sha256,
    validate_checkpoint_schema,
    validate_cp114_frozen_metadata,
)


@pytest.fixture(scope="module")
def official_student():
    torch.manual_seed(14)
    return build_static_student()


def test_schema_dimensions_and_stable_hash():
    schema = CP114ObservationSchema(critic_dim=128)
    assert schema.legacy_actor_dim + schema.extra_precision_dim == schema.student_lower_dim == 581
    assert schema.to_dict()["extra_order"] == list(CP114_BASE_SCHEMA.extra_order)
    assert schema.sha256 == CP114ObservationSchema(critic_dim=128).sha256


def test_extra_observation_order_and_signed_error():
    base_lin = torch.tensor([[1.0, -2.0, 3.0]])
    command = torch.tensor([[1.5, -1.0, -0.5]])
    base_ang = torch.tensor([[7.0, 8.0, 2.0]])
    extra = build_precision_extra_observation(base_lin, command, base_ang)
    assert torch.equal(extra, torch.tensor([[1.0, -2.0, 3.0, 0.5, 1.0, -2.5]]))


def test_student_prefix_and_shape():
    legacy = torch.randn(4, 575)
    extra = build_student_lower_observation(
        legacy,
        torch.randn(4, 3),
        torch.randn(4, 3),
        torch.randn(4, 3),
    )
    assert extra.shape == (4, 581)
    assert torch.equal(extra[:, :575], legacy)


def test_storage_schema_shapes_and_detached_buffers():
    schema = CP114ObservationSchema(critic_dim=8)
    storage = create_cp114_rollout_storage(3, 4, "cpu", schema, {"lower_body": 15, "upper_body": 14})
    assert storage.actor_obs.shape == (4, 3, 575)
    assert storage.actor_obs_lower.shape == (4, 3, 581)
    assert storage.critic_obs.shape == (4, 3, 8)
    assert not storage.actor_obs.requires_grad and storage.actor_obs.grad_fn is None


def _transition_bundle(num_envs=3, critic_dim=8):
    transitions = __import__("humanoidverse.agents.modules.data_utils", fromlist=["RolloutStorage"]).RolloutStorage.MultiTransitions(
        keys=["lower_body", "upper_body"]
    )
    lower = transitions.transition_lower_body
    upper = transitions.transition_upper_body
    lower.actor_obs = torch.randn(num_envs, 581)
    upper.actor_obs = lower.actor_obs[:, :575].clone()
    critic = torch.randn(num_envs, critic_dim)
    lower.critic_obs = critic.clone()
    upper.critic_obs = critic.clone()
    for key, transition, action_dim in (("lower_body", lower, 15), ("upper_body", upper, 14)):
        transition.actions = torch.randn(num_envs, action_dim)
        transition.rewards = torch.randn(num_envs, 1)
        transition.dones = torch.zeros(num_envs, 1)
        transition.values = torch.randn(num_envs, 1)
        transition.actions_log_prob = torch.randn(num_envs, 1)
        transition.action_mean = torch.randn(num_envs, action_dim)
        transition.action_sigma = torch.ones(num_envs, action_dim)
    return transitions


def test_transition_insertion_and_minibatch_schema():
    schema = CP114ObservationSchema(critic_dim=8)
    storage = create_cp114_rollout_storage(3, 4, "cpu", schema, {"lower_body": 15, "upper_body": 14})
    for _ in range(4):
        insert_cp114_multi_transitions(storage, _transition_bundle(), schema, {"lower_body": 15, "upper_body": 14})
    assert storage.step == 4
    batch = next(storage.mini_batch_generator(2, 1))
    assert batch["actor_obs_lower"].shape[-1] == 581
    assert batch["actor_obs"].shape[-1] == 575
    assert batch["critic_obs"].shape[-1] == 8


def test_transition_rejects_575_student_schema():
    schema = CP114ObservationSchema(critic_dim=8)
    storage = create_cp114_rollout_storage(3, 1, "cpu", schema, {"lower_body": 15, "upper_body": 14})
    transitions = _transition_bundle()
    transitions.transition_lower_body.actor_obs = torch.randn(3, 575)
    with pytest.raises(AssertionError, match="student_lower_obs"):
        insert_cp114_multi_transitions(storage, transitions, schema, {"lower_body": 15, "upper_body": 14})


def test_network_input_and_output_contract(official_student):
    official, student = official_student
    assert student(torch.randn(2, 581)).shape == (2, 15)
    assert official.lower_body(torch.randn(2, 575)).shape == (2, 15)
    assert official.upper_body(torch.randn(2, 575)).shape == (2, 14)
    with pytest.raises(ValueError):
        student(torch.randn(2, 575))


def test_student_teacher_zero_init_and_frozen_paths(official_student):
    official, student = official_student
    legacy = torch.randn(16, 575)
    with torch.no_grad():
        teacher = official.lower_body(legacy)
        candidate = student(torch.cat((legacy, torch.zeros(16, 6)), dim=-1))
    assert (teacher - candidate).abs().max() <= 1e-6
    assert all(not p.requires_grad for p in official.lower_body.parameters())
    assert all(not p.requires_grad for p in official.upper_body.parameters())
    upper = CP114FrozenUpperActor(official.upper_body)
    assert all(not p.requires_grad for p in upper.parameters())


def test_synthetic_update_gradients_are_finite_and_nonzero(official_student):
    official, student_net = official_student
    actor = CP114StudentLowerActor(official.lower_body)
    upper = CP114FrozenUpperActor(official.upper_body)
    critic = nn.Linear(8, 1)
    actor_optimizer = torch.optim.AdamW(
        [
            {"params": actor.actor.precision_projection.parameters(), "lr": 1e-4},
            {"params": actor.actor.legacy_projection.parameters(), "lr": 5e-6},
        ],
        weight_decay=0.0,
    )
    critic_optimizer = torch.optim.AdamW(critic.parameters(), lr=1e-4, weight_decay=0.0)
    hashes_before = {
        "student": state_dict_sha256(actor),
        "critic": state_dict_sha256(critic),
        "teacher": state_dict_sha256(official.lower_body),
        "upper": state_dict_sha256(upper),
    }
    lower_obs = torch.randn(16, 581)
    critic_obs = torch.randn(16, 8)
    actor.update_distribution(lower_obs)
    actions = actor.distribution.sample()
    old_log_prob = actor.get_actions_log_prob(actions).detach()
    actor.update_distribution(lower_obs)
    ratio = torch.exp(actor.get_actions_log_prob(actions) - old_log_prob)
    actor_loss = (ratio * torch.randn(16)).mean() + 0.1 * actor.action_mean.square().mean()
    critic_loss = (critic(critic_obs) - torch.randn(16, 1)).square().mean()
    actor_loss.backward()
    critic_loss.backward()
    precision_grads = [p.grad for p in actor.actor.precision_projection.parameters()]
    legacy_grads = [p.grad for p in actor.actor.legacy_projection.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in precision_grads + legacy_grads)
    assert sum(float(g.abs().sum()) for g in precision_grads) > 0.0
    assert sum(float(g.abs().sum()) for g in legacy_grads) > 0.0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in critic.parameters())
    assert all(p.grad is None for p in official.lower_body.parameters())
    assert all(p.grad is None for p in official.upper_body.parameters())
    assert all(p.grad is None for p in upper.parameters())
    actor_optimizer.step()
    critic_optimizer.step()
    assert state_dict_sha256(actor) != hashes_before["student"]
    assert state_dict_sha256(critic) != hashes_before["critic"]
    assert state_dict_sha256(official.lower_body) == hashes_before["teacher"]
    assert state_dict_sha256(upper) == hashes_before["upper"]


def test_checkpoint_schema_is_strict():
    expected = CP114ObservationSchema(critic_dim=128)
    payload = checkpoint_schema_fields(expected)
    validate_checkpoint_schema(payload, expected)
    bad = dict(payload)
    bad["observation_schema"] = dict(payload["observation_schema"], student_lower_dim=575)
    with pytest.raises(ValueError, match="schema mismatch"):
        validate_checkpoint_schema(bad, expected)
    missing = {"observation_schema": expected.to_dict()}
    with pytest.raises(ValueError, match="schema mismatch"):
        validate_checkpoint_schema(missing, expected)

class _RecordingWriter:
    def __init__(self):
        self.values = {}

    def add_scalar(self, name, value, step):
        self.values[name] = (float(value), step)


def _logger_fixture(official):
    actors = {
        "lower_body": CP114StudentLowerActor(official.lower_body),
        "upper_body": CP114FrozenUpperActor(official.upper_body),
    }
    actor_optimizers = {
        "lower_body": torch.optim.AdamW(
            [
                {"params": actors["lower_body"].actor.precision_projection.parameters(), "lr": 1e-4, "name": "precision_projection"},
                {"params": actors["lower_body"].actor.legacy_projection.parameters(), "lr": 5e-6, "name": "legacy_lower"},
                {"params": [actors["lower_body"].std], "lr": 1e-4, "name": "lower_action_std"},
            ],
            weight_decay=0.0,
        )
    }
    critics = {"lower_body": nn.Linear(8, 1), "upper_body": nn.Linear(8, 1)}
    critic_optimizers = {
        key: torch.optim.AdamW(critic.parameters(), lr=1e-4, weight_decay=0.0)
        for key, critic in critics.items()
    }
    metadata = build_cp114_module_metadata(
        actor_optimizers, critic_optimizers, actors, official.lower_body
    )
    return actors, actor_optimizers, critics, critic_optimizers, metadata


def test_logger_contract_registry_and_learning_rates(official_student):
    official, _ = official_student
    actors, actor_optimizers, critics, critic_optimizers, metadata = _logger_fixture(official)
    assert set(actor_optimizers) == {"lower_body"}
    assert metadata["optimizer_registry"]["actor"] == ["lower_body"]
    assert metadata["lower_body"]["optimizer_present"] is True
    assert metadata["lower_body"]["legacy_lr"] == 5e-6
    assert metadata["lower_body"]["precision_projection_lr"] == 1e-4
    assert set(metadata["critic"]["learning_rates"].values()) == {1e-4}
    for key in ("upper_body", "teacher_lower"):
        assert metadata[key]["trainable"] is False
        assert metadata[key]["frozen"] is True
        assert metadata[key]["optimizer_present"] is False
    assert metadata["upper_optimizer_state_present"] is False
    assert metadata["teacher_optimizer_state_present"] is False


def test_logger_writes_real_lrs_and_frozen_metadata(official_student, tmp_path):
    official, _ = official_student
    actors, actor_optimizers, critics, critic_optimizers, metadata = _logger_fixture(official)
    writer = _RecordingWriter()
    fake = SimpleNamespace(
        writer=writer,
        module_metadata=lambda: metadata,
        actors=actors,
        config={},
        keys=["lower_body", "upper_body"],
        rewbuffer_decoupled={"lower_body": [], "upper_body": []},
        env=SimpleNamespace(),
        cp1_14_metrics_path=tmp_path / "metrics.jsonl",
        tot_time=0.0,
        contract_evidence=lambda: {"teacher_lower_hash_unchanged": True, "upper_actor_hash_unchanged": True},
    )
    log = {"it": 0, "loss_dict": {"Value_lower_body": 1.0}, "collection_time": 1.0, "learn_time": 1.0, "rewbuffer": [], "lenbuffer": []}
    train = {"fps": 10, "mean_std": {"lower_body": 0.05, "upper_body": 0.05}}
    CP114NativePPO._logging_to_writer(fake, log, train, {})
    expected = {
        "actor/lower_body/legacy_lr": 5e-6,
        "actor/lower_body/precision_projection_lr": 1e-4,
        "actor/upper_body/trainable": 0.0,
        "actor/upper_body/optimizer_present": 0.0,
        "actor/upper_body/frozen": 1.0,
        "teacher/lower_body/optimizer_present": 0.0,
        "critic/lr": 1e-4,
    }
    assert {key: writer.values[key][0] for key in expected} == expected
    assert not any("learning_rate_upper_body" in key for key in writer.values)
    metric = json.loads((tmp_path / "metrics.jsonl").read_text())
    assert metric["logger_contract_version"] == LOGGER_CONTRACT_VERSION
    assert metric["module_metadata"] == metadata


def test_logger_disabled_writer_is_supported(official_student, tmp_path):
    official, _ = official_student
    actors, actor_optimizers, critics, critic_optimizers, metadata = _logger_fixture(official)
    fake = SimpleNamespace(
        writer=None,
        module_metadata=lambda: metadata,
        actors=actors,
        config={},
        keys=["lower_body", "upper_body"],
        rewbuffer_decoupled={"lower_body": [], "upper_body": []},
        env=SimpleNamespace(),
        cp1_14_metrics_path=tmp_path / "disabled.jsonl",
        tot_time=0.0,
        contract_evidence=lambda: {},
    )
    log = {"it": 0, "loss_dict": {}, "collection_time": 1.0, "learn_time": 1.0, "rewbuffer": [], "lenbuffer": []}
    train = {"fps": 10, "mean_std": {"lower_body": 0.05, "upper_body": 0.05}}
    CP114NativePPO._logging_to_writer(fake, log, train, {})
    assert json.loads((tmp_path / "disabled.jsonl").read_text())["writer_enabled"] is False


def test_frozen_checkpoint_metadata_rejects_optimizer_state(official_student):
    official, _ = official_student
    actors, actor_optimizers, critics, critic_optimizers, metadata = _logger_fixture(official)
    payload = {
        "module_metadata": metadata,
        "actor_optimizer_state_dict": {"lower_body": actor_optimizers["lower_body"].state_dict()},
        "upper_optimizer_present": False,
        "teacher_lower_optimizer_present": False,
    }
    validate_cp114_frozen_metadata(payload, metadata)
    payload["actor_optimizer_state_dict"]["upper_body"] = {}
    with pytest.raises(ValueError, match="forbidden frozen optimizer"):
        validate_cp114_frozen_metadata(payload, metadata)


def test_checkpoint_roundtrip_has_no_frozen_optimizer(official_student, tmp_path, monkeypatch):
    official, _ = official_student
    actors, actor_optimizers, critics, critic_optimizers, metadata = _logger_fixture(official)
    fake = SimpleNamespace(
        actors=actors,
        teacher_lower=official.lower_body,
        teacher_upper=official.upper_body,
        critics=critics,
        actor_optimizers=actor_optimizers,
        critic_optimizers=critic_optimizers,
        actor_learning_rates={"lower_body": 5e-6},
        critic_learning_rates={"lower_body": 1e-4, "upper_body": 1e-4},
        keys=["lower_body", "upper_body"],
        current_learning_iteration=2,
        env=SimpleNamespace(cp1_14_update=2, cp1_13_resample_round=3),
        resume_metadata={"usd_sha256": "usd"},
        observation_schema=CP114ObservationSchema(critic_dim=128),
        official_onnx_sha256="onnx",
        device="cpu",
        module_metadata=lambda: metadata,
        contract_evidence=lambda: {},
        _teacher_weight=lambda: 1.0,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    path = tmp_path / "model_2.pt"
    CP114NativePPO.save(fake, path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["upper_actor_frozen"] is True
    assert payload["upper_optimizer_present"] is False
    assert payload["teacher_lower_frozen"] is True
    assert payload["teacher_lower_optimizer_present"] is False
    assert set(payload["actor_optimizer_state_dict"]) == {"lower_body"}
    assert payload["scheduler_state_dict"]["managed_actor_keys"] == ["lower_body"]
    CP114NativePPO.load(fake, path)
    assert fake.current_learning_iteration == 2


def test_driver_failure_status_contract_present():
    source = (REPO / "scripts/cp1_14_campaign_driver.sh").read_text()
    for token in ("write_failure_status", "WORKER_EXIT_", "training_process_alive", "wait \"$HPID\""):
        assert token in source

