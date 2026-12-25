"""S1H frozen-lower PPO: a minimal 54-D upper residual branch only."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn, optim

from humanoidverse.agents.modules.data_utils import RolloutStorage

from .s1r_dual_ppo import (
    CRITIC_OBS_DIM,
    LOWER_ACTION_DIM,
    OFFICIAL_ONNX_SHA256,
    S1RCritic,
    S1RGaussianActor,
    UPPER_ACTION_DIM,
    ConfigNode,
    build_recovered_s1r_actors,
    sha256,
)
from .s1u_upper_ppo import S1UUpperPPO, UPPER_KEY, _clone_state_dict_cpu, module_sha256, state_dict_sha256


S1H_UPPER_OBS_DIM = 54


class S1HResidualActor(nn.Module):
    """Small zero-mean residual controller; it does not encode a push posture."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(S1H_UPPER_OBS_DIM, 128), nn.ELU(),
            nn.Linear(128, 128), nn.ELU(),
            nn.Linear(128, UPPER_ACTION_DIM),
        )
        # The D_LEGAL anchor is the exact initial behavior.  Zero output is
        # therefore intentional, rather than a learned nominal posture.
        final = self.layers[-1]
        with torch.no_grad():
            final.weight.zero_()
            final.bias.zero_()

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        if observation.shape[-1] != S1H_UPPER_OBS_DIM:
            raise ValueError(f"S1H_UPPER_OBS_DIM_MISMATCH:{tuple(observation.shape)}")
        return self.layers(observation)


class S1HUpperPPO(S1UUpperPPO):
    """Reuse FALCON PPO/storage while registering only the S1H upper branch."""

    def _setup_models_and_optimizer(self):
        recovered, lower_provenance, lower_regression = build_recovered_s1r_actors(
            self.lower_recovered, self.upper_recovered, self.device
        )
        self.frozen_lower_actor = recovered["lower_body"]
        self.frozen_lower_actor.eval()
        for parameter in self.frozen_lower_actor.parameters():
            parameter.requires_grad_(False)
        self._frozen_lower_reference = _clone_state_dict_cpu(self.frozen_lower_actor)
        self.frozen_lower_checksum_initial = module_sha256(self.frozen_lower_actor)

        upper = S1RGaussianActor(
            S1HResidualActor(),
            torch.full((UPPER_ACTION_DIM,), 0.01, dtype=torch.float32),
        ).to(self.device)
        self.actors = nn.ModuleDict({UPPER_KEY: upper})
        self.critics = nn.ModuleDict({UPPER_KEY: S1RCritic().to(self.device)})
        self.actor_learning_rates = {UPPER_KEY: float(self.actor_learning_rate)}
        self.critic_learning_rates = {UPPER_KEY: float(self.critic_learning_rate)}
        self.actor_optimizers = {
            UPPER_KEY: optim.AdamW(
                self.actors[UPPER_KEY].parameters(),
                lr=self.actor_learning_rates[UPPER_KEY],
                weight_decay=float(self.config.get("weight_decay", 0.01)),
            )
        }
        self.critic_optimizers = {
            UPPER_KEY: optim.AdamW(
                self.critics[UPPER_KEY].parameters(),
                lr=self.critic_learning_rates[UPPER_KEY],
                weight_decay=float(self.config.get("weight_decay", 0.01)),
            )
        }
        self.provenance = {
            "campaign": "PUSH_FALCON_S1H",
            "lower_initialization": "verified_official_recovered_FALCON_actor_only",
            "lower_source": lower_provenance["lower_source"],
            "lower_sha256": lower_provenance["lower_sha256"],
            "official_onnx_sha256": OFFICIAL_ONNX_SHA256,
            "upper_initialization": "fresh_zero_mean_minimal_54D_residual_about_D_LEGAL_anchor",
            "iteration250_or_1250_used": False,
            "s1r_best_or_last_used": False,
        }
        self.initialization_regression = {
            "status": "PASS",
            "lower_official_regression": lower_regression["lower_official_output_max_abs"],
            "lower_official_atol": lower_regression["official_output_equivalence_atol"],
            "upper_observation_dim": S1H_UPPER_OBS_DIM,
            "upper_final_layer_max_abs": float(self.actors[UPPER_KEY].actor.layers[-1].weight.abs().max()),
            "upper_final_bias_max_abs": float(self.actors[UPPER_KEY].actor.layers[-1].bias.abs().max()),
            "upper_initial_std": self.actors[UPPER_KEY].std.detach().cpu().tolist(),
            "lower_frozen_checksum_initial": self.frozen_lower_checksum_initial,
        }
        self.env.set_frozen_lower_actor(self.frozen_lower_actor)
        self.actors[UPPER_KEY].set_action_bound(self.env.physical_env.upper_residual_delta_limit)
        self.initialization_regression["upper_delta_bound_rad"] = self.env.physical_env.upper_residual_delta_limit.detach().cpu().tolist()
        self.initialization_regression["upper_absolute_bound_rad"] = self.env.physical_env.upper_residual_absolute_limit.detach().cpu().tolist()
        self._assert_frozen_lower_integrity()

    def _setup_storage(self):
        self.storage = RolloutStorage(self.env.num_envs, self.num_steps_per_env, device=self.device)
        self.storage.register_key("actor_obs", shape=(S1H_UPPER_OBS_DIM,), dtype=torch.float)
        self.storage.register_key("critic_obs", shape=(CRITIC_OBS_DIM,), dtype=torch.float)
        self.storage.register_key("actions_" + UPPER_KEY, shape=(UPPER_ACTION_DIM,), dtype=torch.float)
        for name in ("rewards", "dones", "returns", "advantages", "values", "actions_log_prob"):
            self.storage.register_key(name + "_" + UPPER_KEY, shape=(1,), dtype=torch.float)
        self.storage.register_key("action_mean_" + UPPER_KEY, shape=(UPPER_ACTION_DIM,), dtype=torch.float)
        self.storage.register_key("action_sigma_" + UPPER_KEY, shape=(UPPER_ACTION_DIM,), dtype=torch.float)

    def synthetic_gradient_contract_test(self, batch_size: int = 32) -> dict:
        actor_obs = torch.randn(batch_size, S1H_UPPER_OBS_DIM, device=self.device)
        critic_obs = torch.randn(batch_size, CRITIC_OBS_DIM, device=self.device)
        actor = self.actors[UPPER_KEY]
        with torch.no_grad():
            actor.act(actor_obs)
            bound = actor.action_bound.to(self.device)
            action = (actor.action_mean.detach() + 0.15 * bound * torch.tanh(torch.linspace(0.05, 0.15, UPPER_ACTION_DIM, device=self.device))).clamp(-bound * .9999, bound * .9999)
            old_log_prob = actor.get_actions_log_prob(action).detach().unsqueeze(1)
            old_mu, old_sigma = actor.action_mean.detach().clone(), actor.action_std.detach().clone()
        state = {
            "actor_obs": actor_obs, "critic_obs": critic_obs,
            "actions_" + UPPER_KEY: action,
            "values_" + UPPER_KEY: torch.zeros(batch_size, 1, device=self.device),
            "advantages_" + UPPER_KEY: torch.linspace(-.75, 1.25, batch_size, device=self.device).unsqueeze(1),
            "returns_" + UPPER_KEY: torch.linspace(-.4, .6, batch_size, device=self.device).unsqueeze(1),
            "actions_log_prob_" + UPPER_KEY: old_log_prob,
            "action_mean_" + UPPER_KEY: old_mu,
            "action_sigma_" + UPPER_KEY: old_sigma,
        }
        lower_before = module_sha256(self.frozen_lower_actor)
        actor.zero_grad(set_to_none=True); self.critics[UPPER_KEY].zero_grad(set_to_none=True); self.frozen_lower_actor.zero_grad(set_to_none=True)
        actor_loss, _critic_loss, *_ = self._compute_ppo_loss(state, UPPER_KEY)
        actor_loss.backward()
        upper_actor_grad = float(torch.sqrt(torch.stack([p.grad.square().sum() for p in actor.parameters() if p.grad is not None]).sum()))
        lower_actor_grad = sum(float(p.grad.square().sum()) for p in self.frozen_lower_actor.parameters() if p.grad is not None) ** .5
        actor.zero_grad(set_to_none=True); self.critics[UPPER_KEY].zero_grad(set_to_none=True); self.frozen_lower_actor.zero_grad(set_to_none=True)
        _actor_loss, critic_loss, *_ = self._compute_ppo_loss(state, UPPER_KEY)
        critic_loss.backward()
        upper_critic_grad = float(torch.sqrt(torch.stack([p.grad.square().sum() for p in self.critics[UPPER_KEY].parameters() if p.grad is not None]).sum()))
        lower_critic_grad = sum(float(p.grad.square().sum()) for p in self.frozen_lower_actor.parameters() if p.grad is not None) ** .5
        actor.zero_grad(set_to_none=True); self.critics[UPPER_KEY].zero_grad(set_to_none=True); self.frozen_lower_actor.zero_grad(set_to_none=True)
        lower_after = module_sha256(self.frozen_lower_actor)
        integrity = self._assert_frozen_lower_integrity()
        result = {
            "upper_actor_grad_l2": upper_actor_grad,
            "upper_critic_grad_l2": upper_critic_grad,
            "lower_actor_grad_l2_after_upper_actor_loss": lower_actor_grad,
            "lower_actor_grad_l2_after_upper_critic_loss": lower_critic_grad,
            "lower_checksum_unchanged": lower_before == lower_after,
            "lower_integrity": integrity,
        }
        result["status"] = "PASS" if upper_actor_grad > 0 and upper_critic_grad > 0 and lower_actor_grad == 0 and lower_critic_grad == 0 and result["lower_checksum_unchanged"] and integrity["parameters_exactly_equal"] else "FAIL"
        return result

    def contract_snapshot(self) -> dict:
        integrity = self.lower_integrity()
        return {
            "status": "PASS" if integrity["parameters_exactly_equal"] and integrity["requires_grad_all_false"] and not integrity["optimizer_contains_lower"] else "FAIL",
            "parent_algorithm": "humanoidverse.agents.decouple.ppo_decoupled_wbc_ma.PPOMultiActorCritic",
            "storage": "humanoidverse.agents.modules.data_utils.RolloutStorage",
            "rollout": "one 29-D physical rollout: frozen official lower 15-D plus trainable upper residual 14-D",
            "lower": {"actor_observation_dim": 575, "frozen": True, "ppo_loss": False, "critic": False, "optimizer": False, "checksum": integrity},
            "upper": {"actor_observation_dim": S1H_UPPER_OBS_DIM, "actor": "zero-mean minimal residual", "critic": "private", "ppo_loss": True, "gae": True},
            "shared_scalar_reward_enters_ppo": False,
            "timeout_bootstrap_source": "captured_pre_reset_terminal_critic_obs",
            "terminated_bootstrap": False,
        }

    def save_checkpoint(self, path: Path, infos: dict | None = None):
        self._assert_frozen_lower_integrity()
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "s1h_format": 1,
            "upper_actor_model_state_dict": self.actors[UPPER_KEY].state_dict(),
            "upper_critic_model_state_dict": self.critics[UPPER_KEY].state_dict(),
            "upper_actor_optimizer_state_dict": self.actor_optimizers[UPPER_KEY].state_dict(),
            "upper_critic_optimizer_state_dict": self.critic_optimizers[UPPER_KEY].state_dict(),
            "frozen_lower_actor_state_dict": self.frozen_lower_actor.state_dict(),
            "frozen_lower_checksum": self.frozen_lower_checksum_initial,
            "iter": self.current_learning_iteration,
            "infos": infos or {}, "provenance": self.provenance,
            "initialization_regression": self.initialization_regression,
            "contract": self.contract_snapshot(),
        }, path)

    def load_s1h_checkpoint(self, path: Path, load_optimizer: bool = False):
        payload = torch.load(Path(path), map_location=self.device, weights_only=False)
        if payload.get("s1h_format") != 1:
            raise RuntimeError("S1H_CHECKPOINT_FORMAT_MISMATCH")
        if payload.get("frozen_lower_checksum") != self.frozen_lower_checksum_initial or state_dict_sha256(payload["frozen_lower_actor_state_dict"]) != self.frozen_lower_checksum_initial:
            raise RuntimeError("S1H_CHECKPOINT_FROZEN_LOWER_MISMATCH")
        self.actors[UPPER_KEY].load_state_dict(payload["upper_actor_model_state_dict"], strict=True)
        self.critics[UPPER_KEY].load_state_dict(payload["upper_critic_model_state_dict"], strict=True)
        if load_optimizer:
            self.actor_optimizers[UPPER_KEY].load_state_dict(payload["upper_actor_optimizer_state_dict"])
            self.critic_optimizers[UPPER_KEY].load_state_dict(payload["upper_critic_optimizer_state_dict"])
        self.current_learning_iteration = int(payload.get("iter", 0))
        self._assert_frozen_lower_integrity()
        return payload


def make_s1h_ppo_config(*, actor_lr: float = 1.0e-5, critic_lr: float = 3.0e-4, rollout_steps: int = 24, epochs: int = 3, minibatches: int = 8) -> ConfigNode:
    return ConfigNode(save_interval=5, num_steps_per_env=int(rollout_steps), load_optimizer=True, num_learning_iterations=1, init_at_random_ep_len=False, desired_kl=None, schedule="fixed", actor_learning_rate=float(actor_lr), critic_learning_rate=float(critic_lr), clip_param=.2, num_learning_epochs=int(epochs), num_mini_batches=int(minibatches), gamma=.99, lam=.95, value_loss_coef=1., entropy_coef=.002, max_grad_norm=1., use_clipped_value_loss=True, weight_decay=.01)


__all__ = ["S1H_UPPER_OBS_DIM", "S1HResidualActor", "S1HUpperPPO", "make_s1h_ppo_config"]
