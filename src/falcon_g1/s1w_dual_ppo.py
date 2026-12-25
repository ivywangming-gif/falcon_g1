"""S1W specialization of the local FALCON dual-agent PPO implementation.

It keeps the S1P object observation/storage path and its independent critics,
returns and GAE.  The only initialization change is intentional: the upper
branch is a residual around an attach reference, so its final action layer is
zero at iteration zero while its official hidden trunk is retained.
"""

from __future__ import annotations

import torch
from torch import nn, optim

from .s1p_dual_ppo import (
    LOWER_ACTION_DIM, UPPER_ACTION_DIM, S1PDualPPO, S1PActorBranch,
    S1PTaskAdapter, LOWER_OBS_DIM, UPPER_OBS_DIM, OFFICIAL_OBS_DIM,
    LOWER_OBJECT_OBS_DIM, _initialize_extended_actor, _linear_layers,
    _payload_std, recovered_actor_branch, sha256, OFFICIAL_ONNX_SHA256,
)
from .s1r_dual_ppo import S1RCritic, S1RGaussianActor


def build_recovered_s1w_actors(lower_path, upper_path, device, *, upper_action_bound: float = .35):
    """Initialize lower exactly official and upper as a zero residual policy."""
    lower_payload = torch.load(lower_path, map_location="cpu", weights_only=False)
    upper_payload = torch.load(upper_path, map_location="cpu", weights_only=False)
    for name, payload in (("lower", lower_payload), ("upper", upper_payload)):
        if payload.get("official_onnx_sha256") != OFFICIAL_ONNX_SHA256:
            raise RuntimeError(f"S1W_{name.upper()}_OFFICIAL_PROVENANCE_MISMATCH")
    lower_official, upper_official = recovered_actor_branch(lower_payload), recovered_actor_branch(upper_payload)
    lower = _initialize_extended_actor(lower_official, LOWER_OBS_DIM, LOWER_ACTION_DIM)
    upper = _initialize_extended_actor(upper_official, UPPER_OBS_DIM, UPPER_ACTION_DIM)
    with torch.no_grad():
        final = _linear_layers(upper)[-1]
        final.weight.zero_(); final.bias.zero_()
    lower_actor = S1RGaussianActor(lower, _payload_std(lower_payload, LOWER_ACTION_DIM))
    upper_actor = S1RGaussianActor(upper, _payload_std(upper_payload, UPPER_ACTION_DIM))
    upper_actor.set_action_bound(torch.full((UPPER_ACTION_DIM,), float(upper_action_bound)))
    actors = nn.ModuleDict({"lower_body": lower_actor, "upper_body": upper_actor}).to(device)
    reference_lower = recovered_actor_branch(lower_payload).to(device).eval()
    for parameter in reference_lower.parameters():
        parameter.requires_grad_(False)
    sample = torch.randn(31, OFFICIAL_OBS_DIM, device=device)
    with torch.no_grad():
        lower_input = torch.cat((sample, torch.zeros(sample.shape[0], LOWER_OBJECT_OBS_DIM, device=device)), dim=-1)
        upper_input = torch.cat((sample, torch.zeros(sample.shape[0], UPPER_OBS_DIM - OFFICIAL_OBS_DIM, device=device)), dim=-1)
        lower_delta = (actors["lower_body"].actor(lower_input) - lower_official.to(device)(sample)).abs().max()
        upper_mean = actors["upper_body"].actor(upper_input).abs().max()
        new_lower = _linear_layers(actors["lower_body"].actor)[0].weight[:, OFFICIAL_OBS_DIM:].abs().max()
        new_upper = _linear_layers(actors["upper_body"].actor)[0].weight[:, OFFICIAL_OBS_DIM:].abs().max()
    regression = {
        "status": "PASS" if float(lower_delta) <= 1.e-5 and float(upper_mean) == 0.0 and float(new_lower) == 0.0 and float(new_upper) == 0.0 else "FAIL",
        "lower_official_output_max_abs": float(lower_delta),
        "upper_residual_iteration0_max_abs": float(upper_mean),
        "lower_new_first_layer_columns": LOWER_OBJECT_OBS_DIM,
        "upper_new_first_layer_columns": UPPER_OBS_DIM - OFFICIAL_OBS_DIM,
        "lower_new_column_max_abs": float(new_lower), "upper_new_column_max_abs": float(new_upper),
        "upper_residual_final_head": "exact_zero_weight_and_bias",
        "upper_action_bound_delta_a": float(upper_action_bound),
    }
    provenance = {
        "initialization": "official_recovered_lower_exact_plus_official_upper_hidden_zero_residual_head",
        "lower_source": str(lower_path), "upper_source": str(upper_path),
        "lower_sha256": sha256(lower_path), "upper_sha256": sha256(upper_path),
        "official_onnx_sha256": OFFICIAL_ONNX_SHA256,
        "iteration250_or_1250_used": False,
        "upper_q_target": "q_ref_upper + 0.25 * delta_a_upper",
        "lower_q_target": "q_default_lower + 0.25 * a_lower",
    }
    return actors, reference_lower, provenance, regression


class S1WDualPPO(S1PDualPPO):
    """S1P storage/rewards interface with S1W residual/freeze semantics."""

    def __init__(self, *args, lower_frozen: bool, upper_action_bound: float = .35, **kwargs):
        self.lower_frozen = bool(lower_frozen)
        self.upper_action_bound = float(upper_action_bound)
        super().__init__(*args, **kwargs)

    def _setup_models_and_optimizer(self):
        actors, reference, provenance, regression = build_recovered_s1w_actors(
            self.lower_recovered, self.upper_recovered, self.device, upper_action_bound=self.upper_action_bound,
        )
        self.actors, self.frozen_lower_reference = actors, reference
        self.critics = nn.ModuleDict({key: S1RCritic().to(self.device) for key in self.keys})
        if self.critics["lower_body"] is self.critics["upper_body"]:
            raise RuntimeError("S1W_CRITIC_ALIAS_FORBIDDEN")
        self.provenance, self.initialization_regression = provenance, regression
        self.actor_learning_rates = {"lower_body": self.s1p_lower_actor_lr, "upper_body": self.s1p_upper_actor_lr}
        self.critic_learning_rates = {key: float(self.critic_learning_rate) for key in self.keys}
        self.actor_optimizers = {key: optim.AdamW(self.actors[key].parameters(), lr=self.actor_learning_rates[key], weight_decay=float(self.config.get("weight_decay", .01))) for key in self.keys}
        self.critic_optimizers = {key: optim.AdamW(self.critics[key].parameters(), lr=self.critic_learning_rates[key], weight_decay=float(self.config.get("weight_decay", .01))) for key in self.keys}

    def _multi_actor_critic_rollout_step(self, obs_dict: dict) -> dict:
        actions = super()._multi_actor_critic_rollout_step(obs_dict)
        if self.lower_frozen:
            # H0/H1 lower behavior is the exact recovered mean, not PPO noise.
            actor = self.actors["lower_body"]
            transition = getattr(self.multi_transitions, "transition_lower_body")
            actor.update_distribution(obs_dict["actor_obs_lower"])
            deterministic = actor.action_mean.detach()
            transition.actions = deterministic
            transition.actions_log_prob = actor.get_actions_log_prob(deterministic).detach().unsqueeze(1)
            transition.action_mean = actor.action_mean.detach()
            transition.action_sigma = actor.action_std.detach()
            actions["lower_body"] = deterministic
        return actions

    def _update_ppo(self, policy_state_dict: dict, loss_dict: dict, key: str):
        if not (self.lower_frozen and key == "lower_body"):
            return super()._update_ppo(policy_state_dict, loss_dict, key)
        actor_loss, critic_loss, value_loss, surrogate_loss, entropy_loss, kl_mean = self._compute_ppo_loss(policy_state_dict, key)
        # Actor gradients are deliberately computed nowhere in frozen H0/H1;
        # its private critic still learns the lower return for auditability.
        self.critic_optimizers[key].zero_grad(set_to_none=True)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critics[key].parameters(), self.max_grad_norm)
        self.critic_optimizers[key].step()
        loss_dict["Value_" + key] += float(value_loss.detach())
        loss_dict["Surrogate_" + key] += float(surrogate_loss.detach())
        loss_dict["Entropy_" + key] += float(entropy_loss.detach())
        loss_dict["KL_" + key] += float(kl_mean.detach())
        return loss_dict

    def contract_snapshot(self) -> dict:
        result = super().contract_snapshot()
        result.update({"s1w_upper_residual_head": "zero_initialized", "lower_frozen": self.lower_frozen, "frozen_lower_rollout": "official deterministic mean" if self.lower_frozen else "trainable stochastic PPO", "upper_residual_action_bound": self.upper_action_bound})
        return result


__all__ = ["S1PTaskAdapter", "S1WDualPPO", "build_recovered_s1w_actors"]
