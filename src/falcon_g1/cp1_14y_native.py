"""Trace-only CP1.14Y task and PPO subclasses.

The production CP1.14 implementation remains untouched. These subclasses add
detached measurements around the same reward and optimizer calls.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import torch
from torch import nn

from falcon_g1.cp1_13_falcon_backend import CP114NativePrecisionTask
from falcon_g1.cp1_14_native import CP114NativePPO, state_dict_sha256
from falcon_g1.cp1_14_signal_trace import (
    TRACE_CONTRACT_VERSION,
    SignalTraceRecorder,
    append_jsonl,
    component_gradient_telemetry,
    optimizer_step_count,
    summarize_minibatches,
)


class CP114YSignalTraceRecorder(SignalTraceRecorder):
    def __init__(self, control_dt: float, steady_start_s: float = 1.0):
        super().__init__(control_dt, steady_start_s)
        self.extra_body_errors = []
        self.extra_signed_errors = []

    def observe_rollout_contract(
        self,
        student_observation: torch.Tensor,
        requested_command: torch.Tensor,
        post_callback_command: torch.Tensor,
        actor_observation_command: torch.Tensor,
        reward_command: torch.Tensor,
        mode: torch.Tensor,
        tapping: torch.Tensor,
        base_linear_velocity: torch.Tensor,
        base_angular_velocity: torch.Tensor,
        episode_length: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        extra = student_observation[:, 575:581]
        expected_error = torch.cat(
            (
                requested_command[:, :2] - base_linear_velocity[:, :2],
                requested_command[:, 2:3] - base_angular_velocity[:, 2:3],
            ),
            dim=-1,
        )
        self.extra_body_errors.append((extra[:, :3] - base_linear_velocity).detach().abs().amax(dim=-1))
        self.extra_signed_errors.append((extra[:, 3:] - expected_error).detach().abs().amax(dim=-1))
        super().observe_rollout(
            student_observation,
            requested_command,
            post_callback_command,
            actor_observation_command,
            reward_command,
            mode,
            tapping,
            episode_length,
            valid_mask,
        )

    def summary(self) -> dict:
        result = super().summary()
        body_error = float(torch.cat(self.extra_body_errors).max())
        signed_error = float(torch.cat(self.extra_signed_errors).max())
        result.update({
            "extra_contract_max_abs_error": {
                "body_frame_velocity": body_error,
                "signed_command_error": signed_error,
            },
            "body_frame_velocity_pass": body_error <= 1.0e-6,
            "signed_error_pass": signed_error <= 1.0e-6,
            "wz_error_preserves_sign": signed_error <= 1.0e-6,
        })
        return result


class CP114YSignalTraceTask(CP114NativePrecisionTask):
    """Production task plus detached rollout/reward accounting."""

    def __init__(self, config, device):
        self.cp114_signal_recorder = None
        super().__init__(config, device)

    def enable_signal_trace(self) -> CP114YSignalTraceRecorder:
        self.cp114_signal_recorder = CP114YSignalTraceRecorder(float(self.dt), steady_start_s=1.0)
        return self.cp114_signal_recorder

    def current_actor_observation_command(self) -> torch.Tensor:
        raw = self.obs_buf_dict_raw["actor_obs"]
        return torch.cat((raw["command_lin_vel"], raw["command_ang_vel"]), dim=-1)

    def _resample_commands(self, env_ids):
        super()._resample_commands(env_ids)
        recorder = self.cp114_signal_recorder
        if recorder is not None and len(env_ids):
            recorder.observe_resample(self.commands[env_ids, :3])

    def _reset_tasks_callback(self, env_ids):
        super()._reset_tasks_callback(env_ids)
        recorder = self.cp114_signal_recorder
        if recorder is not None and len(env_ids):
            recorder.observe_reset(
                self.cp1_13_target_twist[env_ids],
                self.commands[env_ids, :3],
            )

    def _compute_reward(self):
        recorder = self.cp114_signal_recorder
        if recorder is None:
            return super()._compute_reward()
        before = {name: values.clone() for name, values in self.episode_sums.items()}
        super()._compute_reward()
        reward_terms = {
            name: values - before[name]
            for name, values in self.episode_sums.items()
            if name in before
        }
        actual = torch.cat((self.base_lin_vel[:, :2], self.base_ang_vel[:, 2:3]), dim=-1)
        recorder.observe_rewards(reward_terms, self.commands[:, :3], actual)

    def _check_termination(self):
        super()._check_termination()
        recorder = self.cp114_signal_recorder
        if recorder is not None:
            recorder.observe_terminations(
                total=self.cp114_last_termination,
                timeout=self.cp114_last_timeout,
                illegal_contact=self.cp114_last_illegal_contact,
                root_height=self.cp114_last_root_height,
                orientation=self.cp114_last_orientation,
                other=self.cp114_last_other_termination,
            )


def _tensor_stats(values: torch.Tensor) -> dict:
    flat = values.detach().float().reshape(-1)
    return {
        "mean": float(flat.mean()),
        "std": float(flat.std(unbiased=False)),
        "min": float(flat.min()),
        "max": float(flat.max()),
        "p01": float(torch.quantile(flat, 0.01)),
        "p99": float(torch.quantile(flat, 0.99)),
    }


def _module_delta_norm(before: dict[str, torch.Tensor], module: nn.Module) -> float:
    total = torch.zeros((), dtype=torch.float64)
    for name, value in module.state_dict().items():
        delta = value.detach().cpu().double() - before[name].double()
        total += delta.square().sum()
    return float(torch.sqrt(total))


class CP114YSignalTracePPO(CP114NativePPO):
    """Exact CP1.14 PPO update with autograd.grad-only component probes."""

    def _init_config(self):
        super()._init_config()
        self.cp114_signal_trace_enabled = False
        self.cp114_signal_metrics_path = None
        self._cp114_signal_rows = []
        self._cp114_signal_batch_context = None
        self._cp114_signal_batch_index = 0

    def enable_signal_trace(self, metrics_path: str | Path) -> None:
        if self.current_learning_iteration != 100:
            raise ValueError("CP1.14Y signal trace must branch from update 100")
        if not isinstance(self.env, CP114YSignalTraceTask):
            raise TypeError("CP1.14Y signal trace requires CP114YSignalTraceTask")
        self.cp114_signal_metrics_path = Path(metrics_path).resolve()
        self.cp114_signal_trace_enabled = True
        self._cp114_signal_batch_index = 0
        self._cp114_signal_rows.clear()
        self.cp114_signal_recorder = self.env.enable_signal_trace()
        actor = self.actors["lower_body"]
        self._cp114_signal_before = {
            "student": {name: value.detach().cpu().clone() for name, value in actor.state_dict().items()},
            "legacy": {name: value.detach().cpu().clone() for name, value in actor.actor.legacy_projection.state_dict().items()},
            "precision": {name: value.detach().cpu().clone() for name, value in actor.actor.precision_projection.state_dict().items()},
            "precision_weight_norm": float(actor.actor.precision_projection_norm().detach()),
            "optimizer_steps": {
                "actor_lower": optimizer_step_count(self.actor_optimizers["lower_body"]),
                **{f"critic_{key}": optimizer_step_count(value) for key, value in self.critic_optimizers.items()},
            },
        }

    def _multi_actor_critic_rollout_step(self, obs_dict):
        if self.cp114_signal_trace_enabled:
            env = self.env
            requested = env.cp1_13_target_twist
            self.cp114_signal_recorder.observe_rollout_contract(
                obs_dict["actor_obs_lower"],
                requested,
                env.commands[:, :3],
                env.current_actor_observation_command(),
                env.commands[:, :3],
                env.commands[:, 4],
                env.tapping_in_place[:, 0],
                env.base_lin_vel,
                env.base_ang_vel,
                env.episode_length_buf,
                torch.ones(env.num_envs, dtype=torch.bool, device=env.device),
            )
        return super()._multi_actor_critic_rollout_step(obs_dict)

    def _compute_ppo_loss(self, policy_state_dict, key):
        result = super()._compute_ppo_loss(policy_state_dict, key)
        if self.cp114_signal_trace_enabled and key == "lower_body":
            actor_loss, critic_loss, value_loss, surrogate_loss, entropy_loss, kl_mean, teacher_mse, l2sp = result
            actor = self.actors[key]
            actions = policy_state_dict["actions_" + key]
            old_log_prob = policy_state_dict["actions_log_prob_" + key].squeeze(-1)
            log_prob = actor.get_actions_log_prob(actions)
            ratio = torch.exp(log_prob - old_log_prob)
            advantage = policy_state_dict["advantages_" + key].squeeze(-1)
            unclipped = -advantage * ratio
            clipped = -advantage * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
            returns = policy_state_dict["returns_" + key].squeeze(-1)
            values = self.critics[key].evaluate(policy_state_dict["critic_obs"]).squeeze(-1)
            return_variance = returns.var(unbiased=False)
            explained_variance = 1.0 - (returns - values).var(unbiased=False) / return_variance.clamp_min(1.0e-12)
            teacher_weight = self._teacher_weight()
            self._cp114_signal_batch_context = {
                "components": {
                    "ppo_actor": surrogate_loss,
                    "teacher_mse": teacher_weight * teacher_mse,
                    "l2sp": self.l2sp_weight * l2sp,
                    "entropy": -self.entropy_coef * entropy_loss,
                    "total_actor": actor_loss,
                },
                "actor_loss": actor_loss,
                "critic_loss": critic_loss,
                "value_loss": value_loss,
                "surrogate_loss": surrogate_loss,
                "entropy_loss": entropy_loss,
                "teacher_mse": teacher_mse,
                "l2sp": l2sp,
                "teacher_weight": teacher_weight,
                "kl_mean": kl_mean,
                "ratio": ratio,
                "unclipped": unclipped,
                "clipped": clipped,
                "returns": returns,
                "advantages": advantage,
                "explained_variance": explained_variance,
                "action_mean": actor.action_mean,
                "action_std": actor.action_std,
                "log_prob": log_prob,
            }
        return result

    def _update_algo_step(self, policy_state_dict, loss_dict):
        trace_row = None
        for key in self.keys:
            actor_loss, critic_loss, value_loss, surrogate_loss, entropy_loss, kl_mean, teacher_mse, l2sp = self._compute_ppo_loss(policy_state_dict, key)
            self.critic_optimizers[key].zero_grad()
            if key == "lower_body":
                self.actor_optimizers[key].zero_grad()
                if self.cp114_signal_trace_enabled:
                    context = self._cp114_signal_batch_context
                    actor_parameters = list(self.actors[key].parameters())
                    legacy_parameters = list(self.actors[key].actor.legacy_projection.parameters())
                    precision_parameters = list(self.actors[key].actor.precision_projection.parameters())
                    gradient_rows = component_gradient_telemetry(
                        context["components"],
                        actor_parameters,
                        legacy_parameters,
                        precision_parameters,
                        critic_loss,
                        list(self.critics[key].parameters()),
                    )
                    local_index = self._cp114_signal_batch_index % (self.num_learning_epochs * self.num_mini_batches)
                    trace_row = {
                        "record_type": "ppo_minibatch",
                        "trace_contract_version": TRACE_CONTRACT_VERSION,
                        "update": 100 + self._cp114_signal_batch_index // (self.num_learning_epochs * self.num_mini_batches) + 1,
                        "epoch": local_index // self.num_mini_batches,
                        "minibatch": local_index % self.num_mini_batches,
                        "desired_kl": float(self.desired_kl),
                        "clip_param": float(self.clip_param),
                        "approximate_kl": float(context["kl_mean"]),
                        "clip_fraction": float(((context["ratio"] - 1.0).abs() > self.clip_param).float().mean()),
                        "probability_ratio": _tensor_stats(context["ratio"]),
                        "surrogate_loss": float(context["surrogate_loss"].detach()),
                        "unclipped_surrogate_loss": float(context["unclipped"].mean().detach()),
                        "clipped_surrogate_loss": float(context["clipped"].mean().detach()),
                        "ppo_actor_loss": float(context["components"]["ppo_actor"].detach()),
                        "value_loss": float(context["value_loss"].detach()),
                        "entropy": float(context["entropy_loss"].detach()),
                        "entropy_loss": float(context["components"]["entropy"].detach()),
                        "teacher_action_mse": float(context["teacher_mse"].detach()),
                        "teacher_action_coefficient": float(context["teacher_weight"]),
                        "teacher_action_weighted_loss": float(context["components"]["teacher_mse"].detach()),
                        "l2sp": float(context["l2sp"].detach()),
                        "l2sp_coefficient": float(self.l2sp_weight),
                        "l2sp_weighted_loss": float(context["components"]["l2sp"].detach()),
                        "total_actor_loss": float(context["actor_loss"].detach()),
                        "critic_loss": float(context["critic_loss"].detach()),
                        "returns": _tensor_stats(context["returns"]),
                        "advantages": _tensor_stats(context["advantages"]),
                        "explained_variance": float(context["explained_variance"].detach()),
                        "action_mean": _tensor_stats(context["action_mean"]),
                        "action_std": _tensor_stats(context["action_std"]),
                        "log_prob": _tensor_stats(context["log_prob"]),
                        **gradient_rows,
                    }
                actor_loss.backward(retain_graph=False)
                self._record_gradient_evidence("precision_projection", self.actors[key].actor.precision_projection.parameters())
                self._record_gradient_evidence("legacy_lower", self.actors[key].actor.legacy_projection.parameters())
                self._contract_evidence["teacher_grad_all_none"] = all(parameter.grad is None for parameter in self.teacher_lower.parameters())
                self._contract_evidence["upper_grad_all_none"] = all(parameter.grad is None for parameter in self.actors["upper_body"].parameters())
                nn.utils.clip_grad_norm_(self.actors[key].parameters(), 1.0)
                self.actor_optimizers[key].step()
            critic_loss.backward()
            self._record_gradient_evidence(f"critic_{key}", self.critics[key].parameters())
            nn.utils.clip_grad_norm_(self.critics[key].parameters(), 1.0)
            self.critic_optimizers[key].step()
            loss_dict["Value_" + key] += value_loss.item()
            loss_dict["Surrogate_" + key] += surrogate_loss.item()
            loss_dict["Entropy_" + key] += entropy_loss.item()
            loss_dict["KL_" + key] += kl_mean.item()
        if trace_row is not None:
            actor_optimizer = self.actor_optimizers["lower_body"]
            trace_row.update({
                "optimizer_param_groups": [
                    {"name": str(group["name"]), "actual_lr": float(group["lr"])}
                    for group in actor_optimizer.param_groups
                ],
                "legacy_lower_actual_lr": float(next(group["lr"] for group in actor_optimizer.param_groups if group["name"] == "legacy_lower")),
                "precision_projection_actual_lr": float(next(group["lr"] for group in actor_optimizer.param_groups if group["name"] == "precision_projection")),
                "precision_legacy_lr_ratio": float(
                    next(group["lr"] for group in actor_optimizer.param_groups if group["name"] == "precision_projection")
                    / next(group["lr"] for group in actor_optimizer.param_groups if group["name"] == "legacy_lower")
                ),
                "critic_actual_lr": {key: float(optimizer.param_groups[0]["lr"]) for key, optimizer in self.critic_optimizers.items()},
                "optimizer_step_count": {
                    "actor_lower": optimizer_step_count(actor_optimizer),
                    **{f"critic_{key}": optimizer_step_count(value) for key, value in self.critic_optimizers.items()},
                },
            })
            self._cp114_signal_rows.append(trace_row)
            append_jsonl(self.cp114_signal_metrics_path, trace_row)
            self._cp114_signal_batch_index += 1
            self._cp114_signal_batch_context = None
        return loss_dict

    def signal_trace_summary(self) -> dict:
        actor = self.actors["lower_body"]
        result = summarize_minibatches(self._cp114_signal_rows)
        precision_after = float(actor.actor.precision_projection_norm().detach())
        result.update({
            "trace_contract_version": TRACE_CONTRACT_VERSION,
            "trace_checkpoint_promotion_authorized": False,
            "formal_driver_auto_loads_trace_checkpoint": False,
            "precision_weight_norm_before": self._cp114_signal_before["precision_weight_norm"],
            "precision_weight_norm_after": precision_after,
            "precision_weight_delta_norm": _module_delta_norm(self._cp114_signal_before["precision"], actor.actor.precision_projection),
            "legacy_weight_delta_norm": _module_delta_norm(self._cp114_signal_before["legacy"], actor.actor.legacy_projection),
            "total_student_delta_norm": _module_delta_norm(self._cp114_signal_before["student"], actor),
            "optimizer_steps_before": self._cp114_signal_before["optimizer_steps"],
            "optimizer_steps_after": {
                "actor_lower": optimizer_step_count(self.actor_optimizers["lower_body"]),
                **{f"critic_{key}": optimizer_step_count(value) for key, value in self.critic_optimizers.items()},
            },
            "teacher_lower_hash_unchanged": state_dict_sha256(self.teacher_lower) == self._initial_teacher_lower_sha256,
            "teacher_upper_hash_unchanged": state_dict_sha256(self.teacher_upper) == self._initial_teacher_upper_sha256,
            "upper_actor_hash_unchanged": state_dict_sha256(self.actors["upper_body"]) == self._initial_upper_actor_sha256,
            "live_graph_references_retained": self._cp114_signal_batch_context is not None,
            "environment": self.cp114_signal_recorder.summary(),
        })
        return result

    def save(self, path, infos=None):
        super().save(path, infos)
        if self.cp114_signal_trace_enabled:
            path = Path(path)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            payload["trace_only"] = True
            payload["promotion_authorized"] = False
            payload["trace_contract_version"] = TRACE_CONTRACT_VERSION
            temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
            torch.save(payload, temporary)
            os.replace(temporary, path)
