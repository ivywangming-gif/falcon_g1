"""S2I no-box lower adaptation around a fixed q0 -> qpush upper reference.

This module is deliberately a thin wrapper around the audited Stage-A backend:
no box/contact/force task is introduced, and the official locomotion reward,
observation schema, PD mapping, and dual-agent critic semantics remain intact.
"""
from __future__ import annotations
import copy
import torch
from torch import nn
from falcon_g1.stage_a_falcon_backend import StageANoBoxTask, StageAFreshPPOMultiActorCritic


class S2INoBoxTask(StageANoBoxTask):
    """Fixed whole-body upper target with lower-only PPO adaptation."""
    def __init__(self, config, device):
        stage = config.stage_a
        s2i = stage.get("s2i", {})
        self._s2i_bootstrap = True
        # The parent validates the legacy mode set and performs all simulator
        # setup. We use POSTURE only during construction, then replace the
        # target/command hooks below with the S2I contract.
        stage.mode = "POSTURE"
        super().__init__(config, device)
        self.stage_a_mode = "S2I"
        self._stage_a_s2i = True
        self._s2i_q0 = torch.as_tensor(s2i.get("q0_upper14", [0.0]*14), dtype=torch.float32, device=self.device)
        self._s2i_qpush = torch.as_tensor(s2i.get("qpush_upper14", [0.0]*14), dtype=torch.float32, device=self.device)
        self.stage_a_s2i_alpha_max = float(s2i.get("alpha_max", 0.2))
        self.stage_a_s2i_lambda0 = float(s2i.get("lambda0", 0.10))
        if tuple(self._s2i_q0.shape) != (14,) or tuple(self._s2i_qpush.shape) != (14,):
            raise ValueError("S2I_UPPER_TARGET_SHAPE_MISMATCH")
        if not 0.0 <= self.stage_a_s2i_alpha_max <= 1.0:
            raise ValueError("S2I_ALPHA_OUT_OF_RANGE")
        self.stage_a_adaptation_mask[:] = True
        self.stage_a_kind[:] = self._RESIDUAL_ADAPTER_ADAPTATION
        self.stage_a_alpha[:] = self.stage_a_s2i_alpha_max
        self.stage_a_velocity_level[:] = 0.3
        self.stage_a_transition_progress[:] = 1.0
        self._s2i_bootstrap = False
        self._s2i_refresh_target()
        self._s2i_apply_commands()
        self._s2i_apply_ref()

    def _stage_a_assign(self, env_ids):
        if getattr(self, "_s2i_bootstrap", False):
            return super()._stage_a_assign(env_ids)
        if len(env_ids) == 0:
            return
        self.stage_a_kind[env_ids] = self._RESIDUAL_ADAPTER_ADAPTATION
        self.stage_a_adaptation_mask[env_ids] = True
        self.stage_a_alpha[env_ids] = self.stage_a_s2i_alpha_max
        self.stage_a_velocity_level[env_ids] = 0.3
        self.stage_a_transition_progress[env_ids] = 1.0
        self._s2i_refresh_target()

    def _stage_a_refresh_target_buffers(self):
        if getattr(self, "_s2i_bootstrap", False):
            return super()._stage_a_refresh_target_buffers()
        self._s2i_refresh_target()

    def _s2i_refresh_target(self):
        target = self._s2i_q0 + self.stage_a_s2i_alpha_max * (self._s2i_qpush - self._s2i_q0)
        self.stage_a_target_upper_dof_pos[:] = target
        self.stage_a_desired_upper_dof_pos[:] = target
        self.stage_a_alpha[:] = self.stage_a_s2i_alpha_max

    def set_stage_a_iteration(self, iteration: int):
        # Alpha is set by the campaign driver at worker construction; changing
        # it only between checkpointed workers avoids within-rollout target
        # discontinuities.
        self.stage_a_global_iteration = int(iteration)
        self._s2i_refresh_target()

    def _resample_commands(self, env_ids):
        if getattr(self, "_s2i_bootstrap", False):
            return super()._resample_commands(env_ids)
        super(StageANoBoxTask, self)._resample_commands(env_ids)
        if len(env_ids) == 0:
            return
        self.commands[env_ids, 0] = 0.3
        self.commands[env_ids, 1:3] = 0.0
        self.commands[env_ids, 4] = 1.0
        self.tapping_in_place[env_ids, 0] = 1.0
        self.commands[env_ids, 5:8] = 0.0
        self.commands[env_ids, 8] = self.config.rewards.desired_base_height
        self._s2i_refresh_target()

    def _s2i_apply_commands(self):
        self.commands[:, 0] = 0.3
        self.commands[:, 1:3] = 0.0
        self.commands[:, 4] = 1.0
        self.tapping_in_place[:, 0] = 1.0
        self.commands[:, 5:8] = 0.0
        self.commands[:, 8] = self.config.rewards.desired_base_height

    def _stage_a_apply_persistent_commands(self):
        if getattr(self, "_s2i_bootstrap", False):
            return super()._stage_a_apply_persistent_commands()
        self._s2i_apply_commands()
        self._s2i_refresh_target()
        self._s2i_apply_ref()
        if hasattr(self, "stage_a_waist_after_override"):
            self.stage_a_waist_after_override.copy_(self.commands[:, 5:8])

    def _stage_a_apply_persistent_ref(self):
        if getattr(self, "_s2i_bootstrap", False):
            return super()._stage_a_apply_persistent_ref()
        self._s2i_apply_ref()

    def _s2i_apply_ref(self):
        self.stage_a_ref_before_override.copy_(self.ref_upper_dof_pos)
        self.ref_upper_dof_pos.copy_(self.stage_a_target_upper_dof_pos)
        self.stage_a_desired_upper_dof_pos.copy_(self.stage_a_target_upper_dof_pos)
        self.stage_a_override_mask[:] = True
        self.stage_a_ref_after_override.copy_(self.ref_upper_dof_pos)

    def _compute_torques(self, actions):
        effective = actions.clone()
        effective[:, -int(self.config.robot.upper_body_actions_dim):] = 0.0
        return super()._compute_torques(effective)

    def stage_a_distribution(self):
        return {"S2I_lower_adaptation": int(self.num_envs), "alpha_max": self.stage_a_s2i_alpha_max}

    def stage_a_command_summary(self):
        return {
            "count": int(self.num_envs), "alpha_min": self.stage_a_s2i_alpha_max,
            "alpha_max": self.stage_a_s2i_alpha_max, "alpha_mean": self.stage_a_s2i_alpha_max,
            "velocity_min_mps": 0.3, "velocity_max_mps": 0.3,
        }


class S2ILowerOnlyPPOMultiActorCritic(StageAFreshPPOMultiActorCritic):
    """Official dual critics; only lower actor is trainable with KL anchor."""
    def install_s2i_kl_anchor(self):
        self.s2i_official_lower = copy.deepcopy(self.actors["lower_body"]).to(self.device).eval()
        for p in self.s2i_official_lower.parameters():
            p.requires_grad_(False)
        self.s2i_lambda0 = float(getattr(self.env, "stage_a_s2i_lambda0", 0.10))
        self.last_s2i_kl = 0.0

    def _compute_ppo_loss(self, policy_state_dict, key):
        losses = list(super()._compute_ppo_loss(policy_state_dict, key))
        if key == "lower_body" and hasattr(self, "s2i_official_lower"):
            obs = policy_state_dict["actor_obs"]
            with torch.no_grad():
                ref = self.s2i_official_lower.act_inference(obs)
            mu = self.actors[key].action_mean
            # Normalized action-space KL anchor; it is strong at alpha=0 and
            # fades linearly as the fixed q_ref approaches qpush.
            lam = self.s2i_lambda0 * max(0.0, 1.0 - float(self.env.stage_a_s2i_alpha_max))
            anchor = 0.5 * torch.mean(torch.square((mu - ref) / self.actors[key].std.clamp_min(1.0e-4)))
            losses[0] = losses[0] + lam * anchor
            self.last_s2i_kl = float((lam * anchor).detach().item())
        return tuple(losses)

__all__ = ["S2INoBoxTask", "S2ILowerOnlyPPOMultiActorCritic"]
