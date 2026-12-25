"""Personal IsaacLab compatibility task for CP1.13 Phase A.

The official force task computes hand-force limits from an IsaacGym-style
Jacobian on every physics step, even when force application is disabled.  The
Phase A contract explicitly has no external force curriculum, so this local
subclass keeps the official task/reward/PD behavior while making all force
state deterministic zero and avoiding the unavailable Jacobian.
"""
from __future__ import annotations

import torch

from humanoidverse.envs.decoupled_locomotion.decoupled_locomotion_stand_height_waist_wbc_ma_diff_force import (
    LeggedRobotDecoupledLocomotionStanceHeightWBCForce,
)
from humanoidverse.agents.decouple.ppo_decoupled_wbc_ma import PPOMultiActorCritic
from falcon_g1.cp1_13_precision_reward import precision_reward_terms
from falcon_g1.cp1_14_native import CP114_BASE_SCHEMA, build_student_lower_observation


def apply_cp114_command_values(commands, tapping_in_place, requested, env_ids=None, epsilon=1.0e-7):
    """Apply an exact CP1.14 command, mode, and tapping contract."""
    target = torch.as_tensor(requested, device=commands.device, dtype=commands.dtype)
    if target.ndim == 1:
        target = target.view(1, 3)
    if target.shape[-1] != 3:
        raise ValueError(f"CP1.14 command must have shape (*, 3), got {tuple(target.shape)}")
    if env_ids is None:
        ids = slice(None)
        selected = target if target.shape[0] == commands.shape[0] else target.expand(commands.shape[0], -1)
    else:
        selected = target if target.shape[0] == len(env_ids) else target[env_ids]
        ids = env_ids
    commands[ids, :3] = selected
    moving = torch.any(selected.abs() > epsilon, dim=-1).to(commands.dtype)
    commands[ids, 4] = moving
    tapping_in_place[ids, 0] = moving


class CP113PhaseANoForceTask(LeggedRobotDecoupledLocomotionStanceHeightWBCForce):
    """Official FALCON force task with the Phase A force path disabled."""

    def __init__(self, config, device):
        if not bool(config.get("cp1_13_phase_a_no_force", False)):
            raise ValueError("CP113PhaseANoForceTask requires cp1_13_phase_a_no_force=true")
        self.cp1_13_target_twist = torch.zeros(config.num_envs, 3, dtype=torch.float32, device=device)
        self.cp1_13_resample_round = 0
        self.cp1_13_curriculum_level = int(config.get("cp1_13_curriculum_level", 0))
        if self.cp1_13_curriculum_level != 0:
            raise ValueError("CP1.13R launch is restricted to Phase A curriculum level 0")
        super().__init__(config, device)
        if bool(config.get("apply_force_in_physics_step", True)):
            raise ValueError("Phase A requires apply_force_in_physics_step=false")
        if float(config.get("random_force_prob", 0.0)) != 0.0:
            raise ValueError("Phase A requires random_force_prob=0")

    def _calculate_ee_forces(self):
        """Keep official force telemetry allocated but exactly zero."""
        self.left_ee_apply_force.zero_()
        self.right_ee_apply_force.zero_()
        self.apply_force_tensor.zero_()
        self.apply_force_pos_tensor.zero_()

    def _apply_force_in_physics_step(self):
        # Preserve the official torque/PD path; no external force call is made.
        self.torques = self._compute_torques(self.actions_after_delay).view(self.torques.shape)
        self.simulator.apply_torques_at_dof(self.torques)

    def _update_tasks_callback(self):
        super()._update_tasks_callback()
        if not self.is_evaluating:
            self.commands[:, :3] = self.cp1_13_target_twist

    def _resample_commands(self, env_ids):
        super()._resample_commands(env_ids)
        if len(env_ids) == 0:
            return
        # Canonical level-0 cycle: stand=1/9, with exact signed pairs over time.
        cases = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0], [-0.1, 0.0, 0.0],
            [0.2, 0.0, 0.0], [-0.2, 0.0, 0.0],
            [0.0, 0.0, 0.1], [0.0, 0.0, -0.1],
            [0.0, 0.0, 0.2], [0.0, 0.0, -0.2],
        ], dtype=torch.float32, device=self.device)
        case_ids = (env_ids + self.cp1_13_resample_round * self.num_envs) % len(cases)
        targets = cases[case_ids]
        self.cp1_13_target_twist[env_ids] = targets
        self.commands[env_ids, :3] = targets
        moving = torch.any(targets != 0.0, dim=1)
        self.commands[env_ids, 4] = moving.float()
        self.tapping_in_place[env_ids, 0] = 1.0
        self.cp1_13_resample_round += 1

    def _compute_reward(self):
        super()._compute_reward()
        actual_twist = torch.cat((self.base_lin_vel[:, :2], self.base_ang_vel[:, 2:3]), dim=-1)
        command_twist = self.commands[:, :3]
        cfg = self.config.cp1_13_precision_reward
        total, terms, next_integral = precision_reward_terms(
            actual_twist, command_twist, self.cp1_13_integrated_error, dt=self.dt,
            physical_scale=0.10, weights={k: float(cfg[k]) for k in cfg.keys()}
        )
        self.cp1_13_integrated_error.copy_(next_integral)
        for name, value in terms.items():
            scaled = value * self.dt
            self.rew_buf["lower_body"] += scaled
            self.episode_sums["cp1_13_" + name] += scaled
            self.log_dict["cp1_13_" + name] = value.mean().detach()

    def _compute_observations(self):
        """Build official history once, then append lower-only current signals."""
        super()._compute_observations()
        signed_twist_error = torch.cat((
            self.commands[:, 0:2] - self.base_lin_vel[:, 0:2],
            self.commands[:, 2:3] - self.base_ang_vel[:, 2:3],
        ), dim=-1)
        self.obs_buf_dict["actor_obs_lower"] = torch.cat(
            (self.obs_buf_dict["actor_obs"], self.base_lin_vel, signed_twist_error), dim=-1
        )

    def _init_buffers(self):
        super()._init_buffers()
        self.obs_buf_dict["actor_obs_lower"] = torch.zeros(
            self.num_envs, 581, dtype=torch.float32, device=self.device
        )
        self.cp1_13_integrated_error = torch.zeros(
            self.num_envs, 3, dtype=torch.float32, device=self.device
        )

    def _prepare_reward_function(self):
        super()._prepare_reward_function()
        for name in ("precision_twist", "cross_axis", "integrated_error", "wrong_sign", "stand"):
            self.episode_sums["cp1_13_" + name] = torch.zeros(
                self.num_envs, dtype=torch.float32, device=self.device
            )

    def _reset_buffers_callback(self, env_ids, target_buf=None):
        super()._reset_buffers_callback(env_ids, target_buf)
        if hasattr(self, "cp1_13_integrated_error"):
            self.cp1_13_integrated_error[env_ids] = 0.0


# Personal dual-agent PPO adapter with separate lower/upper observations.
class CP113FreshPPOMultiActorCritic(PPOMultiActorCritic):
    def _init_config(self):
        super()._init_config()
        self.algo_obs_dim_dict = dict(self.algo_obs_dim_dict)
        self.algo_obs_dim_dict["actor_obs_lower"] = 581
        self.algo_history_length_dict = dict(self.algo_history_length_dict)
        self.algo_history_length_dict["actor_obs_lower"] = 1
        self.config.module_dict.actor_lower_body.input_dim = ["actor_obs_lower"]
        # PPOActor's dict form creates a 29-element sigma for both actors.
        self.config.init_noise_std.lower_body = float(self.config.init_noise_std.lower_body)
        self.config.init_noise_std.upper_body = float(self.config.init_noise_std.upper_body)

    def _setup_models_and_optimizer(self):
        super()._setup_models_and_optimizer()
        for actor in self.actors.values():
            last_linear = next(layer for layer in reversed(actor.actor.module) if isinstance(layer, torch.nn.Linear))
            torch.nn.init.uniform_(last_linear.weight, -1.0e-3, 1.0e-3)
            torch.nn.init.zeros_(last_linear.bias)

    def _multi_actor_critic_rollout_step(self, obs_dict):
        actions_dict = {}
        for key in self.keys:
            transition = getattr(self.multi_transitions, "transition_" + key)
            actor_obs_key = "actor_obs_lower" if key == "lower_body" else "actor_obs"
            actor_obs = obs_dict[actor_obs_key]
            actions = self.actors[key].act(actor_obs)
            actions_dict[key] = actions
            transition.actions = actions
            transition.actions_log_prob = self.actors[key].get_actions_log_prob(actions).detach().unsqueeze(1)
            transition.action_mean = self.actors[key].action_mean.detach()
            transition.action_sigma = self.actors[key].action_std.detach()
            transition.values = self.critic_evaluation(obs_dict["critic_obs"], key)
            transition.actor_obs = actor_obs
            transition.critic_obs = obs_dict["critic_obs"]
        return actions_dict

    def _process_env_step(self, rewards, dones, infos):
        for key in self.keys:
            transition = getattr(self.multi_transitions, "transition_" + key)
            transition.rewards = rewards[key]
            transition.dones = dones
            if "time_outs" in infos:
                transition.rewards += self.gamma * transition.values * infos["time_outs"].unsqueeze(1).to(self.device)
            obs_key = "actor_obs_lower" if key == "lower_body" else "actor_obs"
            self.storage.update_key(obs_key, transition.actor_obs)
            self.storage.update_key("critic_obs", transition.critic_obs)
            self.storage.update_key("actions_" + key, transition.actions)
            self.storage.update_key("rewards_" + key, transition.rewards.view(-1, 1))
            self.storage.update_key("dones_" + key, transition.dones.view(-1, 1))
            self.storage.update_key("values_" + key, transition.values)
            self.storage.update_key("actions_log_prob_" + key, transition.actions_log_prob.view(-1, 1))
            self.storage.update_key("action_mean_" + key, transition.action_mean)
            self.storage.update_key("action_sigma_" + key, transition.action_sigma)
        self.storage.increment_step()
        self.multi_transitions.clear()
        for actor in self.actors.values():
            actor.reset(dones)
        for critic in self.critics.values():
            critic.reset(dones)

    def _compute_ppo_loss(self, policy_state_dict, key):
        actor_obs_key = "actor_obs_lower" if key == "lower_body" else "actor_obs"
        original = policy_state_dict.get("actor_obs")
        policy_state_dict["actor_obs"] = policy_state_dict[actor_obs_key]
        try:
            return super()._compute_ppo_loss(policy_state_dict, key)
        finally:
            policy_state_dict["actor_obs"] = original

    def act_inference(self, actor_obs):
        if isinstance(actor_obs, dict):
            lower_obs = actor_obs["actor_obs_lower"]
            upper_obs = actor_obs["actor_obs"]
        else:
            lower_obs = actor_obs
            upper_obs = actor_obs
        return {
            "lower_body": self.actors["lower_body"].act_inference(lower_obs),
            "upper_body": self.actors["upper_body"].act_inference(upper_obs),
        }


class CP114NativePrecisionTask(CP113PhaseANoForceTask):
    """CP1.14 low-speed signed-twist command curriculum, force-free."""

    def __init__(self, config, device):
        self.cp1_14_update = 0
        self.cp114_fixed_eval_enabled = False
        self.cp114_fixed_eval_command = None
        super().__init__(config, device)

    def _init_buffers(self):
        super()._init_buffers()
        self.obs_buf_dict["actor_obs_lower"] = torch.zeros(
            self.num_envs,
            CP114_BASE_SCHEMA.student_lower_dim,
            dtype=torch.float32,
            device=self.device,
        )

    def _compute_observations(self):
        super()._compute_observations()
        legacy_obs = self.obs_buf_dict["actor_obs"]
        student_obs = build_student_lower_observation(
            legacy_obs,
            self.base_lin_vel,
            self.commands[:, :3],
            self.base_ang_vel,
        )
        if not torch.equal(student_obs[..., : CP114_BASE_SCHEMA.legacy_actor_dim], legacy_obs):
            raise AssertionError("CP1.14 student legacy observation prefix changed")
        self.obs_buf_dict["actor_obs_lower"] = student_obs

    def set_is_evaluating(self, command=None):
        super().set_is_evaluating(command=command)
        self.cp114_fixed_eval_enabled = command is not None
        self.cp114_fixed_eval_command = None
        if command is not None:
            target = torch.as_tensor(command, device=self.device, dtype=self.commands.dtype).view(1, 3)
            self.cp114_fixed_eval_command = target.expand(self.num_envs, -1).clone()
            self._apply_cp114_fixed_eval_command()

    def _apply_cp114_fixed_eval_command(self, env_ids=None):
        if self.cp114_fixed_eval_enabled and self.cp114_fixed_eval_command is not None:
            apply_cp114_command_values(
                self.commands, self.tapping_in_place, self.cp114_fixed_eval_command, env_ids
            )

    def _update_tasks_callback(self):
        super()._update_tasks_callback()
        # Parent callback applies heading/dead-zone logic; restore the exact
        # requested command after it so actor, reward, and telemetry agree.
        self._apply_cp114_fixed_eval_command()

    def _reset_tasks_callback(self, env_ids):
        super()._reset_tasks_callback(env_ids)
        self._apply_cp114_fixed_eval_command(env_ids)

    def _check_termination(self):
        super()._check_termination()

        terminated = self.reset_buf.bool().clone()
        timeout = self.time_out_buf.bool().clone() & terminated

        illegal_contact = torch.zeros_like(terminated)
        if bool(self.config.termination.terminate_by_contact):
            illegal_contact = torch.any(
                torch.norm(
                    self.simulator.contact_forces[:, self.termination_contact_indices, :],
                    dim=-1,
                ) > 1.0,
                dim=1,
            ) & terminated

        root_height = torch.zeros_like(terminated)
        if bool(self.config.termination.terminate_by_low_height):
            root_height = (
                self.simulator.robot_root_states[:, 2]
                < float(self.config.termination_scales.termination_min_base_height)
            ) & terminated

        orientation = torch.zeros_like(terminated)
        if bool(self.config.termination.terminate_by_gravity):
            orientation = (
                (self.projected_gravity[:, 0].abs()
                 > float(self.config.termination_scales.termination_gravity_x))
                | (self.projected_gravity[:, 1].abs()
                   > float(self.config.termination_scales.termination_gravity_y))
            ) & terminated

        # Keep categories exclusive while retaining every terminated env.
        illegal_contact &= ~timeout
        root_height &= ~(timeout | illegal_contact)
        orientation &= ~(timeout | illegal_contact | root_height)
        other = terminated & ~(timeout | illegal_contact | root_height | orientation)
        self.cp114_last_termination = terminated
        self.cp114_last_timeout = timeout
        self.cp114_last_illegal_contact = illegal_contact
        self.cp114_last_root_height = root_height
        self.cp114_last_orientation = orientation
        self.cp114_last_other_termination = other

    def _resample_commands(self, env_ids):
        super()._resample_commands(env_ids)
        if len(env_ids) == 0:
            return
        cases = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0], [-0.1, 0.0, 0.0],
            [0.0, 0.0, 0.1], [0.0, 0.0, -0.1],
        ], dtype=torch.float32, device=self.device)
        if self.cp1_14_update >= 50:
            cases = torch.tensor([
                [0.0, 0.0, 0.0],
                [0.1, 0.0, 0.0], [-0.1, 0.0, 0.0],
                [0.0, 0.0, 0.1], [0.0, 0.0, -0.1],
                [0.2, 0.0, 0.0], [-0.2, 0.0, 0.0],
                [0.0, 0.0, 0.2], [0.0, 0.0, -0.2],
            ], dtype=torch.float32, device=self.device)
        case_ids = (env_ids + (self.cp1_13_resample_round - 1) * self.num_envs) % len(cases)
        targets = cases[case_ids]
        self.cp1_13_target_twist[env_ids] = targets
        apply_cp114_command_values(self.commands, self.tapping_in_place, targets, env_ids)
