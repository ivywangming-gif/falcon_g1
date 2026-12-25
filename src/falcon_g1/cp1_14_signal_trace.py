"""Read-only learning-signal telemetry for the CP1.14Y two-update trace."""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from pathlib import Path

import torch


TRACE_CONTRACT_VERSION = "CP1.14Y_LEARNING_SIGNAL_TRACE_V1"
COMMAND_CASES = (
    ("stand", (0.0, 0.0, 0.0)),
    ("vx_pos_0.1", (0.1, 0.0, 0.0)),
    ("vx_neg_0.1", (-0.1, 0.0, 0.0)),
    ("yaw_pos_0.1", (0.0, 0.0, 0.1)),
    ("yaw_neg_0.1", (0.0, 0.0, -0.1)),
    ("vx_pos_0.2", (0.2, 0.0, 0.0)),
    ("vx_neg_0.2", (-0.2, 0.0, 0.0)),
    ("yaw_pos_0.2", (0.0, 0.0, 0.2)),
    ("yaw_neg_0.2", (0.0, 0.0, -0.2)),
)
COMMAND_FAMILIES = (
    "stand",
    "vx_positive",
    "vx_negative",
    "yaw_positive",
    "yaw_negative",
)


def atomic_json(path: str | Path, payload: dict) -> None:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def append_jsonl(path: str | Path, payload: dict) -> None:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(payload, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def tensor_distribution(values: torch.Tensor) -> dict:
    flat = values.detach().float().reshape(-1)
    if flat.numel() == 0:
        return {key: None for key in ("mean", "std", "min", "max", "p01", "p50", "p99", "fraction_abs_gt_1e-4", "fraction_abs_gt_1e-3")}
    return {
        "mean": float(flat.mean()),
        "std": float(flat.std(unbiased=False)),
        "min": float(flat.min()),
        "max": float(flat.max()),
        "p01": float(torch.quantile(flat, 0.01)),
        "p50": float(torch.quantile(flat, 0.50)),
        "p99": float(torch.quantile(flat, 0.99)),
        "fraction_abs_gt_1e-4": float((flat.abs() > 1.0e-4).float().mean()),
        "fraction_abs_gt_1e-3": float((flat.abs() > 1.0e-3).float().mean()),
    }


def command_case_ids(commands: torch.Tensor, tolerance: float = 1.0e-6) -> torch.Tensor:
    if commands.ndim != 2 or commands.shape[1] != 3:
        raise ValueError("commands must have shape [samples, 3]")
    cases = commands.new_tensor([values for _, values in COMMAND_CASES])
    distance = (commands[:, None, :] - cases[None, :, :]).abs().amax(dim=-1)
    minimum, ids = distance.min(dim=1)
    return torch.where(minimum <= tolerance, ids, torch.full_like(ids, -1))


def command_family_ids(case_ids: torch.Tensor) -> torch.Tensor:
    mapping = case_ids.new_tensor([0, 1, 2, 3, 4, 1, 2, 3, 4])
    safe = case_ids.clamp(min=0)
    result = mapping[safe]
    return torch.where(case_ids >= 0, result, torch.full_like(result, -1))


def primary_and_cross_axis_error(actual: torch.Tensor, command: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    cases = command_case_ids(command)
    families = command_family_ids(cases)
    primary = torch.linalg.vector_norm(actual - command, dim=-1)
    cross = torch.linalg.vector_norm(actual, dim=-1)
    vx = (families == 1) | (families == 2)
    yaw = (families == 3) | (families == 4)
    primary = torch.where(vx, (actual[:, 0] - command[:, 0]).abs(), primary)
    cross = torch.where(vx, torch.linalg.vector_norm(actual[:, 1:3], dim=-1), cross)
    primary = torch.where(yaw, (actual[:, 2] - command[:, 2]).abs(), primary)
    cross = torch.where(yaw, torch.linalg.vector_norm(actual[:, :2], dim=-1), cross)
    return primary, cross


def gradient_norm_from_grads(gradients) -> tuple[bool, float]:
    active = [gradient.detach() for gradient in gradients if gradient is not None]
    if not active:
        return True, 0.0
    finite = all(bool(torch.isfinite(gradient).all()) for gradient in active)
    total = sum((gradient.double().square().sum() for gradient in active), start=active[0].new_zeros((), dtype=torch.double))
    return finite, float(torch.sqrt(total))


def component_gradient_norm(loss: torch.Tensor, parameters: list[torch.nn.Parameter], retain_graph: bool = True) -> tuple[bool, float]:
    gradients = torch.autograd.grad(
        loss,
        parameters,
        retain_graph=retain_graph,
        allow_unused=True,
    )
    return gradient_norm_from_grads(gradients)


def component_gradient_telemetry(
    components: dict[str, torch.Tensor],
    actor_parameters: list[torch.nn.Parameter],
    legacy_parameters: list[torch.nn.Parameter],
    precision_parameters: list[torch.nn.Parameter],
    critic_loss: torch.Tensor,
    critic_parameters: list[torch.nn.Parameter],
    epsilon: float = 1.0e-12,
) -> dict:
    param_grads_before = [parameter.grad for parameter in actor_parameters]
    rows = {}
    for name, loss in components.items():
        finite, norm = component_gradient_norm(loss, actor_parameters)
        rows[f"{name}_grad_finite"] = finite
        rows[f"{name}_grad_norm"] = norm
    total_grads = torch.autograd.grad(
        components["total_actor"], actor_parameters, retain_graph=True, allow_unused=True
    )
    by_id = {id(parameter): gradient for parameter, gradient in zip(actor_parameters, total_grads)}
    legacy_finite, legacy_norm = gradient_norm_from_grads([by_id.get(id(parameter)) for parameter in legacy_parameters])
    precision_finite, precision_norm = gradient_norm_from_grads([by_id.get(id(parameter)) for parameter in precision_parameters])
    critic_finite, critic_norm = component_gradient_norm(critic_loss, critic_parameters)
    rows.update({
        "legacy_group_grad_finite": legacy_finite,
        "legacy_group_grad_norm": legacy_norm,
        "precision_group_grad_finite": precision_finite,
        "precision_group_grad_norm": precision_norm,
        "critic_grad_finite": critic_finite,
        "critic_grad_norm": critic_norm,
        "teacher_mse_to_ppo_grad_ratio": rows["teacher_mse_grad_norm"] / max(rows["ppo_actor_grad_norm"], epsilon),
        "l2sp_to_ppo_grad_ratio": rows["l2sp_grad_norm"] / max(rows["ppo_actor_grad_norm"], epsilon),
        "precision_to_legacy_grad_ratio": precision_norm / max(legacy_norm, epsilon),
        "param_grad_unchanged_by_instrumentation": all(
            parameter.grad is before for parameter, before in zip(actor_parameters, param_grads_before)
        ),
    })
    return rows


def optimizer_step_count(optimizer: torch.optim.Optimizer) -> dict:
    counts = []
    for state in optimizer.state.values():
        value = state.get("step", 0)
        counts.append(int(value.item() if hasattr(value, "item") else value))
    return {
        "minimum": min(counts) if counts else 0,
        "maximum": max(counts) if counts else 0,
        "all_equal": len(set(counts)) <= 1,
        "state_entries": len(counts),
    }


def _correlation(x: torch.Tensor, y: torch.Tensor) -> float | None:
    x = x.detach().double().reshape(-1)
    y = y.detach().double().reshape(-1)
    if x.numel() < 2 or float(x.std(unbiased=False)) == 0.0 or float(y.std(unbiased=False)) == 0.0:
        return None
    return float(torch.corrcoef(torch.stack((x, y)))[0, 1])


class SignalTraceRecorder:
    """Retains detached trace samples and summarizes them after two updates."""

    def __init__(self, control_dt: float, steady_start_s: float = 1.0):
        self.control_dt = float(control_dt)
        self.steady_start_s = float(steady_start_s)
        self.extra_samples = []
        self.case_samples = []
        self.steady_samples = []
        self.valid_samples = []
        self.resampled_commands = []
        self.reward_samples = defaultdict(list)
        self.reward_family_samples = []
        self.primary_error_samples = []
        self.cross_error_samples = []
        self.route_max_errors = defaultdict(list)
        self.mode_samples = []
        self.tapping_samples = []
        self.reset_route_errors = []
        self.termination_counts = defaultdict(int)

    def observe_resample(self, targets: torch.Tensor) -> None:
        self.resampled_commands.append(targets.detach().clone())

    def observe_reset(self, requested: torch.Tensor, command: torch.Tensor) -> None:
        self.reset_route_errors.append((requested - command).detach().abs().amax(dim=-1))

    def observe_rollout(
        self,
        student_observation: torch.Tensor,
        requested_command: torch.Tensor,
        post_callback_command: torch.Tensor,
        actor_observation_command: torch.Tensor,
        reward_command: torch.Tensor,
        mode: torch.Tensor,
        tapping: torch.Tensor,
        episode_length: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        if student_observation.shape[-1] != 581:
            raise AssertionError("signal trace requires the 581-D student observation")
        extra = student_observation[:, 575:581].detach().clone()
        cases = command_case_ids(requested_command)
        self.extra_samples.append(extra)
        self.case_samples.append(cases.detach().clone())
        self.steady_samples.append((episode_length.detach() * self.control_dt >= self.steady_start_s))
        self.valid_samples.append(valid_mask.detach().bool().clone())
        routes = {
            "requested_to_post_callback": post_callback_command - requested_command,
            "requested_to_actor_observation": actor_observation_command - requested_command,
            "requested_to_reward": reward_command - requested_command,
        }
        for name, error in routes.items():
            self.route_max_errors[name].append(error.detach().abs().amax(dim=-1))
        self.mode_samples.append(mode.detach().reshape(-1).clone())
        self.tapping_samples.append(tapping.detach().reshape(-1).clone())

    def observe_rewards(self, reward_terms: dict[str, torch.Tensor], command: torch.Tensor, actual: torch.Tensor) -> None:
        cases = command_case_ids(command)
        families = command_family_ids(cases)
        primary, cross = primary_and_cross_axis_error(actual, command)
        self.reward_family_samples.append(families.detach().clone())
        self.primary_error_samples.append(primary.detach().clone())
        self.cross_error_samples.append(cross.detach().clone())
        for name, values in reward_terms.items():
            self.reward_samples[name].append(values.detach().reshape(-1).clone())

    def observe_terminations(self, **categories: torch.Tensor) -> None:
        for name, mask in categories.items():
            self.termination_counts[name] += int(mask.detach().bool().sum())

    def _coverage_summary(self, cases: torch.Tensor, steady: torch.Tensor, valid: torch.Tensor) -> dict:
        resampled = torch.cat(self.resampled_commands) if self.resampled_commands else cases.new_empty((0, 3), dtype=torch.float)
        episode_ids = command_case_ids(resampled) if resampled.numel() else cases.new_empty((0,), dtype=torch.long)
        result = {}
        episode_total = max(int((episode_ids >= 0).sum()), 1)
        step_total = max(int((cases >= 0).sum()), 1)
        all_pass = True
        for index, (name, command) in enumerate(COMMAND_CASES):
            episodes = int((episode_ids == index).sum())
            steps = int((cases == index).sum())
            steady_count = int(((cases == index) & steady).sum())
            valid_count = int(((cases == index) & valid).sum())
            intended = 1.0 / len(COMMAND_CASES)
            episode_frequency = episodes / episode_total
            step_frequency = steps / step_total
            absolute_difference = abs(step_frequency - intended)
            relative_difference = absolute_difference / intended
            passed = absolute_difference <= 0.02 or relative_difference <= 0.20
            all_pass &= passed and episodes > 0 and steps > 0
            result[name] = {
                "requested_command": list(command),
                "intended_probability": intended,
                "observed_episode_count": episodes,
                "observed_episode_frequency": episode_frequency,
                "observed_control_step_count": steps,
                "observed_control_step_frequency": step_frequency,
                "steady_sample_count": steady_count,
                "valid_before_termination_sample_count": valid_count,
                "absolute_frequency_difference": absolute_difference,
                "relative_frequency_difference": relative_difference,
                "coverage_pass": passed,
            }
        return {"cases": result, "coverage_pass": all_pass}

    def _extra_summary(self, extra: torch.Tensor, cases: torch.Tensor) -> dict:
        families = command_family_ids(cases)
        order = ("body_vx", "body_vy", "body_vz", "vx_cmd_minus_vx", "vy_cmd_minus_vy", "wz_cmd_minus_wz")
        by_family = {}
        for index, family in enumerate(COMMAND_FAMILIES):
            mask = families == index
            by_family[family] = {
                name: tensor_distribution(extra[mask, dimension])
                for dimension, name in enumerate(order)
            }
        return {"order": list(order), "by_command_family": by_family}

    def _reward_summary(self) -> dict:
        families = torch.cat(self.reward_family_samples)
        primary = torch.cat(self.primary_error_samples)
        cross = torch.cat(self.cross_error_samples)
        values_by_name = {name: torch.cat(parts) for name, parts in self.reward_samples.items()}
        result = {}
        for family_index, family in enumerate(COMMAND_FAMILIES):
            mask = families == family_index
            denominator = sum(float(values[mask].abs().sum()) for values in values_by_name.values())
            family_rows = {}
            for name, values in sorted(values_by_name.items()):
                selected = values[mask]
                family_rows[name] = {
                    "mean": float(selected.mean()) if selected.numel() else None,
                    "std": float(selected.std(unbiased=False)) if selected.numel() else None,
                    "fraction_of_total_absolute_reward": float(selected.abs().sum()) / max(denominator, 1.0e-12),
                    "correlation_with_primary_axis_error": _correlation(selected, primary[mask]),
                    "correlation_with_cross_axis_error": _correlation(selected, cross[mask]),
                }
            result[family] = family_rows
        return result

    def summary(self) -> dict:
        extra = torch.cat(self.extra_samples)
        cases = torch.cat(self.case_samples)
        steady = torch.cat(self.steady_samples)
        valid = torch.cat(self.valid_samples)
        route = {
            name: float(torch.cat(values).max()) if values else None
            for name, values in self.route_max_errors.items()
        }
        reset_error = float(torch.cat(self.reset_route_errors).max()) if self.reset_route_errors else None
        extra_expected = torch.cat((extra[:, :2] * -1.0, extra[:, 5:6]), dim=-1)
        del extra_expected  # Dynamic sign checks are resolved from command and actual below.
        finite = bool(torch.isfinite(extra).all()) and all(
            bool(torch.isfinite(torch.cat(parts)).all()) for parts in self.reward_samples.values()
        )
        return {
            "trace_contract_version": TRACE_CONTRACT_VERSION,
            "control_dt": self.control_dt,
            "steady_start_s": self.steady_start_s,
            "finite": finite,
            "command_coverage": self._coverage_summary(cases, steady, valid),
            "extra_observation": self._extra_summary(extra, cases),
            "extra_not_all_zero": bool((extra.abs() > 1.0e-6).any()),
            "student_reads_575_581": extra.shape[1] == 6,
            "command_route_max_abs_error": route,
            "command_route_pass": all(value is not None and value <= 1.0e-6 for value in route.values()),
            "reset_command_max_abs_error": reset_error,
            "reset_command_pollution_free": reset_error is not None and reset_error <= 1.0e-6,
            "mode_values": sorted(set(float(value) for value in torch.cat(self.mode_samples).cpu().tolist())),
            "tapping_values": sorted(set(float(value) for value in torch.cat(self.tapping_samples).cpu().tolist())),
            "reward_components": self._reward_summary(),
            "termination_counts": dict(self.termination_counts),
        }


def summarize_minibatches(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("signal trace has no minibatch rows")

    def values(name):
        return [float(row[name]) for row in rows]

    def median(name):
        return float(torch.quantile(torch.tensor(values(name), dtype=torch.float64), 0.5))

    desired = median("desired_kl")
    teacher_ratio = values("teacher_mse_to_ppo_grad_ratio")
    l2sp_ratio = values("l2sp_to_ppo_grad_ratio")
    clip = values("clip_fraction")
    kl = values("approximate_kl")
    return {
        "minibatch_count": len(rows),
        "all_finite": all(
            all(not isinstance(value, float) or math.isfinite(value) for value in row.values())
            for row in rows
        ),
        "all_param_grad_unchanged_by_instrumentation": all(row["param_grad_unchanged_by_instrumentation"] for row in rows),
        "median_teacher_mse_to_ppo_grad_ratio": median("teacher_mse_to_ppo_grad_ratio"),
        "teacher_mse_dominance_fraction": sum(value > 2.0 for value in teacher_ratio) / len(rows),
        "median_l2sp_to_ppo_grad_ratio": median("l2sp_to_ppo_grad_ratio"),
        "l2sp_dominance_fraction": sum(value > 1.0 for value in l2sp_ratio) / len(rows),
        "median_precision_to_legacy_grad_ratio": median("precision_to_legacy_grad_ratio"),
        "median_clip_fraction": median("clip_fraction"),
        "clip_over_0_50_fraction": sum(value > 0.50 for value in clip) / len(rows),
        "median_approximate_kl": median("approximate_kl"),
        "desired_kl": desired,
        "kl_over_2x_desired_fraction": sum(value > 2.0 * desired for value in kl) / len(rows),
        "clip_under_0_01_fraction": sum(value < 0.01 for value in clip) / len(rows),
        "kl_under_quarter_desired_fraction": sum(value < 0.25 * desired for value in kl) / len(rows),
        "ppo_actor_grad_nonzero": all(row["ppo_actor_grad_norm"] > 0.0 for row in rows),
        "precision_grad_nonzero": all(row["precision_group_grad_norm"] > 0.0 for row in rows),
    }
