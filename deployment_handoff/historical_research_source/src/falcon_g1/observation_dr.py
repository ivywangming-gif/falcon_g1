"""State-level observation randomization for the original General-SE(2) actor.

The module intentionally operates on Box/Root state before the historical
32-D frame builder.  It never edits a flattened actor vector and never owns
the simulator, controller, reward, or contact sensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch


def _wrap_angle(value: torch.Tensor) -> torch.Tensor:
    return torch.remainder(value + torch.pi, 2.0 * torch.pi) - torch.pi


@dataclass(frozen=True)
class ObservationDRProfile:
    """One bounded causal measurement profile.

    The values are deliberately explicit and exploratory.  They are not a
    claim about hardware calibration; a calibrated deployment profile must be
    supplied separately after sensor qualification.
    """

    name: str
    box_position_bias_m: float = 0.0
    root_position_bias_m: float = 0.0
    box_yaw_bias_rad: float = 0.0
    root_yaw_bias_rad: float = 0.0
    common_position_bias_m: float = 0.0
    common_yaw_bias_rad: float = 0.0
    bias_distribution: str = "normal"
    box_position_noise_m: float = 0.0
    root_position_noise_m: float = 0.0
    box_yaw_noise_rad: float = 0.0
    root_yaw_noise_rad: float = 0.0
    latency_min_s: float = 0.0
    latency_max_s: float = 0.0
    latency_jitter_s: float = 0.0
    dropout_probability: float = 0.0
    drift_step_m: float = 0.0
    drift_step_rad: float = 0.0
    drift_bound_m: float = 0.0
    drift_bound_rad: float = 0.0
    clean_episode_fraction: float = 0.0
    stale_stop_s: float = 0.25
    max_prediction_s: float = 0.25
    gravity_noise: float = 0.0

    @classmethod
    def from_mapping(cls, name: str, value: Mapping[str, Any]) -> "ObservationDRProfile":
        def number(key: str, default: float = 0.0) -> float:
            raw = value.get(key, default)
            return float(raw)

        return cls(
            name=str(name),
            box_position_bias_m=number("box_position_bias_m"),
            root_position_bias_m=number("root_position_bias_m"),
            box_yaw_bias_rad=number("box_yaw_bias_rad"),
            root_yaw_bias_rad=number("root_yaw_bias_rad"),
            common_position_bias_m=number("common_position_bias_m"),
            common_yaw_bias_rad=number("common_yaw_bias_rad"),
            bias_distribution=str(value.get("bias_distribution", "normal")),
            box_position_noise_m=number("box_position_noise_m"),
            root_position_noise_m=number("root_position_noise_m"),
            box_yaw_noise_rad=number("box_yaw_noise_rad"),
            root_yaw_noise_rad=number("root_yaw_noise_rad"),
            latency_min_s=number("latency_min_s"),
            latency_max_s=number("latency_max_s"),
            latency_jitter_s=number("latency_jitter_s"),
            dropout_probability=number("dropout_probability"),
            drift_step_m=number("drift_step_m"),
            drift_step_rad=number("drift_step_rad"),
            drift_bound_m=number("drift_bound_m"),
            drift_bound_rad=number("drift_bound_rad"),
            clean_episode_fraction=number("clean_episode_fraction"),
            stale_stop_s=number("stale_stop_s", 0.25),
            max_prediction_s=number("max_prediction_s", 0.25),
            gravity_noise=number("gravity_noise"),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "box_position_bias_m": self.box_position_bias_m,
            "root_position_bias_m": self.root_position_bias_m,
            "box_yaw_bias_rad": self.box_yaw_bias_rad,
            "root_yaw_bias_rad": self.root_yaw_bias_rad,
            "common_position_bias_m": self.common_position_bias_m,
            "common_yaw_bias_rad": self.common_yaw_bias_rad,
            "bias_distribution": self.bias_distribution,
            "box_position_noise_m": self.box_position_noise_m,
            "root_position_noise_m": self.root_position_noise_m,
            "box_yaw_noise_rad": self.box_yaw_noise_rad,
            "root_yaw_noise_rad": self.root_yaw_noise_rad,
            "latency_min_s": self.latency_min_s,
            "latency_max_s": self.latency_max_s,
            "latency_jitter_s": self.latency_jitter_s,
            "dropout_probability": self.dropout_probability,
            "drift_step_m": self.drift_step_m,
            "drift_step_rad": self.drift_step_rad,
            "drift_bound_m": self.drift_bound_m,
            "drift_bound_rad": self.drift_bound_rad,
            "clean_episode_fraction": self.clean_episode_fraction,
            "stale_stop_s": self.stale_stop_s,
            "max_prediction_s": self.max_prediction_s,
            "gravity_noise": self.gravity_noise,
        }

    @property
    def is_identity(self) -> bool:
        """Whether this profile must preserve the original measured state."""
        values = (
            self.box_position_bias_m,
            self.root_position_bias_m,
            self.box_yaw_bias_rad,
            self.root_yaw_bias_rad,
            self.common_position_bias_m,
            self.common_yaw_bias_rad,
            self.clean_episode_fraction,
            self.box_position_noise_m,
            self.root_position_noise_m,
            self.box_yaw_noise_rad,
            self.root_yaw_noise_rad,
            self.latency_min_s,
            self.latency_max_s,
            self.latency_jitter_s,
            self.dropout_probability,
            self.drift_step_m,
            self.drift_step_rad,
            self.drift_bound_m,
            self.drift_bound_rad,
            self.gravity_noise,
        )
        return all(abs(float(value)) <= 1.0e-12 for value in values)


class StateLevelObservationDR:
    """Causal noisy Box/Root state source for actor observation construction.

    ``update`` accepts only the current simulator state and appends a noisy
    measurement to a finite timestamped buffer.  The returned estimate is
    selected from an older buffer entry, so future simulator state cannot
    enter a delayed observation.  A dropped measurement holds/predicts the
    last delivered estimate and raises ``stale`` after the configured bound.
    """

    REQUIRED_KEYS = (
        "box_xy", "box_yaw", "box_velocity_world", "box_yaw_rate",
        "root_xy", "root_yaw", "root_velocity_world", "root_yaw_rate",
        "gravity_b",
    )

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        profile: ObservationDRProfile,
        *,
        dt_s: float = 0.1,
        seed: int = 0,
    ) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.profile = profile
        self.dt_s = float(dt_s)
        if self.num_envs <= 0 or self.dt_s <= 0.0:
            raise ValueError("OBS_DR_DIMENSION_OR_DT_INVALID")
        if profile.latency_min_s < 0.0 or profile.latency_max_s < profile.latency_min_s:
            raise ValueError("OBS_DR_LATENCY_RANGE_INVALID")
        if not 0.0 <= profile.dropout_probability <= 1.0:
            raise ValueError("OBS_DR_DROPOUT_INVALID")
        if not 0.0 <= profile.clean_episode_fraction <= 1.0:
            raise ValueError("OBS_DR_CLEAN_EPISODE_FRACTION_INVALID")
        if profile.bias_distribution not in {"normal", "uniform_signed"}:
            raise ValueError(f"OBS_DR_BIAS_DISTRIBUTION_INVALID:{profile.bias_distribution}")
        if profile.latency_jitter_s < 0.0 or profile.drift_bound_m < 0.0 or profile.drift_bound_rad < 0.0:
            raise ValueError("OBS_DR_BOUND_INVALID")
        if profile.stale_stop_s < 0.0 or profile.max_prediction_s < 0.0:
            raise ValueError("OBS_DR_STALE_RANGE_INVALID")
        self.max_delay_steps = int(torch.ceil(torch.tensor(profile.latency_max_s / self.dt_s)).item())
        self.buffer_length = max(4, self.max_delay_steps + 4)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))
        shape2 = (self.num_envs, 2)
        shape1 = (self.num_envs,)
        self._box_xy = torch.zeros((*shape2,), device=self.device)
        self._box_yaw = torch.zeros(shape1, device=self.device)
        self._box_velocity = torch.zeros((self.num_envs, 3), device=self.device)
        self._box_yaw_rate = torch.zeros(shape1, device=self.device)
        self._root_xy = torch.zeros((*shape2,), device=self.device)
        self._root_yaw = torch.zeros(shape1, device=self.device)
        self._root_velocity = torch.zeros((self.num_envs, 3), device=self.device)
        self._root_yaw_rate = torch.zeros(shape1, device=self.device)
        self._gravity_b = torch.zeros((self.num_envs, 3), device=self.device)
        self._last_box_xy = torch.zeros((*shape2,), device=self.device)
        self._last_root_xy = torch.zeros((*shape2,), device=self.device)
        self._last_box_yaw = torch.zeros(shape1, device=self.device)
        self._last_root_yaw = torch.zeros(shape1, device=self.device)
        self._last_timestamp = torch.zeros(shape1, device=self.device)
        # ``_last_timestamp`` is the timestamp of the last delivered
        # estimate, not the wall-clock time of the current update.  Keeping
        # this separate is required for causal finite-difference velocities
        # when the selected sample is delayed or a packet is dropped.
        self._last_sample_timestamp = torch.zeros(shape1, device=self.device)
        self._age_s = torch.zeros(shape1, device=self.device)
        self._initialized = torch.zeros(shape1, dtype=torch.bool, device=self.device)
        self._stale = torch.zeros(shape1, dtype=torch.bool, device=self.device)
        self._dropout_count = torch.zeros(shape1, dtype=torch.long, device=self.device)
        self._max_age_s = torch.zeros(shape1, device=self.device)
        self._delay_steps = torch.zeros(shape1, dtype=torch.long, device=self.device)
        self._box_bias = torch.zeros((*shape2,), device=self.device)
        self._root_bias = torch.zeros((*shape2,), device=self.device)
        self._clean_episode = torch.zeros(shape1, dtype=torch.bool, device=self.device)
        self._box_yaw_bias = torch.zeros(shape1, device=self.device)
        self._root_yaw_bias = torch.zeros(shape1, device=self.device)
        self._box_drift = torch.zeros((*shape2,), device=self.device)
        self._root_drift = torch.zeros((*shape2,), device=self.device)
        self._box_yaw_drift = torch.zeros(shape1, device=self.device)
        self._root_yaw_drift = torch.zeros(shape1, device=self.device)
        self._measurement_box_xy = torch.zeros((self.num_envs, self.buffer_length, 2), device=self.device)
        self._measurement_box_yaw = torch.zeros((self.num_envs, self.buffer_length), device=self.device)
        self._measurement_root_xy = torch.zeros((self.num_envs, self.buffer_length, 2), device=self.device)
        self._measurement_root_yaw = torch.zeros((self.num_envs, self.buffer_length), device=self.device)
        self._measurement_gravity = torch.zeros((self.num_envs, self.buffer_length, 3), device=self.device)
        self._measurement_timestamp = torch.zeros((self.num_envs, self.buffer_length), device=self.device)
        self._measurement_valid = torch.zeros((self.num_envs, self.buffer_length), dtype=torch.bool, device=self.device)
        self._current_timestamp = torch.zeros(shape1, device=self.device)

    def _randn(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.randn(shape, device=self.device, generator=self.generator)

    def _rand(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.rand(shape, device=self.device, generator=self.generator)

    def _bias_sample(self, shape: tuple[int, ...], scale: float) -> torch.Tensor:
        if abs(float(scale)) <= 1.0e-12:
            return torch.zeros(shape, device=self.device)
        if self.profile.bias_distribution == "uniform_signed":
            return (self._rand(shape) * 2.0 - 1.0) * float(scale)
        return self._randn(shape) * float(scale)

    def _check_state(self, state: Mapping[str, torch.Tensor]) -> None:
        missing = [key for key in self.REQUIRED_KEYS if key not in state]
        if missing:
            raise ValueError(f"OBS_DR_STATE_MISSING:{missing}")
        expected = {
            "box_xy": (self.num_envs, 2), "box_yaw": (self.num_envs,),
            "box_velocity_world": (self.num_envs, 3), "box_yaw_rate": (self.num_envs,),
            "root_xy": (self.num_envs, 2), "root_yaw": (self.num_envs,),
            "root_velocity_world": (self.num_envs, 3), "root_yaw_rate": (self.num_envs,),
            "gravity_b": (self.num_envs, 3),
        }
        for key, shape in expected.items():
            value = state[key]
            if tuple(value.shape) != shape or not bool(torch.isfinite(value).all()):
                raise ValueError(f"OBS_DR_STATE_SHAPE_OR_FINITE:{key}:{tuple(value.shape)}:{shape}")

    def _sample_reset_noise(self, ids: torch.Tensor) -> None:
        count = int(ids.numel())
        if count == 0:
            return
        p = self.profile
        clean = self._rand((count,)) < p.clean_episode_fraction
        active = (~clean).to(dtype=torch.float32)
        self._clean_episode[ids] = clean
        common_position = self._bias_sample((count, 2), p.common_position_bias_m) * active[:, None]
        common_yaw = self._bias_sample((count,), p.common_yaw_bias_rad) * active
        self._box_bias[ids] = common_position + self._bias_sample((count, 2), p.box_position_bias_m) * active[:, None]
        self._root_bias[ids] = common_position + self._bias_sample((count, 2), p.root_position_bias_m) * active[:, None]
        self._box_yaw_bias[ids] = common_yaw + self._bias_sample((count,), p.box_yaw_bias_rad) * active
        self._root_yaw_bias[ids] = common_yaw + self._bias_sample((count,), p.root_yaw_bias_rad) * active
        self._box_drift[ids] = 0.0
        self._root_drift[ids] = 0.0
        self._box_yaw_drift[ids] = 0.0
        self._root_yaw_drift[ids] = 0.0
        if p.latency_max_s <= p.latency_min_s:
            delay = int(round(p.latency_min_s / self.dt_s))
            self._delay_steps[ids] = delay
        else:
            low = int(torch.floor(torch.tensor(p.latency_min_s / self.dt_s)).item())
            high = int(torch.ceil(torch.tensor(p.latency_max_s / self.dt_s)).item())
            self._delay_steps[ids] = torch.randint(low, high + 1, (count,), device=self.device, generator=self.generator)
        self._delay_steps[ids] = torch.where(clean, torch.zeros_like(self._delay_steps[ids]), self._delay_steps[ids])

    def _make_measurement(self, state: Mapping[str, torch.Tensor], ids: torch.Tensor) -> tuple[torch.Tensor, ...]:
        count = int(ids.numel())
        p = self.profile
        active = (~self._clean_episode[ids]).to(dtype=torch.float32)
        self._box_drift[ids] += self._randn((count, 2)) * p.drift_step_m * active[:, None]
        self._root_drift[ids] += self._randn((count, 2)) * p.drift_step_m * active[:, None]
        self._box_yaw_drift[ids] += self._randn((count,)) * p.drift_step_rad * active
        self._root_yaw_drift[ids] += self._randn((count,)) * p.drift_step_rad * active
        if p.drift_bound_m > 0.0:
            self._box_drift[ids].clamp_(-p.drift_bound_m, p.drift_bound_m)
            self._root_drift[ids].clamp_(-p.drift_bound_m, p.drift_bound_m)
        if p.drift_bound_rad > 0.0:
            self._box_yaw_drift[ids].clamp_(-p.drift_bound_rad, p.drift_bound_rad)
            self._root_yaw_drift[ids].clamp_(-p.drift_bound_rad, p.drift_bound_rad)
        box_xy = state["box_xy"][ids] + self._box_bias[ids] + self._box_drift[ids]
        root_xy = state["root_xy"][ids] + self._root_bias[ids] + self._root_drift[ids]
        box_xy = box_xy + self._randn((count, 2)) * p.box_position_noise_m * active[:, None]
        root_xy = root_xy + self._randn((count, 2)) * p.root_position_noise_m * active[:, None]
        box_yaw = _wrap_angle(state["box_yaw"][ids] + self._box_yaw_bias[ids] + self._box_yaw_drift[ids] + self._randn((count,)) * p.box_yaw_noise_rad * active)
        root_yaw = _wrap_angle(state["root_yaw"][ids] + self._root_yaw_bias[ids] + self._root_yaw_drift[ids] + self._randn((count,)) * p.root_yaw_noise_rad * active)
        gravity = state["gravity_b"][ids] + self._randn((count, 3)) * p.gravity_noise * active[:, None]
        return box_xy, box_yaw, root_xy, root_yaw, gravity

    def _reset_ids(self, ids: torch.Tensor, state: Mapping[str, torch.Tensor], timestamp: torch.Tensor) -> None:
        count = int(ids.numel())
        if count == 0:
            return
        self._sample_reset_noise(ids)
        box_xy, box_yaw, root_xy, root_yaw, gravity = self._make_measurement(state, ids)
        self._measurement_box_xy[ids] = box_xy[:, None, :]
        self._measurement_box_yaw[ids] = box_yaw[:, None]
        self._measurement_root_xy[ids] = root_xy[:, None, :]
        self._measurement_root_yaw[ids] = root_yaw[:, None]
        self._measurement_gravity[ids] = gravity[:, None, :]
        self._measurement_timestamp[ids] = timestamp[ids, None]
        self._measurement_valid[ids] = True
        self._last_box_xy[ids] = box_xy
        self._last_root_xy[ids] = root_xy
        self._last_box_yaw[ids] = box_yaw
        self._last_root_yaw[ids] = root_yaw
        self._last_timestamp[ids] = timestamp[ids]
        self._last_sample_timestamp[ids] = timestamp[ids]
        self._age_s[ids] = 0.0
        self._stale[ids] = False
        self._dropout_count[ids] = 0
        self._max_age_s[ids] = 0.0
        self._initialized[ids] = True
        self._current_timestamp[ids] = timestamp[ids]
        self._box_xy[ids] = box_xy
        self._box_yaw[ids] = box_yaw
        self._root_xy[ids] = root_xy
        self._root_yaw[ids] = root_yaw
        self._gravity_b[ids] = gravity
        self._box_velocity[ids] = state["box_velocity_world"][ids]
        self._box_yaw_rate[ids] = state["box_yaw_rate"][ids]
        self._root_velocity[ids] = state["root_velocity_world"][ids]
        self._root_yaw_rate[ids] = state["root_yaw_rate"][ids]

    def _select_delayed(self) -> tuple[torch.Tensor, ...]:
        indices = self.buffer_length - 1 - self._delay_steps.clamp(0, self.buffer_length - 1)
        rows = torch.arange(self.num_envs, device=self.device)
        target_valid = self._measurement_valid[rows, indices]
        selected_index = indices.clone()
        selected_valid = target_valid.clone()
        # Search only backward in the finite buffer.  This is causal and
        # keeps a dropped delayed sample from accidentally reading the future.
        for offset in range(1, self.buffer_length):
            candidate = (indices - offset).clamp_min(0)
            candidate_valid = self._measurement_valid[rows, candidate]
            replace = (~selected_valid) & candidate_valid
            selected_index = torch.where(replace, candidate, selected_index)
            selected_valid = selected_valid | candidate_valid
        box_xy = self._measurement_box_xy[rows, selected_index]
        box_yaw = self._measurement_box_yaw[rows, selected_index]
        root_xy = self._measurement_root_xy[rows, selected_index]
        root_yaw = self._measurement_root_yaw[rows, selected_index]
        gravity = self._measurement_gravity[rows, selected_index]
        timestamp = self._measurement_timestamp[rows, selected_index]
        return box_xy, box_yaw, root_xy, root_yaw, gravity, timestamp, selected_valid

    @torch.no_grad()
    def update(
        self,
        state: Mapping[str, torch.Tensor],
        timestamp_s: torch.Tensor,
        *,
        reset_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        self._check_state(state)
        timestamp = torch.as_tensor(timestamp_s, device=self.device, dtype=torch.float32).reshape(-1)
        if tuple(timestamp.shape) != (self.num_envs,) or not bool(torch.isfinite(timestamp).all()):
            raise ValueError("OBS_DR_TIMESTAMP_SHAPE_OR_FINITE")
        if reset_mask is None:
            reset_mask = ~self._initialized
        reset_mask = torch.as_tensor(reset_mask, device=self.device, dtype=torch.bool).reshape(-1)
        if tuple(reset_mask.shape) != (self.num_envs,):
            raise ValueError("OBS_DR_RESET_MASK_SHAPE")

        # Clean-D is an observation-parity control, not a finite-difference
        # estimator.  Replacing the simulator's instantaneous velocities with
        # position differences would change the original C4 input even when
        # every configured perturbation is exactly zero.  Keep the causal
        # validity/timestamp diagnostics, while passing the complete measured
        # Box/Root state through unchanged.
        if self.profile.is_identity:
            self._box_xy = state["box_xy"].clone()
            self._box_yaw = state["box_yaw"].clone()
            self._box_velocity = state["box_velocity_world"].clone()
            self._box_yaw_rate = state["box_yaw_rate"].clone()
            self._root_xy = state["root_xy"].clone()
            self._root_yaw = state["root_yaw"].clone()
            self._root_velocity = state["root_velocity_world"].clone()
            self._root_yaw_rate = state["root_yaw_rate"].clone()
            self._gravity_b = state["gravity_b"].clone()
            self._last_box_xy = self._box_xy.clone()
            self._last_root_xy = self._root_xy.clone()
            self._last_box_yaw = self._box_yaw.clone()
            self._last_root_yaw = self._root_yaw.clone()
            self._last_timestamp = timestamp.clone()
            self._last_sample_timestamp = timestamp.clone()
            self._current_timestamp = timestamp.clone()
            self._age_s.zero_()
            self._max_age_s.zero_()
            self._stale.zero_()
            self._dropout_count.zero_()
            self._delay_steps.zero_()
            self._initialized.fill_(True)
            self._measurement_box_xy[:] = self._box_xy[:, None, :]
            self._measurement_box_yaw[:] = self._box_yaw[:, None]
            self._measurement_root_xy[:] = self._root_xy[:, None, :]
            self._measurement_root_yaw[:] = self._root_yaw[:, None]
            self._measurement_gravity[:] = self._gravity_b[:, None, :]
            self._measurement_timestamp[:] = timestamp[:, None]
            self._measurement_valid.fill_(True)
            return {
                "box_xy": self._box_xy.clone(),
                "box_yaw": self._box_yaw.clone(),
                "box_velocity_world": self._box_velocity.clone(),
                "box_yaw_rate": self._box_yaw_rate.clone(),
                "root_xy": self._root_xy.clone(),
                "root_yaw": self._root_yaw.clone(),
                "root_velocity_world": self._root_velocity.clone(),
                "root_yaw_rate": self._root_yaw_rate.clone(),
                "gravity_b": self._gravity_b.clone(),
                "age_s": self._age_s.clone(),
                "stale": self._stale.clone(),
                "valid": torch.ones(self.num_envs, dtype=torch.bool, device=self.device),
                "clean_episode": torch.ones(self.num_envs, dtype=torch.bool, device=self.device),
            }
        reset_ids = torch.where(reset_mask)[0]
        self._reset_ids(reset_ids, state, timestamp)
        active_ids = torch.where(~reset_mask)[0]
        if active_ids.numel():
            self._measurement_box_xy[active_ids, :-1] = self._measurement_box_xy[active_ids, 1:].clone()
            self._measurement_box_yaw[active_ids, :-1] = self._measurement_box_yaw[active_ids, 1:].clone()
            self._measurement_root_xy[active_ids, :-1] = self._measurement_root_xy[active_ids, 1:].clone()
            self._measurement_root_yaw[active_ids, :-1] = self._measurement_root_yaw[active_ids, 1:].clone()
            self._measurement_gravity[active_ids, :-1] = self._measurement_gravity[active_ids, 1:].clone()
            self._measurement_timestamp[active_ids, :-1] = self._measurement_timestamp[active_ids, 1:].clone()
            self._measurement_valid[active_ids, :-1] = self._measurement_valid[active_ids, 1:].clone()
            measurement = self._make_measurement(state, active_ids)
            dropped = self._rand((int(active_ids.numel()),)) < self.profile.dropout_probability
            dropped = dropped & ~self._clean_episode[active_ids]
            if self.profile.latency_jitter_s > 0.0:
                jitter_steps = torch.round(
                    (self._rand((int(active_ids.numel()),)) * 2.0 - 1.0)
                    * (self.profile.latency_jitter_s / self.dt_s)
                ).to(dtype=torch.long)
                self._delay_steps[active_ids] = (
                    self._delay_steps[active_ids] + jitter_steps
                ).clamp_min(0).clamp_max(self.max_delay_steps)
                self._delay_steps[active_ids] = torch.where(
                    self._clean_episode[active_ids],
                    torch.zeros_like(self._delay_steps[active_ids]),
                    self._delay_steps[active_ids],
                )
            self._measurement_box_xy[active_ids, -1] = measurement[0]
            self._measurement_box_yaw[active_ids, -1] = measurement[1]
            self._measurement_root_xy[active_ids, -1] = measurement[2]
            self._measurement_root_yaw[active_ids, -1] = measurement[3]
            self._measurement_gravity[active_ids, -1] = measurement[4]
            self._measurement_timestamp[active_ids, -1] = timestamp[active_ids]
            self._measurement_valid[active_ids, -1] = ~dropped
            self._dropout_count[active_ids] += dropped.long()
            self._current_timestamp[active_ids] = timestamp[active_ids]
        selected = self._select_delayed()
        box_xy, box_yaw, root_xy, root_yaw, gravity, sample_timestamp, valid = selected
        now = timestamp
        age = (now - sample_timestamp).clamp_min(0.0)
        dt = (sample_timestamp - self._last_sample_timestamp).clamp_min(self.dt_s * 0.25)
        box_velocity = (box_xy - self._last_box_xy) / dt[:, None]
        root_velocity = (root_xy - self._last_root_xy) / dt[:, None]
        box_yaw_rate = _wrap_angle(box_yaw - self._last_box_yaw) / dt
        root_yaw_rate = _wrap_angle(root_yaw - self._last_root_yaw) / dt
        prediction = (~valid) | (age > self.profile.max_prediction_s)
        hold_dt = (now - self._last_timestamp).clamp_min(0.0).clamp_max(self.profile.max_prediction_s)
        held_box_xy = self._last_box_xy + self._box_velocity[:, :2] * hold_dt[:, None]
        held_root_xy = self._last_root_xy + self._root_velocity[:, :2] * hold_dt[:, None]
        held_box_yaw = _wrap_angle(self._last_box_yaw + self._box_yaw_rate * hold_dt)
        held_root_yaw = _wrap_angle(self._last_root_yaw + self._root_yaw_rate * hold_dt)
        box_xy = torch.where(prediction[:, None], held_box_xy, box_xy)
        root_xy = torch.where(prediction[:, None], held_root_xy, root_xy)
        box_yaw = torch.where(prediction, held_box_yaw, box_yaw)
        root_yaw = torch.where(prediction, held_root_yaw, root_yaw)
        box_velocity = torch.where(prediction[:, None], self._box_velocity, torch.cat((box_velocity, torch.zeros((self.num_envs, 1), device=self.device)), dim=-1))
        root_velocity = torch.where(prediction[:, None], self._root_velocity, torch.cat((root_velocity, torch.zeros((self.num_envs, 1), device=self.device)), dim=-1))
        box_yaw_rate = torch.where(prediction, self._box_yaw_rate, box_yaw_rate)
        root_yaw_rate = torch.where(prediction, self._root_yaw_rate, root_yaw_rate)
        gravity = torch.where(prediction[:, None], self._gravity_b, gravity)
        # A clean episode is an explicit parity sample inside the mixed
        # training population.  Keep its simulator velocities and gravity
        # exact so it remains equivalent to the original C4 builder, while
        # preserving the same causal buffer implementation for perturbed IDs.
        clean = self._clean_episode
        if bool(clean.any()):
            box_xy = torch.where(clean[:, None], state["box_xy"], box_xy)
            box_yaw = torch.where(clean, state["box_yaw"], box_yaw)
            box_velocity = torch.where(clean[:, None], state["box_velocity_world"], box_velocity)
            box_yaw_rate = torch.where(clean, state["box_yaw_rate"], box_yaw_rate)
            root_xy = torch.where(clean[:, None], state["root_xy"], root_xy)
            root_yaw = torch.where(clean, state["root_yaw"], root_yaw)
            root_velocity = torch.where(clean[:, None], state["root_velocity_world"], root_velocity)
            root_yaw_rate = torch.where(clean, state["root_yaw_rate"], root_yaw_rate)
            gravity = torch.where(clean[:, None], state["gravity_b"], gravity)
            self._age_s = torch.where(clean, torch.zeros_like(self._age_s), self._age_s)
            self._stale = torch.where(clean, torch.zeros_like(self._stale), self._stale)
            valid = torch.where(clean, torch.ones_like(valid), valid)
        self._age_s = torch.where(valid, age, (now - self._last_timestamp).clamp_min(0.0))
        self._max_age_s = torch.maximum(self._max_age_s, self._age_s)
        self._stale = self._age_s > self.profile.stale_stop_s
        self._last_box_xy = box_xy
        self._last_root_xy = root_xy
        self._last_box_yaw = box_yaw
        self._last_root_yaw = root_yaw
        # A held/predicted estimate must not refresh the measurement clock;
        # otherwise age would be reset on every dropped packet.  The selected
        # timestamp advances only when a valid delayed sample is delivered.
        self._last_timestamp = torch.where(valid, sample_timestamp, self._last_timestamp)
        self._last_sample_timestamp = torch.where(valid, sample_timestamp, self._last_sample_timestamp)
        self._box_xy = box_xy
        self._box_yaw = box_yaw
        self._box_velocity = box_velocity
        self._box_yaw_rate = box_yaw_rate
        self._root_xy = root_xy
        self._root_yaw = root_yaw
        self._root_velocity = root_velocity
        self._root_yaw_rate = root_yaw_rate
        self._gravity_b = gravity
        return {
            "box_xy": box_xy,
            "box_yaw": box_yaw,
            "box_velocity_world": box_velocity,
            "box_yaw_rate": box_yaw_rate,
            "root_xy": root_xy,
            "root_yaw": root_yaw,
            "root_velocity_world": root_velocity,
            "root_yaw_rate": root_yaw_rate,
                "gravity_b": gravity,
                "age_s": self._age_s.clone(),
                "stale": self._stale.clone(),
                "valid": valid.clone(),
                "clean_episode": self._clean_episode.clone(),
            }

    def reset_reference_progress(self, value: torch.Tensor | float = 0.0) -> None:
        self._reference_sigma = torch.as_tensor(value, device=self.device, dtype=torch.float32).reshape(-1).clone()

    def diagnostics(self) -> dict[str, Any]:
        return {
            "profile": self.profile.as_dict(),
            "buffer_length": int(self.buffer_length),
            "max_delay_steps": int(self.max_delay_steps),
            "delay_steps": self._delay_steps.detach().cpu().tolist(),
            "dropout_count": self._dropout_count.detach().cpu().tolist(),
            "max_age_s": self._max_age_s.detach().cpu().tolist(),
            "stale_count": int(self._stale.sum().item()),
            "stale": self._stale.detach().cpu().tolist(),
            "clean_episode_count": int(self._clean_episode.sum().item()),
            "clean_episode_fraction_observed": float(self._clean_episode.float().mean().item()),
        }
