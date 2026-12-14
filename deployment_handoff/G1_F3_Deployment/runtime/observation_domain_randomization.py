"""Causal sensor-domain randomization for the General-SE2 deployment contract.

This module deliberately operates on pose packets only.  It does not accept
ground-truth velocity or contact as an input.  Velocities and yaw rates are
finite differences of the last two delivered pose packets, using the packet
timestamps.  The Isaac integration keeps this object on the observation path;
reward, termination, and privileged critic paths remain simulator-side.

The implementation is torch-only so the same code runs on CPU unit tests and
the CUDA Isaac worker.  All episode parameters are sampled once at reset and
are immutable until the next reset of that environment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch


def wrap_angle(value: torch.Tensor) -> torch.Tensor:
    return (value + torch.pi) % (2.0 * torch.pi) - torch.pi


@dataclass(frozen=True)
class SensorEnvelope:
    """One immutable profile, expressed in physical units."""

    name: str
    box_bias_xy_m: float
    box_bias_yaw_rad: float
    box_sigma_xy_min_m: float
    box_sigma_xy_max_m: float
    box_sigma_yaw_min_rad: float
    box_sigma_yaw_max_rad: float
    box_latency_max_s: float
    box_latency_jitter_s: float
    box_dropout_max: float
    box_burst_probability: float
    box_burst_duration_min_s: float
    box_burst_duration_max_s: float
    robot_bias_xy_m: float
    robot_bias_yaw_rad: float
    robot_sigma_xy_min_m: float
    robot_sigma_xy_max_m: float
    robot_sigma_yaw_min_rad: float
    robot_sigma_yaw_max_rad: float
    robot_latency_max_s: float
    robot_latency_jitter_s: float
    robot_dropout_max: float
    robot_burst_probability: float
    robot_burst_duration_min_s: float
    robot_burst_duration_max_s: float
    timestamp_skew_max_s: float
    robot_drift_xy_max_m: float
    robot_drift_yaw_max_rad: float
    outlier_probability: float = 0.0
    outlier_xy_m: float = 0.0
    outlier_yaw_rad: float = 0.0

    @classmethod
    def c0(cls) -> "SensorEnvelope":
        return cls(
            "C0", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )

    @classmethod
    def c1(cls, scale: float = 1.0, name: str = "C1") -> "SensorEnvelope":
        # These are the authoritative ASSUMED_SENSOR_ENVELOPE_V1 ranges.
        # A half-C1 curriculum profile scales amplitudes, latency, probability,
        # and burst duration without changing the causal estimator.
        s = float(scale)
        return cls(
            name,
            0.020 * s, torch.pi / 120.0 * s,
            0.003 * s, 0.010 * s, torch.pi / 900.0 * s, torch.pi / 180.0 * s,
            0.080 * s, 0.010 * s, 0.030 * s, 0.20 * s, 0.050 * s, 0.200 * s,
            0.015 * s, torch.pi / 180.0 * s,
            0.002 * s, 0.008 * s, torch.pi / 1800.0 * s, torch.pi / 360.0 * s,
            0.060 * s, 0.010 * s, 0.030 * s, 0.20 * s, 0.050 * s, 0.200 * s,
            0.020 * s, 0.020 * s, torch.pi / 180.0 * s,
        )

    @classmethod
    def c2_safety(cls) -> "SensorEnvelope":
        return cls(
            "C2_SAFETY_ONLY", 0.050, torch.pi / 45.0,
            0.0, 0.0, 0.0, 0.0, 0.200, 0.0, 0.100,
            0.35, 0.300, 0.500, 0.040, torch.pi / 60.0,
            0.0, 0.0, 0.0, 0.0, 0.200, 0.0, 0.100,
            0.35, 0.300, 0.500, 0.020, 0.040, torch.pi / 60.0,
            outlier_probability=0.10, outlier_xy_m=0.10, outlier_yaw_rad=8.0 * torch.pi / 180.0,
        )


@dataclass
class SensorBatch:
    box_xy: torch.Tensor
    box_yaw: torch.Tensor
    box_velocity_xy: torch.Tensor
    box_yaw_rate: torch.Tensor
    robot_xy: torch.Tensor
    robot_yaw: torch.Tensor
    robot_velocity_xy: torch.Tensor
    robot_yaw_rate: torch.Tensor
    box_valid: torch.Tensor
    robot_valid: torch.Tensor
    box_age_s: torch.Tensor
    robot_age_s: torch.Tensor
    box_new_packet: torch.Tensor
    robot_new_packet: torch.Tensor


class CausalObservationDomainRandomizer:
    """Vectorized, packet-based, causal measurement simulator.

    The caller supplies current simulator poses and a monotonically increasing
    per-environment observation clock.  The class creates noisy packets,
    applies episode-fixed latency/dropout/burst parameters, and returns the
    newest packet whose delivery time is not in the future.  Missing packets
    hold the last pose and derived velocity while age/freshness expose the
    fault to the runtime watchdog.
    """

    PACKET_CAPACITY = 16

    def __init__(self, num_envs: int, device: str | torch.device, dt_s: float = 0.1):
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.dt_s = float(dt_s)
        shape = (self.num_envs,)
        self.clock = torch.zeros(shape, device=self.device)
        self.profile_name = ["C0"] * self.num_envs
        self.params: dict[str, torch.Tensor] = {}
        self._alloc()
        self.reset(torch.arange(self.num_envs, device=self.device), profile="C0")

    def _alloc(self) -> None:
        n, k = self.num_envs, self.PACKET_CAPACITY
        d = self.device
        self.box_packets_xy = torch.zeros((n, k, 2), device=d)
        self.box_packets_yaw = torch.zeros((n, k), device=d)
        self.box_packets_stamp = torch.full((n, k), -1e9, device=d)
        self.box_packets_delivery = torch.full((n, k), 1e9, device=d)
        self.box_packets_valid = torch.zeros((n, k), dtype=torch.bool, device=d)
        self.robot_packets_xy = torch.zeros((n, k, 2), device=d)
        self.robot_packets_yaw = torch.zeros((n, k), device=d)
        self.robot_packets_stamp = torch.full((n, k), -1e9, device=d)
        self.robot_packets_delivery = torch.full((n, k), 1e9, device=d)
        self.robot_packets_valid = torch.zeros((n, k), dtype=torch.bool, device=d)
        self.packet_cursor = torch.zeros(n, dtype=torch.long, device=d)
        self.last_box_xy = torch.zeros((n, 2), device=d)
        self.last_box_yaw = torch.zeros(n, device=d)
        self.prev_box_xy = torch.zeros((n, 2), device=d)
        self.prev_box_yaw = torch.zeros(n, device=d)
        self.last_robot_xy = torch.zeros((n, 2), device=d)
        self.last_robot_yaw = torch.zeros(n, device=d)
        self.prev_robot_xy = torch.zeros((n, 2), device=d)
        self.prev_robot_yaw = torch.zeros(n, device=d)
        self.box_velocity_xy = torch.zeros((n, 2), device=d)
        self.box_yaw_rate = torch.zeros(n, device=d)
        self.robot_velocity_xy = torch.zeros((n, 2), device=d)
        self.robot_yaw_rate = torch.zeros(n, device=d)
        self.box_last_stamp = torch.full((n,), -1e9, device=d)
        self.box_prev_stamp = torch.full((n,), -1e9, device=d)
        self.robot_last_stamp = torch.full((n,), -1e9, device=d)
        self.robot_prev_stamp = torch.full((n,), -1e9, device=d)
        self.box_delivered = torch.zeros(n, dtype=torch.bool, device=d)
        self.robot_delivered = torch.zeros(n, dtype=torch.bool, device=d)
        self.box_drift_target_xy = torch.zeros((n, 2), device=d)
        self.box_drift_target_yaw = torch.zeros(n, device=d)
        self.robot_drift_target_xy = torch.zeros((n, 2), device=d)
        self.robot_drift_target_yaw = torch.zeros(n, device=d)
        self.box_burst_start = torch.full((n,), 1e9, device=d)
        self.box_burst_end = torch.full((n,), -1e9, device=d)
        self.robot_burst_start = torch.full((n,), 1e9, device=d)
        self.robot_burst_end = torch.full((n,), -1e9, device=d)

    def _rand(self, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.rand(shape, device=self.device, dtype=torch.float32)

    def _uniform(self, low: float, high: float, shape: tuple[int, ...]) -> torch.Tensor:
        return float(low) + (float(high) - float(low)) * self._rand(shape)

    def _set_param(self, key: str, value: torch.Tensor) -> None:
        self.params[key] = value

    def _sample_component(self, prefix: str, env_ids: torch.Tensor, profile: SensorEnvelope) -> None:
        m = int(env_ids.numel())
        if m == 0:
            return
        d = self.device
        def put(name: str, value: torch.Tensor) -> None:
            if name not in self.params:
                self.params[name] = torch.zeros(self.num_envs, device=d)
            self.params[name][env_ids] = value.reshape(-1)
        xy_bias = self._uniform(-profile.box_bias_xy_m if prefix == "box" else -profile.robot_bias_xy_m,
                                profile.box_bias_xy_m if prefix == "box" else profile.robot_bias_xy_m, (m, 2))
        yaw_bound = profile.box_bias_yaw_rad if prefix == "box" else profile.robot_bias_yaw_rad
        put(f"{prefix}_bias_x", xy_bias[:, 0]); put(f"{prefix}_bias_y", xy_bias[:, 1])
        put(f"{prefix}_bias_yaw", self._uniform(-yaw_bound, yaw_bound, (m,)))
        if prefix == "box":
            sig_xy_lo, sig_xy_hi = profile.box_sigma_xy_min_m, profile.box_sigma_xy_max_m
            sig_yaw_lo, sig_yaw_hi = profile.box_sigma_yaw_min_rad, profile.box_sigma_yaw_max_rad
            lat_max, jitter, drop = profile.box_latency_max_s, profile.box_latency_jitter_s, profile.box_dropout_max
            burst_p, bmin, bmax = profile.box_burst_probability, profile.box_burst_duration_min_s, profile.box_burst_duration_max_s
            drift_xy, drift_yaw = 0.0, 0.0
        else:
            sig_xy_lo, sig_xy_hi = profile.robot_sigma_xy_min_m, profile.robot_sigma_xy_max_m
            sig_yaw_lo, sig_yaw_hi = profile.robot_sigma_yaw_min_rad, profile.robot_sigma_yaw_max_rad
            lat_max, jitter, drop = profile.robot_latency_max_s, profile.robot_latency_jitter_s, profile.robot_dropout_max
            burst_p, bmin, bmax = profile.robot_burst_probability, profile.robot_burst_duration_min_s, profile.robot_burst_duration_max_s
            drift_xy, drift_yaw = profile.robot_drift_xy_max_m, profile.robot_drift_yaw_max_rad
        put(f"{prefix}_sigma_xy", self._uniform(sig_xy_lo, sig_xy_hi, (m,)))
        put(f"{prefix}_sigma_yaw", self._uniform(sig_yaw_lo, sig_yaw_hi, (m,)))
        put(f"{prefix}_latency", self._uniform(0.0, lat_max, (m,)))
        # Keep the episode's base latency fixed, but draw the permitted
        # temporal jitter independently for each packet.  This models a
        # timestamp/transport jitter bound rather than silently turning it
        # into another episode-fixed latency bias.
        put(f"{prefix}_jitter", torch.full((m,), float(jitter), device=self.device))
        put(f"{prefix}_dropout", self._uniform(0.0, drop, (m,)))
        put(f"{prefix}_burst_enabled", (self._rand((m,)) < burst_p).float())
        start = self._uniform(0.35, 2.0, (m,))
        duration = self._uniform(bmin, bmax, (m,))
        put(f"{prefix}_burst_start", start); put(f"{prefix}_burst_end", start + duration)
        drift_target = self._uniform(-drift_xy, drift_xy, (m, 2))
        put(f"{prefix}_drift_target_x", drift_target[:, 0]); put(f"{prefix}_drift_target_y", drift_target[:, 1])
        put(f"{prefix}_drift_target_yaw", self._uniform(-drift_yaw, drift_yaw, (m,)))
        if "timestamp_skew" not in self.params:
            self.params["timestamp_skew"] = torch.zeros(self.num_envs, device=d)
        self.params["timestamp_skew"][env_ids] = self._uniform(-profile.timestamp_skew_max_s, profile.timestamp_skew_max_s, (m,))
        if "outlier_probability" not in self.params:
            self.params["outlier_probability"] = torch.zeros(self.num_envs, device=d)
            self.params["outlier_xy_m"] = torch.zeros(self.num_envs, device=d)
            self.params["outlier_yaw_rad"] = torch.zeros(self.num_envs, device=d)
        self.params["outlier_probability"][env_ids] = profile.outlier_probability
        self.params["outlier_xy_m"][env_ids] = profile.outlier_xy_m
        self.params["outlier_yaw_rad"][env_ids] = profile.outlier_yaw_rad

    def reset(self, env_ids: torch.Tensor | None = None, profile: str | SensorEnvelope = "C0") -> None:
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(-1)
        if isinstance(profile, str):
            name = profile.upper()
            if name == "C0": envelope = SensorEnvelope.c0()
            elif name in ("C1", "C1_FULL"): envelope = SensorEnvelope.c1()
            elif name in ("C1_HALF", "HALF_C1"): envelope = SensorEnvelope.c1(0.5, "C1_HALF")
            elif name in ("C2", "C2_SAFETY_ONLY"): envelope = SensorEnvelope.c2_safety()
            elif name in ("ORACLE", "BYPASS"): envelope = SensorEnvelope.c0()
            else: raise ValueError(f"unknown observation profile: {profile}")
        else:
            envelope = profile
            name = envelope.name
        for value in ids.detach().cpu().tolist():
            self.profile_name[int(value)] = name
        self.clock[ids] = 0.0
        for packets in (self.box_packets_valid, self.robot_packets_valid): packets[ids] = False
        for packets in (self.box_packets_stamp, self.robot_packets_stamp): packets[ids] = -1e9
        for packets in (self.box_packets_delivery, self.robot_packets_delivery): packets[ids] = 1e9
        self.packet_cursor[ids] = 0
        for tensor in (self.last_box_xy, self.last_box_yaw, self.prev_box_xy, self.prev_box_yaw,
                       self.last_robot_xy, self.last_robot_yaw, self.prev_robot_xy, self.prev_robot_yaw,
                       self.box_velocity_xy, self.box_yaw_rate, self.robot_velocity_xy, self.robot_yaw_rate):
            tensor[ids] = 0.0
        for tensor in (self.box_last_stamp, self.box_prev_stamp, self.robot_last_stamp, self.robot_prev_stamp): tensor[ids] = -1e9
        self.box_delivered[ids] = False; self.robot_delivered[ids] = False
        # Parameters are sampled once per episode.  Resetting a subset does
        # not alter another environment's profile or measurement history.
        self._sample_component("box", ids, envelope)
        self._sample_component("robot", ids, envelope)

    def set_profiles(self, profiles: list[str]) -> None:
        if len(profiles) != self.num_envs:
            raise ValueError("profile batch length mismatch")
        for i, name in enumerate(profiles):
            self.reset(torch.tensor([i], device=self.device), name)

    def _noise_pose(self, prefix: str, gt_xy: torch.Tensor, gt_yaw: torch.Tensor, now: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = self.params
        if prefix == "box":
            drift_duration = 2.0
        else:
            drift_duration = 2.0
        fade = (now / drift_duration).clamp(0.0, 1.0)
        xy = gt_xy.clone()
        xy[:, 0] += p[f"{prefix}_bias_x"] + p[f"{prefix}_drift_target_x"] * fade
        xy[:, 1] += p[f"{prefix}_bias_y"] + p[f"{prefix}_drift_target_y"] * fade
        xy += torch.randn_like(xy) * p[f"{prefix}_sigma_xy"][:, None]
        yaw = gt_yaw + p[f"{prefix}_bias_yaw"] + p[f"{prefix}_drift_target_yaw"] * fade
        yaw = yaw + torch.randn_like(yaw) * p[f"{prefix}_sigma_yaw"]
        outlier = self._rand((self.num_envs,)) < p["outlier_probability"]
        xy = torch.where(outlier[:, None], xy + torch.randn_like(xy) * p["outlier_xy_m"][:, None], xy)
        yaw = torch.where(outlier, yaw + torch.randn_like(yaw) * p["outlier_yaw_rad"], yaw)
        return xy, wrap_angle(yaw)

    def _write_packet(self, prefix: str, xy: torch.Tensor, yaw: torch.Tensor, now: torch.Tensor) -> None:
        cursor = self.packet_cursor
        idx = torch.arange(self.num_envs, device=self.device)
        packet_jitter = (self._rand((self.num_envs,)) * 2.0 - 1.0) * self.params[f"{prefix}_jitter"]
        # The skew is a relative clock offset between the box tracker and
        # robot localization.  Robot timestamps define the local reference;
        # only the box stream receives the episode-fixed offset.
        timestamp = now + (self.params["timestamp_skew"] if prefix == "box" else 0.0)
        if prefix == "box":
            self.box_packets_xy[idx, cursor] = xy
            self.box_packets_yaw[idx, cursor] = yaw
            self.box_packets_stamp[idx, cursor] = timestamp
            self.box_packets_delivery[idx, cursor] = now + self.params[f"{prefix}_latency"] + packet_jitter
            burst = (now >= self.params[f"{prefix}_burst_start"]) & (now <= self.params[f"{prefix}_burst_end"]) & (self.params[f"{prefix}_burst_enabled"] > 0.5)
            drop = (self._rand((self.num_envs,)) < self.params[f"{prefix}_dropout"]) | burst
            self.box_packets_valid[idx, cursor] = ~drop
        else:
            self.robot_packets_xy[idx, cursor] = xy
            self.robot_packets_yaw[idx, cursor] = yaw
            self.robot_packets_stamp[idx, cursor] = timestamp
            self.robot_packets_delivery[idx, cursor] = now + self.params[f"{prefix}_latency"] + packet_jitter
            burst = (now >= self.params[f"{prefix}_burst_start"]) & (now <= self.params[f"{prefix}_burst_end"]) & (self.params[f"{prefix}_burst_enabled"] > 0.5)
            drop = (self._rand((self.num_envs,)) < self.params[f"{prefix}_dropout"]) | burst
            self.robot_packets_valid[idx, cursor] = ~drop

    def _deliver(self, prefix: str, now: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.arange(self.num_envs, device=self.device)
        if prefix == "box":
            valid = self.box_packets_valid & (self.box_packets_delivery <= now[:, None])
            stamp = self.box_packets_stamp
            xy_packets, yaw_packets = self.box_packets_xy, self.box_packets_yaw
            last_xy, last_yaw = self.last_box_xy, self.last_box_yaw
            prev_xy, prev_yaw = self.prev_box_xy, self.prev_box_yaw
            last_stamp, prev_stamp = self.box_last_stamp, self.box_prev_stamp
            velocity, yaw_rate, delivered = self.box_velocity_xy, self.box_yaw_rate, self.box_delivered
        else:
            valid = self.robot_packets_valid & (self.robot_packets_delivery <= now[:, None])
            stamp = self.robot_packets_stamp
            xy_packets, yaw_packets = self.robot_packets_xy, self.robot_packets_yaw
            last_xy, last_yaw = self.last_robot_xy, self.last_robot_yaw
            prev_xy, prev_yaw = self.prev_robot_xy, self.prev_robot_yaw
            last_stamp, prev_stamp = self.robot_last_stamp, self.robot_prev_stamp
            velocity, yaw_rate, delivered = self.robot_velocity_xy, self.robot_yaw_rate, self.robot_delivered
        # Packet timestamps are causal sensor stamps.  The latest eligible
        # packet is selected; no future interpolation or GT velocity exists.
        score = torch.where(valid, stamp, torch.full_like(stamp, -1e9))
        packet = score.argmax(dim=1)
        new_stamp = score[idx, packet]
        is_new = new_stamp > last_stamp + 1e-7
        got_any = score.max(dim=1).values > -1e8
        use = is_new & got_any
        delivered_xy = xy_packets[idx, packet]
        delivered_yaw = yaw_packets[idx, packet]
        dt = (new_stamp - last_stamp).clamp_min(1e-4)
        finite_diff_xy = (delivered_xy - last_xy) / dt[:, None]
        finite_diff_yaw = wrap_angle(delivered_yaw - last_yaw) / dt
        first = ~delivered
        use_velocity = use & ~first & torch.isfinite(dt)
        velocity[:] = torch.where(use_velocity[:, None], finite_diff_xy, velocity)
        yaw_rate[:] = torch.where(use_velocity, finite_diff_yaw, yaw_rate)
        prev_xy[:] = torch.where(use[:, None], last_xy, prev_xy)
        prev_yaw[:] = torch.where(use, last_yaw, prev_yaw)
        prev_stamp[:] = torch.where(use, last_stamp, prev_stamp)
        last_xy[:] = torch.where(use[:, None], delivered_xy, last_xy)
        last_yaw[:] = torch.where(use, delivered_yaw, last_yaw)
        last_stamp[:] = torch.where(use, new_stamp, last_stamp)
        delivered[:] |= use
        age = torch.where(delivered, (now - last_stamp).clamp_min(0.0), torch.full_like(now, float("inf")))
        # Match the deployment CausalBoxEstimator's bounded causal
        # extrapolation.  The extrapolated pose uses only the last delivered
        # packet and finite-difference twist; it never queries simulator GT.
        horizon = age.clamp(0.0, 0.15).where(delivered, torch.zeros_like(age))
        estimated_xy = last_xy + velocity * horizon[:, None]
        estimated_yaw = wrap_angle(last_yaw + yaw_rate * horizon)
        return estimated_xy.clone(), estimated_yaw.clone(), velocity.clone(), yaw_rate.clone(), use.clone(), age

    @torch.no_grad()
    def step(
        self,
        box_xy: torch.Tensor,
        box_yaw: torch.Tensor,
        robot_xy: torch.Tensor,
        robot_yaw: torch.Tensor,
        now: torch.Tensor | None = None,
    ) -> SensorBatch:
        """Advance one high-level observation tick from poses only."""
        box_xy = torch.as_tensor(box_xy, device=self.device, dtype=torch.float32).reshape(self.num_envs, 2)
        box_yaw = torch.as_tensor(box_yaw, device=self.device, dtype=torch.float32).reshape(self.num_envs)
        robot_xy = torch.as_tensor(robot_xy, device=self.device, dtype=torch.float32).reshape(self.num_envs, 2)
        robot_yaw = torch.as_tensor(robot_yaw, device=self.device, dtype=torch.float32).reshape(self.num_envs)
        now = self.clock + self.dt_s if now is None else torch.as_tensor(now, device=self.device, dtype=torch.float32).reshape(self.num_envs)
        self.clock[:] = now
        box_measured, box_measured_yaw = self._noise_pose("box", box_xy, box_yaw, now)
        robot_measured, robot_measured_yaw = self._noise_pose("robot", robot_xy, robot_yaw, now)
        self._write_packet("box", box_measured, box_measured_yaw, now)
        self._write_packet("robot", robot_measured, robot_measured_yaw, now)
        self.packet_cursor[:] = (self.packet_cursor + 1) % self.PACKET_CAPACITY
        box_out = self._deliver("box", now)
        robot_out = self._deliver("robot", now)
        return SensorBatch(
            box_xy=box_out[0], box_yaw=box_out[1], box_velocity_xy=box_out[2], box_yaw_rate=box_out[3],
            robot_xy=robot_out[0], robot_yaw=robot_out[1], robot_velocity_xy=robot_out[2], robot_yaw_rate=robot_out[3],
            box_valid=self.box_delivered.clone(), robot_valid=self.robot_delivered.clone(),
            box_age_s=box_out[5], robot_age_s=robot_out[5], box_new_packet=box_out[4], robot_new_packet=robot_out[4],
        )

    def diagnostics(self) -> dict[str, Any]:
        return {
            "profiles": list(self.profile_name),
            "velocity_source": "causal_finite_difference_of_delivered_pose_packets",
            "future_interpolation": False,
            "ground_truth_velocity_input": False,
            "episode_parameter_resampling": False,
            "packet_capacity": self.PACKET_CAPACITY,
        }
