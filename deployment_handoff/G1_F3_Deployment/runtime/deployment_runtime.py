"""Small, source-agnostic 10-Hz push runtime used by dry-run and screening."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .perception_messages import BoxPoseSample, PlannerReference, RobotStateSample
from .perception_pipeline import DeploymentObservationGraph, ObservationTick
from .perception_supervisor import PerceptionSafetySupervisor, SafetyDecision
from .ppo_actor import ActionPipeline, GeneralSE2Actor
from .state_input import G1State


@dataclass(frozen=True)
class PushRuntimeTick:
    observation_tick: ObservationTick
    safety: SafetyDecision
    raw_actor_mean: np.ndarray
    mapped_command: np.ndarray
    final_body_command: np.ndarray


class PushRuntime:
    """P1 reference -> causal observation -> ONNX PPO -> supervisor."""

    def __init__(self, model_path: str, *, graph: DeploymentObservationGraph | None = None):
        self.graph = graph or DeploymentObservationGraph()
        self.actor = GeneralSE2Actor(model_path)
        self.action = ActionPipeline(self.actor)
        self.supervisor = PerceptionSafetySupervisor()
        self._g1_stamp_s: float | None = None
        self._g1_valid = False

    def ingest(self, box: BoxPoseSample | None, robot: RobotStateSample | None) -> None:
        if box is not None:
            self.graph.ingest_box(box)
        if robot is not None:
            self.graph.ingest_robot(robot)

    def ingest_g1_state(self, state: G1State) -> None:
        """Register G1 state health for the joint-state watchdog."""
        stamp = float(state.timestamp_s)
        finite = np.isfinite(stamp) and stamp >= 0.0 and np.isfinite(state.base_ang_vel_body_radps).all() and np.isfinite(state.projected_gravity_body).all() and np.isfinite(state.joint_position_rad).all() and np.isfinite(state.joint_velocity_radps).all()
        self._g1_stamp_s = stamp
        self._g1_valid = bool(finite and state.crc_valid is not False)

    def push_tick(self, now_s: float, reference: PlannerReference, *, gait_phase_fraction: float) -> PushRuntimeTick:
        observation_tick = self.graph.tick(now_s, reference, gait_phase_fraction=gait_phase_fraction)
        box_age = None if observation_tick.box is None else observation_tick.box.age_s
        robot_age = None if observation_tick.robot is None else observation_tick.robot.age_s
        planner_age = max(0.0, float(now_s) - float(reference.timestamp_s))
        # A missing LowState is not equivalent to an optional joint stream.  It
        # must fail closed before the first actor tick, exactly like a stale
        # sample after the stream has started.
        joint_age = float("inf") if self._g1_stamp_s is None else float(now_s) - self._g1_stamp_s
        safety = self.supervisor.check(now_s=now_s, box_age_s=box_age, robot_age_s=robot_age, planner_age_s=planner_age, valid=observation_tick.valid, joint_age_s=joint_age, joint_valid=self._g1_valid)
        raw = np.zeros(3, dtype=np.float32); mapped = np.zeros(3, dtype=np.float32); final = np.zeros(3, dtype=np.float32)
        if safety.allow_push and observation_tick.observation is not None:
            result = self.action.push(observation_tick.observation)
            raw = np.asarray(result["raw_actor_output"], dtype=np.float32)
            mapped = np.asarray(result["mapped_command"], dtype=np.float32)
            safety = self.supervisor.accept_push_command(np.asarray(result["final_body_command"], dtype=np.float32))
            final = safety.command
            if safety.allow_push:
                self.graph.update_previous_residual(raw)
        else:
            final = safety.command
        return PushRuntimeTick(observation_tick, safety, raw, mapped, final)
