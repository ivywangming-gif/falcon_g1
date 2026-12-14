"""Fail-safe overlay for semantic sensor freshness and invalid inference."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .ppo_actor import HighLevelCommandLimiter


@dataclass(frozen=True)
class SafetyDecision:
    allow_push: bool
    command: np.ndarray
    reason: str
    recovery_ready: bool
    explicit_permit_required: bool


class PerceptionSafetySupervisor:
    """Ensures a stale box cannot leave the nominal +0.30 m/s path active."""

    def __init__(self, *, box_stop_age_s: float = 0.25, planner_stop_age_s: float = 0.30, joint_stop_age_s: float = 0.10, stable_recovery_ticks: int = 3):
        self.box_stop_age_s = float(box_stop_age_s)
        self.planner_stop_age_s = float(planner_stop_age_s)
        self.joint_stop_age_s = float(joint_stop_age_s)
        self.stable_recovery_ticks = int(stable_recovery_ticks)
        self.limiter = HighLevelCommandLimiter()
        self.safe_stop_active = False
        self.recovery_ticks = 0
        self.recovery_permit = False
        self.last_reason = "INITIALIZE"

    def reset(self) -> None:
        self.limiter = HighLevelCommandLimiter()
        self.safe_stop_active = False
        self.recovery_ticks = 0
        self.recovery_permit = False
        self.last_reason = "INITIALIZE"

    def request_recovery_permit(self) -> None:
        self.recovery_permit = True

    def _stop(self, reason: str) -> SafetyDecision:
        self.safe_stop_active = True
        self.recovery_ticks = 0
        self.recovery_permit = False
        self.last_reason = str(reason)
        # This is a command-level standing request.  It is deliberately not a
        # LowCmd/torque zero and is passed to the unchanged FALCON standing path.
        self.limiter.previous.fill(0.0)
        return SafetyDecision(False, np.zeros(3, dtype=np.float32), str(reason), False, True)

    def check(self, *, now_s: float, box_age_s: float | None, robot_age_s: float | None, planner_age_s: float | None, valid: bool, actor_output: np.ndarray | None = None, joint_age_s: float | None = None, joint_valid: bool = True) -> SafetyDecision:
        ages = (box_age_s, robot_age_s, planner_age_s)
        if not bool(valid):
            return self._stop("INVALID_REQUIRED_INPUT")
        if any(value is None or not np.isfinite(float(value)) for value in ages):
            return self._stop("REQUIRED_INPUT_AGE_UNKNOWN")
        if joint_age_s is not None and (not bool(joint_valid) or not np.isfinite(float(joint_age_s)) or float(joint_age_s) < 0.0 or float(joint_age_s) > self.joint_stop_age_s):
            return self._stop("JOINT_STATE_STALE")
        if float(box_age_s) > self.box_stop_age_s:
            return self._stop("BOX_STATE_STALE")
        if float(robot_age_s) > self.box_stop_age_s:
            return self._stop("ROBOT_LOCALIZATION_STALE")
        if float(planner_age_s) > self.planner_stop_age_s:
            return self._stop("PLANNER_REFERENCE_STALE")
        if actor_output is not None and (np.asarray(actor_output).shape != (3,) or not np.isfinite(actor_output).all()):
            return self._stop("INVALID_ACTOR_OUTPUT")
        if self.safe_stop_active:
            self.recovery_ticks += 1
            ready = self.recovery_ticks >= self.stable_recovery_ticks
            if not (ready and self.recovery_permit):
                return SafetyDecision(False, np.zeros(3, dtype=np.float32), "SAFE_STOP_WAITING_FOR_EXPLICIT_RECOVERY", ready, True)
            self.safe_stop_active = False
            self.recovery_ticks = 0
            self.recovery_permit = False
            self.last_reason = "RECOVERED_WITH_EXPLICIT_PERMIT"
        return SafetyDecision(True, np.zeros(3, dtype=np.float32), "OK", True, False)

    def accept_push_command(self, command: np.ndarray) -> SafetyDecision:
        value = np.asarray(command, dtype=np.float32).reshape(3)
        if not np.isfinite(value).all():
            return self._stop("INVALID_FINAL_COMMAND")
        if self.safe_stop_active:
            return SafetyDecision(False, np.zeros(3, dtype=np.float32), self.last_reason, False, True)
        # Safety check is after PPO postprocessing.  This is the crucial guard
        # against raw residual=0 becoming nominal vx=0.30 on a stale object.
        return SafetyDecision(True, value.copy(), "OK", True, False)
