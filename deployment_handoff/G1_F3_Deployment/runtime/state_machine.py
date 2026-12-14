"""Access-aware deployment state machine, hardware-neutral by default."""

from __future__ import annotations

from enum import Enum

import numpy as np

from .ppo_actor import ActionPipeline, GeneralSE2Actor, HighLevelCommandLimiter


class Mode(str, Enum):
    HOLD = "HOLD"; INITIALIZE = "INITIALIZE"; STANDING = "STANDING"; PLANNING = "PLANNING"; PUSH = "PUSH"; SETTLE = "SETTLE"; RELEASE = "RELEASE"; REPOSITION = "REPOSITION"; PRE_ATTACH = "PRE_ATTACH"; ENGAGE = "ENGAGE"; GOAL = "GOAL"; SAFE_STOP = "SAFE_STOP"


class DeploymentStateMachine:
    """Routes PUSH through PPO and all reposition phases through P-control."""

    def __init__(self, actor: GeneralSE2Actor):
        self.actor = actor
        self.mode = Mode.HOLD
        self.pipeline = ActionPipeline(actor)
        self.limiter = self.pipeline.limiter

    def transition(self, mode: Mode, reason: str) -> None:
        self.mode = Mode(mode)

    def push_tick(self, raw_observation: np.ndarray) -> dict[str, np.ndarray | str | float]:
        if self.mode != Mode.PUSH: raise RuntimeError("PUSH tick outside PUSH mode")
        result = self.pipeline.push(np.asarray(raw_observation, dtype=np.float32))
        return {"mode": self.mode.value, "raw_actor_output": result["raw_actor_output"], "requested_command": result["mapped_command"], "final_body_command": result["final_body_command"], "walking_flag": 1.0}

    def reposition_tick(self, p_control_command: np.ndarray) -> dict[str, np.ndarray | str | float]:
        if self.mode not in {Mode.SETTLE, Mode.RELEASE, Mode.REPOSITION, Mode.PRE_ATTACH, Mode.ENGAGE}: raise RuntimeError("reposition tick outside reposition phases")
        result = self.limiter.apply(np.asarray(p_control_command, dtype=np.float32), push=False)
        return {"mode": self.mode.value, "requested_command": result.requested, "final_body_command": result.effective, "raw_actor_output": np.zeros(3, dtype=np.float32), "walking_flag": 1.0}

    def safe_stop(self, reason: str) -> dict[str, np.ndarray | str]:
        self.transition(Mode.SAFE_STOP, str(reason))
        return {"mode": self.mode.value, "reason": str(reason), "final_body_command": self.pipeline.safe_zero()}
