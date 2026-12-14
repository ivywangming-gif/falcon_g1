"""Official G1 29-DoF FALCON I/O contract with hardware-neutral inference."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from .joint_contract import load_joint_contract


class FalconRuntime:
    """Frozen official FALCON inference, history, scaling, and q target."""

    FRAME_DIM = 115
    HISTORY_LENGTH = 5
    ACTION_SCALE = 0.25

    def __init__(self, model_path: str | Path, q_upper: np.ndarray, config: dict):
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("onnxruntime is required for FALCON inference") from exc
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("FALCON must have one input and one output")
        self.input_name, self.output_name = inputs[0].name, outputs[0].name
        if inputs[0].shape != [1, 575] or outputs[0].shape != [1, 29]:
            raise ValueError(f"official FALCON shape changed: {inputs[0].shape}->{outputs[0].shape}")
        # Resolve the contract from the portable package root.  The deployed
        # model is expected under ``models/``; no source-machine path is used.
        contract_path = Path(model_path).resolve().parents[1] / "config" / "g1_29dof_joint_contract.json"
        self.joint_contract = load_joint_contract(contract_path)
        self.default = np.asarray(config["DEFAULT_DOF_ANGLES"], dtype=np.float32).reshape(29)
        # Official UnitreeStateProcessor promotes decoded LowState values to
        # float64 before LocoManipPolicy builds and finally casts actor_obs.
        # Keep this separate from the float32 target-control arrays below.
        self.observation_default = np.asarray(config["DEFAULT_DOF_ANGLES"], dtype=np.float64).reshape(29)
        self.lower = np.asarray(config["motor_pos_lower_limit_list"], dtype=np.float32).reshape(29)
        self.upper = np.asarray(config["motor_pos_upper_limit_list"], dtype=np.float32).reshape(29)
        self.q_upper = np.asarray(q_upper, dtype=np.float32).reshape(14)
        self.history = np.zeros((5, 115), dtype=np.float32)
        self.previous_action = np.zeros(29, dtype=np.float32)

    def reset_history(self) -> None:
        self.history.fill(0.0)
        self.previous_action.fill(0.0)

    def _frame(self, *, base_ang_vel_b, projected_gravity_b, command, joint_position, joint_velocity, q_upper) -> np.ndarray:
        q = np.asarray(joint_position, dtype=np.float64).reshape(29)
        dq = np.asarray(joint_velocity, dtype=np.float64).reshape(29)
        cmd = np.asarray(command, dtype=np.float64).reshape(3)
        frame = np.concatenate((
            self.previous_action,
            np.asarray(base_ang_vel_b, dtype=np.float64).reshape(3) * 0.25,
            np.asarray((cmd[2],), dtype=np.float64),
            np.asarray((0.75 * 2.0,), dtype=np.float64),
            cmd[:2],
            np.asarray((1.0,), dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            q - self.observation_default,
            dq * 0.05,
            np.asarray(projected_gravity_b, dtype=np.float64).reshape(3),
            np.asarray(q_upper, dtype=np.float64).reshape(14),
        ))
        if frame.shape != (115,) or not np.isfinite(frame).all():
            raise ValueError("FALCON frame must be finite shape (115,)")
        return frame.astype(np.float32)

    def infer(self, *, base_ang_vel_b, projected_gravity_b, command, joint_position, joint_velocity) -> dict[str, np.ndarray]:
        frame = self._frame(base_ang_vel_b=base_ang_vel_b, projected_gravity_b=projected_gravity_b, command=command, joint_position=joint_position, joint_velocity=joint_velocity, q_upper=self.q_upper)
        self.history[:-1] = self.history[1:]
        self.history[-1] = frame
        observation = np.clip(self.history.reshape(1, 575), -100.0, 100.0).astype(np.float32)
        raw_action = np.asarray(self.session.run([self.output_name], {self.input_name: observation})[0], dtype=np.float32).reshape(29)
        if not np.isfinite(raw_action).all():
            raise FloatingPointError("invalid FALCON ONNX output")
        raw_action = np.clip(raw_action, -100.0, 100.0)
        # The locked historical fixed-upper Isaac runners mask the upper
        # residual before it becomes the next frame's ``actions`` field. Keep
        # ``action`` below as the raw ONNX output for telemetry, but preserve
        # the fixed-upper control contract in history as well as in target.
        target_action = raw_action.copy()
        target_action[15:] = 0.0
        target = np.clip(self.default + self.ACTION_SCALE * target_action, self.lower, self.upper)
        target[15:] = self.q_upper
        self.previous_action = target_action.copy()
        return {
            "observation": observation.reshape(575).copy(),
            "action": raw_action.copy(),
            "target_action": target_action.copy(),
            "joint_target": target.astype(np.float32, copy=True),
        }
