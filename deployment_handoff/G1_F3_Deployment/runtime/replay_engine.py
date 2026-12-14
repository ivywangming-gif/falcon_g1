"""Hardware-free replay of the semantic deployment graph."""

from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import yaml

from .falcon_runtime import FalconRuntime
from .observation import BoxPlanarState, GeneralObservationBuilder, PushReference, RobotPlanarState
from .planner_adapter import static_map_audit
from .ppo_actor import ActionPipeline
from .run_logger import DeploymentLogger
from .state_input import StateFreshnessMonitor, StateSample
from .synchronizer import SynchronizerConfig, TimestampSynchronizer


def _reference_from_sample(sample: StateSample, root: Path) -> PushReference:
    if sample.planner_reference is None:
        raise ValueError("replay sample is missing planner_reference")
    payload = sample.planner_reference
    templates = json.loads((root / "config/interaction_templates.json").read_text())["templates"]
    template = templates[str(payload["face"])]
    return PushReference(np.asarray(payload["start_box_se2"], dtype=np.float64), float(payload["length_m"]), float(payload.get("curvature_m_inv", 0.0)), str(payload["face"]), np.asarray(template["robot_root_relative_box_xy_m"], dtype=np.float64), float(template["relative_yaw_rad"]))


class OfflineReplayRunner:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def run(self, samples: list[StateSample], *, log_root: str | Path | None = None, run_name: str = "replay") -> dict:
        if not samples:
            raise ValueError("replay input is empty")
        map_audit = static_map_audit(self.root / "config/example_map.json")
        q_upper = np.asarray(json.loads((self.root / "config/golden_q_upper.json").read_text())["angles_rad"], dtype=np.float32)
        falcon_config = yaml.safe_load((self.root / "config/g1_29dof_falcon.yaml").read_text())
        from .ppo_actor import GeneralSE2Actor
        actor = GeneralSE2Actor(self.root / "models/general_se2_u300_actor.onnx")
        pipeline = ActionPipeline(actor)
        falcon = FalconRuntime(self.root / "models/falcon_g1_29dof.onnx", q_upper, falcon_config)
        builder = GeneralObservationBuilder()
        monitor = StateFreshnessMonitor()
        sync = TimestampSynchronizer(SynchronizerConfig())
        logger = DeploymentLogger(log_root or self.root / "logs/replay" / run_name)
        reference_loaded = False
        current_command = np.zeros(3, dtype=np.float32)
        actor_ticks = 0
        safe_stops = 0
        next_actor_timestamp = float(samples[0].g1.timestamp_s)
        for index, sample in enumerate(samples):
            actor_observation = None
            action_result = None
            sync.push_robot(sample.robot); sync.push_box(sample.box); sync.push_g1(sample.g1)
            if sample.planner_reference is not None:
                sync.push_planner_reference(sample.planner_reference, float(sample.planner_reference.get("timestamp_s", sample.g1.timestamp_s)))
            target_time = max(sample.robot.timestamp_s, sample.box.timestamp_s, sample.g1.timestamp_s)
            coherent = sync.select(target_time)
            if coherent.valid and coherent.robot is not None and coherent.box is not None and coherent.g1 is not None and coherent.planner_reference is not None:
                if not reference_loaded:
                    reference = _reference_from_sample(sample, self.root)
                    builder.set_reference(reference, BoxPlanarState(np.asarray((coherent.box.center_world_x_m, coherent.box.center_world_y_m)), coherent.box.yaw_rad, np.asarray(coherent.box.velocity_world_mps), coherent.box.yaw_rate_radps, coherent.box.timestamp_s))
                    reference_loaded = True
                robot = RobotPlanarState(np.asarray((coherent.robot.world_x_m, coherent.robot.world_y_m)), coherent.robot.world_yaw_rad, np.asarray(coherent.robot.velocity_body_mps), coherent.robot.yaw_rate_radps, coherent.g1.projected_gravity_body, coherent.robot.timestamp_s)
                box = BoxPlanarState(np.asarray((coherent.box.center_world_x_m, coherent.box.center_world_y_m)), coherent.box.yaw_rad, np.asarray(coherent.box.velocity_world_mps), coherent.box.yaw_rate_radps, coherent.box.timestamp_s)
                if target_time >= next_actor_timestamp - 1.0e-7:
                    actor_observation = builder.build_frame(robot, box, gait_phase_fraction=(coherent.g1.timestamp_s / 0.9) % 1.0)
                    action_result = pipeline.push(actor_observation)
                    current_command = np.asarray(action_result["final_body_command"], dtype=np.float32)
                    builder.update_previous_residual(np.asarray(action_result["raw_actor_output"], dtype=np.float32))
                    actor_ticks += 1
                    next_actor_timestamp += 0.10
                freshness = {"robot": True, "localization": True, "box": True, "joint": True, "planner_reference": True}
                planner_state = "PUSH"
            else:
                current_command = pipeline.safe_zero(); safe_stops += 1
                freshness = {"robot": coherent.robot is not None and coherent.robot.valid, "localization": coherent.robot is not None and coherent.robot.valid, "box": coherent.box is not None and coherent.box.valid, "joint": coherent.g1 is not None, "planner_reference": coherent.planner_reference is not None}
                planner_state = "SAFE_HOLD"
                logger.transition("PUSH", "SAFE_STOP", coherent.reason, target_time)
            g1 = sample.g1
            falcon_result = falcon.infer(base_ang_vel_b=g1.base_ang_vel_body_radps, projected_gravity_b=g1.projected_gravity_body, command=current_command, joint_position=g1.joint_position_rad, joint_velocity=g1.joint_velocity_radps)
            logger.log_10hz(timestamp_s=target_time, planner_state=planner_state, current_edge=(sample.planner_reference or {}).get("edge_id"), interaction_template=(sample.planner_reference or {}).get("face"), q_ref=(sample.planner_reference or {}).get("reference_state"), actual_box_se2=np.asarray((sample.box.center_world_x_m, sample.box.center_world_y_m, sample.box.yaw_rad)), actual_robot_se2=np.asarray((sample.robot.world_x_m, sample.robot.world_y_m, sample.robot.world_yaw_rad)), raw_actor_observation=actor_observation, raw_actor_output=(np.asarray(action_result["raw_actor_output"]) if action_result is not None else np.zeros(3, dtype=np.float32)), final_body_command=current_command, freshness=freshness, synchronizer_alignment_residual_s=coherent.alignment_residual_s)
            logger.log_50hz(timestamp_s=target_time, falcon_observation=falcon_result["observation"], falcon_action=falcon_result["action"], joint_positions=g1.joint_position_rad, joint_velocities=g1.joint_velocity_radps, joint_target=falcon_result["joint_target"], imu=g1.projected_gravity_body, command=current_command)
        log_path = logger.close()
        result = {"schema": "G1_OFFLINE_REPLAY_REPORT.v1", "samples": len(samples), "ppo_ticks": actor_ticks, "safe_stop_samples": safe_stops, "planner_audit": map_audit, "log": str(log_path), "lowcmd_published": False, "motion_service_released": False, "hardware_connection": False}
        Path(log_path).with_name("report.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
