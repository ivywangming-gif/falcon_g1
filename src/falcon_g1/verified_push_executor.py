"""The one physical executor authorized for S1K push rollouts.

This module deliberately preserves the successful ``cp1_proven_runner``
scene, reset, official ONNX observation and four-5-ms action loop.  It is a
small single-environment executor, not an IsaacLab environment wrapper.  A
baseline rollout and a later PPO collector therefore make exactly the same
calls to :meth:`reset` and :meth:`step`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np


REPO = Path(__file__).resolve().parents[2]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
BOX_HALF_X_M = 0.70
BOX_DIMS_M = np.asarray((1.40, 0.70, 0.80), dtype=np.float64)
DT_S = 0.005
CONTROL_DECIMATION = 4
CONTROL_DT_S = DT_S * CONTROL_DECIMATION
HAND_CONTACT_EPS_N = 0.25
ILLEGAL_CONTACT_EPS_N = 5.0

NON_HAND_LINKS = (
    "pelvis", "left_hip_pitch_link", "right_hip_pitch_link", "waist_yaw_link",
    "left_hip_roll_link", "right_hip_roll_link", "waist_roll_link",
    "left_hip_yaw_link", "right_hip_yaw_link", "torso_link",
    "left_knee_link", "right_knee_link", "left_shoulder_pitch_link",
    "right_shoulder_pitch_link", "left_ankle_pitch_link", "right_ankle_pitch_link",
    "left_shoulder_roll_link", "right_shoulder_roll_link", "left_ankle_roll_link",
    "right_ankle_roll_link", "left_shoulder_yaw_link", "right_shoulder_yaw_link",
    "left_elbow_link", "right_elbow_link", "left_wrist_roll_link",
    "right_wrist_roll_link", "left_wrist_pitch_link", "right_wrist_pitch_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link",
)


def rotation_wxyz(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = map(float, quaternion)
    return np.asarray(
        ((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
         (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
         (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))),
        dtype=np.float64,
    )


def rpy_wxyz(quaternion: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = map(float, quaternion)
    return (
        math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
        math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))),
        math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
    )


@dataclass(frozen=True)
class PushReset:
    """Frozen D_LEGAL reset plus only the S1K rear-face placement."""

    upper_q_14d: np.ndarray
    rear_face_x_m: float | None = None
    # S1K uses this form.  The rear plane is placed after the first verified
    # robot seed step, relative to the measured root state, so the requested
    # signed stance is exact without inventing a different reset backend.
    standoff_m: float | None = None
    box_y_m: float = 0.0
    box_z_m: float = 0.40


class VerifiedPushExecutor:
    """The verified CP1/D4 5-kg physical push executor.

    Construction owns Isaac Sim objects. ``reset`` performs the exact two
    seed physics steps. ``step`` performs one 50-Hz official-lower decision
    followed by four 5-ms PD/PhysX steps, returning pre-reset physical state.
    """

    def __init__(
        self,
        run_root: Path,
        *,
        render: bool,
        camera_views: bool = False,
        urdf: Path | None = None,
        usd_path: Path | None = None,
        scene_augmenter=None,
    ):
        self.run_root = Path(run_root)
        self.render = bool(render)
        self.camera_views = bool(camera_views)
        self.urdf = Path(URDF if urdf is None else urdf).resolve()
        self.usd_path = None if usd_path is None else Path(usd_path).resolve()
        self.scene_augmenter = scene_augmenter
        self._constructed = False
        self._closed = False
        self._reset_count = 0

    @staticmethod
    def launch_app(*, enable_cameras: bool = True):
        from isaaclab.app import AppLauncher
        # Keep the launcher alive: its finalizer closes the Kit application.
        launcher = AppLauncher(headless=True, enable_cameras=enable_cameras)
        VerifiedPushExecutor._app_launcher_owner = launcher
        return launcher.app

    def construct(self) -> None:
        print('VERIFIED_EXECUTOR_STAGE=CONSTRUCT_ENTER', flush=True)
        if self._constructed:
            return
        import sys

        for path in (str(REPO / "src"), str(REPO / "scripts"), str(FALCON)):
            if path not in sys.path:
                sys.path.insert(0, path)
        import torch
        from isaacsim.core.utils.extensions import enable_extension
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
        from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
        import isaaclab.sim as sim_utils
        from isaaclab.sim import SimulationCfg, SimulationContext
        from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg
        from falcon_g1.cp1_policy import (
            ACTION_SCALE, DEFAULT_JOINT_POS, HISTORY_LENGTH, ISAACLAB_JOINT_ORDER,
            ISAACLAB_TO_OFFICIAL, JOINT_KD, JOINT_KP, OBSERVATION_DIMS,
            OBSERVATION_ORDER, OFFICIAL_POLICY_JOINT_ORDER, OFFICIAL_TO_ISAACLAB,
            OnnxReferencePolicy, ObservationHistory, POLICY_OBSERVATION_DIM,
            SINGLE_FRAME_DIM, build_frame,
        )
        from falcon_g1.cp1_runtime_constants import (
            JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER, JOINT_VELOCITY_LIMIT,
        )
        import cp2c_rigid_box_precontact_geometry_sanity as cp2c

        self.torch = torch
        self.ACTION_SCALE = ACTION_SCALE
        self.DEFAULT_JOINT_POS = DEFAULT_JOINT_POS
        self.ISAACLAB_TO_OFFICIAL = np.asarray(ISAACLAB_TO_OFFICIAL)
        self.OFFICIAL_TO_ISAACLAB = np.asarray(OFFICIAL_TO_ISAACLAB)
        self.ObservationHistory = ObservationHistory
        self.build_frame = build_frame
        self.ObservationPolicy = OnnxReferencePolicy
        self.JOINT_POS_LOWER = JOINT_POS_LOWER
        self.JOINT_POS_UPPER = JOINT_POS_UPPER
        self._obs_offset = {}
        cursor = 0
        for name in OBSERVATION_ORDER:
            self._obs_offset[name] = (cursor, cursor + OBSERVATION_DIMS[name])
            cursor += OBSERVATION_DIMS[name]
        if cursor != SINGLE_FRAME_DIM or POLICY_OBSERVATION_DIM != SINGLE_FRAME_DIM * HISTORY_LENGTH:
            raise RuntimeError("VERIFIED_EXECUTOR_OFFICIAL_OBSERVATION_CONTRACT_FAILED")
        self._last_frame = (HISTORY_LENGTH - 1) * SINGLE_FRAME_DIM

        enable_extension("isaacsim.asset.importer.urdf")
        if self.usd_path is None:
            usd_dir = self.run_root / "artifacts/g1_usd"
            usd_dir.mkdir(parents=True, exist_ok=True)
            converter = UrdfConverter(UrdfConverterCfg(
                asset_path=str(self.urdf), usd_dir=str(usd_dir), usd_file_name=self.urdf.stem + ".usd",
                fix_base=False, merge_fixed_joints=True, force_usd_conversion=True,
                joint_drive=UrdfConverterCfg.JointDriveCfg(
                    gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
                    target_type="position",
                ),
            ))
            robot_usd_path = Path(converter.usd_path).resolve()
        else:
            if not self.usd_path.is_file():
                raise RuntimeError(f"VERIFIED_EXECUTOR_USD_MISSING:{self.usd_path}")
            robot_usd_path = self.usd_path
        self.sim = SimulationContext(SimulationCfg(dt=DT_S, render_interval=1, device="cuda:0"))
        if float(self.sim.cfg.gravity[2]) >= -9.0:
            raise RuntimeError("VERIFIED_EXECUTOR_GRAVITY_CONTRACT_FAILED")
        ground = sim_utils.GroundPlaneCfg()
        ground.func("/World/defaultGroundPlane", ground)
        actuators = {
            name: ImplicitActuatorCfg(
                joint_names_expr=[name], effort_limit_sim=float(JOINT_EFFORT_LIMIT[index]),
                velocity_limit_sim=float(JOINT_VELOCITY_LIMIT[index]), stiffness=float(JOINT_KP[index]),
                damping=float(JOINT_KD[index]),
            )
            for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)
        }
        initial = {name: float(DEFAULT_JOINT_POS[index]) for index, name in enumerate(OFFICIAL_POLICY_JOINT_ORDER)}
        self.robot = Articulation(ArticulationCfg(
            prim_path="/World/envs/env_0/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(robot_usd_path), activate_contact_sensors=True,
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    articulation_enabled=True, enabled_self_collisions=True,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.8), joint_pos=initial),
            actuators=actuators,
        ))
        self.box = RigidObject(RigidObjectCfg(
            prim_path="/World/envs/env_0/Box",
            spawn=sim_utils.CuboidCfg(
                size=tuple(BOX_DIMS_M),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    rigid_body_enabled=True, kinematic_enabled=False, disable_gravity=False,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True, contact_offset=0.002, rest_offset=0.0),
                mass_props=sim_utils.MassPropertiesCfg(mass=5.0),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=0.15, dynamic_friction=0.15, restitution=0.0,
                    friction_combine_mode="average", restitution_combine_mode="average",
                ),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.58, 0.31, 0.12)),
                activate_contact_sensors=True,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(4.0, 0.0, 0.4), rot=(1.0, 0.0, 0.0, 0.0)),
        ))
        self.left_hand = ContactSensor(ContactSensorCfg(
            prim_path="/World/envs/env_0/Robot/left_rubber_hand", filter_prim_paths_expr=["/World/envs/env_0/Box"],
            max_contact_data_count_per_prim=32, history_length=0,
        ))
        self.right_hand = ContactSensor(ContactSensorCfg(
            prim_path="/World/envs/env_0/Robot/right_rubber_hand", filter_prim_paths_expr=["/World/envs/env_0/Box"],
            max_contact_data_count_per_prim=32, history_length=0,
        ))
        self.box_nonhand = ContactSensor(ContactSensorCfg(
            prim_path="/World/envs/env_0/Box",
            filter_prim_paths_expr=[f"/World/envs/env_0/Robot/{name}" for name in NON_HAND_LINKS],
            max_contact_data_count_per_prim=32, history_length=0,
        ))
        self.left_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/left_ankle_roll_link"))
        self.right_foot = ContactSensor(ContactSensorCfg(prim_path="/World/envs/env_0/Robot/right_ankle_roll_link"))
        self.main_camera = None
        if self.render:
            self.main_camera = Camera(CameraCfg(
                prim_path="/World/ReviewCamera", update_period=0.0, height=480, width=640, data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 20.0)),
            ))
        self.side_camera = None
        if self.render and self.camera_views:
            self.side_camera = Camera(CameraCfg(
                prim_path="/World/S1K_SideCamera", update_period=0.0, height=480, width=640, data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0, horizontal_aperture=20.955, clipping_range=(0.1, 20.0)),
            ))
        if self.scene_augmenter is not None:
            self.scene_augmenter(self)
        print('VERIFIED_EXECUTOR_STAGE=PRE_RESET', flush=True)
        self.sim.reset()
        print('VERIFIED_EXECUTOR_STAGE=POST_RESET', flush=True)
        for item in (self.robot, self.box, self.left_hand, self.right_hand, self.box_nonhand, self.left_foot, self.right_foot, self.main_camera, self.side_camera):
            if item is not None:
                item.reset()
        if tuple(self.robot.joint_names) != ISAACLAB_JOINT_ORDER:
            raise RuntimeError("VERIFIED_EXECUTOR_JOINT_ORDER_CONTRACT_FAILED")
        if self.main_camera is not None:
            self.main_camera.set_world_poses_from_view(
                torch.tensor([[3.0, 3.0, 1.8]], device=self.sim.device), torch.tensor([[0.0, 0.0, 0.65]], device=self.sim.device)
            )
        if self.side_camera is not None:
            self.side_camera.set_world_poses_from_view(
                torch.tensor([[0.45, 2.8, 1.15]], device=self.sim.device), torch.tensor([[0.25, 0.0, 0.72]], device=self.sim.device)
            )
        from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload

        frame_payload, self.physical_frame, self.frame_provenance = physical_palmar_frame_payload()
        palms = cp2c.load_calibrated_palms(frame_payload)
        self._palm_vertices = {side: np.asarray(cp2c.surface_vertices(palms[side]), dtype=np.float64) for side in ("left", "right")}
        self._palm_support = {}
        for side in ("left", "right"):
            physical_rotation = np.asarray(self.physical_frame[side]["rotation"], dtype=np.float64)
            physical_offset = np.asarray(self.physical_frame[side]["offset"], dtype=np.float64)
            local = (self._palm_vertices[side] - physical_offset[None, :]) @ physical_rotation
            leading = float(np.max(local[:, 0]))
            selected = local[np.abs(local[:, 0] - leading) <= 5.0e-4]
            if not len(selected):
                raise RuntimeError(f"VERIFIED_EXECUTOR_EMPTY_PALM_SUPPORT:{side}")
            self._palm_support[side] = np.mean(selected, axis=0) @ physical_rotation.T + physical_offset
        self._hand_indices = {side: self.robot.body_names.index(f"{side}_rubber_hand") for side in ("left", "right")}
        self._foot_indices = {side: self.robot.body_names.index(f"{side}_ankle_roll_link") for side in ("left", "right")}
        print('VERIFIED_EXECUTOR_STAGE=PALM_READY', flush=True)
        self._policy = self.ObservationPolicy()
        if (self._policy.input_name, self._policy.output_name) != ("actor_obs", "action"):
            raise RuntimeError("VERIFIED_EXECUTOR_OFFICIAL_ONNX_IO_CONTRACT_FAILED")
        self._constructed = True
        print('VERIFIED_EXECUTOR_STAGE=CONSTRUCT_DONE', flush=True)

    def reset(self, reset: PushReset) -> dict:
        if not self._constructed:
            self.construct()
        upper = np.asarray(reset.upper_q_14d, dtype=np.float32)
        if upper.shape != (14,) or not np.isfinite(upper).all():
            raise RuntimeError("VERIFIED_EXECUTOR_UPPER_RESET_INVALID")
        if (reset.rear_face_x_m is None) == (reset.standoff_m is None):
            raise RuntimeError("VERIFIED_EXECUTOR_RESET_REQUIRES_EXACTLY_ONE_REAR_OR_STANDOFF")
        if self._reset_count:
            # Later episodes use the same scene and same methods.  The first
            # episode is special only because it must exactly preserve the
            # historical runner's just-created scene sequence below.
            self.sim.reset()
            for item in (self.robot, self.box, self.left_hand, self.right_hand, self.box_nonhand, self.left_foot, self.right_foot, self.main_camera, self.side_camera):
                if item is not None:
                    item.reset()
        self._upper_ref = upper.copy()
        self._history = self.ObservationHistory.zeros()
        self._previous_action = np.zeros(29, dtype=np.float32)
        self._control_steps = 0
        self._sim_steps = 0
        seed = self.DEFAULT_JOINT_POS.copy()
        seed[15:] = upper
        seed_isaac = self.torch.as_tensor(
            seed[self.OFFICIAL_TO_ISAACLAB], device=self.sim.device, dtype=self.robot.data.joint_pos.dtype
        ).unsqueeze(0)
        # The verified D4 seed sequence is intentionally kept verbatim.
        self.robot.write_joint_state_to_sim(seed_isaac, self.torch.zeros_like(seed_isaac))
        self.robot.set_joint_position_target(seed_isaac)
        self.robot.write_data_to_sim()
        self.sim.step(render=False)
        self.robot.update(self.sim.get_physics_dt())
        if reset.standoff_m is None:
            rear_x = float(reset.rear_face_x_m)
        else:
            # At reset yaw is identity.  Reading the actual root state after
            # seed step one keeps the documented d sign exact.
            rear_x = float(self.robot.data.root_pos_w[0, 0].item()) + float(reset.standoff_m)
        box_pose = self.torch.tensor(
            [[float(rear_x + BOX_HALF_X_M), float(reset.box_y_m), float(reset.box_z_m), 1.0, 0.0, 0.0, 0.0]],
            device=self.sim.device, dtype=self.torch.float32,
        )
        self.box.write_root_pose_to_sim(box_pose)
        self.box.write_root_velocity_to_sim(self.torch.zeros((1, 6), device=self.sim.device, dtype=self.torch.float32))
        self.box.write_data_to_sim()
        self.sim.step(render=False)
        self._update_all()
        self._reset_count += 1
        return self.state()

    def _update_all(self) -> None:
        dt = self.sim.get_physics_dt()
        for item in (self.robot, self.box, self.left_hand, self.right_hand, self.box_nonhand, self.left_foot, self.right_foot, self.main_camera, self.side_camera):
            if item is not None:
                item.update(dt)

    def _palm_state(self, box_state: np.ndarray, rotation_box: np.ndarray) -> dict:
        body_pos = self.robot.data.body_pos_w[0].detach().cpu().numpy().astype(np.float64)
        body_quat = self.robot.data.body_quat_w[0].detach().cpu().numpy().astype(np.float64)
        output = {}
        for side in ("left", "right"):
            index = self._hand_indices[side]
            rotation_hand = rotation_wxyz(body_quat[index])
            vertices_w = self._palm_vertices[side] @ rotation_hand.T + body_pos[index]
            vertices_b = (vertices_w - box_state[:3]) @ rotation_box
            support_w = self._palm_support[side] @ rotation_hand.T + body_pos[index]
            support_b = (support_w - box_state[:3]) @ rotation_box
            patch_rotation = rotation_hand @ np.asarray(self.physical_frame[side]["rotation"], dtype=np.float64)
            output[side] = {
                "normal_gap_m": float(-BOX_HALF_X_M - np.max(vertices_b[:, 0])),
                "support_y_B_m": float(support_b[1]), "support_z_B_m": float(support_b[2]),
                "full_palm_y_min_B_m": float(np.min(vertices_b[:, 1])),
                "full_palm_y_max_B_m": float(np.max(vertices_b[:, 1])),
                "full_palm_z_min_B_m": float(np.min(vertices_b[:, 2])),
                "full_palm_z_max_B_m": float(np.max(vertices_b[:, 2])),
                "normal_world": patch_rotation[:, 0], "distal_world": patch_rotation[:, 2],
            }
        return output

    def _policy_target(
        self,
        command: tuple[float, float, float],
        upper_target: np.ndarray,
        *,
        base_height_command: float = 0.75,
        waist_dofs_command: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0),
        stand_command: float = 1.0,
    ) -> tuple[np.ndarray, dict]:
        """Evaluate the official ONNX through its native command interface.

        The defaults exactly preserve the verified S1K route.  Callers may
        vary only command fields that already exist in FALCON's 115-D frame;
        this never writes a leg/waist target outside the frozen policy action.
        """
        vx, vy, wz = map(float, command)
        height = float(base_height_command)
        waist = np.asarray(waist_dofs_command, dtype=np.float32)
        stand = float(stand_command)
        if not np.isfinite([vx, vy, wz, height, stand]).all() or waist.shape != (3,) or not np.isfinite(waist).all():
            raise RuntimeError("VERIFIED_EXECUTOR_COMMAND_INVALID")
        q = self.robot.data.joint_pos[0].detach().cpu().numpy()[self.ISAACLAB_TO_OFFICIAL].astype(np.float32)
        dq = self.robot.data.joint_vel[0].detach().cpu().numpy()[self.ISAACLAB_TO_OFFICIAL].astype(np.float32)
        fields = {
            "actions": self._previous_action,
            "base_ang_vel": self.robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float32),
            "command_ang_vel": np.asarray([wz], dtype=np.float32),
            "command_base_height": np.asarray([height], dtype=np.float32),
            "command_lin_vel": np.asarray([vx, vy], dtype=np.float32),
            "command_stand": np.asarray([stand], dtype=np.float32),
            "command_waist_dofs": waist,
            "dof_pos": q - self.DEFAULT_JOINT_POS,
            "dof_vel": dq,
            "projected_gravity": self.robot.data.projected_gravity_b[0].detach().cpu().numpy().astype(np.float32),
            "ref_upper_dof_pos": np.asarray(upper_target, dtype=np.float32),
        }
        observation = self._history.push(self.build_frame(fields))
        action = self._policy(observation)[0]
        action[15:] = 0.0  # lower is frozen; S1K upper is supplied only by the template/IK.
        self._previous_action = action
        target = np.clip(self.DEFAULT_JOINT_POS + self.ACTION_SCALE * action, self.JOINT_POS_LOWER, self.JOINT_POS_UPPER)
        target[15:] = np.clip(upper_target, self.JOINT_POS_LOWER[15:], self.JOINT_POS_UPPER[15:])
        route = {
            "command": [vx, vy, wz],
            "command_stand": stand,
            "command_base_height": height,
            "command_waist_dofs": waist.astype(np.float64).copy(),
            "onnx_observation_command": [
                float(observation[0, self._last_frame + self._obs_offset["command_lin_vel"][0]]),
                float(observation[0, self._last_frame + self._obs_offset["command_lin_vel"][0] + 1]),
                float(observation[0, self._last_frame + self._obs_offset["command_ang_vel"][0]]),
            ],
            "onnx_observation_base_height": float(observation[0, self._last_frame + self._obs_offset["command_base_height"][0]]),
            "onnx_observation_waist_dofs": observation[0, self._last_frame + self._obs_offset["command_waist_dofs"][0]:self._last_frame + self._obs_offset["command_waist_dofs"][1]].astype(np.float64).copy(),
            "lower_action_15": action[:15].astype(np.float64).copy(),
        }
        return target[self.OFFICIAL_TO_ISAACLAB], route

    def step(
        self,
        command: tuple[float, float, float],
        upper_target: np.ndarray,
        *,
        base_height_command: float = 0.75,
        waist_dofs_command: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 0.0),
        stand_command: float = 1.0,
    ) -> dict:
        """Execute one official 50-Hz control action plus four PhysX substeps."""
        if not self._constructed:
            raise RuntimeError("VERIFIED_EXECUTOR_NOT_CONSTRUCTED")
        upper = np.asarray(upper_target, dtype=np.float32)
        if upper.shape != (14,) or not np.isfinite(upper).all():
            raise RuntimeError("VERIFIED_EXECUTOR_UPPER_TARGET_INVALID")
        target, route = self._policy_target(
            command,
            upper,
            base_height_command=base_height_command,
            waist_dofs_command=waist_dofs_command,
            stand_command=stand_command,
        )
        for _ in range(CONTROL_DECIMATION):
            self.robot.set_joint_position_target(self.torch.tensor(target, device=self.sim.device).unsqueeze(0))
            self.robot.write_data_to_sim()
            self.sim.step(render=self.render)
            self._update_all()
            self._sim_steps += 1
        self._upper_ref = upper.copy()
        self._control_steps += 1
        state = self.state()
        state["route"] = route
        state["upper_target_14"] = upper.copy()
        return state

    def state(self) -> dict:
        root_pos = self.robot.data.root_pos_w[0].detach().cpu().numpy().astype(np.float64)
        root_quat = self.robot.data.root_quat_w[0].detach().cpu().numpy().astype(np.float64)
        root_lin = self.robot.data.root_lin_vel_b[0].detach().cpu().numpy().astype(np.float64)
        root_ang = self.robot.data.root_ang_vel_b[0].detach().cpu().numpy().astype(np.float64)
        q = self.robot.data.joint_pos[0].detach().cpu().numpy()[self.ISAACLAB_TO_OFFICIAL].astype(np.float64)
        dq = self.robot.data.joint_vel[0].detach().cpu().numpy()[self.ISAACLAB_TO_OFFICIAL].astype(np.float64)
        body_pos = self.robot.data.body_pos_w[0].detach().cpu().numpy().astype(np.float64)
        body_quat = self.robot.data.body_quat_w[0].detach().cpu().numpy().astype(np.float64)
        body_lin_vel = self.robot.data.body_lin_vel_w[0].detach().cpu().numpy().astype(np.float64)
        box_state = self.box.data.root_state_w[0].detach().cpu().numpy().astype(np.float64)
        rotation_box = rotation_wxyz(box_state[3:7])
        base_box = rotation_box.T @ (root_pos - box_state[:3])
        box_twist = rotation_box.T @ box_state[7:10]
        box_wz = float((rotation_box.T @ box_state[10:13])[2])
        palms = self._palm_state(box_state, rotation_box)
        nonhand = self.box_nonhand.data.force_matrix_w
        illegal_force, illegal_link = 0.0, ""
        if nonhand is not None:
            matrix = nonhand
            if matrix.ndim == 4 and matrix.shape[1] == 1:
                matrix = matrix[:, 0]
            matrix_np = matrix[0].detach().cpu().numpy().astype(np.float64)
            norms = np.linalg.norm(matrix_np, axis=-1)
            index = int(np.argmax(norms))
            illegal_force, illegal_link = float(norms[index]), NON_HAND_LINKS[index]
        roll, pitch, yaw = rpy_wxyz(root_quat)
        left_force = float(self.torch.linalg.vector_norm(self.left_hand.data.net_forces_w[0]).item())
        right_force = float(self.torch.linalg.vector_norm(self.right_hand.data.net_forces_w[0]).item())
        left_foot_force = float(self.torch.linalg.vector_norm(self.left_foot.data.net_forces_w[0]).item())
        right_foot_force = float(self.torch.linalg.vector_norm(self.right_foot.data.net_forces_w[0]).item())
        return {
            "time_s": self._sim_steps * DT_S,
            "control_step": self._control_steps,
            "root_pos_w": root_pos, "root_quat_wxyz": root_quat,
            "root_height": float(root_pos[2]), "roll": roll, "pitch": pitch, "yaw": yaw,
            "base_vx_b": float(root_lin[0]), "base_vy_b": float(root_lin[1]), "base_wz_b": float(root_ang[2]),
            "joint_pos_official_29": q, "joint_vel_official_29": dq,
            "body_pos_w": body_pos, "body_quat_wxyz": body_quat,
            "body_lin_vel_w": body_lin_vel,
            "foot_body_indices": dict(self._foot_indices),
            "left_foot_contact_force": left_foot_force, "right_foot_contact_force": right_foot_force,
            "box_state_w": box_state, "box_x": float(box_state[0]),
            "box_vx_B": float(box_twist[0]), "box_vy_B": float(box_twist[1]), "box_wz_B": box_wz,
            "standoff_m": float(-BOX_HALF_X_M - base_box[0]),
            "palms": palms,
            "left_box_contact_force": left_force, "right_box_contact_force": right_force,
            "left_allowed_contact": bool(left_force > HAND_CONTACT_EPS_N),
            "right_allowed_contact": bool(right_force > HAND_CONTACT_EPS_N),
            "illegal_box_contact_force": illegal_force, "illegal_box_link": illegal_link,
            "illegal_contact": bool(illegal_force > ILLEGAL_CONTACT_EPS_N),
            "fall": bool(root_pos[2] < 0.55 or abs(roll) > 0.6 or abs(pitch) > 0.6),
            "main_rgb": None if not self.render else self.main_camera.data.output["rgb"][0].detach().cpu().numpy(),
            "side_rgb": None if not self.render or self.side_camera is None else self.side_camera.data.output["rgb"][0].detach().cpu().numpy(),
        }

    def close(self) -> None:
        if self._closed:
            return
        for item in (getattr(self, "left_foot", None), getattr(self, "right_foot", None), getattr(self, "robot", None), getattr(self, "main_camera", None), getattr(self, "side_camera", None), getattr(self, "box_nonhand", None), getattr(self, "left_hand", None), getattr(self, "right_hand", None), getattr(self, "box", None)):
            if item is not None:
                item._clear_callbacks()
                item._invalidate_initialize_callback(None)
        if getattr(self, "sim", None) is not None:
            if self.sim._app_control_on_stop_handle is not None:
                self.sim._app_control_on_stop_handle.unsubscribe()
                self.sim._app_control_on_stop_handle = None
            self.sim.stop()
            self.sim.clear_all_callbacks()
            self.sim.clear_instance()
        self._closed = True
