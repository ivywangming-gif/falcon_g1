#!/usr/bin/env python3
"""S1H: D_LEGAL anchor + frozen official lower + standoff governor + 54-D upper residual."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
RECOVERED_ROOT = RUNS / "stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts"
LOWER_RECOVERED = RECOVERED_ROOT / "lower_actor_recovered.pt"
UPPER_RECOVERED = RECOVERED_ROOT / "upper_actor_recovered.pt"
D_LEGAL = RUNS / "s1g_legal_hand_only_candidates_20260813_1530/S1G_dx_0p15m.json"
GOVERNOR_CONTRACT = RUNS / "s1h_relative_stance_20260813_1345/s1h_governor_contract.json"
EXACT_RESET_STATE = RUNS / "s1h_relative_stance_20260813_1345/s1h_exact_dlegal_pre_policy_reset.json"
CONTROL_DT = 0.02
BOX_REAR_X = 0.37569968651836083
ROOT_Z = 0.8
ILLEGAL_TERMINATION_FORCE_N = 5.0
CONTACT_THRESHOLD_N = 0.25


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("contract", "parity", "train5", "eval"))
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--updates", type=int, default=5)
    parser.add_argument("--rollout-steps", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--minibatches", type=int, default=8)
    parser.add_argument("--actor-lr", type=float, default=1.0e-5)
    parser.add_argument("--critic-lr", type=float, default=3.0e-4)
    parser.add_argument("--checkpoint", type=Path)
    return parser.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]

# The historical S1 scene owns the sole Isaac Sim app.  S1H uses its same G1,
# real 5 kg cuboid, collision sensors, gravity, and contact matrix only.
_argv = list(sys.argv)
sys.argv = [str(REPO / "scripts/push_falcon_s1_worker.py"), "--mode", "smoke", "--run-root", str(ARGS.run_root / "_scene_bootstrap"), "--num-envs", str(ARGS.num_envs), "--seed", str(ARGS.seed)]
try:
    import push_falcon_s1_worker as s1
finally:
    sys.argv = _argv

import numpy as np
import torch

from falcon_g1.cp1_7_training import build_actor_frame_torch
from falcon_g1.cp1_policy import DEFAULT_JOINT_POS, ISAACLAB_TO_OFFICIAL
from falcon_g1.cp1_runtime_constants import JOINT_EFFORT_LIMIT, JOINT_POS_LOWER, JOINT_POS_UPPER
from falcon_g1.s1h_upper_ppo import S1H_UPPER_OBS_DIM, S1HUpperPPO, make_s1h_ppo_config
from falcon_g1.s1r_dual_ppo import CRITIC_OBS_DIM, LOWER_OBS_DIM, UPPER_ACTION_DIM
from falcon_g1.s1u_upper_ppo import S1UTaskAdapter, UPPER_KEY


def clean(value):
    if isinstance(value, torch.Tensor): return clean(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, (np.floating, float)): return float(value)
    if isinstance(value, (np.integer, int, bool)) or value is None or isinstance(value, str): return value
    return str(value)


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_json(path: Path):
    return json.loads(path.read_text())


def smoothstep(value: torch.Tensor) -> torch.Tensor:
    value = value.clamp(0.0, 1.0)
    return value.square() * (3.0 - 2.0 * value)


@s1.configclass
class S1HEnvCfg(s1.S1EnvCfg):
    episode_length_s = 10.0
    observation_space = LOWER_OBS_DIM
    state_space = CRITIC_OBS_DIM
    # Exact D_LEGAL uses SimulationCfg and GroundPlaneCfg defaults.  The
    # historical S1 training scene overrides the global material to multiply
    # friction and creates an importer plane; that changed the first two
    # seeded physical steps before any policy action was evaluated.
    sim = s1.SimulationCfg(dt=s1.PHYSICS_DT, render_interval=s1.DECIMATION, device="cuda:0")


class S1HPushEnv(s1.S1Env):
    """Physical S1H executor; reward is exclusively upper-residual PPO reward."""

    # Bounds are radians because the residual is applied directly to the
    # D_LEGAL joint target.  Wrists are deliberately tighter than shoulders
    # and elbows, as frozen by Phase 7.
    UPPER_ABSOLUTE_RESIDUAL_LIMIT = (0.060, 0.050, 0.040, 0.055, 0.020, 0.018, 0.018, 0.060, 0.050, 0.040, 0.055, 0.020, 0.018, 0.018)
    UPPER_DELTA_RESIDUAL_LIMIT = (0.008, 0.007, 0.006, 0.007, 0.003, 0.0025, 0.0025, 0.008, 0.007, 0.006, 0.007, 0.003, 0.0025, 0.0025)
    REWARD_SCALES = {"box_vx_tracking": 3.0, "box_vy_tracking": 0.25, "box_wz_tracking": 0.25, "surface_proximity": 0.30, "bilateral_symmetry": -0.08, "anchor_magnitude": -0.35, "residual_rate": -0.20}

    def _setup_scene(self):
        # Reconstruct the validated standalone D4 scene topology.  This is
        # deliberately a runner-only parity fix: G1 USD, actuator gains, box,
        # contact sensors, policy contracts and all task constants are still
        # inherited unchanged from S1EnvCfg.
        # Register the ground before any dynamic actors.  This is the exact
        # construction order used by cp1_proven_runner_canary's D4 replay.
        ground = s1.sim_utils.GroundPlaneCfg()
        ground.func("/World/defaultGroundPlane", ground)
        self.robot = s1.Articulation(self.cfg.robot)
        self.box = s1.RigidObject(self.cfg.box)
        self.box_robot_contact = s1.ContactSensor(self.cfg.box_robot_contact)
        self.all_contacts = s1.ContactSensor(self.cfg.all_robot_contact)
        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["box"] = self.box
        self.scene.sensors["box_robot_contact"] = self.box_robot_contact
        self.scene.sensors["all_contacts"] = self.all_contacts
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.scene.clone_environments(copy_from_source=False)
        s1.sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75)).func(
            "/World/Light", s1.sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        )

    def reset(self, seed=None, options=None):
        """Reset without DirectRLEnv's post-reset `sim.forward()`.

        `_reset_idx` already performs the two exact D_LEGAL physical seed
        steps.  A subsequent forward pass is absent from the validated runner
        and changes joint velocities before the first official observation.
        """
        del options
        if seed is not None:
            self.seed(seed)
        env_ids = torch.arange(self.num_envs, dtype=torch.int64, device=self.device)
        self._reset_idx(env_ids)
        return self._get_observations(), self.extras

    def __init__(self, cfg):
        self.contract = load_json(GOVERNOR_CONTRACT)
        self.d_legal = load_json(D_LEGAL)
        self.exact_reset_payload = load_json(EXACT_RESET_STATE)
        if self.exact_reset_payload.get("schema") != "S1H_EXACT_DLEGAL_PRE_POLICY_RESET_V1":
            raise RuntimeError("S1H_EXACT_RESET_SCHEMA_INVALID")
        self.exact_reset_state = self.exact_reset_payload["state"]
        self.anchor_q = torch.tensor(self.d_legal["q_14d"], dtype=torch.float32)
        super().__init__(cfg)
        self.default = torch.tensor(DEFAULT_JOINT_POS, device=self.device)
        self.to_official = torch.tensor(ISAACLAB_TO_OFFICIAL, device=self.device, dtype=torch.long)
        self.q_lower = torch.tensor(JOINT_POS_LOWER, device=self.device)
        self.q_upper = torch.tensor(JOINT_POS_UPPER, device=self.device)
        self.effort = torch.tensor(JOINT_EFFORT_LIMIT, device=self.device)
        self.anchor_q = self.anchor_q.to(self.device)
        self.upper_residual_absolute_limit = torch.tensor(self.UPPER_ABSOLUTE_RESIDUAL_LIMIT, device=self.device)
        self.upper_residual_delta_limit = torch.tensor(self.UPPER_DELTA_RESIDUAL_LIMIT, device=self.device)
        self.upper_residual = torch.zeros(self.num_envs, 14, device=self.device)
        self.previous_residual = torch.zeros_like(self.upper_residual)
        self.lower_history = torch.zeros(self.num_envs, 5, 115, device=self.device)
        self.command_vx = torch.full((self.num_envs,), float(self.contract["nominal_lower_vx_mps"]), device=self.device)
        self.last_governor_target = self.command_vx.clone()
        self.left_hand = self.robot.body_names.index("left_rubber_hand"); self.right_hand = self.robot.body_names.index("right_rubber_hand")
        diagnosis = load_json(Path(self.contract["source_diagnosis"]))
        reference_yz = diagnosis["legal_4s_reference"]["palm_support_reference_box_yz_m"]
        self.reference_yz = torch.tensor([reference_yz["left"], reference_yz["right"]], device=self.device)
        # The near-surface bands are measured from the D_LEGAL_4S physical
        # collision-mesh trace (2--98 percentile), not tuned after S1H began.
        self.surface_near_band = torch.tensor([[-0.1624125267, -0.0232597658], [-0.0828484374, 0.09722258497]], device=self.device)
        import cp2c_rigid_box_precontact_geometry_sanity as cp2c
        frame_payload, physical_frame, frame_provenance = cp2c.physical_frame_payload()
        palms = cp2c.load_calibrated_palms(frame_payload)
        support = {}
        for side in ("left", "right"):
            vertices = np.asarray(cp2c.surface_vertices(palms[side]), dtype=np.float32)
            rotation = np.asarray(physical_frame[side]["rotation"], dtype=np.float32)
            offset = np.asarray(physical_frame[side]["offset"], dtype=np.float32)
            vertices_physical = (vertices - offset[None, :]) @ rotation
            front = float(vertices_physical[:, 0].max())
            selected = vertices_physical[np.abs(vertices_physical[:, 0] - front) <= 5.0e-4]
            if not len(selected):
                raise RuntimeError(f"S1H_CALIBRATED_PALM_SURFACE_EMPTY:{side}")
            support[side] = selected.mean(axis=0) @ rotation.T + offset
            setattr(self, f"{side}_palm_vertices_link", torch.tensor(vertices, device=self.device))
            setattr(self, f"{side}_palm_support_link", torch.tensor(support[side], device=self.device))
        self.palm_frame_provenance = {
            "source": frame_provenance,
            "semantics": "calibrated physical rubber-hand collision surface; never wrist origin",
            "support_link_local_m": {side: support[side].tolist() for side in support},
        }
        self.last_lower_action = torch.zeros(self.num_envs, 15, device=self.device)
        self.latest_upper_reward = torch.zeros(self.num_envs, device=self.device)
        self.latest_s1u_obs = {}; self.terminal_critic_obs = torch.zeros(self.num_envs, CRITIC_OBS_DIM, device=self.device); self.pre_reset_telemetry = {}

    def _official_frame(self):
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        return build_actor_frame_torch({
            "actions": torch.cat((self.last_lower_action, torch.zeros(self.num_envs, 14, device=self.device)), dim=-1),
            "base_ang_vel": self.robot.data.root_ang_vel_b,
            "command_ang_vel": torch.zeros(self.num_envs, 1, device=self.device),
            "command_base_height": torch.full((self.num_envs, 1), .75, device=self.device),
            "command_lin_vel": torch.stack((self.command_vx, torch.zeros_like(self.command_vx)), dim=-1),
            "command_stand": torch.ones(self.num_envs, 1, device=self.device),
            "command_waist_dofs": torch.zeros(self.num_envs, 3, device=self.device),
            "dof_pos": q - self.default, "dof_vel": dq,
            "projected_gravity": self.robot.data.projected_gravity_b,
            "ref_upper_dof_pos": self.anchor_q.unsqueeze(0).expand(self.num_envs, -1),
        })

    def _standoff(self):
        box_pos, box_quat = self._box_pose()
        base = s1.quat_rotate_inverse(box_quat, self.robot.data.root_pos_w - box_pos)
        return -.70 - base[:, 0]

    def _palm_surface_state(self):
        # Both normal gaps and tangential coordinates are physical calibrated
        # collision-mesh quantities, transformed by real hand-body poses.
        box_pos, box_quat = self._box_pose()
        body_pos = self.robot.data.body_pos_w
        body_quat = self.robot.data.body_quat_w
        gap_parts, yz_parts = [], []
        for side, body_index in (("left", self.left_hand), ("right", self.right_hand)):
            vertices = getattr(self, f"{side}_palm_vertices_link")
            count = vertices.shape[0]
            hand_quat = body_quat[:, body_index]
            vertices_w = s1.quat_rotate(
                hand_quat[:, None, :].expand(-1, count, -1).reshape(-1, 4),
                vertices.unsqueeze(0).expand(self.num_envs, -1, -1).reshape(-1, 3),
            ).reshape(self.num_envs, count, 3) + body_pos[:, body_index, None, :]
            vertices_b = s1.quat_rotate_inverse(
                box_quat[:, None, :].expand(-1, count, -1).reshape(-1, 4),
                (vertices_w - box_pos[:, None, :]).reshape(-1, 3),
            ).reshape(self.num_envs, count, 3)
            support_w = body_pos[:, body_index] + s1.quat_rotate(hand_quat, getattr(self, f"{side}_palm_support_link").expand(self.num_envs, -1))
            support_b = s1.quat_rotate_inverse(box_quat, support_w - box_pos)
            gap_parts.append(-.70 - vertices_b[..., 0].amax(dim=-1))
            yz_parts.append(support_b[:, 1:3])
        return torch.stack(gap_parts, dim=-1), torch.stack(yz_parts, dim=1)

    def _upper_observation(self):
        twist = self._box_twist_B()
        gaps, yz = self._palm_surface_state()
        desired = torch.tensor([.3, 0., 0.], device=self.device).expand(self.num_envs, -1)
        q = self.robot.data.joint_pos[:, self.to_official][:, 15:]
        dq = self.robot.data.joint_vel[:, self.to_official][:, 15:]
        result = torch.cat((desired, twist, gaps[:, :1], yz[:, 0], gaps[:, 1:2], yz[:, 1], q, dq, self.previous_residual), dim=-1)
        if result.shape[-1] != S1H_UPPER_OBS_DIM: raise RuntimeError(f"S1H_OBS_SHAPE_INVALID:{tuple(result.shape)}")
        return result

    def _critic_observation(self):
        force = self._contact_forces(); q = self.robot.data.joint_pos[:, self.to_official]; dq = self.robot.data.joint_vel[:, self.to_official]
        values = torch.cat((self._official_frame().reshape(self.num_envs, -1), self._upper_observation(), self.robot.data.root_lin_vel_w, self.robot.data.root_ang_vel_w, self.robot.data.root_pos_w[:, 2:3], force.reshape(self.num_envs, -1), q, dq), dim=-1)
        return torch.nn.functional.pad(values, (0, max(0, CRITIC_OBS_DIM-values.shape[-1])))[:, :CRITIC_OBS_DIM]

    def _get_observations(self):
        frame = self._official_frame(); history = torch.roll(self.lower_history, -1, dims=1); history[:, -1] = frame; self.lower_history.copy_(history)
        raw = {"lower": history.reshape(self.num_envs, -1), "upper": self._upper_observation(), "critic": self._critic_observation()}
        self.latest_s1u_obs = {k: v.detach().clone() for k, v in raw.items()}
        return {"policy": raw["lower"], "critic": raw["critic"]}

    def _pre_physics_step(self, actions):
        requested = actions[:, 15:].clamp(-self.upper_residual_delta_limit, self.upper_residual_delta_limit)
        t = self.episode_step.float() * CONTROL_DT
        activation = smoothstep(((t - 1.0) / .5).unsqueeze(-1))
        self.previous_residual = self.upper_residual.clone()
        self.upper_residual = (self.upper_residual + activation * requested).clamp(-self.upper_residual_absolute_limit, self.upper_residual_absolute_limit)
        self.last_lower_action = actions[:, :15].detach().clone()
        target = self.default.unsqueeze(0) + .25 * torch.cat((self.last_lower_action, torch.zeros_like(self.upper_residual)), dim=-1)
        target[:, 15:] = self.anchor_q + self.upper_residual
        self.processed_actions = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)[:, self.to_isaac]
        self.episode_step += 1

    def _apply_action(self): self.robot.set_joint_position_target(self.processed_actions)

    def _governor_update(self):
        s = self._standoff(); stop=float(self.contract["stop_standoff_m"]); activation=float(self.contract["activation_standoff_m"]); nominal=float(self.contract["nominal_lower_vx_mps"])
        target = nominal * smoothstep((s-stop)/(activation-stop))
        delta = float(self.contract["command_rate_limit_mps2"])*CONTROL_DT
        self.command_vx = torch.clamp(torch.minimum(torch.maximum(target, self.command_vx-delta), self.command_vx+delta), 0., nominal)
        self.last_governor_target = target

    def _get_rewards(self):
        self._governor_update()
        twist = self._box_twist_B(); gaps, yz = self._palm_surface_state(); q = self.robot.data.joint_pos[:, self.to_official][:, 15:]
        rate = self.upper_residual - self.previous_residual
        near = torch.exp(-((gaps - gaps.clamp(self.surface_near_band[:, 0], self.surface_near_band[:, 1])).square())/.02**2).mean(-1)
        yz_error = yz - self.reference_yz.unsqueeze(0)
        symmetry = (gaps[:, 0]-gaps[:, 1]).square() + (yz_error[:, 0]-yz_error[:, 1]).square().sum(-1)
        terms = {"box_vx_tracking": torch.exp(-((twist[:,0]-.3)/.10).square()), "box_vy_tracking": torch.exp(-(twist[:,1]/.08).square()), "box_wz_tracking": torch.exp(-(twist[:,2]/.12).square()), "surface_proximity": near, "bilateral_symmetry": symmetry, "anchor_magnitude": self.upper_residual.square().mean(-1), "residual_rate": rate.square().mean(-1)}
        reward = sum((scale*terms[name] for name,scale in self.REWARD_SCALES.items()), torch.zeros(self.num_envs,device=self.device))*CONTROL_DT
        force = self._contact_forces(); force_norm=torch.linalg.vector_norm(force,dim=-1); illegal_force=force_norm[:,self.illegal_ids].amax(-1)
        illegal=illegal_force>ILLEGAL_TERMINATION_FORCE_N; gravity=self.robot.data.projected_gravity_b; fall=(self.robot.data.root_pos_w[:,2]<.55)|(gravity[:,2]>-.75)
        self.latest_upper_reward=reward; self.terminal_critic_obs=self._critic_observation().detach().clone()
        self.pre_reset_telemetry={"time_s":self.episode_step.float()*CONTROL_DT,"standoff_m":self._standoff(),"governor_command_vx":self.command_vx,"governor_target_vx":self.last_governor_target,"lower_action_15":self.last_lower_action,"box_vx":twist[:,0],"box_vy":twist[:,1],"box_wz":twist[:,2],"base_vx":self.robot.data.root_lin_vel_b[:,0],"root_height":self.robot.data.root_pos_w[:,2],"left_palm_gap":gaps[:,0],"right_palm_gap":gaps[:,1],"left_palm_y":yz[:,0,0],"left_palm_z":yz[:,0,1],"right_palm_y":yz[:,1,0],"right_palm_z":yz[:,1,1],"upper_q":q,"upper_residual":self.upper_residual,"left_contact":(force_norm[:,self.box_left_contact_id]>CONTACT_THRESHOLD_N).float(),"right_contact":(force_norm[:,self.box_right_contact_id]>CONTACT_THRESHOLD_N).float(),"illegal":illegal.float(),"terminated":(fall|illegal).float(),"upper_reward":reward,**{"upper_term_"+k:v for k,v in terms.items()}}
        return torch.zeros_like(reward)

    def _get_dones(self):
        force=torch.linalg.vector_norm(self._contact_forces()[:,self.illegal_ids],dim=-1).amax(-1); gravity=self.robot.data.projected_gravity_b
        return (self.robot.data.root_pos_w[:,2]<.55)|(gravity[:,2]>-.75)|(force>ILLEGAL_TERMINATION_FORCE_N), self.episode_length_buf>=self.max_episode_length-1

    def _restore_exact_pre_policy_state(self, env_ids, dt):
        """Restore D4's observed state immediately before lower inference.

        The state is a recorded consequence of the frozen two-step D_LEGAL
        seed in the verified standalone runner.  It is not a changed posture,
        physics setting, or task initialization; it removes DirectRLEnv's
        otherwise-observable scene-wrapper cache discrepancy.
        """
        state = self.exact_reset_state
        count = len(env_ids)
        origin = self.scene.env_origins[env_ids]
        def values(name):
            return torch.tensor(state[name], device=self.device, dtype=torch.float32).expand(count, -1).clone()
        root_pose = torch.cat((values("root_pos_w") + origin, values("root_quat_wxyz")), dim=-1)
        root_velocity = torch.cat((values("root_lin_vel_w"), values("root_ang_vel_w")), dim=-1)
        q = values("joint_pos_official_29")[:, self.to_isaac]
        dq = values("joint_vel_official_29")[:, self.to_isaac]
        box_state = values("box_root_state_w")
        box_state[:, :3] += origin
        self.robot.write_root_pose_to_sim(root_pose, env_ids)
        self.robot.write_root_velocity_to_sim(root_velocity, env_ids)
        self.robot.write_joint_state_to_sim(q, dq, None, env_ids)
        self.robot.set_joint_position_target(q, env_ids=env_ids)
        self.box.write_root_pose_to_sim(box_state[:, :7], env_ids)
        self.box.write_root_velocity_to_sim(box_state[:, 7:], env_ids)
        self.robot.write_data_to_sim(); self.box.write_data_to_sim()
        self.robot.update(dt); self.box.update(dt)

    def _reset_idx(self, env_ids=None):
        # DirectRLEnv can invoke the virtual reset hook while the parent
        # constructor is still creating its buffers.  Preserve that inherited
        # bootstrap; the exact D_LEGAL reset is installed immediately after.
        if not hasattr(self, "upper_residual"):
            return super()._reset_idx(env_ids)
        if env_ids is None or len(env_ids)==self.num_envs: env_ids=self.robot._ALL_INDICES
        self.robot.reset(env_ids); self.box.reset(env_ids); super()._reset_idx(env_ids)
        root=self.robot.data.default_root_state[env_ids].clone(); root[:,:3]=self.scene.env_origins[env_ids]; root[:,2]=ROOT_Z; root[:,3:7]=torch.tensor([1.,0.,0.,0.],device=self.device)
        q=torch.tensor(DEFAULT_JOINT_POS,device=self.device).expand(len(env_ids),-1).clone(); q[:,15:]=self.anchor_q; q=q[:,self.to_isaac]
        self.robot.write_root_pose_to_sim(root[:,:7],env_ids); self.robot.write_root_velocity_to_sim(torch.zeros(len(env_ids),6,device=self.device),env_ids); self.robot.write_joint_state_to_sim(q,torch.zeros_like(q),None,env_ids)
        # Exact D_LEGAL reset semantics: seed the anchored robot, advance one
        # physics step while the box is far away, then place the dynamic box
        # on the recovered rear face and advance once more before the first
        # 50-Hz official lower inference.  This mirrors the validated runner.
        far_box=torch.zeros(len(env_ids),7,device=self.device); far_box[:,:3]=self.scene.env_origins[env_ids]+torch.tensor([4.,0.,.40],device=self.device); far_box[:,3]=1.
        self.box.write_root_pose_to_sim(far_box,env_ids); self.box.write_root_velocity_to_sim(torch.zeros(len(env_ids),6,device=self.device),env_ids)
        self.robot.set_joint_position_target(q)
        self.robot.write_data_to_sim(); self.box.write_data_to_sim()
        self.sim.step(render=False); dt=self.sim.get_physics_dt(); self.robot.update(dt); self.box.update(dt)
        box=torch.zeros(len(env_ids),7,device=self.device); box[:,:3]=self.scene.env_origins[env_ids]+torch.tensor([BOX_REAR_X+.70,0.,.40],device=self.device); box[:,3]=1.
        self.box.write_root_pose_to_sim(box,env_ids); self.box.write_root_velocity_to_sim(torch.zeros(len(env_ids),6,device=self.device),env_ids); self.box.write_data_to_sim()
        self.sim.step(render=False); self.robot.update(dt); self.box.update(dt)
        self._restore_exact_pre_policy_state(env_ids, dt)
        self.upper_residual[env_ids]=0; self.previous_residual[env_ids]=0; self.lower_history[env_ids]=0; self.command_vx[env_ids]=float(self.contract["nominal_lower_vx_mps"]); self.last_governor_target[env_ids]=self.command_vx[env_ids]; self.episode_step[env_ids]=0
        self.last_lower_action[env_ids]=0; self.robot.write_data_to_sim(); self.box.write_data_to_sim()


class S1HAdapter(S1UTaskAdapter):
    def _obs(self, raw):
        if "lower" not in raw: raw=self.physical_env.latest_s1u_obs
        self.current_lower_obs=raw["lower"].detach().clone()
        return {"actor_obs":raw["upper"],"critic_obs":raw["critic"]}


def make_env_algo():
    cfg=S1HEnvCfg(); cfg.scene.num_envs=ARGS.num_envs; cfg.seed=ARGS.seed
    # The exact D4 runner spawns the box far away before the reset sequence.
    # S1EnvCfg's historical task state starts it at x=1.0, which can populate
    # DirectRLEnv startup contact/cache state before S1H writes its own far
    # seed pose.  Match the D4 scene from construction onward.
    cfg.box.init_state.pos = (4.0, 0.0, 0.40)
    if ARGS.num_envs == 1:
        # The D4 reference has a single directly-instantiated scene, not a
        # PhysX-cloned environment.  Preserve that topology for the required
        # one-env deterministic parity gate.
        cfg.scene.replicate_physics = False
        cfg.scene.filter_collisions = False
    env=S1HPushEnv(cfg); env.reset(seed=ARGS.seed); s1.assert_scene_contract(env)
    adapter=S1HAdapter(env); algo=S1HUpperPPO(adapter,make_s1h_ppo_config(actor_lr=ARGS.actor_lr,critic_lr=ARGS.critic_lr,rollout_steps=ARGS.rollout_steps,epochs=ARGS.epochs,minibatches=ARGS.minibatches),ARGS.run_root/"tensorboard",LOWER_RECOVERED,UPPER_RECOVERED,env.device)
    return env,adapter,algo


def run_trace(env,adapter,algo,steps,label):
    obs=adapter.reset_all(); rows=[]; active=torch.ones(adapter.num_envs,dtype=torch.bool,device=env.device)
    with torch.no_grad():
        for step in range(steps):
            action=torch.zeros(adapter.num_envs,UPPER_ACTION_DIM,device=env.device) if label=="zero-residual" else algo.deterministic_upper_actions(obs)
            # Capture the frozen-lower input before the action is composed.
            # This audit field is telemetry only and is not consumed by either
            # the policy, the governor, or physics.
            lower_observation_before_action=adapter.current_lower_obs.detach().clone()
            obs,_rewards,dones,infos=adapter.step({"actions":action}); tele=infos["pre_reset_telemetry"]
            for i in torch.where(active)[0].cpu().tolist():
                row={"env_id":i,"step":step,"label":label}
                row["lower_actor_history_575"]=clean(lower_observation_before_action[i])
                for name,value in tele.items():
                    if isinstance(value,torch.Tensor) and value.shape[0]==adapter.num_envs: row[name]=clean(value[i])
                rows.append(row)
            active&=~dones
            if not bool(active.any()): break
    return rows


def contract(env,adapter,algo):
    gradient=algo.synthetic_gradient_contract_test(); payload={"S1H_CONTRACT":"PASS" if gradient["status"]=="PASS" else "FAIL","upper_observation_dim":S1H_UPPER_OBS_DIM,"upper_observation":["desired_box_twist_B(3)","actual_box_twist_B(3)","L/R physical palm gap,y,z(6)","upper_q(14)","upper_qdot(14)","previous_residual(14)"],"governor":load_json(GOVERNOR_CONTRACT),"gradient":gradient,"ppo":algo.contract_snapshot(),"reward":{"scales":S1HPushEnv.REWARD_SCALES,"terms":"R1 box twist; R2 surface proximity; R3 bilateral gap/y/z symmetry; R4 anchor and residual rate"}}
    write_json(ARGS.run_root/"s1h_contract.json",payload); return payload


def parity(env,adapter,algo):
    rows=run_trace(env,adapter,algo,ARGS.steps,"zero-residual")
    path=ARGS.run_root/"s1h_training_zero_update_timeseries.csv"
    with path.open("w",newline="") as f: writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    reference=list(csv.DictReader((RUNS/"s1h_governor_zero_learning_20260813_1405/S1H_governor_zero_learning_10s_telemetry.csv").open()))
    columns={"standoff_m":"standoff_m","base_vx":"base_vx_b","box_vx":"box_vx_B","left_palm_gap":"left_palm_normal_gap_m","right_palm_gap":"right_palm_normal_gap_m"}
    comparison={}
    for target,source in columns.items():
        aligned_reference=reference[3::4]  # 50-Hz pre-reset state after every four 5-ms physics steps.
        a=np.asarray([float(row[target]) for row in rows if row["env_id"]==0]); b=np.asarray([float(row[source]) for row in aligned_reference[:len(a)]])
        comparison[target]={"rmse":float(np.sqrt(np.mean((a-b)**2))),"max_abs":float(np.max(np.abs(a-b)))}
    a_q=np.asarray([row["upper_q"] for row in rows if row["env_id"]==0]); b_q=np.asarray([json.loads(row["joint_pos_official_29"])[15:] for row in aligned_reference[:len(a_q)]])
    comparison["upper_q"]={"rmse":float(np.sqrt(np.mean((a_q-b_q)**2))),"max_abs":float(np.max(np.abs(a_q-b_q)))}
    for target, source in (("left_contact", "left_box_contact_force"), ("right_contact", "right_box_contact_force")):
        a=np.asarray([float(row[target])>.5 for row in rows if row["env_id"]==0], dtype=np.float64); b=np.asarray([float(row[source])>CONTACT_THRESHOLD_N for row in aligned_reference[:len(a)]], dtype=np.float64)
        comparison[target]={"disagreement_ratio":float(np.mean(a!=b)),"max_abs":float(np.max(np.abs(a-b))),"rmse":float(np.sqrt(np.mean((a-b)**2)))}
    # Exact replay means the initial seed, target anchor, governor and lower
    # contract must match; numerical proximity is then checked in the trace.
    tolerance={"standoff_m":.003,"base_vx":.03,"box_vx":.01,"upper_q":.02,"left_palm_gap":.003,"right_palm_gap":.003,"left_contact":.05,"right_contact":.05}
    pass_flag=len(rows)>=ARGS.steps and len(aligned_reference)>=len(rows) and all(np.isfinite(item["rmse"]) and item["max_abs"]<=tolerance[name] for name,item in comparison.items())
    payload={"TRAINING_ZERO_UPDATE_PARITY":"PASS" if pass_flag else "FAIL","zero_residual":True,"exploration":False,"timeseries":str(path),"reference":"/root/autodl-tmp/robotics/runs/s1h_governor_zero_learning_20260813_1405/S1H_governor_zero_learning_10s_telemetry.csv","alignment":"runner physical steps 3,7,11,... align to S1H 50-Hz control steps","comparison":comparison,"tolerance":tolerance,"required_state_match":["exact D_LEGAL two-prestep box/root/q reset","fixed anchor","official frozen lower", "standoff governor","pre-reset telemetry"],"status":"PASS" if pass_flag else "FAIL"}
    write_json(ARGS.run_root/"s1h_zero_update_parity.json",payload); return payload


def train5(env,adapter,algo):
    before=algo.lower_integrity(); obs=adapter.reset_all(); history=[]
    for update in range(1,ARGS.updates+1):
        obs,loss=algo.train_one_iteration(obs); history.append({"update":update,**clean(loss),**algo.last_rollout_summary,"lower_integrity":algo.lower_integrity()})
    after=algo.lower_integrity(); checkpoint=ARGS.run_root/"checkpoints"/f"s1h_after_{ARGS.updates}.pt"; algo.save_checkpoint(checkpoint,{"updates":ARGS.updates,"history":history})
    payload={"S1H_TRAIN5":"PASS" if before["parameters_exactly_equal"] and after["parameters_exactly_equal"] and after["relative_parameter_l2_delta"]==0.0 else "FAIL","history":history,"lower_before":before,"lower_after":after,"checkpoint":str(checkpoint)}; write_json(ARGS.run_root/"s1h_train5.json",payload); return payload


def main():
    env,adapter,algo=make_env_algo()
    if ARGS.mode=="contract": result=contract(env,adapter,algo)
    elif ARGS.mode=="parity": result=parity(env,adapter,algo)
    elif ARGS.mode=="train5": result=train5(env,adapter,algo)
    else: raise RuntimeError("S1H_EVAL_NOT_IMPLEMENTED_UNTIL_TRAIN5_GATE")
    print(json.dumps(clean(result),indent=2,sort_keys=True))


if __name__=="__main__": main()
