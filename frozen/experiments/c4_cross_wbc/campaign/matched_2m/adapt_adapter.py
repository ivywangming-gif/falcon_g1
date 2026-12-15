"""Frozen U8500 ADAPT command, observer and upper-hold adapter for the matched plant."""
from pathlib import Path
import hashlib
import json
import sys

import mujoco as mj
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "vendor/adapt_20261117"
sys.path.insert(0, str(VENDOR))

from deployment.policy_manager import load_policy
from deployment.robot_interface import RobotState


ADAPT = ROOT / "results/force_adaptive_wbc_20261117/adapt"
EXPORT = ADAPT / "stage2b_u8000_to10000_max10n_failure_targets_v1/u08500/lower15_golden14_execution.onnx"
CANONICAL = ROOT / "results/adapt_recovery_20261117/campaign_design/prepared_model/adapt_g1_canonical_palm_v2.xml"
GOLDEN = ROOT / "frozen_c4/config/golden_q_upper.json"
UPPER = Path(__file__).with_name("ADAPT_UPPER_HOLD_CONFIG.json")
CHECKPOINT_SHA = "b4dc716fe3465b37f02e51081df5f50650553df409595c2b4e13c7092d01bf6b"
ONNX_SHA = "d8cc25f6b262472b62a35d90bc4001e19db673c3d9aa7d7f0d6f9715523493cc"
CONFIG_SHA = "876d022c4138dd42d1400af75639f782fc5b4a7a158fc8b544485180e00ad53f"
CANONICAL_SHA = "12c536253a1aea051de16524b4bf561a27f1259d247c40804a77761564a8d37f"
GOLDEN_SHA = "453a336b23be659a721bdfbadb3565bed0a6a833be904f6fd08f9e38e9d6197c"
UPPER_CONFIG_SHA = "56c2286b33f6dfd288874b93f9dd3171dcfcf4bbe09acba7842a4665f02068b0"


def _joint_dimensions(joint_type):
    if joint_type == mj.mjtJoint.mjJNT_FREE:
        return 7, 6
    if joint_type == mj.mjtJoint.mjJNT_BALL:
        return 4, 3
    if joint_type in (mj.mjtJoint.mjJNT_SLIDE, mj.mjtJoint.mjJNT_HINGE):
        return 1, 1
    raise ValueError(f"Unsupported MuJoCo joint type: {joint_type}")


def _observer_model_signature(model):
    bodies = []
    for body_id in range(1, model.nbody):
        bodies.append({
            "name": model.body(body_id).name,
            "mass": model.body_mass[body_id].tolist() if isinstance(model.body_mass[body_id], np.ndarray)
            else float(model.body_mass[body_id]),
            "ipos": model.body_ipos[body_id].tolist(),
            "iquat": model.body_iquat[body_id].tolist(),
            "inertia": model.body_inertia[body_id].tolist(),
            "gravcomp": float(model.body_gravcomp[body_id]),
        })
    joints = []
    for joint_id in range(model.njnt):
        qpos_count, dof_count = _joint_dimensions(model.jnt_type[joint_id])
        qpos_start = int(model.jnt_qposadr[joint_id])
        dof_start = int(model.jnt_dofadr[joint_id])
        joints.append({
            "name": model.joint(joint_id).name,
            "type": int(model.jnt_type[joint_id]),
            "stiffness": float(model.jnt_stiffness[joint_id]),
            "limited": bool(model.jnt_limited[joint_id]),
            "range": model.jnt_range[joint_id].tolist(),
            "solref": model.jnt_solref[joint_id].tolist(),
            "solimp": model.jnt_solimp[joint_id].tolist(),
            "springref": model.qpos_spring[qpos_start:qpos_start + qpos_count].tolist(),
            "damping": model.dof_damping[dof_start:dof_start + dof_count].tolist(),
            "armature": model.dof_armature[dof_start:dof_start + dof_count].tolist(),
            "frictionloss": model.dof_frictionloss[dof_start:dof_start + dof_count].tolist(),
        })
    signature = {"gravity": model.opt.gravity.tolist(), "bodies": bodies, "joints": joints}
    digest = hashlib.sha256(json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return digest


def check_sha(path, expected):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch at {path}")


class C4VelocityToADAPTAdapter:
    """The C4 final command already uses the ADAPT planar body-frame convention."""

    # Official Stage 2 envelope; C4's normal PUSH commands are strictly inside it.
    # A rejected command cannot silently clip or change a frozen C4 command.
    envelope = np.array([1.5, 1.0, 1.0])

    def __call__(self, command):
        command = np.asarray(command, dtype=np.float64)
        if command.shape != (3,) or not np.isfinite(command).all():
            raise ValueError("Expected finite C4 body-frame [vx, vy, wz]")
        if np.any(np.abs(command) > self.envelope):
            raise ValueError(f"C4 command lies outside the ADAPT Stage 2 envelope: {command}")
        return command.astype(np.float32)


class AdaptAdapter:
    """Execute the native 15D policy and the frozen repaired 14D law on the matched robot."""

    def __init__(self, plant, seed, *, observer_dynamics="native"):
        self.plant = plant
        self.model, self.data = plant.model, plant.data
        self.seed = int(seed)
        if observer_dynamics not in ("native", "plant_matched"):
            raise ValueError("observer_dynamics must be 'native' or 'plant_matched'")
        self.observer_dynamics = observer_dynamics
        self.velocity_adapter = C4VelocityToADAPTAdapter()
        meta = json.loads(EXPORT.with_suffix(".metadata.json").read_text())
        check_sha(meta["checkpoint"], CHECKPOINT_SHA)
        check_sha(EXPORT, ONNX_SHA)
        check_sha(EXPORT.with_suffix(".json"), CONFIG_SHA)
        check_sha(CANONICAL, CANONICAL_SHA)
        check_sha(GOLDEN, GOLDEN_SHA)
        check_sha(UPPER, UPPER_CONFIG_SHA)
        upper = json.loads(UPPER.read_text())
        check_sha(ROOT / upper["source_contract_path"], upper["source_contract_sha256"])
        self.policy = load_policy(EXPORT, name="adapt")
        self.cfg = cfg = self.policy.cfg
        self.nominal = mj.MjModel.from_xml_path(str(CANONICAL))
        self.observer_dynamics_match = (
            self._match_observer_dynamics_to_plant()
            if observer_dynamics == "plant_matched"
            else {"mode": "native", "applied": False}
        )
        self.observer = self.policy.attach_observer(self.nominal)
        self.measurement = mj.MjData(self.nominal)
        payload = json.loads(GOLDEN.read_text())
        self.golden = np.asarray(payload["angles_rad"])
        assert cfg.joint_names[15:] == payload["joint_names"] == upper["joint_names"]
        np.testing.assert_array_equal(upper["golden_rad"], self.golden)
        self.initial_q = np.asarray(cfg.default_position, dtype=np.float64)
        self.initial_q[15:] = self.golden
        self.timestep = cfg.timestep
        self.decimation = cfg.decimation
        assert np.isclose(self.model.opt.timestep, self.timestep) and self.decimation == 4
        assert cfg.observation_dim == 554 and cfg.residual_mode == "full"
        self.joint_ids = np.array([self.model.joint(name).id for name in cfg.joint_names])
        self.qpos_ids = self.model.jnt_qposadr[self.joint_ids]
        self.dof_ids = self.model.jnt_dofadr[self.joint_ids]
        self.root_joint = self.model.joint("floating_base_joint")
        self.root_qpos_id = self.root_joint.qposadr[0]
        self.root_dof_id = self.root_joint.dofadr[0]
        self.motor_ids = np.array([self._motor(joint) for joint in self.joint_ids])
        assert np.all(self.model.actuator_gaintype[self.motor_ids] == mj.mjtGain.mjGAIN_FIXED)
        assert np.all(self.model.actuator_biastype[self.motor_ids] == mj.mjtBias.mjBIAS_NONE)
        np.testing.assert_array_equal(self.model.actuator_gainprm[self.motor_ids, 0], 1.0)
        np.testing.assert_array_equal(self.model.actuator_gear[self.motor_ids, 0], 1.0)
        assert not np.any(self.model.actuator_forcelimited[self.motor_ids])
        self.unused_motors = np.setdiff1d(np.arange(self.model.nu), self.motor_ids)
        self.gravity_data = mj.MjData(self.model)
        self.bias_scratch = np.zeros(self.model.nv)
        self.native_site = self.nominal.site("imu_in_pelvis").id
        self.nominal_pelvis = self.nominal.body("pelvis").id
        self.kp = np.asarray(cfg.stiffness, dtype=np.float64)
        self.kd = np.asarray(cfg.damping, dtype=np.float64)
        np.testing.assert_array_equal(self.kp[15:], upper["native_kp"])
        np.testing.assert_array_equal(self.kd[15:], upper["native_kd"])
        self.kp[15:] = upper["kp"]
        self.kd[15:] = upper["kd"]
        self.nominal_ids = self.policy.actuators
        self.nominal.actuator_gainprm[self.nominal_ids, 0] = self.kp
        self.nominal.actuator_biasprm[self.nominal_ids, 1] = -self.kp
        self.nominal.actuator_biasprm[self.nominal_ids, 2] = -self.kd
        self.export_caps = np.asarray(cfg.effort_limits, dtype=np.float64)
        nominal_limits = self.nominal.actuator_forcerange[self.nominal_ids]
        nominal_joint = self.nominal.jnt_actfrcrange[1:]
        nominal_lower = np.maximum(nominal_limits[:, 0], nominal_joint[:, 0])
        nominal_upper = np.minimum(nominal_limits[:, 1], nominal_joint[:, 1])
        np.testing.assert_array_equal(np.stack((nominal_lower[15:], nominal_upper[15:]), axis=1),
                                      upper["torque_ranges_Nm"])
        self.caps = nominal_upper
        np.testing.assert_array_equal(-self.caps, nominal_lower)
        # The canonical XML's joint cap is 88 Nm on the two hip-roll motors
        # even though the native JSON lists a 139 Nm actuator effort limit.
        assert np.all(self.caps <= self.export_caps)
        assert np.all(self.model.jnt_actfrclimited[self.joint_ids])
        np.testing.assert_array_equal(self.model.jnt_actfrcrange[self.joint_ids, 0], -self.caps)
        np.testing.assert_array_equal(self.model.jnt_actfrcrange[self.joint_ids, 1], self.caps)
        ctrl_limited = self.model.actuator_ctrllimited[self.motor_ids].astype(bool)
        np.testing.assert_array_equal(self.model.actuator_ctrlrange[self.motor_ids[ctrl_limited], 0],
                                      -self.caps[ctrl_limited])
        np.testing.assert_array_equal(self.model.actuator_ctrlrange[self.motor_ids[ctrl_limited], 1],
                                      self.caps[ctrl_limited])
        assert not np.any(self.model.body_gravcomp)
        self.ff_cap = upper["feedforward_effort_fraction"] * self.caps[15:]
        self.state = None
        self._telemetry = {}

    def _match_observer_dynamics_to_plant(self):
        """Copy robot inertials and passive joint terms into the observer-only model."""
        body_pairs = []
        for observer_id in range(1, self.nominal.nbody):
            name = self.nominal.body(observer_id).name
            try:
                plant_id = self.model.body(name).id
            except KeyError as exc:
                raise ValueError(f"Plant is missing observer body {name}") from exc
            body_pairs.append((observer_id, plant_id, name))
            self.nominal.body_mass[observer_id] = self.model.body_mass[plant_id]
            self.nominal.body_ipos[observer_id] = self.model.body_ipos[plant_id]
            self.nominal.body_iquat[observer_id] = self.model.body_iquat[plant_id]
            self.nominal.body_inertia[observer_id] = self.model.body_inertia[plant_id]
            self.nominal.body_gravcomp[observer_id] = self.model.body_gravcomp[plant_id]

        plant_joint_ids = {
            self.model.joint(joint_id).name: joint_id for joint_id in range(self.model.njnt)
        }
        joint_pairs = []
        for observer_id in range(self.nominal.njnt):
            name = self.nominal.joint(observer_id).name
            if name not in plant_joint_ids:
                raise ValueError(f"Plant is missing observer joint {name}")
            plant_id = plant_joint_ids[name]
            if self.nominal.jnt_type[observer_id] != self.model.jnt_type[plant_id]:
                raise ValueError(f"Observer/plant joint type mismatch for {name}")
            qpos_count, dof_count = _joint_dimensions(self.nominal.jnt_type[observer_id])
            observer_qpos = int(self.nominal.jnt_qposadr[observer_id])
            plant_qpos = int(self.model.jnt_qposadr[plant_id])
            observer_dof = int(self.nominal.jnt_dofadr[observer_id])
            plant_dof = int(self.model.jnt_dofadr[plant_id])
            self.nominal.qpos_spring[observer_qpos:observer_qpos + qpos_count] = \
                self.model.qpos_spring[plant_qpos:plant_qpos + qpos_count]
            self.nominal.dof_damping[observer_dof:observer_dof + dof_count] = \
                self.model.dof_damping[plant_dof:plant_dof + dof_count]
            self.nominal.dof_armature[observer_dof:observer_dof + dof_count] = \
                self.model.dof_armature[plant_dof:plant_dof + dof_count]
            self.nominal.dof_frictionloss[observer_dof:observer_dof + dof_count] = \
                self.model.dof_frictionloss[plant_dof:plant_dof + dof_count]
            self.nominal.jnt_stiffness[observer_id] = self.model.jnt_stiffness[plant_id]
            self.nominal.jnt_solref[observer_id] = self.model.jnt_solref[plant_id]
            self.nominal.jnt_solimp[observer_id] = self.model.jnt_solimp[plant_id]
            self.nominal.jnt_range[observer_id] = self.model.jnt_range[plant_id]
            self.nominal.jnt_limited[observer_id] = self.model.jnt_limited[plant_id]
            joint_pairs.append((observer_id, plant_id, name))

        self.nominal.opt.gravity[:] = self.model.opt.gravity
        scratch = mj.MjData(self.nominal)
        mj.mj_setConst(self.nominal, scratch)

        body_mass_error = max(abs(float(self.nominal.body_mass[o] - self.model.body_mass[p]))
                              for o, p, _ in body_pairs)
        body_com_error = max(float(np.max(np.abs(self.nominal.body_ipos[o] - self.model.body_ipos[p])))
                             for o, p, _ in body_pairs)
        body_inertia_error = max(float(np.max(np.abs(self.nominal.body_inertia[o] - self.model.body_inertia[p])))
                                 for o, p, _ in body_pairs)
        dof_errors = {}
        for field in ("dof_damping", "dof_armature", "dof_frictionloss"):
            errors = []
            for observer_id, plant_id, _ in joint_pairs:
                _, dof_count = _joint_dimensions(self.nominal.jnt_type[observer_id])
                observer_dof = int(self.nominal.jnt_dofadr[observer_id])
                plant_dof = int(self.model.jnt_dofadr[plant_id])
                errors.extend(np.abs(getattr(self.nominal, field)[observer_dof:observer_dof + dof_count]
                                     - getattr(self.model, field)[plant_dof:plant_dof + dof_count]).tolist())
            dof_errors[field] = float(max(errors, default=0.0))
        body_iquat_error = max(float(np.max(np.abs(self.nominal.body_iquat[o] - self.model.body_iquat[p])))
                               for o, p, _ in body_pairs)
        body_gravcomp_error = max(abs(float(self.nominal.body_gravcomp[o] - self.model.body_gravcomp[p]))
                                  for o, p, _ in body_pairs)
        joint_errors = {
            "stiffness": max(abs(float(self.nominal.jnt_stiffness[o] - self.model.jnt_stiffness[p]))
                             for o, p, _ in joint_pairs),
            "range": max(float(np.max(np.abs(self.nominal.jnt_range[o] - self.model.jnt_range[p])))
                         for o, p, _ in joint_pairs),
            "solref": max(float(np.max(np.abs(self.nominal.jnt_solref[o] - self.model.jnt_solref[p])))
                          for o, p, _ in joint_pairs),
            "solimp": max(float(np.max(np.abs(self.nominal.jnt_solimp[o] - self.model.jnt_solimp[p])))
                          for o, p, _ in joint_pairs),
            "springref": 0.0,
        }
        joint_errors["springref"] = max(
            float(np.max(np.abs(
                self.nominal.qpos_spring[int(self.nominal.jnt_qposadr[o]):
                                         int(self.nominal.jnt_qposadr[o]) + _joint_dimensions(self.nominal.jnt_type[o])[0]]
                - self.model.qpos_spring[int(self.model.jnt_qposadr[p]):
                                         int(self.model.jnt_qposadr[p]) + _joint_dimensions(self.model.jnt_type[p])[0]]
            ))) for o, p, _ in joint_pairs
        )
        joint_limit_mismatch_count = sum(
            bool(self.nominal.jnt_limited[o]) != bool(self.model.jnt_limited[p]) for o, p, _ in joint_pairs
        )
        gravity_error = float(np.max(np.abs(self.nominal.opt.gravity - self.model.opt.gravity)))
        if max(body_mass_error, body_com_error, body_inertia_error, body_iquat_error,
               body_gravcomp_error, gravity_error, *dof_errors.values(), *joint_errors.values()) > 1e-12 \
                or joint_limit_mismatch_count:
            raise AssertionError("observer dynamics failed exact name-mapped parity")
        return {
            "mode": "plant_matched", "applied": True,
            "matched_body_count": len(body_pairs), "matched_joint_count": len(joint_pairs),
            "observer_contains_box_or_contact_geoms": False,
            "max_body_mass_abs_error_kg": body_mass_error,
            "max_body_com_abs_error_m": body_com_error,
            "max_body_diagonal_inertia_abs_error_kg_m2": body_inertia_error,
            "max_body_inertial_quat_abs_error": body_iquat_error,
            "max_body_gravcomp_abs_error": body_gravcomp_error,
            "max_gravity_abs_error_mps2": gravity_error,
            "max_dof_abs_error": dof_errors,
            "max_joint_abs_error": joint_errors,
            "joint_limit_mismatch_count": joint_limit_mismatch_count,
            "gravity_mps2": self.nominal.opt.gravity.tolist(),
            "dynamics_signature_sha256": _observer_model_signature(self.nominal),
            "actuation_contract": "Existing configured position-PD observer actuators, effort caps, and bounded Golden gravity feedforward are applied after this inertial/passive match.",
        }

    def _motor(self, joint):
        ids = np.flatnonzero(self.model.actuator_trnid[:, 0] == joint)
        if len(ids) != 1:
            raise ValueError(f"Expected one torque motor for joint {self.model.joint(joint).name}")
        return ids[0]

    def state_from_plant(self):
        reference = self.measurement
        start_q, start_v = self.root_qpos_id, self.root_dof_id
        reference.qpos[:7] = self.data.qpos[start_q:start_q + 7]
        reference.qvel[:6] = self.data.qvel[start_v:start_v + 6]
        reference.qpos[7:] = self.data.qpos[self.qpos_ids]
        reference.qvel[6:] = self.data.qvel[self.dof_ids]
        # Evaluate the exact velocity at the official offset in its local frame.
        # The historical FALCON scene only has a torso-mounted IMU.
        mj.mj_kinematics(self.nominal, reference)
        mj.mj_comPos(self.nominal, reference)
        mj.mj_comVel(self.nominal, reference)
        site_vel = np.empty(6)
        mj.mj_objectVelocity(self.nominal, reference, mj.mjtObj.mjOBJ_SITE, self.native_site, site_vel, 1)
        return RobotState(reference.qpos.copy(), reference.qvel.copy(), site_vel[3:].copy(),
                          site_vel[:3].copy(), reference.xmat[self.nominal_pelvis].reshape(3, 3).copy())

    def reset(self):
        self.state = self.state_from_plant()
        self.policy.reset(self.state)
        raw_golden = np.zeros(29, dtype=np.float32)
        raw_golden[15:] = (self.golden - self.cfg.default_position[15:]) / np.asarray(self.cfg.action_scale[15:])
        self.policy.obs_gen.update_last_action(raw_golden)
        self._telemetry.clear()

    def infer(self, command):
        native_command = self.velocity_adapter(command)
        target = self.policy.step(self.state, native_command).astype(np.float64)
        np.testing.assert_allclose(target[15:], self.golden, rtol=0, atol=2e-7)
        observation_history = self.policy.obs_gen.buffers
        np.testing.assert_array_equal(observation_history["command"][-1], native_command)
        self._telemetry.update({
            "native_command": native_command.copy(), "actor_raw_29": self.policy.obs_gen.last_action.copy(),
            "target_q_29": target.copy(), "momentum_residual_35": self.policy.local_residual(self.state),
            "actor_observation_554": np.concatenate([observation_history[term["name"]].ravel()
                                                      for term in self.cfg.observations]),
            "upper_actuator_target_error_rad": float(np.max(np.abs(target[15:] - self.golden))),
        })
        return target

    def _gravity_ff(self):
        self.gravity_data.qpos[:] = self.data.qpos
        mj.mj_fwdPosition(self.model, self.gravity_data)
        mj.mj_comVel(self.model, self.gravity_data)
        mj.mj_rne(self.model, self.gravity_data, 0, self.bias_scratch)
        return np.clip(self.bias_scratch[self.dof_ids[15:]], -self.ff_cap, self.ff_cap)

    def step(self, target, *, allow_wrist_wrenches=False):
        if np.any(self.data.xfrc_applied) or np.any(self.data.qfrc_applied):
            allowed = np.zeros(self.model.nbody, dtype=bool)
            allowed[self.model.body("left_wrist_yaw_link").id] = True
            allowed[self.model.body("right_wrist_yaw_link").id] = True
            non_wrist = np.flatnonzero(np.any(self.data.xfrc_applied != 0, axis=1) & ~allowed)
            if (not allow_wrist_wrenches or non_wrist.size
                    or np.any(self.data.qfrc_applied)):
                raise RuntimeError("Unexpected external wrench; only opt-in wrist-body wrenches are allowed")
        q, dq = self.data.qpos[self.qpos_ids], self.data.qvel[self.dof_ids]
        effort = self.kp * (target - q) - self.kd * dq
        ff = self._gravity_ff()
        effort[15:] += ff
        bounded = np.clip(effort, -self.caps, self.caps)
        self.data.ctrl[self.unused_motors] = 0.0
        self.data.ctrl[self.motor_ids] = bounded
        mj.mj_step(self.model, self.data)
        applied = self.data.qfrc_actuator[self.dof_ids].copy()
        np.testing.assert_allclose(applied, bounded, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(self.data.qfrc_actuator[self.root_dof_id:self.root_dof_id + 6], 0)
        self._telemetry.update({"torque_demand_Nm": effort, "torque_Nm": applied, "gravity_ff_Nm": ff,
                                "torque_saturated": np.abs(effort) >= self.caps})

    def after_tick(self, target):
        self.state = self.state_from_plant()
        self.policy.refresh_encoder(self.state)
        # Known commanded torque enters the same affine observation model as PD.
        # At 50 Hz the official observer evaluates it against synchronized q/dq.
        self.nominal.actuator_biasprm[self.nominal_ids[15:], 0] = self._gravity_ff()
        self.policy.update_momo(self.state, target)

    @property
    def telemetry(self):
        return self._telemetry

    def contract(self):
        mass_differences = {}
        for body in range(1, self.nominal.nbody):
            body_name = self.nominal.body(body).name
            nominal_mass = float(self.nominal.body_mass[body])
            joint_plant_mass = float(self.model.body(body_name).mass[0])
            if abs(nominal_mass - joint_plant_mass) > 1e-5:
                mass_differences[body_name] = {"plant_kg": joint_plant_mass, "nominal_kg": nominal_mass}
        return {
            "candidate": "ADAPT U8500", "checkpoint_sha256": CHECKPOINT_SHA, "onnx_sha256": ONNX_SHA,
            "deployment_json_sha256": CONFIG_SHA, "observer_model_sha256": CANONICAL_SHA,
            "golden_sha256": GOLDEN_SHA, "upper_hold_config_sha256": UPPER_CONFIG_SHA,
            "joint_names": self.cfg.joint_names, "physics_dt_s": self.timestep,
            "policy_dt_s": self.cfg.control_dt, "initial_q": self.initial_q.tolist(),
            "command_frame": "robot planar body +X forward, +Y left, +WZ CCW, m/s and rad/s",
            "command_envelope_abs": self.velocity_adapter.envelope.tolist(),
            "command_scaling": "no additional scaling before ADAPT's exported observation/normalization",
            "stop": "zero command in the same actor, with continuous history and observer",
            "pelvis_height": "U8500 learned ~0.765 m, no commanded height channel",
            "observations": self.cfg.observations,
            "observer": {"gain": self.cfg.observer_gain, "filter_order": self.cfg.filter_order,
                         "cutoff_hz": self.cfg.cutoff_hz, "residual_mode": self.cfg.residual_mode,
                         "residual_scale": self.cfg.residual_scale,
                         "dynamics_mode": self.observer_dynamics,
                         "dynamics_match": self.observer_dynamics_match,
                         "runtime_dynamics_signature_sha256": _observer_model_signature(self.nominal)},
            "actor_action": {"trainable": 15, "ONNX_output": 29, "scale": self.cfg.action_scale,
                             "offset": self.cfg.default_position, "fixed_upper_targets": self.golden.tolist()},
            "motor_ids": self.motor_ids.tolist(), "unused_motors": self.unused_motors.tolist(),
            "kp": self.kp.tolist(), "kd": self.kd.tolist(), "effort_caps_Nm": self.caps.tolist(),
            "exported_actuator_effort_caps_Nm": self.export_caps.tolist(),
            "upper_gravity_ff_caps_Nm": self.ff_cap.tolist(),
            "plant_dof_damping": self.model.dof_damping[self.dof_ids].tolist(),
            "plant_dof_armature": self.model.dof_armature[self.dof_ids].tolist(),
            "plant_dof_frictionloss": self.model.dof_frictionloss[self.dof_ids].tolist(),
            "observer_dof_damping": self.nominal.dof_damping[6:].tolist(),
            "observer_dof_armature": self.nominal.dof_armature[6:].tolist(),
            "observer_dof_frictionloss": self.nominal.dof_frictionloss[6:].tolist(),
            "body_mass_differences": mass_differences,
        }
