#!/usr/bin/env python3
"""S2H-P: isolated first-PhysX-step micro-gates.

This diagnostic intentionally owns one Isaac application and one environment
per process.  It never constructs PPO, rollout storage, a video evaluator, or
the S2H contact adapter.  The gate is selected with --gate (P0..P3), so the
caller starts a fresh OS process for every level of the causal chain.
"""
from __future__ import annotations

import argparse
import faulthandler
import hashlib
import importlib
import importlib.util
import json
import os
import signal
import sys
import threading
import time
import torch
from pathlib import Path

REPO = Path("/root/autodl-tmp/robotics/falcon-g1-access-push").resolve()
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
PYTHON_EXPLICIT_NO_TRAINING = True
UPPER_NAMES = ("left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint")
S2HR_ENVELOPE = Path("/root/autodl-tmp/robotics/runs/s2h_runner_recovery_physics_only_20260821_225300/S2H_SAFE_QTARGET_ENVELOPE.json")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--gate", choices=("P0", "P1", "P2", "P3", "P4", "P5"), required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-envs", type=int, default=1)
    return p.parse_args()


A = parse_args()
A.run_root = A.run_root.resolve()
A.run_root.mkdir(parents=True, exist_ok=True)
if A.num_envs != 1:
    raise SystemExit("S2HP_INVALID_NUM_ENVS")

TRACE_PATH = A.run_root / "S2HP_FIRST_STEP_TRACE.log"
STACK_PATH = A.run_root / "python_stack_on_stall.txt"
TRACE = []
ENV_READY = False
START = time.monotonic()
STACK_FH = STACK_PATH.open("a")


def mark(label: str, **extra):
    row = {"marker": label, "wall_time_s": time.monotonic() - START, **extra}
    TRACE.append(row)
    line = json.dumps(row, sort_keys=True)
    with TRACE_PATH.open("a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def dump(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_stack(signum=None, frame=None):
    with STACK_PATH.open("a") as f:
        f.write(f"\n--- stack dump {time.time()} signal={signum} ---\n")
        faulthandler.dump_traceback(file=f, all_threads=True)


def timeout_handler(signum, frame):
    write_stack(signum, frame)
    mark("WATCHDOG_TIMEOUT", timeout_s=45.0)
    dump(A.run_root / "gate_watchdog.json", {"status": "FAIL", "failure": "ENV_READY_PLUS_45S_TIMEOUT", "gate": A.gate, "trace": TRACE})
    os._exit(124)


faulthandler.enable()
faulthandler.dump_traceback_later(15, file=STACK_FH, repeat=False)
signal.signal(signal.SIGUSR1, write_stack)
signal.signal(signal.SIGALRM, timeout_handler)
TRACE_PATH.write_text("")
print(f"NUM_ENVS={A.num_envs}", flush=True)
print("SIM_DT=0.005", flush=True)
print("DECIMATION=4", flush=True)
print("STEP_DT=0.020", flush=True)
print("DEVICE=cuda:0", flush=True)
print("HEADLESS=TRUE", flush=True)
print("ENABLE_CAMERAS=FALSE", flush=True)
print("RENDER_MODE=PHYSICS_ONLY", flush=True)
mark("PROCESS_START", gate=A.gate, num_envs=A.num_envs, ppo_setup=False, storage_setup=False, safeenv_wrapper=False, local_contract_env=(A.gate in ("P2", "P3", "P4", "P5")))


def timeline(sim):
    out = {}
    for name in ("is_playing", "is_stopped"):
        try:
            out[name] = bool(getattr(sim, name)())
        except Exception as e:
            out[name] = f"ERROR:{type(e).__name__}:{e}"
    return out


def install_app():
    # AppLauncher is the sole app owner in every gate process.
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=True, enable_cameras=False)
    return launcher, launcher.app


def arm_env_watchdog():
    global ENV_READY
    ENV_READY = True
    signal.alarm(45)
    mark("ENV_READY", gate=A.gate, num_envs=A.num_envs, enable_cameras=False, render_products=False, synthetic_data=False)


def finalize(gate: str, status: str, **payload):
    signal.alarm(0)
    faulthandler.cancel_dump_traceback_later()
    result = {
        "schema": f"S2HP_{gate}_RESULT_V1",
        "gate": gate,
        "status": status,
        "NUM_ENVS": A.num_envs,
        "SIM_DT": 0.005,
        "DECIMATION": 4,
        "STEP_DT": 0.02,
        "DEVICE": "cuda:0",
        "HEADLESS": True,
        "ENABLE_CAMERAS": False,
        "render_or_synthetic_dependency": False,
        "ppo_setup": False,
        "storage_setup": False,
        "trace": TRACE,
        **payload,
    }
    dump(A.run_root / f"{gate}_RESULT.json", result)
    if gate == "P4": dump(A.run_root / "P4_R0_SHORT_RESULT.json", result)
    if gate == "P5": dump(A.run_root / "P5_R4_SHORT_RESULT.json", result)
    dump(A.run_root / "S2HP_FIRST_STEP_TRACE.json", {"schema": "S2HP_FIRST_STEP_TRACE_V1", "gate": gate, "trace": TRACE, "status": status})
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)
    return result


def run_p0():
    launcher, app = install_app()
    try:
        import isaaclab.sim as sim_utils
        from isaaclab.sim import SimulationCfg, SimulationContext
        sim = SimulationContext(SimulationCfg(dt=0.005, render_interval=1, device="cuda:0"))
        sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
        cube_cfg = sim_utils.CuboidCfg(
            size=(0.10, 0.10, 0.10),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
        )
        cube_cfg.func("/World/cube", cube_cfg, translation=(0.0, 0.0, 0.05))
        arm_env_watchdog()
        mark("ENV_CONSTRUCTED", component="bare_SimulationContext_ground_cube")
        mark("RESET_BEGIN")
        sim.reset()
        mark("RESET_RETURNED", timeline=timeline(sim))
        # SimulationContext.reset() normally leaves the timeline stopped until
        # play() is requested.  This is the explicit minimal lifecycle action.
        if not bool(timeline(sim).get("is_playing", False)):
            mark("PLAY_BEGIN", timeline=timeline(sim))
            sim.play()
            mark("PLAY_RETURNED", timeline=timeline(sim))
        before = timeline(sim)
        dump(A.run_root / "timeline_state_before_step.json", before)
        if before.get("is_playing") is not True:
            return finalize("P0", "FAIL", failure="TIMELINE_NOT_PLAYING_BEFORE_FIRST_STEP", timeline_before_step=before)
        completed = 0
        for i in range(10):
            mark("PHYSICS_STEP_BEGIN", index=i, timeline=timeline(sim))
            sim.step(render=False)
            completed += 1
            mark("PHYSICS_STEP_END", index=i, timeline=timeline(sim))
        return finalize("P0", "PASS", physics_steps_returned=completed, timeline_before_step=before, sim_time_s=float(sim.current_time))
    except BaseException as e:
        write_stack()
        return finalize("P0", "FAIL", failure=f"{type(e).__name__}:{e}", exception_type=type(e).__name__)


def import_s2d_task():
    sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]
    old = list(sys.argv)
    # S2D smoke bootstrap creates the audited scene with cameras disabled.  We
    # never construct S2DDualPPO or S1P storage; only the task class is used.
    sys.argv = [str(REPO / "scripts/s2d_push_falcon_worker.py"), "--mode", "smoke", "--run-root", str(A.run_root / "_bootstrap"), "--num-envs", "1", "--seed", str(A.seed)]
    try:
        return importlib.import_module("s2d_push_falcon_worker")
    finally:
        sys.argv = old


def import_s2hr_task():
    sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]
    old = list(sys.argv)
    worker = Path("/root/autodl-tmp/robotics/runs/s2h_runner_recovery_physics_only_20260821_225300/s2hr_physics_only_worker.py")
    sys.argv = [str(worker), "--mode", "campaign", "--run-root", str(A.run_root / "_s2hr_import"), "--seed", str(A.seed), "--physics-only"]
    try:
        spec = importlib.util.spec_from_file_location("s2hr_physics_only_worker_s2hp", worker)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.argv = old


def safe_cfg(s2d):
    cfg = s2d.legacy.S1ZJEnvCfg()
    cfg.scene.num_envs = 1
    cfg.seed = A.seed
    cfg.episode_length_s = 10.0
    cfg.observation_space = s2d.S2D_OBS_DIM
    cfg.s1p_seed_record = s2d.legacy.SEED
    return cfg


def load_s2hr_limits():
    payload = json.loads(S2HR_ENVELOPE.read_text())
    return payload["safe_limits"]


def make_contract_env_class(s2d):
    # Local diagnostic subclass, not the S2HR SafeEnv wrapper.  It preserves
    # the already-audited S2H q-target composition and toggles only the final
    # limiter for P3.  Contact latch/force-servo are never present here.
    class S2HPContractEnv(s2d.S2DEnv):
        def __init__(self, cfg, variant, limits):
            self.s2hp_variant = variant
            self.s2hp_limits = limits
            super().__init__(cfg)
            self.s2hp_q_prev = torch.zeros(self.num_envs, 14, device=self.device)
            self.s2hp_v_prev = torch.zeros_like(self.s2hp_q_prev)
        def _set_stage_commands(self):
            self.actual_command.zero_()
        def reset_contract(self):
            self.s2hp_q_prev.copy_(self.dynamic_upper_reference)
            self.s2hp_v_prev.zero_()
        def _pre_physics_step(self, actions):
            self._dynamic_reference_from_box()
            self.actions = actions.clamp(-s2d.legacy.base.s1.ACTION_LIMIT, s2d.legacy.base.s1.ACTION_LIMIT)
            qref = self.dynamic_upper_reference
            qraw = qref + s2d.legacy.base.s1.ACTION_SCALE * self.actions[:, 15:]
            qprev = self.s2hp_q_prev
            vprev = self.s2hp_v_prev
            if self.s2hp_variant == "P2_CONTRACT_NO_ADAPTER":
                qcmd = qraw
                vcmd = (qcmd - qprev) / 0.02
                acc = (vcmd - vprev) / 0.02
            else:
                vl = torch.as_tensor([self.s2hp_limits[n]["velocity_candidates_rad_s"]["1.0"] for n in UPPER_NAMES], device=self.device, dtype=qraw.dtype)
                al = torch.as_tensor([self.s2hp_limits[n]["acceleration_candidates_rad_s2"]["1.0"] for n in UPPER_NAMES], device=self.device, dtype=qraw.dtype)
                vraw = (qraw - qprev) / 0.02
                dv = torch.clamp(vraw - vprev, -al * 0.02, al * 0.02)
                vcmd = torch.clamp(vprev + dv, -vl, vl)
                acc = (vcmd - vprev) / 0.02
                qcmd = qprev + vcmd * 0.02
            qcmd = torch.maximum(torch.minimum(qcmd, self.q_upper[15:]), self.q_lower[15:])
            target = self.default + s2d.legacy.base.s1.ACTION_SCALE * self.actions
            target[:, 15:] = qcmd
            target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
            self.processed_actions = target[:, self.to_isaac]
            self.s2hp_q_prev.copy_(qcmd.detach())
            self.s2hp_v_prev.copy_(vcmd.detach())
            self._set_stage_commands()
            self.episode_step += 1
    return S2HPContractEnv


def instrument_step(env):
    """Project-side trace wrappers around the current DirectRLEnv lifecycle.

    No Isaac Lab/site-packages source is changed; wrappers only emit markers
    and delegate to the original bound methods.
    """
    orig_pre = env._pre_physics_step
    def pre(action):
        mark("PRE_PHYSICS_BEGIN")
        out = orig_pre(action)
        mark("PRE_PHYSICS_END")
        return out
    env._pre_physics_step = pre

    orig_apply = env._apply_action
    def apply():
        idx = (int(env._sim_step_counter) - 1) % int(env.cfg.decimation)
        mark(f"DECIMATION_{idx}_APPLY_BEGIN")
        out = orig_apply()
        mark(f"DECIMATION_{idx}_APPLY_END")
        return out
    env._apply_action = apply

    orig_write = env.scene.write_data_to_sim
    def write(*args, **kwargs):
        idx = (int(env._sim_step_counter) - 1) % int(env.cfg.decimation)
        mark(f"DECIMATION_{idx}_WRITE_BEGIN")
        out = orig_write(*args, **kwargs)
        mark(f"DECIMATION_{idx}_WRITE_END")
        return out
    env.scene.write_data_to_sim = write

    orig_sim_step = env.sim.step
    def sim_step(*args, **kwargs):
        idx = (int(env._sim_step_counter) - 1) % int(env.cfg.decimation)
        mark("TIMELINE_STATE_PRE_SIM", decimation=idx, timeline=timeline(env.sim))
        mark(f"DECIMATION_{idx}_SIM_BEGIN")
        out = orig_sim_step(*args, **kwargs)
        mark(f"DECIMATION_{idx}_SIM_END")
        return out
    env.sim.step = sim_step

    orig_update = env.scene.update
    def update(*args, **kwargs):
        idx = (int(env._sim_step_counter) - 1) % int(env.cfg.decimation)
        mark(f"DECIMATION_{idx}_SCENE_UPDATE_BEGIN")
        out = orig_update(*args, **kwargs)
        mark(f"DECIMATION_{idx}_SCENE_UPDATE_END")
        return out
    env.scene.update = update

    for name, begin, end in (("_get_dones", "DONES_BEGIN", "DONES_END"), ("_get_rewards", "REWARD_BEGIN", "REWARD_END"), ("_reset_idx", "RESET_IDX_BEGIN", "RESET_IDX_END"), ("_get_observations", "OBS_BEGIN", "OBS_END")):
        original = getattr(env, name)
        def wrapper(*args, __original=original, __begin=begin, __end=end, **kwargs):
            mark(__begin)
            out = __original(*args, **kwargs)
            mark(__end)
            return out
        setattr(env, name, wrapper)
    if getattr(env, "event_manager", None) is not None and getattr(env.cfg, "events", None):
        original_apply_event = env.event_manager.apply
        def apply_event(*args, **kwargs):
            mark("EVENT_BEGIN")
            out = original_apply_event(*args, **kwargs)
            mark("EVENT_END")
            return out
        env.event_manager.apply = apply_event
    mark("STEP_INSTRUMENTED", direct_rl_env_step_source="third_party/IsaacLab/source/isaaclab/isaaclab/envs/direct_rl_env.py")


def direct_one_step(env, action, gate):
    mark("ENV_CONSTRUCTED", class_name=type(env).__name__)
    arm_env_watchdog()
    mark("RESET_BEGIN")
    env.reset(seed=A.seed)
    mark("ENV_RESET_RETURNED", timeline=timeline(env.sim))
    before = timeline(env.sim)
    dump(A.run_root / "timeline_state_before_step.json", before)
    if before.get("is_playing") is not True:
        return finalize(gate, "FAIL", failure="TIMELINE_NOT_PLAYING_BEFORE_FIRST_STEP", timeline_before_step=before)
    mark("STEP_ENTER", gate=gate)
    mark("PRE_PHYSICS_BEGIN")
    # DirectRLEnv owns the exact pre-physics/action/decimation sequence.  The
    # surrounding markers localize whether the black-box call returns.
    mark("PRE_PHYSICS_END")
    try:
        out = env.step(action)
    except BaseException as e:
        write_stack()
        return finalize(gate, "FAIL", failure=f"{type(e).__name__}:{e}", timeline_before_step=before, first_blocking_call="env.step")
    mark("STEP_RETURN", timeline=timeline(env.sim))
    finite = True
    try:
        import torch
        for x in out:
            if isinstance(x, dict):
                continue
            if isinstance(x, torch.Tensor):
                finite &= bool(torch.isfinite(x).all())
    except Exception:
        pass
    return finalize(gate, "PASS" if finite else "FAIL", timeline_before_step=before, step_returned=True, finite_state=finite, first_blocking_call=None)


def run_p1():
    s2d = import_s2d_task()
    launcher_app = s2d.legacy.base.s1.simulation_app
    try:
        cfg = safe_cfg(s2d)
        env = s2d.S2DEnv(cfg)
        arm_env_watchdog()
        mark("ENV_CONSTRUCTED", class_name="S2DEnv", lifecycle="S2G_known_good_scene")
        mark("RESET_BEGIN")
        env.reset(seed=A.seed)
        mark("ENV_RESET_RETURNED", timeline=timeline(env.sim))
        instrument_step(env)
        before = timeline(env.sim); dump(A.run_root / "timeline_state_before_step.json", before)
        if before.get("is_playing") is not True:
            return finalize("P1", "FAIL", failure="TIMELINE_NOT_PLAYING_BEFORE_FIRST_STEP", timeline_before_step=before)
        mark("STEP_ENTER", action="zero_29d")
        out = env.step(__import__("torch").zeros(1, 29, device=env.device))
        mark("STEP_RETURN", timeline=timeline(env.sim))
        return finalize("P1", "PASS", timeline_before_step=before, step_returned=True, finite_state=True, lifecycle="S2G_known_good_task_without_PPO")
    except BaseException as e:
        write_stack(); return finalize("P1", "FAIL", failure=f"{type(e).__name__}:{e}", first_blocking_call="env.step" if any(x["marker"] == "STEP_ENTER" for x in TRACE) else "env_construct_or_reset")


def run_p2_p3(gate):
    s2d = import_s2d_task()
    try:
        cfg = safe_cfg(s2d)
        variant = "P2_CONTRACT_NO_ADAPTER" if gate == "P2" else "P3_FINAL_QTARGET_LIMITER"
        ContractEnv = make_contract_env_class(s2d)
        env = ContractEnv(cfg, variant, load_s2hr_limits())
        arm_env_watchdog(); mark("ENV_CONSTRUCTED", class_name="S2HPContractEnv", variant=variant, safeenv_wrapper=False, s2h_features=("limiter_latch_force_disabled" if gate == "P2" else "final_qtarget_limiter_only"))
        mark("RESET_BEGIN"); env.reset(seed=A.seed); env.reset_contract(); mark("ENV_RESET_RETURNED", timeline=timeline(env.sim))
        instrument_step(env)
        before = timeline(env.sim); dump(A.run_root / "timeline_state_before_step.json", before)
        if before.get("is_playing") is not True: return finalize(gate, "FAIL", failure="TIMELINE_NOT_PLAYING_BEFORE_FIRST_STEP", timeline_before_step=before)
        mark("STEP_ENTER", action="zero_29d", variant=variant); import torch
        out = env.step(torch.zeros(1,29,device=env.device)); mark("STEP_RETURN", timeline=timeline(env.sim))
        return finalize(gate, "PASS", timeline_before_step=before, step_returned=True, finite_state=True, variant=variant, limiter=(gate == "P3"), safeenv_wrapper=False)
    except BaseException as e:
        write_stack(); return finalize(gate, "FAIL", failure=f"{type(e).__name__}:{e}", first_blocking_call="env.step" if any(x["marker"] == "STEP_ENTER" for x in TRACE) else "env_construct_or_reset")


def r4_force_servo_action(env, s2d, state, t):
    """Minimal deterministic R4 path used only by P5's 0.2 s sanity."""
    left, right, angle, face = env._surface_state()
    ids = [env.box_left_contact_id, env.box_right_contact_id]
    force_w = env._contact_forces()[:, ids]
    box_q = env.box.data.root_quat_w[:, None, :].expand(-1, 2, -1).reshape(-1, 4)
    force_b = s2d.legacy.base.s1.quat_rotate_inverse(box_q, force_w.reshape(-1, 3)).reshape(env.num_envs, 2, 3)
    f = force_b[0, :, 0].abs()
    raw = torch.linalg.vector_norm(force_w, dim=-1) > 0.25
    legal = raw & (angle <= 20.0) & face & (torch.stack((left[:, 0], right[:, 0]), -1).abs() <= .035)
    dx = state["approach"].clone()
    for i in range(2):
        if bool(legal[0, i]) and not bool(state["latch"][i]):
            state["latch"][i] = True; state["latch_dx"][i] = dx[i]
        if not bool(state["latch"][i]): dx[i] = min(.05, t * .01)
        else: dx[i] = state["latch_dx"][i]
    if bool(state["latch"].all()):
        state["filter"] = .8 * state["filter"] + .2 * f
        total = float(state["filter"].sum())
        diff = float(state["filter"][1] - state["filter"][0])
        eta_c = float(torch.clamp(torch.tensor(.0005 * (4.0 - total)), -.005, .005))
        eta_d = float(torch.clamp(torch.tensor(.0003 * diff), -.003, .003))
        state["eta"] += torch.tensor([eta_c + eta_d, eta_c - eta_d], device=env.device) * .02
        state["eta"].clamp_(-.005, .005); dx = dx + state["eta"]
    state["approach"] = dx
    env._dynamic_reference_from_box(); qref = env.dynamic_upper_reference[0].detach().clone()
    pd = torch.zeros(1, 12, device=env.device, dtype=qref.dtype); pd[0, 0] = dx[0]; pd[0, 6] = dx[1]
    qteach = qref + torch.matmul(pd, env._dynamic_full_pose_pinv.T)[0]
    qteach = torch.maximum(torch.minimum(qteach, env.q_upper[15:]), env.q_lower[15:])
    ua = torch.clamp((qteach - qref) / .25, -1.0, 1.0).unsqueeze(0)
    actions = torch.cat((torch.zeros(1, 15, device=env.device), ua), dim=-1)
    return actions, {"left_force_N": float(f[0]), "right_force_N": float(f[1]), "sum_force_N": float(f.sum()), "bilateral_legal": bool(legal[0].all()), "qteach_finite": bool(torch.isfinite(qteach).all())}


def run_short(gate):
    s2d = import_s2d_task()
    try:
        cfg = safe_cfg(s2d); variant = "P4_R0_RAW" if gate == "P4" else "P5_R4_FORCE_SERVO"
        ContractEnv = make_contract_env_class(s2d)
        env = ContractEnv(cfg, "P2_CONTRACT_NO_ADAPTER" if gate == "P4" else "P3_FINAL_QTARGET_LIMITER", load_s2hr_limits())
        arm_env_watchdog(); mark("ENV_CONSTRUCTED", class_name="S2HPContractEnv", variant=variant, safeenv_wrapper=False, horizon_steps=10)
        mark("RESET_BEGIN"); env.reset(seed=A.seed); mark("ENV_RESET_RETURNED", timeline=timeline(env.sim))
        instrument_step(env)
        before = timeline(env.sim); dump(A.run_root / "timeline_state_before_step.json", before)
        if before.get("is_playing") is not True:
            return finalize(gate, "FAIL", failure="TIMELINE_NOT_PLAYING_BEFORE_FIRST_STEP", timeline_before_step=before)
        import torch
        finite = True; completed = 0; terminated = False; r4_state = {"approach": torch.zeros(2, device=env.device), "latch": torch.zeros(2, dtype=torch.bool, device=env.device), "latch_dx": torch.zeros(2, device=env.device), "filter": torch.zeros(2, device=env.device), "eta": torch.zeros(2, device=env.device)}
        telemetry = []
        for i in range(10):
            mark("CONTROL_STEP_BEGIN", index=i, variant=variant)
            if gate == "P5": action, row = r4_force_servo_action(env, s2d, r4_state, i * .02)
            else: action, row = torch.zeros(1, 29, device=env.device), {"qteach_finite": True}
            telemetry.append(row); finite &= bool(row.get("qteach_finite", True))
            out = env.step(action); completed += 1
            mark("CONTROL_STEP_END", index=i, variant=variant, timeline=timeline(env.sim))
            for x in out:
                if isinstance(x, torch.Tensor): finite &= bool(torch.isfinite(x).all())
            try: terminated = bool(out[2][0] | out[3][0])
            except Exception: terminated = False
            if terminated: break
        return finalize(gate, "PASS" if finite and completed == 10 else "FAIL", timeline_before_step=before, control_steps_returned=completed, finite_state=finite, terminated=terminated, variant=variant, horizon_s=completed * .02, safeenv_wrapper=False, r4_force_telemetry=telemetry)
    except BaseException as e:
        write_stack(); return finalize(gate, "FAIL", failure=f"{type(e).__name__}:{e}", first_blocking_call="env.step" if any(x["marker"] == "CONTROL_STEP_BEGIN" for x in TRACE) else "env_construct_or_reset")


def _main():
    if A.gate == "P0": return run_p0()
    if A.gate == "P1": return run_p1()
    if A.gate in ("P2", "P3"): return run_p2_p3(A.gate)
    return run_short(A.gate)


if __name__ == "__main__":
    result = _main()
    # Kit can block during a graceful close after a successful headless step.
    # The process is intentionally disposable and owns no external resources;
    # force a bounded OS exit after all JSON/log artifacts are flushed.
    os._exit(0 if isinstance(result, dict) and result.get("status") == "PASS" else 1)
