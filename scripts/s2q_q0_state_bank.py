#!/usr/bin/env python3
"""Read-only S2Q Q0 state-bank extraction and restore audit.

This module is intentionally separate from the PPO worker.  It imports the
already audited S2P environment, replays update-150 deterministically, stores
only real bilateral/legal/non-fall states, and restores a sample without any
optimizer or PPO update.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
SOURCE_DEFAULT = RUNS / "s2p_assisted_sustain_dual_agent_v1_20260822_141151"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--source-run", type=Path, default=SOURCE_DEFAULT)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--replay-steps", type=int, default=500)
    p.add_argument("--bank-size", type=int, default=20)
    p.add_argument("--history-frames", type=int, default=10)
    p.add_argument("--restore-steps", type=int, default=15)
    return p.parse_args()


def _dump(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    def clean(v):
        if isinstance(v, dict):
            return {str(k): clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        if isinstance(v, np.ndarray):
            return clean(v.tolist())
        if isinstance(v, (np.floating, float)):
            return float(v) if math.isfinite(float(v)) else None
        if isinstance(v, (np.integer, int)) and not isinstance(v, bool):
            return int(v)
        return v
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def _snapshot(env, env_index: int, telemetry: dict, action, contact_history, history_frames: int):
    """Copy all state needed by the S2P reset/restore contract."""
    def cpu(x):
        return x.detach().cpu().numpy().copy()

    root = cpu(env.robot.data.root_state_w[env_index])
    # root_state_w is [pos(3), quat(4), lin vel(3), ang vel(3)].
    box = cpu(env.box.data.root_state_w[env_index])
    origin = cpu(env.scene.env_origins[env_index])
    root_rel = root.copy(); box_rel = box.copy()
    root_rel[:3] -= origin; box_rel[:3] -= origin
    contact_arr = np.asarray(contact_history, dtype=np.float32)
    if contact_arr.ndim == 1:
        contact_arr = contact_arr[:, None]
    padded = np.zeros((history_frames, contact_arr.shape[-1] if contact_arr.size else 7), dtype=np.float32)
    if contact_arr.size:
        padded[-min(history_frames, len(contact_arr)):] = contact_arr[-history_frames:]
    return {
        "source_env_origin_w": origin,
        "root_state_rel": root_rel,
        "box_root_state_rel": box_rel,
        "root_state_w": root,
        "joint_pos_isaac": cpu(env.robot.data.joint_pos[env_index]),
        "joint_vel_isaac": cpu(env.robot.data.joint_vel[env_index]),
        "joint_pos_target_isaac": cpu(env.robot.data.joint_pos_target[env_index]),
        "box_root_state_w": box,
        "action_29": cpu(action[env_index]),
        "processed_action_29": cpu(getattr(env, "processed_actions", action)[env_index]),
        "applied_upper_14": cpu(env.applied_upper[env_index]),
        "previous_action_29": cpu(env.previous_action[env_index]),
        "previous_joint_vel_29": cpu(env.previous_joint_vel[env_index]),
        "history_5x115": cpu(env.history[env_index]),
        "upper_reference_14": cpu(env.upper_reference[env_index]),
        "actual_command_3": cpu(env.actual_command[env_index]),
        "contact_history_real": padded,
        "telemetry": {
            "bilateral_pad_contact": float(telemetry["bilateral_pad_contact"][env_index]),
            "left_pad_contact": float(telemetry["left_pad_contact"][env_index]),
            "right_pad_contact": float(telemetry["right_pad_contact"][env_index]),
            "left_pad_normal_force_N": float(telemetry["left_pad_normal_force"][env_index]),
            "right_pad_normal_force_N": float(telemetry["right_pad_normal_force"][env_index]),
            "summed_legal_normal_force_N": float(telemetry["summed_legal_normal_force"][env_index]),
            "illegal": float(telemetry["illegal"][env_index]),
            "terminated": float(telemetry["terminated"][env_index]),
            "truncated": float(telemetry["truncated"][env_index]),
            "left_palm_gap_m": float(telemetry["left_palm_gap"][env_index]),
            "right_palm_gap_m": float(telemetry["right_palm_gap"][env_index]),
        },
        "episode_step": int(env.episode_step[env_index]),
        "bilateral_contact_steps": int(env.bilateral_contact_steps[env_index]),
        "s2p_ramp_started": bool(env.s2p_ramp_started[env_index]),
        "s2p_ramp_start_s": float(env.s2p_ramp_start_s[env_index]),
        "s2p_pref_pos": cpu(env.s2p_pref_pos[env_index]),
        "s2p_box_initial_pos": cpu(env.s2p_box_initial_pos[env_index]),
        "s2p_box_ref_vx": float(env.s2p_box_ref_vx[env_index]),
        "s2p_assistance_force": cpu(env.s2p_assistance_force[env_index]),
        "s2p_assistance_force_norm": float(env.s2p_assistance_force_norm[env_index]),
        "s2p_peak_assistance_force": float(env.s2p_peak_assistance_force[env_index]),
        "s2p_bilateral_stable_at_ramp": bool(env.s2p_bilateral_stable_at_ramp[env_index]),
        "s2p_lambda": float(env.s2p_lambda),
    }


def _stack_snapshots(snapshots: list[dict], history_frames: int) -> dict[str, np.ndarray]:
    """Convert selected snapshots to a compact NPZ-friendly dictionary."""
    keys = (
        "source_env_origin_w", "root_state_rel", "box_root_state_rel", "root_state_w", "joint_pos_isaac", "joint_vel_isaac", "box_root_state_w",
        "action_29", "processed_action_29", "applied_upper_14", "previous_action_29",
        "previous_joint_vel_29", "history_5x115", "joint_pos_target_isaac", "contact_history_real",
        "episode_step", "bilateral_contact_steps", "s2p_ramp_started", "s2p_ramp_start_s",
        "s2p_pref_pos", "s2p_box_initial_pos", "s2p_box_ref_vx",
        "s2p_assistance_force", "s2p_assistance_force_norm", "s2p_peak_assistance_force",
        "s2p_bilateral_stable_at_ramp", "s2p_lambda",
    )
    out = {}
    for key in keys:
        vals = [s[key] for s in snapshots]
        out[key] = np.stack(vals, axis=0) if np.asarray(vals[0]).ndim else np.asarray(vals)
    # Keep telemetry as named scalar arrays rather than an object array.
    tele_keys = sorted(snapshots[0]["telemetry"])
    for key in tele_keys:
        out["telemetry__" + key] = np.asarray([s["telemetry"][key] for s in snapshots], dtype=np.float32)
    out["history_frames_requested"] = np.asarray([history_frames], dtype=np.int32)
    return out


def _restore_batch(env, snapshots: list[dict], device):
    """Restore bank states into env slots 0..K-1, translating origins."""
    import torch

    count = len(snapshots)
    ids = torch.arange(count, device=device, dtype=torch.long)
    env._reset_idx(ids)

    state_dtype = env.robot.data.joint_pos.dtype

    def stack(name, dtype=None):
        value = torch.as_tensor(np.stack([s[name] for s in snapshots]), device=device)
        return value.to(dtype=dtype if dtype is not None else state_dtype)

    target_origin = env.scene.env_origins[ids]
    root_rel = stack("root_state_rel")
    box_rel = stack("box_root_state_rel")
    root_world = root_rel.clone(); root_world[:, :3] += target_origin
    box_world = box_rel.clone(); box_world[:, :3] += target_origin
    env.robot.write_root_pose_to_sim(root_world[:, :7], ids)
    env.robot.write_root_velocity_to_sim(root_world[:, 7:13], ids)
    env.robot.write_joint_state_to_sim(stack("joint_pos_isaac"), stack("joint_vel_isaac"), None, ids)
    # Restore the exact PD target as well as q/dq.  Leaving the reset seed in
    # joint_pos_target would create an artificial full-body impulse on the
    # first post-restore step and falsely classify a valid bank state as
    # unstable.
    env.robot.set_joint_position_target(stack("joint_pos_target_isaac"), env_ids=ids)
    env.box.write_root_pose_to_sim(box_world[:, :7], ids)
    env.box.write_root_velocity_to_sim(box_world[:, 7:13], ids)
    env.actions[ids] = stack("action_29")
    env.processed_actions[ids] = stack("processed_action_29")
    env.applied_upper[ids] = stack("applied_upper_14")
    env.previous_action[ids] = stack("previous_action_29")
    env.previous_joint_vel[ids] = stack("previous_joint_vel_29")
    env.history[ids] = stack("history_5x115")
    env.episode_step[ids] = torch.as_tensor([s["episode_step"] for s in snapshots], device=device, dtype=torch.long)
    env.bilateral_contact_steps[ids] = torch.as_tensor([s["bilateral_contact_steps"] for s in snapshots], device=device, dtype=torch.long)
    env.s2p_ramp_started[ids] = torch.as_tensor([s["s2p_ramp_started"] for s in snapshots], device=device, dtype=torch.bool)
    env.s2p_ramp_start_s[ids] = torch.as_tensor([s["s2p_ramp_start_s"] for s in snapshots], device=device)
    source_origins = stack("source_env_origin_w")
    target_origins = target_origin.to(dtype=state_dtype)
    env.s2p_pref_pos[ids] = stack("s2p_pref_pos") - source_origins[:, :3] + target_origins
    env.s2p_box_initial_pos[ids] = stack("s2p_box_initial_pos") - source_origins[:, :3] + target_origins
    env.s2p_box_ref_vx[ids] = torch.as_tensor([s["s2p_box_ref_vx"] for s in snapshots], device=device)
    # Q0 is a real-contact restore audit.  Do not carry S2P virtual assistance
    # into the restore probe, even though the bank was collected at lambda=1.
    env.set_s2p_lambda(0.0, stage=len(env.ASSIST_STAGES) - 1)
    env.s2p_assistance_force[ids] = 0.0
    env.s2p_assistance_force_norm[ids] = 0.0
    env.s2p_peak_assistance_force[ids] = 0.0
    env.s2p_bilateral_stable_at_ramp[ids] = torch.as_tensor([s["s2p_bilateral_stable_at_ramp"] for s in snapshots], device=device, dtype=torch.bool)
    env.upper_reference[ids] = stack("upper_reference_14")
    env.actual_command[ids] = stack("actual_command_3")
    env.robot.write_data_to_sim(); env.box.write_data_to_sim()
    # Required zero-action synchronization step; contact is evaluated only
    # after PhysX has refreshed the scene.
    env.sim.step(render=False)
    env.scene.update(env.sim.get_physics_dt())


def _q0_contract(args: argparse.Namespace, source: Path, bank_path: Path) -> dict:
    return {
        "schema": "S2Q_CONTACT_PRIVILEGE_CURRICULUM_V1_Q0_CONTRACT",
        "status": "Q0_ONLY_NO_TRAINING",
        "training_started": False,
        "ppo_updates_executed": 0,
        "source_s2p_run": str(source.resolve()),
        "source_checkpoint": str((source / "checkpoints" / "iteration_000150.pt").resolve()),
        "state_bank": {
            "path": str(bank_path.resolve()),
            "real_contact_definition": "bilateral_pad_contact=true AND illegal=false AND terminated=false AND truncated=false",
            "state_fields": ["root pose/velocity", "joint q/dq", "box pose/velocity", "29D action", "processed q-target", "action/history buffers", "10-frame real contact/force history"],
            "position_frame": "relative to source env origin; restore translates to target env origin",
            "bank_context_frames": int(args.history_frames),
        },
        "q0_restore": {
            "restore_count": 20,
            "duration_s": float(args.restore_steps * 0.02),
            "virtual_force": 0.0,
            "physics_only": True,
            "stop_on_termination": True,
            "contact_sensor_internal_history": "not writable; one zero-action PhysX step used before evaluation",
        },
        "q1_if_q0_pass": {
            "max_updates": 150,
            "lower15": "frozen official recovered FALCON",
            "upper14": "trainable from official recovered FALCON",
            "command": [0.0, 0.0, 0.0],
            "box": {"mass_kg": 5.0, "friction": 0.15, "dynamic": True},
            "reset_mixture": {
                "real_contact_bank": 0.60,
                "bank_normal_retract_2_to_5mm": 0.25,
                "bank_normal_retract_5_to_10mm": 0.15,
            },
            "virtual_force": "none",
            "reward": ["real proximity/alignment", "real bilateral contact", "real persistence", "safe legal force/balance", "illegal/action-rate penalty"],
            "stop": "update150 without stable >=0.5s real bilateral contact",
        },
        "q2_if_q1_pass": {
            "max_updates": 350,
            "lower15_upper14": "jointly trainable",
            "box_vx_target": 0.3,
            "privilege": "policy-predicted 2D object-force action gated by proximity/relative velocity, then removed",
            "deterministic_equal_opposite_shell": False,
        },
        "total_update_cap": 500,
    }


def run_q0(args: argparse.Namespace) -> dict:
    # Importing the worker owns the Isaac app and gives us the verified S2P API.
    worker_argv = [
        str(REPO / "scripts" / "push_falcon_s1zj_worker.py"),
        "--mode", "s2p_contact_audit", "--run-root", str(args.run_root / "_worker"),
        "--num-envs", str(args.num_envs), "--seed", str(args.seed),
        "--audit-source-run", str(args.source_run), "--audit-steps", str(args.replay_steps),
        "--s2p-lambda", "1.0",
    ]
    old_argv = list(sys.argv)
    sys.argv = worker_argv
    try:
        import push_falcon_s1zj_worker as worker
    finally:
        sys.argv = old_argv

    env = adapter = algo = None
    try:
        env, adapter, algo = worker.make()
        source = args.source_run.resolve()
        checkpoint = source / "checkpoints" / "iteration_000150.pt"
        if not checkpoint.is_file():
            raise RuntimeError(f"Q0_UPDATE150_CHECKPOINT_MISSING:{checkpoint}")
        algo.load_s1r_checkpoint(checkpoint, load_optimizer=False)
        for module in list(algo.actors.values()) + list(algo.critics.values()):
            module.eval()
        obs = adapter.reset_all()
        ring = [[] for _ in range(env.num_envs)]
        candidates: list[dict] = []
        seen_envs: set[int] = set()
        contact_history = [[] for _ in range(env.num_envs)]
        with __import__("torch").no_grad():
            for step in range(args.replay_steps):
                actions = algo.deterministic_actions(obs)
                obs, _rewards, _dones, infos = adapter.step({"actions": actions})
                tele = infos["pre_reset_telemetry"]
                legal = tele["bilateral_pad_contact"] > 0.5
                terminated = infos["terminated"].bool()
                truncated = infos["truncated"].bool()
                safe = legal & (tele["illegal"] <= 0.5) & ~terminated & ~truncated
                for i in range(env.num_envs):
                    contact_history[i].append((
                        int(bool(legal[i])),
                        int(float(tele["left_pad_contact"][i]) > .5),
                        int(float(tele["right_pad_contact"][i]) > .5),
                        float(tele["left_pad_normal_force"][i]),
                        float(tele["right_pad_normal_force"][i]),
                        float(tele["summed_legal_normal_force"][i]),
                        int(float(tele["illegal"][i]) > .5),
                    ))
                    if len(contact_history[i]) > args.history_frames:
                        contact_history[i].pop(0)
                    snap = _snapshot(env, i, tele, actions, contact_history[i], args.history_frames)
                    ring[i].append(snap)
                    if len(ring[i]) > args.history_frames:
                        ring[i].pop(0)
                    if bool(safe[i]) and len(candidates) < args.bank_size:
                        # Prefer one state per source env so the bank spans
                        # distinct episodes/contacts rather than one 0.3 s run.
                        if len(ring[i]) >= args.history_frames and i not in seen_envs:
                            snap["context_snapshots"] = list(ring[i])
                            snap["source_env_id"] = i
                            snap["source_step"] = step + 1
                            candidates.append(snap)
                            seen_envs.add(i)
                done = terminated | truncated
                for i in done.nonzero(as_tuple=False).flatten().detach().cpu().tolist():
                    ring[i].clear(); contact_history[i].clear()
                if len(candidates) >= args.bank_size:
                    # Continue a few frames only to ensure all selected state tensors are committed.
                    break

        if len(candidates) < args.bank_size:
            raise RuntimeError(f"Q0_BANK_INSUFFICIENT:{len(candidates)}<{args.bank_size}")
        out = args.run_root
        out.mkdir(parents=True, exist_ok=True)
        # Save each candidate's context in a fixed [bank,frames,...] NPZ.  Context
        # lengths are guaranteed equal by the selection condition.
        contexts = [c["context_snapshots"] for c in candidates]
        context_npz = {}
        for key in ("source_env_origin_w", "root_state_rel", "box_root_state_rel", "root_state_w", "joint_pos_isaac", "joint_vel_isaac", "joint_pos_target_isaac", "box_root_state_w", "action_29", "processed_action_29", "applied_upper_14", "previous_action_29", "previous_joint_vel_29", "history_5x115", "upper_reference_14", "actual_command_3", "contact_history_real"):
            context_npz[key] = np.stack([[frame[key] for frame in ctx] for ctx in contexts], axis=0)
        np.savez_compressed(out / "REAL_CONTACT_STATE_BANK.npz", **context_npz)
        bank_path = out / "REAL_CONTACT_STATE_BANK.npz"
        manifest = []
        for idx, c in enumerate(candidates):
            manifest.append({"bank_index": idx, "source_env_id": c["source_env_id"], "source_step": c["source_step"], "telemetry": c["telemetry"], "episode_step": c["episode_step"], "context_frames": len(c["context_snapshots"])})
        _dump(out / "REAL_CONTACT_STATE_BANK.json", {"schema": "S2Q_REAL_CONTACT_STATE_BANK_V1", "source_checkpoint": str(checkpoint), "seed": args.seed, "bank_size": len(candidates), "history_frames": args.history_frames, "entries": manifest})
        _dump(out / "S2Q_Q0_CONTRACT.json", _q0_contract(args, source, bank_path))

        # Restore a random bank subset in parallel and run 0.3 s with no
        # optimizer/PPO calls.  The restore itself uses lambda=0; virtual
        # assistance is not allowed to mask an unstable real state.
        rng = np.random.default_rng(args.seed)
        restore_count = min(20, len(candidates))
        restore_indices = rng.choice(len(candidates), size=restore_count, replace=False).tolist()
        restore_states = [candidates[i] for i in restore_indices]
        _restore_batch(env, restore_states, env.device)
        obs_r = adapter._obs(env._s1p_observations(commit_history=False))
        bilateral_hist = [[] for _ in range(restore_count)]
        force_hist = [[] for _ in range(restore_count)]
        illegal_hist = [[] for _ in range(restore_count)]
        fall_hist = [[] for _ in range(restore_count)]
        active = np.ones(restore_count, dtype=bool)
        first_termination = [None] * restore_count
        for _ in range(args.restore_steps):
            a = algo.deterministic_actions(obs_r)
            obs_r, _r, _d, inf = adapter.step({"actions": a})
            tt = inf["pre_reset_telemetry"]
            for j in range(restore_count):
                if not active[j]:
                    continue
                b = float(tt["bilateral_pad_contact"][j]) > .5
                bilateral_hist[j].append(float(b))
                force_hist[j].append(float(tt["summed_legal_normal_force"][j]) if b else 0.0)
                illegal_hist[j].append(float(tt["illegal"][j]))
                fall_hist[j].append(float(tt["terminated"][j]))
                if bool(inf["terminated"][j]) or bool(inf["truncated"][j]):
                    active[j] = False
                    first_termination[j] = _ + 1
        restore_rows = []
        for j, bank_idx in enumerate(restore_indices):
            legal_forces = [f for f, b in zip(force_hist[j], bilateral_hist[j]) if b > .5]
            restore_rows.append({
                "bank_index": int(bank_idx), "duration_s": len(bilateral_hist[j]) * worker.base.CONTROL_DT,
                "bilateral_survival_fraction": float(np.mean(bilateral_hist[j])),
                "bilateral_survived_0p3s": bool(active[j] and len(bilateral_hist[j]) == args.restore_steps and all(v > .5 for v in bilateral_hist[j])),
                "force_mean_on_bilateral_N": float(np.mean(legal_forces)) if legal_forces else None,
                "force_peak_N": float(max(legal_forces, default=0.0)),
                "illegal_contact": bool(any(v > .5 for v in illegal_hist[j])),
                "fall": bool(any(v > .5 for v in fall_hist[j])),
                "first_termination_step": first_termination[j],
            })
        _dump(out / "REAL_CONTACT_STATE_BANK_RESTORE_AUDIT.json", {"schema": "S2Q_Q0_STATE_BANK_RESTORE_AUDIT_V1", "bank_size": len(candidates), "restore_steps": args.restore_steps, "restore_duration_s": args.restore_steps * worker.base.CONTROL_DT, "rows": restore_rows, "bilateral_survival_fraction_mean": float(np.mean([r["bilateral_survival_fraction"] for r in restore_rows])), "all_states_survive_0p3s": bool(all(r["bilateral_survived_0p3s"] for r in restore_rows)), "any_illegal": bool(any(r["illegal_contact"] for r in restore_rows)), "any_fall": bool(any(r["fall"] for r in restore_rows)), "ppo_updates_executed": 0})
        result = {"status": "PASS" if all(r["bilateral_survived_0p3s"] and not r["illegal_contact"] and not r["fall"] for r in restore_rows) else "FAIL", "bank": str((out / "REAL_CONTACT_STATE_BANK.npz").resolve()), "manifest": str((out / "REAL_CONTACT_STATE_BANK.json").resolve()), "restore_audit": str((out / "REAL_CONTACT_STATE_BANK_RESTORE_AUDIT.json").resolve()), "ppo_updates_executed": 0}
        _dump(out / "Q0_RESULT.json", result)
        return result
    finally:
        if env is not None:
            env.close()
        try:
            worker.base.s1.simulation_app.close()
        except Exception:
            pass


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(run_q0(args), indent=2), flush=True)
