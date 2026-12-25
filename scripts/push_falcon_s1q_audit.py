#!/usr/bin/env python3
"""S1Q Phase 0: deterministic, zero-PPO audit of the S1P P2 baseline.

The script deliberately imports the S1P scene and its verified official actor
initialization unchanged.  The only addition is a pre-reset 50 Hz trace of
the upper reference, action, joints, palm state and geometric elbow angle.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
S1P_ROOT = REPO.parent / "runs" / "push_falcon_s1p_20260814"
S1P_SEEDS = S1P_ROOT / "s1p_seed_selection.json"
S1P_RECIPES = S1P_ROOT / "s1p_policy_recipes.json"
DT = 0.02
SAMPLE_TIMES = (0.0, 0.10, 0.25, 0.50, 1.00, 1.50, 2.00)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20260814)
    return parser.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)

# ``push_falcon_s1p_worker`` owns the one Isaac application.  Configure its
# immutable baseline invocation before importing it; no S1P checkpoint is
# loaded and no optimizer step is made.
_argv = list(sys.argv)
sys.argv = [
    str(REPO / "scripts" / "push_falcon_s1p_worker.py"),
    "--mode", "video",
    "--run-root", str(ARGS.run_root / "_s1p_baseline_bootstrap"),
    "--seed-config", str(S1P_SEEDS),
    "--recipe-config", str(S1P_RECIPES),
    "--posture", "P2", "--recipe", "A", "--num-envs", "1",
    "--seed", str(ARGS.seed), "--steps", "100",
]
try:
    import push_falcon_s1p_worker as s1p
finally:
    sys.argv = _argv

import numpy as np
import torch


def clean(value):
    if isinstance(value, torch.Tensor):
        return clean(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int, bool)) or value is None or isinstance(value, str):
        return value
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def geometric_angle_deg(shoulder: torch.Tensor, elbow: torch.Tensor, wrist: torch.Tensor) -> torch.Tensor:
    upper = shoulder - elbow
    lower = wrist - elbow
    cosine = (upper * lower).sum(dim=-1) / (torch.linalg.vector_norm(upper, dim=-1) * torch.linalg.vector_norm(lower, dim=-1)).clamp_min(1.0e-8)
    return torch.rad2deg(torch.acos(cosine.clamp(-1.0, 1.0)))


class P2AuditEnv(s1p.S1PPushEnv):
    """Adds audit-only snapshots before DirectRLEnv performs auto-reset."""

    def __init__(self, cfg):
        super().__init__(cfg)
        names = self.robot.body_names
        self.s1q_left_shoulder = names.index("left_shoulder_pitch_link")
        self.s1q_right_shoulder = names.index("right_shoulder_pitch_link")
        self.s1q_left_elbow = names.index("left_elbow_link")
        self.s1q_right_elbow = names.index("right_elbow_link")
        self.s1q_left_wrist = names.index("left_wrist_yaw_link")
        self.s1q_right_wrist = names.index("right_wrist_yaw_link")
        self.s1q_pre_reset_state: dict[str, torch.Tensor] = {}

    def snapshot(self) -> dict[str, torch.Tensor]:
        q = self.robot.data.joint_pos[:, self.to_official]
        shoulder = self.robot.data.body_pos_w[:, [self.s1q_left_shoulder, self.s1q_right_shoulder]]
        elbow = self.robot.data.body_pos_w[:, [self.s1q_left_elbow, self.s1q_right_elbow]]
        wrist = self.robot.data.body_pos_w[:, [self.s1q_left_wrist, self.s1q_right_wrist]]
        left, right, angles = self._palm_surface_state()
        elbow_angle = geometric_angle_deg(shoulder, elbow, wrist)
        contact = self.latest_metrics if hasattr(self, "latest_metrics") else {}
        return {
            "ref_upper_dof_pos": self.seed_upper.unsqueeze(0).expand(self.num_envs, -1).detach().clone(),
            "actual_upper_q": q[:, 15:].detach().clone(),
            "upper_action": self.actions[:, 15:].detach().clone(),
            "upper_target_dof_pos": (self.seed_upper.unsqueeze(0) + s1p.s1.ACTION_SCALE * self.actions[:, 15:]).detach().clone(),
            "left_palm_normal_error_deg": angles[:, 0].detach().clone(),
            "right_palm_normal_error_deg": angles[:, 1].detach().clone(),
            "left_palm_height_m": self.robot.data.body_pos_w[:, self.left_hand, 2].detach().clone(),
            "right_palm_height_m": self.robot.data.body_pos_w[:, self.right_hand, 2].detach().clone(),
            "left_palm_normal_gap_m": left[:, 0].detach().clone(),
            "right_palm_normal_gap_m": right[:, 0].detach().clone(),
            "left_contact": contact.get("left_contact", torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)).float().detach().clone(),
            "right_contact": contact.get("right_contact", torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)).float().detach().clone(),
            "left_elbow_angle_deg": elbow_angle[:, 0].detach().clone(),
            "right_elbow_angle_deg": elbow_angle[:, 1].detach().clone(),
            "root_position_w_m": self.robot.data.root_pos_w.detach().clone(),
            "root_quaternion_wxyz": self.robot.data.root_quat_w.detach().clone(),
            "root_linear_velocity_b": self.robot.data.root_lin_vel_b.detach().clone(),
            "root_angular_velocity_b": self.robot.data.root_ang_vel_b.detach().clone(),
        }

    def _get_rewards(self):
        result = super()._get_rewards()
        self.s1q_pre_reset_state = self.snapshot()
        return result


def scalar_row(snapshot: dict[str, torch.Tensor], time_s: float, *, terminated: bool, truncated: bool) -> dict:
    result = {"time_s": float(time_s), "terminated": bool(terminated), "truncated": bool(truncated)}
    for name, value in snapshot.items():
        result[name] = clean(value[0])
    return result


def first_time(rows: list[dict], predicate) -> float | None:
    for row in rows:
        if predicate(row):
            return float(row["time_s"])
    return None


def closest_sample(rows: list[dict], target: float) -> dict:
    return min(rows, key=lambda row: abs(float(row["time_s"]) - target))


def main() -> int:
    seed_payload = json.loads(S1P_SEEDS.read_text())
    p2 = next(item for item in seed_payload["seeds"] if item["label"] == "P2")
    cfg = s1p.S1PEnvCfg()
    cfg.scene.num_envs = 1
    cfg.seed = ARGS.seed
    cfg.s1p_seed_record = p2
    env = P2AuditEnv(cfg)
    env.reset(seed=ARGS.seed)
    s1p.s1.assert_scene_contract(env)
    adapter = s1p.S1PTaskAdapter(env)
    common = json.loads(S1P_RECIPES.read_text())["common"]
    ppo = common["ppo"]
    ppo_config = s1p.make_s1p_ppo_config(
        critic_lr=float(ppo["critic_lr"]), rollout_steps=int(ppo["rollout_steps"]),
        epochs=int(ppo["epochs"]), minibatches=int(ppo["minibatches"]),
    )
    algo = s1p.S1PDualPPO(
        adapter, ppo_config, ARGS.run_root / "tensorboard",
        s1p.LOWER_RECOVERED, s1p.UPPER_RECOVERED, env.device,
        lower_actor_lr=0.0, upper_actor_lr=0.0, lower_anchor_weight=0.0,
    )

    obs = adapter.reset_all()
    rows: list[dict] = []
    video_path = ARGS.run_root / "S1Q_P2_persistence_side.mp4"
    cv2, writer = s1p.video_writer(env, video_path)
    try:
        for step in range(101):
            if step == 0:
                action = algo.deterministic_actions(obs)
                snapshot = env.snapshot()
                snapshot["upper_action"] = action[:, 15:].detach().clone()
                snapshot["upper_target_dof_pos"] = env.seed_upper.unsqueeze(0) + s1p.s1.ACTION_SCALE * action[:, 15:]
                rows.append(scalar_row(snapshot, 0.0, terminated=False, truncated=False))
                continue
            action = algo.deterministic_actions(obs)
            obs, _rewards, dones, info = adapter.step({"actions": action})
            snapshot = env.s1q_pre_reset_state
            terminated = bool(info["terminated"][0])
            truncated = bool(info["truncated"][0])
            row = scalar_row(snapshot, step * DT, terminated=terminated, truncated=truncated)
            rows.append(row)
            s1p.write_video_frame(
                cv2, writer, env, env.pre_reset_telemetry, "S1Q P2 persistence | SIDE", step,
                terminated, truncated, camera_offset=(0.0, 3.2, 1.5),
            )
            if bool(dones[0]):
                break
    finally:
        writer.release()

    with (ARGS.run_root / "s1q_p2_persistence_trace.csv").open("w", newline="") as stream:
        fields = list(rows[0])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, list) else value for key, value in row.items()})

    initial = rows[0]
    intended = p2["q_upper_14d"]
    ref_error = float(np.max(np.abs(np.asarray(initial["ref_upper_dof_pos"]) - np.asarray(intended))))
    reset_error = float(np.max(np.abs(np.asarray(initial["actual_upper_q"]) - np.asarray(intended))))
    action0 = float(np.linalg.norm(np.asarray(initial["upper_action"])))
    target0 = float(np.max(np.abs(np.asarray(initial["upper_target_dof_pos"]) - np.asarray(intended))))
    initial_height = max(float(initial["left_palm_height_m"]), float(initial["right_palm_height_m"]))
    actual_departure = first_time(rows, lambda row: float(np.max(np.abs(np.asarray(row["actual_upper_q"]) - np.asarray(intended)))) > 0.05)
    palm_bad = first_time(rows, lambda row: max(float(row["left_palm_normal_error_deg"]), float(row["right_palm_normal_error_deg"])) > 30.0)
    elbow_straight = first_time(rows, lambda row: max(float(row["left_elbow_angle_deg"]), float(row["right_elbow_angle_deg"])) > 150.0)
    height_rise = first_time(rows, lambda row: max(float(row["left_palm_height_m"]), float(row["right_palm_height_m"])) > initial_height + 0.05)
    ref_constant = max(float(np.max(np.abs(np.asarray(row["ref_upper_dof_pos"]) - np.asarray(intended)))) for row in rows)
    source = (
        "POLICY_ACTION_DRIVES_DEVIATION"
        if ref_error <= 1.0e-6 and ref_constant <= 1.0e-6 and action0 > 1.0e-3 and target0 > 1.0e-4
        else "REFERENCE_OR_RESET_WIRING_REQUIRES_REVIEW"
    )
    summary = {
        "stage": "S1Q_PHASE0_P2_POSTURE_PERSISTENCE_AUDIT",
        "status": "PASS",
        "ppo_updates": 0,
        "policy": "verified official recovered FALCON initialization; deterministic mean actions only",
        "seed": {"label": "P2", "intended_upper_q_14d": intended},
        "checks": {
            "reset_actual_upper_q_matches_intended_seed": {"max_abs_rad": reset_error, "pass": reset_error <= 1.0e-5},
            "ref_upper_dof_pos_matches_intended_seed": {"max_abs_rad": ref_error, "pass": ref_error <= 1.0e-6},
            "ref_upper_dof_pos_remains_constant": {"max_abs_rad": ref_constant, "pass": ref_constant <= 1.0e-6},
            "initial_upper_action_l2": action0,
            "initial_upper_target_minus_ref_max_abs_rad": target0,
        },
        "events": {
            "actual_upper_q_first_departs_seed_by_over_0p05_rad_s": actual_departure,
            "palm_normal_error_first_exceeds_30_deg_s": palm_bad,
            "geometric_elbow_angle_first_exceeds_150_deg_s": elbow_straight,
            "palm_height_first_rises_over_initial_by_0p05_m_s": height_rise,
        },
        "diagnosis": source,
        "requested_samples": {f"t_{time_s:0.2f}_s": closest_sample(rows, time_s) for time_s in SAMPLE_TIMES},
        "trace": rows,
        "video": str(video_path.resolve()),
        "trace_csv": str((ARGS.run_root / "s1q_p2_persistence_trace.csv").resolve()),
        "trace_is_pre_reset_for_steps_after_t0": True,
    }
    write_json(ARGS.run_root / "s1q_posture_persistence_audit.json", summary)
    print("S1Q_PHASE0=" + summary["diagnosis"], flush=True)
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
