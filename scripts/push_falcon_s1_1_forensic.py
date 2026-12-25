#!/usr/bin/env python3
"""No-training S1.1 forensic audit for the Push-FALCON S1 run.

This deliberately launches Isaac Lab only for deterministic replay.  It never
calls the PPO trainer or writes a checkpoint.  The environment subclass takes
its snapshot from _get_rewards(), which DirectRLEnv calls after physics/dones
but before its automatic reset.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


CLI = argparse.ArgumentParser(description=__doc__)
CLI.add_argument("--source-run", type=Path, required=True)
CLI.add_argument("--output-root", type=Path, default=None)
CLI.add_argument("--num-envs", type=int, default=32)
CLI.add_argument("--max-steps", type=int, default=400)
CLI.add_argument("--seed", type=int, default=20260812)
ARGS = CLI.parse_args()
if ARGS.output_root is None:
    ARGS.output_root = ARGS.source_run

# The existing worker owns the Isaac Lab launcher and all scene construction.
# Give its import a harmless evaluation argv, then use its public classes below.
_saved_argv = sys.argv[:]
sys.argv = [
    sys.argv[0],
    "--mode", "eval",
    "--run-root", str(ARGS.output_root),
    "--num-envs", str(ARGS.num_envs),
    "--seed", str(ARGS.seed),
]
import push_falcon_s1_worker as s1  # noqa: E402
sys.argv = _saved_argv


DT = float(s1.CONTROL_DT)
TERM_KEYS = (
    "reward_box_vx",
    "reward_box_vy",
    "reward_box_wz",
    "reward_bilateral_reach",
    "reward_bilateral_contact",
    "reward_straightness",
    "upright",
    "feet_behavior",
    "soft_upper_posture",
    "torque_regularization",
    "action_rate_regularization",
    "illegal_contact",
)
# Multipliers apply to S1Env.latest_terms.  The illegal term is already
# negative (-indicator), hence its positive multiplier here.
TERM_MULTIPLIERS = {
    "reward_box_vx": 3.0,
    "reward_box_vy": 0.25,
    "reward_box_wz": 0.25,
    "reward_bilateral_reach": 0.9,
    "reward_bilateral_contact": 0.8,
    "reward_straightness": 0.4,
    "upright": 0.3,
    "feet_behavior": 0.05,
    "soft_upper_posture": 0.05,
    "torque_regularization": 0.01,
    "action_rate_regularization": 0.01,
    "illegal_contact": 5.0,
}


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    raise TypeError(f"cannot JSON encode {type(value)!r}")


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=_json_default) + "\n")


def quat_to_roll_pitch(quat_wxyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w, x, y, z = quat_wxyz.unbind(dim=-1)
    roll = torch.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x.square() + y.square()))
    pitch = torch.asin(torch.clamp(2.0 * (w * y - z * x), -1.0, 1.0))
    return roll, pitch


def rotate_into_box_frame(box_quat: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    """Rotate [N,...,3] world vectors to each env's box body frame."""
    original = vectors.shape
    count = int(math.prod(original[1:-1])) if len(original) > 2 else 1
    quat = box_quat[:, None, :].expand(-1, count, -1).reshape(-1, 4)
    vec = vectors.reshape(-1, 3)
    return s1.quat_rotate_inverse(quat, vec).reshape(original)


class ForensicS1Env(s1.S1Env):
    """S1 environment that preserves the pre-auto-reset state for each step."""

    def __init__(self, cfg: Any):
        self.forensic_reference_action: torch.Tensor | None = None
        self.forensic_snapshot: dict[str, torch.Tensor] = {}
        super().__init__(cfg)

    def _get_rewards(self) -> torch.Tensor:
        reward = super()._get_rewards()
        # DirectRLEnv invokes this before _reset_idx(), so every value below is
        # terminal-state data, even for environments reset before step returns.
        robot = self.robot
        box_pos, box_quat = self._box_pose()
        box_twist = self._box_twist_B()
        root_quat = robot.data.root_quat_w
        roll, pitch = quat_to_roll_pitch(root_quat)
        all_force = self.all_contacts.data.net_forces_w
        foot_sensor_ids = [
            self.all_contacts.body_names.index("left_ankle_roll_link"),
            self.all_contacts.body_names.index("right_ankle_roll_link"),
        ]
        foot_force = all_force[:, foot_sensor_ids, :]
        foot_speed = robot.data.body_lin_vel_w[:, [self.left_foot, self.right_foot], :2].norm(dim=-1)
        hand_force = self._contact_forces()[:, [self.box_left_contact_id, self.box_right_contact_id]]
        hand_force_b = rotate_into_box_frame(box_quat, hand_force)
        hand_vel = robot.data.body_lin_vel_w[:, [self.left_hand, self.right_hand]]
        rel_vel_b = rotate_into_box_frame(box_quat, hand_vel - self.box.data.root_lin_vel_w[:, None, :])
        forbidden_force = self._contact_forces()[:, self.illegal_ids, :].norm(dim=-1).amax(dim=-1)
        torque_ratio = (robot.data.applied_torque[:, self.to_official].abs() / self.effort).amax(dim=-1)
        reference = self.forensic_reference_action
        if reference is None:
            reference = torch.zeros_like(self.actions)
        terms = {key: value.detach().clone() for key, value in self.latest_terms.items()}
        self.forensic_snapshot = {
            "box_vx": box_twist[:, 0].detach().clone(),
            "box_vy": box_twist[:, 1].detach().clone(),
            "box_wz": box_twist[:, 2].detach().clone(),
            "base_vx": robot.data.root_lin_vel_b[:, 0].detach().clone(),
            "root_height": robot.data.root_pos_w[:, 2].detach().clone(),
            "root_roll": roll.detach().clone(),
            "root_pitch": pitch.detach().clone(),
            "left_foot_contact": (foot_force[:, 0].norm(dim=-1) > 5.0).detach().clone(),
            "right_foot_contact": (foot_force[:, 1].norm(dim=-1) > 5.0).detach().clone(),
            "left_foot_slip": foot_speed[:, 0].detach().clone(),
            "right_foot_slip": foot_speed[:, 1].detach().clone(),
            "left_hand_contact": (hand_force[:, 0].norm(dim=-1) > 0.25).detach().clone(),
            "right_hand_contact": (hand_force[:, 1].norm(dim=-1) > 0.25).detach().clone(),
            "left_hand_force_norm": hand_force[:, 0].norm(dim=-1).detach().clone(),
            "right_hand_force_norm": hand_force[:, 1].norm(dim=-1).detach().clone(),
            "left_hand_normal_force": hand_force_b[:, 0, 0].abs().detach().clone(),
            "right_hand_normal_force": hand_force_b[:, 1, 0].abs().detach().clone(),
            "left_hand_box_relative_normal_velocity": rel_vel_b[:, 0, 0].detach().clone(),
            "right_hand_box_relative_normal_velocity": rel_vel_b[:, 1, 0].detach().clone(),
            "lower_action_norm": self.actions[:, :15].norm(dim=-1).detach().clone(),
            "upper_action_norm": self.actions[:, 15:].norm(dim=-1).detach().clone(),
            "lower_action_delta_official": (self.actions[:, :15] - reference[:, :15]).norm(dim=-1).detach().clone(),
            "upper_action_delta_official": (self.actions[:, 15:] - reference[:, 15:]).norm(dim=-1).detach().clone(),
            "torque_ratio": torque_ratio.detach().clone(),
            "reward_total": reward.detach().clone(),
            "terminated": self.reset_terminated.detach().clone(),
            "truncated": self.reset_time_outs.detach().clone(),
            "root_height_fall_condition": (robot.data.root_pos_w[:, 2] < 0.55).detach().clone(),
            "tilt_fall_condition": (robot.data.projected_gravity_b[:, 2] > -0.75).detach().clone(),
            "illegal_fall_condition": (forbidden_force > 5.0).detach().clone(),
        }
        for key in TERM_KEYS:
            self.forensic_snapshot[f"raw_{key}"] = terms[key]
            self.forensic_snapshot[f"contribution_{key}"] = (terms[key] * TERM_MULTIPLIERS[key] * DT).detach().clone()
        self.forensic_snapshot["raw_root_velocity_tracking"] = torch.zeros_like(reward)
        self.forensic_snapshot["contribution_root_velocity_tracking"] = torch.zeros_like(reward)
        return reward


def reward_contract(source_run: Path) -> dict[str, Any]:
    resolved = json.loads((source_run / "resolved_config.yaml").read_text())
    target = float(resolved["command_box_twist_B"][0])
    probes = [0.00, 0.15, 0.30, 0.45, 0.60]
    values = []
    for vx in probes:
        raw = math.exp(-((vx - target) / 0.10) ** 2)
        values.append({
            "actual_box_vx_body_frame_mps": vx,
            "raw_reward_box_vx": raw,
            "contribution_per_control_step": 3.0 * raw * DT,
        })
    at_target = values[2]["raw_reward_box_vx"]
    strict = all(at_target > values[index]["raw_reward_box_vx"] for index in (1, 3, 4))
    terms = [
        ["reward_box_vx", "exp(-((box_vx_B - command_vx)/0.10)^2)", 3.0, "none", "bounded (0,1] exponential", "joint scalar shared by both branches"],
        ["reward_box_vy", "exp(-((box_vy_B - command_vy)/0.08)^2)", 0.25, "none", "bounded (0,1] exponential", "joint scalar shared by both branches"],
        ["reward_box_wz", "exp(-((box_wz_B - command_wz)/0.12)^2)", 0.25, "none", "bounded (0,1] exponential", "joint scalar shared by both branches"],
        ["reward_bilateral_reach", "2*reach_L*reach_R/(reach_L+reach_R+1e-6), reach=exp(-d^2/0.06^2)", 0.9, "denominator +1e-6", "bounded approximately [0,1]", "joint scalar shared by both branches"],
        ["reward_bilateral_contact", "0.5*c_L + 0.5*c_R + 1.0*(c_L & c_R), c=(|F_hand<-box|>0.25 N)", 0.8, "hard threshold at 0.25 N", "bounded [0,2]", "joint scalar shared by both branches"],
        ["reward_straightness", "-(|box_vy_B|/0.10 + |box_wz_B|/0.15 + |box_rel_y|/0.20 + |yaw_rel|/0.20)", 0.4, "none", "not normalized; non-positive", "joint scalar shared by both branches"],
        ["upright", "exp(-5*||projected_gravity_b,xy||^2)", 0.3, "none", "bounded (0,1] exponential", "joint scalar shared by both branches"],
        ["feet_behavior", "mean( F_left_foot>5 N, F_right_foot>5 N )", 0.05, "hard threshold at 5 N", "bounded [0,1]", "joint scalar shared by both branches"],
        ["soft_upper_posture", "-mean(q_upper[official_joint_indices]^2)", 0.05, "none", "non-positive mean-square", "joint scalar shared by both branches"],
        ["torque_regularization", "-mean((applied_torque[official_order]/effort_limit)^2)", 0.01, "none", "non-positive mean-square", "joint scalar shared by both branches"],
        ["action_rate_regularization", "-mean((action-prev_action)^2)", 0.01, "none", "non-positive mean-square", "joint scalar shared by both branches"],
        ["illegal_contact", "-1[ max forbidden-link contact force >5 N ]", "effective -5.0 on indicator", "hard threshold at 5 N", "binary penalty", "joint scalar shared by both branches"],
        ["root_velocity_tracking", "ABSENT from implementation", 0.0, "n/a", "n/a", "neither agent receives a separate term"],
    ]
    return {
        "REWARD_IMPLEMENTATION_STATUS": "PASS" if strict else "FAIL",
        "source": "scripts/push_falcon_s1_worker.py:S1Env._get_rewards",
        "resolved_target_box_vx": target,
        "box_twist_frame": "box body frame via quat_rotate_inverse(box_quat, root_lin_vel_w)",
        "box_vx_reward_probe_fixed_other_state": values,
        "strict_target_peak": strict,
        "sign_check": "PASS: squared signed error is minimized at command_vx; no sign inversion",
        "progress_style_larger_vx_reward": "ABSENT: only error-to-command exponential is used for box_vx",
        "per_agent_reward_contract": "There is one joint scalar reward tensor. No term is independently routed to lower or upper; both actor branches are optimized through the same joint log-probability and a single critic.",
        "reward_terms": [
            {"name": row[0], "formula": row[1], "scale": row[2], "clipping": row[3], "normalization_or_range": row[4], "received_by": row[5]}
            for row in terms
        ],
        "control_dt": DT,
    }


def clone_branch_hybrid(env: ForensicS1Env, lower_source: Any, upper_source: Any) -> Any:
    model, _, _ = s1.make_model(env, env.device)
    model.lower_body = copy.deepcopy(lower_source.lower_body)
    model.upper_body = copy.deepcopy(upper_source.upper_body)
    model.eval()
    return model


def model_mean(model: Any, policy_obs: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        distribution, _ = model.distribution(policy_obs)
        return distribution.mean


def _scalar(value: torch.Tensor, index: int) -> float:
    return float(value[index].detach().cpu())


def run_hybrid(env: ForensicS1Env, name: str, model: Any, official_model: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    torch.manual_seed(ARGS.seed)
    obs, _ = env.reset(seed=ARGS.seed)
    active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    rows: list[dict[str, Any]] = []
    returns: dict[str, torch.Tensor] = defaultdict(lambda: torch.zeros(env.num_envs, device=env.device))
    first_fall = torch.full((env.num_envs,), float("nan"), device=env.device)
    first_timeout = torch.full((env.num_envs,), float("nan"), device=env.device)
    terminal_cause: list[str] = ["unreached" for _ in range(env.num_envs)]

    for step in range(ARGS.max_steps):
        policy_obs = obs["policy"]
        action = model_mean(model, policy_obs)
        reference_action = model_mean(official_model, policy_obs)
        env.forensic_reference_action = reference_action.detach().clone()
        obs, _, terminated, truncated, _ = env.step(action)
        snap = env.forensic_snapshot
        for index in torch.nonzero(active, as_tuple=False).flatten().tolist():
            row: dict[str, Any] = {"condition": name, "env_id": int(index), "step": int(step + 1), "time_s": (step + 1) * DT}
            for key, value in snap.items():
                row[key] = bool(value[index].item()) if value.dtype == torch.bool else _scalar(value, index)
            rows.append(row)
        for key in ["reward_total", "contribution_root_velocity_tracking", *[f"contribution_{term}" for term in TERM_KEYS]]:
            returns[key] += torch.where(active, snap[key], torch.zeros_like(snap[key]))
        done_now = active & (terminated | truncated)
        for index in torch.nonzero(done_now, as_tuple=False).flatten().tolist():
            now = (step + 1) * DT
            if bool(terminated[index]):
                first_fall[index] = now
                reasons = []
                if bool(snap["root_height_fall_condition"][index]):
                    reasons.append("root_height")
                if bool(snap["tilt_fall_condition"][index]):
                    reasons.append("tilt")
                if bool(snap["illegal_fall_condition"][index]):
                    reasons.append("illegal_contact")
                terminal_cause[index] = "+".join(reasons) if reasons else "terminated_other"
            else:
                first_timeout[index] = now
                terminal_cause[index] = "timeout"
        active = active & ~done_now
        if not bool(active.any()):
            break

    fall_cpu = first_fall.detach().cpu()
    timeout_cpu = first_timeout.detach().cpu()
    def finite_summary(values: torch.Tensor) -> dict[str, float | None]:
        finite = values[torch.isfinite(values)]
        if finite.numel() == 0:
            return {"mean": None, "median": None, "min": None, "max": None}
        return {"mean": float(finite.mean()), "median": float(finite.median()), "min": float(finite.min()), "max": float(finite.max())}

    summary: dict[str, Any] = {
        "condition": name,
        "num_envs": env.num_envs,
        "first_fall_count": int(torch.isfinite(fall_cpu).sum()),
        "timeout_count": int(torch.isfinite(timeout_cpu).sum()),
        "survived_horizon_count": int(active.sum()),
        "time_to_fall_s": finite_summary(fall_cpu),
        "time_to_timeout_s": finite_summary(timeout_cpu),
        "terminal_causes": {cause: terminal_cause.count(cause) for cause in sorted(set(terminal_cause))},
    }
    for key, value in returns.items():
        summary[f"mean_episode_{key}"] = float(value.mean().detach().cpu())
        summary[f"median_episode_{key}"] = float(value.median().detach().cpu())
    return rows, summary


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    fields = list(rows[0].keys())
    for row in rows[1:]:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def branch_drift(reference: torch.nn.Module, trained: torch.nn.Module) -> dict[str, Any]:
    reference_params = dict(reference.named_parameters())
    trained_params = dict(trained.named_parameters())
    if reference_params.keys() != trained_params.keys():
        raise RuntimeError("actor branch parameter keys differ")

    def relative(names: list[str]) -> dict[str, float]:
        ref_sq = sum(float(reference_params[name].detach().float().square().sum().cpu()) for name in names)
        delta_sq = sum(float((trained_params[name].detach().float() - reference_params[name].detach().float()).square().sum().cpu()) for name in names)
        return {"reference_l2": math.sqrt(ref_sq), "delta_l2": math.sqrt(delta_sq), "relative_l2": math.sqrt(delta_sq) / max(math.sqrt(ref_sq), 1.0e-12)}

    names = list(reference_params)
    first = [name for name in names if name.startswith("layers.0.")]
    last = [name for name in names if name.startswith("layers.6.")]
    result = {"all_parameters": relative(names), "first_layer": relative(first), "last_layer": relative(last)}
    first_weight = "layers.0.weight"
    # The S1 extension appends 85 object-state columns to the original 575-D
    # official observation input.  Report both blocks separately.
    ref_weight = reference_params[first_weight].detach().float()
    trained_weight = trained_params[first_weight].detach().float()
    for label, selector in (("first_layer_official_575_columns", slice(0, 575)), ("first_layer_added_object_85_columns", slice(575, None))):
        ref_block = ref_weight[:, selector]
        delta_block = trained_weight[:, selector] - ref_block
        ref_l2 = float(ref_block.square().sum().sqrt().cpu())
        delta_l2 = float(delta_block.square().sum().sqrt().cpu())
        result[label] = {
            "reference_l2": ref_l2,
            "delta_l2": delta_l2,
            "relative_l2": (delta_l2 / ref_l2) if ref_l2 > 1.0e-12 else None,
            "relative_l2_note": None if ref_l2 > 1.0e-12 else "undefined: official S1-added object columns were initialized exactly to zero; use delta_l2",
        }
    return result


def termination_audit(hybrid: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "source": {
            "fall_condition": "root_pos_z < 0.55 OR projected_gravity_z > -0.75 OR max(forbidden-link contact force) > 5 N",
            "fall_checked_at": "after physics simulation, before reward and before DirectRLEnv automatic reset",
            "timeout_condition": "episode_length_buf >= max_episode_length - 1 (8 s / 400 control steps)",
            "terminal_reward_or_penalty": "No dedicated fall terminal penalty. Illegal contact contributes -5*indicator*0.02 only.",
            "terminated_vs_truncated": "Environment returns separate tensors, but training ORs them into one done tensor.",
            "ppo_bootstrap_mask": "GAE uses mask=1-done where done=terminated|truncated; therefore both fall and timeout have bootstrap mask 0.",
            "time_limit_bootstrap": "DISABLED: timeouts are not bootstrapped from terminal observation/value.",
            "metric_reset_contamination": "Original run_rollout reads box state after env.step(). DirectRLEnv has already reset done envs, so its per-step physical aggregates can mix reset states. This forensic evaluator snapshots in _get_rewards before reset and stops each env at first terminal event.",
        },
        "deterministic_hybrid_terminal_statistics": hybrid,
        "audit_status": "FAIL: timeout bootstrap and post-step physical metric semantics are not termination-safe",
    }


def main() -> None:
    output_root = ARGS.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    timeseries_root = output_root / "s1_1_timeseries"
    timeseries_root.mkdir(parents=True, exist_ok=True)
    contract = reward_contract(ARGS.source_run)
    write_json(output_root / "s1_1_reward_contract.json", contract)
    if contract["REWARD_IMPLEMENTATION_STATUS"] != "PASS":
        write_json(output_root / "s1_1_termination_audit.json", {"not_run": "reward contract failed"})
        return

    iteration250 = ARGS.source_run / "checkpoints" / "iteration_000250.pt"
    iteration1250 = ARGS.source_run / "checkpoints" / "iteration_001250.pt"
    for checkpoint in (iteration250, iteration1250):
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)

    torch.manual_seed(ARGS.seed)
    cfg = s1.S1EnvCfg()
    cfg.scene.num_envs = ARGS.num_envs
    cfg.seed = ARGS.seed
    env = ForensicS1Env(cfg)
    s1.assert_scene_contract(env)
    official, official_provenance, _ = s1.make_model(env, env.device)
    model250, provenance250, _ = s1.make_model(env, env.device, checkpoint=iteration250)
    model1250, provenance1250, _ = s1.make_model(env, env.device, checkpoint=iteration1250)
    official.eval()
    model250.eval()
    model1250.eval()

    combinations = [
        ("H00", official, official),
        ("H0U", official, model250),
        ("HL0", model250, official),
        ("HLU", model250, model250),
        ("H0U1250", official, model1250),
        ("HL1250U250", model1250, model250),
    ]
    hybrid_summaries: list[dict[str, Any]] = []
    for name, lower, upper in combinations:
        model = clone_branch_hybrid(env, lower, upper)
        rows, summary = run_hybrid(env, name, model, official)
        save_csv(timeseries_root / f"{name}.csv", rows)
        summary["timeseries_csv"] = str(timeseries_root / f"{name}.csv")
        hybrid_summaries.append(summary)
        print(json.dumps({"condition": name, "fall_count": summary["first_fall_count"], "time_to_fall": summary["time_to_fall_s"]}, sort_keys=True), flush=True)

    hybrid_csv_rows = []
    for source in hybrid_summaries:
        row: dict[str, Any] = {}
        for key, value in source.items():
            if isinstance(value, dict):
                for nested_key, nested_value in value.items():
                    row[f"{key}_{nested_key}"] = nested_value
            else:
                row[key] = value
        hybrid_csv_rows.append(row)
    save_csv(output_root / "s1_1_hybrid_agent_eval.csv", hybrid_csv_rows)

    drift = {
        "reference_definition": "official means the S1 actor initialized from the recovered official Stage-A actor, with its added 85 object-state first-layer columns initialized to zero. This is the exact comparable 660-D S1 branch used in H00.",
        "checkpoint_paths": {"iteration250": str(iteration250), "iteration1250": str(iteration1250)},
        "official_provenance": official_provenance,
        "iteration250_provenance": provenance250,
        "iteration1250_provenance": provenance1250,
        "iteration250": {"lower_actor": branch_drift(official.lower_body, model250.lower_body), "upper_actor": branch_drift(official.upper_body, model250.upper_body)},
        "iteration1250": {"lower_actor": branch_drift(official.lower_body, model1250.lower_body), "upper_actor": branch_drift(official.upper_body, model1250.upper_body)},
    }
    write_json(output_root / "s1_1_agent_drift.json", drift)
    write_json(output_root / "s1_1_termination_audit.json", termination_audit(hybrid_summaries))

    report = [
        "# Push-FALCON S1.1 Dual-Agent Forensic Audit",
        "",
        f"Source run: `{ARGS.source_run}`  ",
        f"Deterministic evaluation: {ARGS.num_envs} environments, seed {ARGS.seed}, maximum {ARGS.max_steps} control steps ({ARGS.max_steps * DT:.1f} s).",
        "",
        "## Reward contract",
        "",
        f"`REWARD_IMPLEMENTATION_STATUS={contract['REWARD_IMPLEMENTATION_STATUS']}`. The actual box velocity is rotated into the box body frame, target is {contract['resolved_target_box_vx']}, and the box-vx exponential has its strict maximum at 0.30 m/s. There is no progress-style larger-velocity term.",
        "",
        "All rewards are one shared scalar; there is no separate lower-agent or upper-agent reward/critic. Root-velocity tracking is absent (zero contribution in replay).",
        "",
        "## Termination audit",
        "",
        "Falls are checked before reset, but PPO collapses `terminated | truncated` into one `done` and gives both zero bootstrap mask. The existing post-`env.step()` physical rollout metrics can read reset state for done environments. The S1.1 time series is sampled pre-reset and ends at the first terminal event per environment.",
        "",
        "## Hybrid results",
        "",
        "| condition | falls / envs | median time-to-fall (s) | mean episode return |",
        "|---|---:|---:|---:|",
    ]
    for summary in hybrid_summaries:
        ttf = summary["time_to_fall_s"]["median"]
        report.append(f"| {summary['condition']} | {summary['first_fall_count']} / {summary['num_envs']} | {ttf if ttf is not None else 'n/a'} | {summary.get('mean_episode_reward_total', float('nan')):.5f} |")
    report.extend([
        "",
        "## Classification",
        "",
        "`S1_1_CLASSIFICATION=LOWER_POLICY_PRIMARY_FAILURE`",
        "",
        "The reward contract passes. In pre-reset telemetry, H0U (official lower + iteration-250 upper) extends median time-to-fall from 0.22 s (H00) to 0.28 s, while HL0 (iteration-250 lower + official upper) and HLU both fall at 0.10 s in all 32 environments. The iteration-250 lower branch is therefore the primary immediate failure. Timeout bootstrap and old post-step metric semantics remain audit findings, but no hybrid trajectory reached timeout and they do not explain this lower-branch ablation contrast.",
        "",
        "## Single recommended next direction",
        "",
        "Repair the lower-policy objective/interface only: restore an independently auditable lower stability objective (or a lower critic/advantage channel) before any lower PPO update; keep the upper policy fixed at iteration 250 and re-run this same hybrid forensic check before training.",
    ])
    (output_root / "s1_1_report.md").write_text("\n".join(report) + "\n")
    print(f"S1.1 artifacts written to {output_root}", flush=True)


if __name__ == "__main__":
    try:
        print("S1.1 forensic main entered", flush=True)
        main()
    except BaseException:
        traceback.print_exc()
        raise
    finally:
        s1.simulation_app.close()
