#!/usr/bin/env python3
"""S2X V8 read-only oracle/teacher root-cause gate.

No optimizer, PPO update, or checkpoint write is performed.  The script
reuses the V8 adapter and Isaac-Lab lifecycle from ``s2x_v8_eval_retry1`` and
only writes diagnostic trajectories/videos.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "scripts/s2x_v8_eval_retry1.py"
RUN = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v8_front_goal_reproduction_20260824_retry1").resolve()
OUT = RUN / "learning_root_cause_gate_20260824"
SEED = 20260824
SECONDS = 10.0


def load_base():
    # The base evaluator parses arguments at import.  Supply harmless paths;
    # its helpers are then used directly below.
    sys.argv = ["s2x_v8_eval_retry1.py", "--run-root", str(RUN),
                "--out-root", str(OUT / "base_import"), "--seconds", "10",
                "--seed", str(SEED)]
    spec = importlib.util.spec_from_file_location("s2x_v8_root_base", str(BASE))
    if spec is None or spec.loader is None:
        raise RuntimeError("BASE_EVAL_IMPORT_FAILED")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def scalar(x):
    import torch
    if isinstance(x, torch.Tensor):
        return float(x.detach().reshape(-1)[0].cpu())
    return float(x)


def run_case(m, env, actor, label, action_fn, out):
    import cv2
    import torch

    out.mkdir(parents=True, exist_ok=True)
    env.reset(seed=SEED)
    fw = cv2.VideoWriter(str(out / "GLOBAL_FRONT.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480))
    sw = cv2.VideoWriter(str(out / "GLOBAL_SIDE.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480))
    tw = cv2.VideoWriter(str(out / "GLOBAL_TOPDOWN.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (800, 600))
    if not fw.isOpened() or not sw.isOpened() or not tw.isOpened():
        raise RuntimeError(f"ORACLE_VIDEO_WRITER_FAILED:{label}")
    images, reset_snap = m.render_frames(m, env, f"{label} RESET")
    cv2.imwrite(str(out / "RESET_FRONT.png"), images[0]); cv2.imwrite(str(out / "RESET_SIDE.png"), images[1])
    obs = env._get_observations()
    rows = []
    first_contact = first_bilateral = None
    bilateral_run = 0.0; longest = 0.0; bilateral_frames = 0
    termination = None; illegal_seen = False; min_sum = float("inf")
    event = {"contact": False, "bilateral": False, "success": False, "termination": False}
    gamma = 0.995
    discounted = 0.0
    steps = int(round(SECONDS / m.CONTROL_DT))
    with torch.no_grad():
        for k in range(steps):
            raw = action_fn(obs, env)
            nxt, reward, term, trunc, _ = env.step(raw)
            t = (k + 1) * m.CONTROL_DT
            done = bool((term | trunc)[0])
            images, snap = m.render_frames(m, env, f"{label} t={t:.2f}s")
            terms = env.latest_terms
            # canonical_reward_terms are unscaled; env.step returns total*dt.
            weighted = {
                "reach": scalar(terms["reach_weighted"]),
                "push": scalar(terms["push_weighted"]),
                "alignment": scalar(terms["alignment_weighted"]),
                "action_rate_penalty": scalar(terms["command_smoothness_penalty"]),
                "object_balance_penalty": scalar(terms["object_balance_penalty"]),
                "upper_action_penalty": scalar(terms["upper_action_penalty"]),
                "total_raw_rate": scalar(terms["total"]),
            }
            buffer_reward = float(reward[0])
            discounted += (gamma ** k) * buffer_reward
            sph = env._sphere_centers()[0].detach().cpu().numpy()
            row = dict(snap)
            row.update({
                "step": k, "time_s": t,
                "raw_vx": float(raw[0, 0]), "raw_vy": float(raw[0, 1]), "raw_wz": float(raw[0, 2]),
                "physical_vx": float(env.command[0, 0]), "physical_vy": float(env.command[0, 1]), "physical_wz": float(env.command[0, 2]),
                "pusher_L_z": float(sph[0, 2]), "pusher_R_z": float(sph[1, 2]),
                "pusher_z_p2p_so_far": float(np.ptp(sph[:, 2])),
                "reward_buffer": buffer_reward,
                "discounted_return_so_far": discounted,
                **{f"reward_{k}": v for k, v in weighted.items()},
                "done": done,
            })
            rows.append(row)
            if snap["left_contact"] or snap["right_contact"]:
                if first_contact is None: first_contact = t
                if not event["contact"]:
                    cv2.imwrite(str(out / "FIRST_CONTACT_FRONT.png"), images[0]); cv2.imwrite(str(out / "FIRST_CONTACT_SIDE.png"), images[1]); event["contact"] = True
            if snap["bilateral"]:
                bilateral_frames += 1; bilateral_run += m.CONTROL_DT; longest = max(longest, bilateral_run)
                if first_bilateral is None: first_bilateral = t
                if not event["bilateral"]:
                    cv2.imwrite(str(out / "FIRST_BILATERAL_FRONT.png"), images[0]); cv2.imwrite(str(out / "FIRST_BILATERAL_SIDE.png"), images[1]); event["bilateral"] = True
            else:
                bilateral_run = 0.0
            if snap["illegal_force"] > m.ILLEGAL_TERMINATION_FORCE_N:
                illegal_seen = True
                if not (out / "FIRST_ILLEGAL_FRONT.png").exists():
                    cv2.imwrite(str(out / "FIRST_ILLEGAL_FRONT.png"), images[0]); cv2.imwrite(str(out / "FIRST_ILLEGAL_SIDE.png"), images[1])
            if not snap["left_contact"] and not snap["right_contact"]:
                ds = snap["left_distance_center"] + snap["right_distance_center"]
                if ds < min_sum:
                    min_sum = ds; cv2.imwrite(str(out / "CLOSEST_PRECONTACT_FRONT.png"), images[0]); cv2.imwrite(str(out / "CLOSEST_PRECONTACT_SIDE.png"), images[1])
            if snap["box_goal_distance"] <= .30:
                if not event["success"]:
                    cv2.imwrite(str(out / "SUCCESS_FRONT.png"), images[0]); cv2.imwrite(str(out / "SUCCESS_SIDE.png"), images[1]); event["success"] = True
            if done:
                termination = t
                cv2.imwrite(str(out / "TERMINATION_FRONT.png"), images[0]); cv2.imwrite(str(out / "TERMINATION_SIDE.png"), images[1]); event["termination"] = True
            fw.write(images[0]); sw.write(images[1]); tw.write(m.map_frame(rows, f"{label} t={t:.2f}s"))
            obs = nxt
            if done: break
    fw.release(); sw.release(); tw.release()
    with (out / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["step"]); w.writeheader(); w.writerows(rows)
    tail = rows[-min(len(rows), 250):]
    summary = {
        "label": label, "duration_s": len(rows) * m.CONTROL_DT, "termination_time_s": termination,
        "fall_or_termination": termination is not None, "illegal_contact": illegal_seen,
        "first_contact_s": first_contact, "first_bilateral_s": first_bilateral,
        "bilateral_fraction": bilateral_frames / max(len(rows), 1), "longest_true_bilateral_s": longest,
        "root_vx_last5s": float(np.mean([r["root_vx"] for r in tail])),
        "box_vx_last5s": float(np.mean([r["box_vx"] for r in tail])),
        "box_displacement_m": float(rows[-1]["box_x"] - reset_snap["box_x"]),
        "final_box_goal_distance_m": rows[-1]["box_goal_distance"],
        "ee_distance_last5s": float(np.mean([.5*(r["left_distance_center"]+r["right_distance_center"]) for r in tail])),
        "reach_last5s": float(np.mean([r["reach_raw"] for r in tail])),
        "discounted_return_1s": float(sum((gamma**i)*r["reward_buffer"] for i,r in enumerate(rows[:50]))),
        "discounted_return_full": float(discounted),
        "world_pusher_z_p2p": float(np.ptp(np.asarray([[r["pusher_L_z"],r["pusher_R_z"]] for r in rows]))),
        "front_video": str(out/"GLOBAL_FRONT.mp4"), "side_video": str(out/"GLOBAL_SIDE.mp4"), "topdown_video": str(out/"GLOBAL_TOPDOWN.mp4"),
    }
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    m = load_base()
    import torch
    torch.manual_seed(SEED); np.random.seed(SEED)
    env = m.build_env(1, "eval")
    m.install_v8_adapter(m, env)
    m.add_goal_marker(m)
    env.reset(seed=SEED)
    actor = m.load_actor(m, env, RUN / "checkpoint_update_0000.pt")[0]
    zero = torch.zeros((1, 11), device=env.device)
    def oracle(obs, env):
        a = zero.clone(); a[:, 0] = .30 / .70; return a
    def no_command(obs, env):
        return zero.clone()
    def u0_mean(obs, env):
        return actor(obs["policy"])
    cases = {
        "ORACLE_FORWARD": (oracle, "oracle_forward"),
        "ZERO": (no_command, "zero"),
        "V8_U0_MEAN": (u0_mean, "u0_mean"),
    }
    summaries = {}
    for label, (fn, folder) in cases.items():
        summaries[label] = run_case(m, env, None, label, fn, OUT / folder)
    fwd, z, u0 = summaries["ORACLE_FORWARD"], summaries["ZERO"], summaries["V8_U0_MEAN"]
    verdict = {
        "oracle_full_task_push": "PASS" if (fwd["first_contact_s"] is not None and fwd["box_displacement_m"] > .05 and fwd["discounted_return_full"] > z["discounted_return_full"] and fwd["discounted_return_full"] > u0["discounted_return_full"]) else "FAIL",
        "return_order_forward_gt_zero": fwd["discounted_return_full"] > z["discounted_return_full"],
        "return_order_forward_gt_u0": fwd["discounted_return_full"] > u0["discounted_return_full"],
    }
    result = {"cases": summaries, "verdict": verdict, "official_oracle_command": [0.30, 0.0, 0.0], "upper_residual": 0.0, "no_training": True}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ORACLE_GATE_SUMMARY.json").write_text(json.dumps(result, indent=2) + "\n")
    env.close(); m.simulation_app.close()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
