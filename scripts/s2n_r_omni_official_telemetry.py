"""Read-only telemetry wrapper for the upstream OmniContact MuJoCo runner.

The upstream runner and policy are imported unchanged.  This subclass only
records simulator state immediately before each physics step so the official
CFgen execution can be audited without changing control semantics.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np


def _id(model, kind, name: str) -> int:
    return int(mujoco.mj_name2id(model, kind, name))


def _body_id(model, *names: str) -> int:
    for name in names:
        idx = _id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if idx >= 0:
            return idx
    return -1


def _joint_qposadr(model, name: str) -> int:
    jid = _id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    return int(model.jnt_qposadr[jid]) if jid >= 0 else -1


def _contact_pair(model, contact) -> tuple[str, str]:
    return (
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom1)) or "",
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(contact.geom2)) or "",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo / "deploy_omnicontact"))
    sys.path.insert(0, str(repo))
    from run_skill_omnicontact import OmniContactRunner
    from omnicontact_runner_args import parse_args as official_parse_args

    # Use the exact official argument parser and values; this wrapper only
    # supplies argv and records state.
    sys.argv = [
        "run_skill_omnicontact.py",
        "--reference-source", "CFgen",
        "--policy", "policy.onnx",
        "--task", "pushbox",
        "--init-pos", "1.0", "0.0",
        "--goal-pos", "3.0", "0.0",
        "--headless",
        "--max-steps", str(args.max_steps),
        "--disable-replan",
        "--seed", str(args.seed),
    ]
    official_args = official_parse_args()

    out = Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    class TelemetryRunner(OmniContactRunner):
        def __init__(self, cli_args):
            self._telemetry = {
                "time_s": [], "qpos": [], "qvel": [], "ctrl": [],
                "policy_action": [], "policy_target": [], "policy_wrist_goal": [],
                "box_pos": [], "box_quat": [], "box_linvel": [], "box_angvel": [],
                "left_palm_pos": [], "right_palm_pos": [],
                "left_palm_quat": [], "right_palm_quat": [],
                "contact_count": [], "contact_pairs": [], "policy_contact": [],
                "base_pos": [], "base_quat": [], "base_linvel": [], "base_angvel": [],
            }
            super().__init__(cli_args)
            self._box_body = _body_id(self.m, "box")
            self._left_palm_body = _body_id(self.m, "left_rubber_hand", "left_wrist_yaw_link", "left_wrist_roll_link")
            self._right_palm_body = _body_id(self.m, "right_rubber_hand", "right_wrist_yaw_link", "right_wrist_roll_link")
            self._box_joint_qpos = _joint_qposadr(self.m, "box")
            self._base_body = _body_id(self.m, "pelvis", "base")
            self._contact_pairs_seen = set()

        def _pd_control(self):
            # Called by the unchanged official loop immediately before mj_step.
            d = self.d
            m = self.m
            self._telemetry["time_s"].append(float(self.sim_counter * self.simulation_dt))
            self._telemetry["qpos"].append(np.asarray(d.qpos).copy())
            self._telemetry["qvel"].append(np.asarray(d.qvel).copy())
            self._telemetry["policy_action"].append(np.asarray(self.policy_action).copy())
            self._telemetry["policy_target"].append(np.asarray(self.policy_output.target).copy())
            self._telemetry["policy_wrist_goal"].append(np.asarray(self.policy_output.wrist_goal).copy())
            self._telemetry["policy_contact"].append(np.asarray(self.policy_output.contact).copy())
            self._telemetry["ctrl"].append(np.asarray(d.ctrl).copy())

            def body_state(bid):
                if bid < 0:
                    return np.zeros(3), np.zeros(4), np.zeros(3), np.zeros(3)
                return (np.asarray(d.xpos[bid]).copy(), np.asarray(d.xquat[bid]).copy(),
                        np.asarray(d.cvel[bid, 3:]).copy(), np.asarray(d.cvel[bid, :3]).copy())

            bp, bq, bv, bw = body_state(self._box_body)
            lp, lq, _, _ = body_state(self._left_palm_body)
            rp, rq, _, _ = body_state(self._right_palm_body)
            pp, pq, pv, pw = body_state(self._base_body)
            self._telemetry["box_pos"].append(bp); self._telemetry["box_quat"].append(bq)
            self._telemetry["box_linvel"].append(bv); self._telemetry["box_angvel"].append(bw)
            self._telemetry["left_palm_pos"].append(lp); self._telemetry["right_palm_pos"].append(rp)
            self._telemetry["left_palm_quat"].append(lq); self._telemetry["right_palm_quat"].append(rq)
            self._telemetry["base_pos"].append(pp); self._telemetry["base_quat"].append(pq)
            self._telemetry["base_linvel"].append(pv); self._telemetry["base_angvel"].append(pw)
            pairs = []
            for i in range(int(d.ncon)):
                pair = _contact_pair(m, d.contact[i])
                pairs.append(pair)
                self._contact_pairs_seen.add(pair)
            self._telemetry["contact_count"].append(len(pairs))
            self._telemetry["contact_pairs"].append(pairs)
            return super()._pd_control()

    runner = TelemetryRunner(official_args)
    runner.run()
    arrays = {k: np.asarray(v, dtype=object if k == "contact_pairs" else None) for k, v in runner._telemetry.items()}
    # Store numeric channels in normal npz arrays; contact pairs remain JSON.
    numeric = {k: v for k, v in arrays.items() if k not in {"contact_pairs"}}
    np.savez_compressed(out.with_suffix(".npz"), **numeric)
    contact_pairs = [[list(x) for x in row] for row in runner._telemetry["contact_pairs"]]
    with out.open("w") as f:
        json.dump({
            "repo": str(repo), "max_steps": args.max_steps, "seed": args.seed,
            "steps_recorded": len(runner._telemetry["time_s"]),
            "contact_pairs_seen": sorted([list(x) for x in runner._contact_pairs_seen]),
            "contact_pairs_by_step": contact_pairs,
            "metrics": runner.last_episode_metrics,
            "body_ids": {"box": runner._box_body, "left_palm": runner._left_palm_body,
                         "right_palm": runner._right_palm_body, "base": runner._base_body},
            "policy_contract": {"reference_source": "CFgen", "task": "pushbox-in",
                                "policy": str(repo / "policy/omnicontact/model/policy.onnx")},
            "npz": str(out.with_suffix(".npz")),
        }, f, indent=2)


if __name__ == "__main__":
    main()
