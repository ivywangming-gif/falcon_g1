#!/usr/bin/env python3
"""S2X V19 bilateral positive-basin gate and fresh teacher trainer.

V18 is deliberately not imported as a training lineage.  The simulator
lifecycle is the verified V16/V9 lifecycle; V19 only patches the command
boundary, dynamic pre-push geometry, timeout bootstrap, and rollout metrics.
The first command-line mode is ``nominal_gate`` and must pass before ``train``
is allowed.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V16 = HERE / "s2x_vofa_g1_v16_positive_basin_straight_push.py"
V16B = HERE / "s2x_vofa_g1_v16b_contact_causal_and_ppo.py"
OLD_REF = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_baseline_contract_reset_v3_20260824/OLD_SPHERE_REFERENCE.json")
V19_SRC = Path(__file__).resolve()


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def clean(x):
    if hasattr(x, "detach"):
        return clean(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (np.integer, int, bool)) or x is None or isinstance(x, str):
        return x
    return str(x)


def write(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(data), indent=2, sort_keys=True) + "\n")


def detach_obs(obs):
    return {k: v.detach().clone() for k, v in obs.items()}


def build_env(args, root: Path, mode: str):
    """Build only the verified simulator lifecycle, then install V19 hooks."""
    import torch

    v16 = load(V16, f"v19_v16_{mode}")
    v16b = load(V16B, f"v19_v16b_{mode}")
    ns = types.SimpleNamespace(num_envs=args.num_envs, seed=args.seed, candidate="v11a")
    paper, v9, v13, v6, env = v16.build_env(ns, root, mode)
    # Fixed FRONT reset is the only V19 task reset.  It sets 5 kg/.15 and no
    # initial contact; no V18 checkpoint or optimizer state is involved.
    v16b.install_fixed(env, args.gap, args.friction)
    env.v19_calibrated_upper = env.old_upper.clone()
    env.v19_calibrated_wz = 0.0
    env.v19_upper_scale = float(args.upper_scale)
    env.v19_fixed_case = None
    env.v19_d_contact = torch.full((env.num_envs,), 1.2773992624769213, device=env.device)
    env.v19_bilateral_run = torch.zeros(env.num_envs, device=env.device)
    env.v19_anneal = torch.ones(env.num_envs, device=env.device)
    env.v19_terminal_obs = None
    env.v19_terminal_timeout = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    base_reset = env._reset_idx

    def reset_v19(self, env_ids=None):
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(-1)
        base_reset(ids)
        self.v19_bilateral_run[ids] = 0.0
        self.v19_anneal[ids] = 1.0
        # Estimate the contact standoff from the actual reset state.  This is
        # used only by the dynamic pre-push target and avoids a world-x magic
        # number.
        d = torch.linalg.vector_norm(self.box.data.root_pos_w[ids, :2] - self.robot.data.root_pos_w[ids, :2], dim=-1)
        self.v19_d_contact[ids] = d.detach()

    env._reset_idx = types.MethodType(reset_v19, env)

    def pre_v19(self, actions):
        import torch

        if actions.shape[-1] != 11:
            raise RuntimeError(f"V19_ACTION_SHAPE:{tuple(actions.shape)}")
        raw = actions.float()
        bounded = raw.clamp(-1.0, 1.0)
        self.raw_high_action = raw.clone()
        self.previous_physical_high_action = self.physical_high_action.clone()
        # Fixed calibration is used by the nominal gate.  Training/evaluation
        # uses the same local map with the actor's bounded 11-D action.
        if self.v19_fixed_case is not None:
            wz = torch.full((self.num_envs,), float(self.v19_fixed_case[0]), device=self.device)
            qref = self.v19_calibrated_upper.clone()
            delta = torch.as_tensor(self.v19_fixed_case[1], device=self.device, dtype=qref.dtype).reshape(1, 8).expand(self.num_envs, -1)
            ix = torch.as_tensor((0, 1, 2, 3, 7, 8, 9, 10), device=self.device, dtype=torch.long)
            qref[:, ix] = qref[:, ix] + delta
            physical_delta = delta
            vx = torch.full((self.num_envs,), 0.30, device=self.device)
        else:
            vx = (0.30 + 0.10 * bounded[:, 0]).clamp(0.20, 0.40)
            wz = self.v19_calibrated_wz + 0.10 * bounded[:, 2]
            physical_delta = self.v19_upper_scale * bounded[:, 3:]
            qref = self.v19_calibrated_upper.clone()
            ix = torch.as_tensor((0, 1, 2, 3, 7, 8, 9, 10), device=self.device, dtype=torch.long)
            # V19 contract uses a residual around the bilateral reference.
            qref[:, ix] = qref[:, ix] - physical_delta
        qref = qref.clamp(self.q_lower[15:], self.q_upper[15:])
        self.command = torch.stack((vx, torch.zeros_like(vx), wz), dim=-1)
        self.q_ref_upper = qref
        self.physical_high_action = torch.cat((self.command, physical_delta), dim=-1)
        self.clip_fraction = (raw.abs() > 1.0).float().mean(-1)
        frame = self._native_frame()
        self.native_history = torch.roll(self.native_history, shifts=-1, dims=1)
        self.native_history[:, -1] = frame
        self.native_action = self.low_policy(self.native_history.reshape(self.num_envs, -1))
        target = self.default.unsqueeze(0).expand(self.num_envs, -1).clone()
        target[:, :15] = self.default[:15] + 0.25 * self.native_action[:, :15]
        target[:, 15:] = self.q_ref_upper + 0.25 * self.native_action[:, 15:]
        self.v19_q_target = target.clamp(self.q_lower, self.q_upper)
        self.processed_actions = self.v19_q_target[:, self.to_isaac]

    env._pre_physics_step = types.MethodType(pre_v19, env)

    base_done = env._get_dones

    def done_v19(self):
        died, timeout = base_done()
        # DirectRLEnv auto-resets before returning from step.  Capture the
        # pre-reset observation here so time-limit transitions bootstrap from
        # the actual terminal state.  This is intentionally local to V19 and
        # does not modify IsaacLab.
        if bool(timeout.any()):
            self.v19_terminal_obs = detach_obs(self._get_observations())
            self.v19_terminal_timeout = timeout.detach().clone()
        else:
            self.v19_terminal_obs = None
            self.v19_terminal_timeout = torch.zeros_like(timeout)
        return died, timeout

    env._get_dones = types.MethodType(done_v19, env)

    base_reward = env._get_rewards

    def reward_v19(self):
        import torch

        base = base_reward()
        box_xy = self.box.data.root_pos_w[:, :2]
        root_xy = self.robot.data.root_pos_w[:, :2]
        goal_xy = self.v9_goal[:, :2]
        g = goal_xy - box_xy
        g = g / (torch.linalg.vector_norm(g, dim=-1, keepdim=True) + 1e-6)
        # Dynamic body-relative pre-push target; no fixed world-x term.
        p_pre = box_xy - (self.v19_d_contact[:, None] + 0.15) * g
        d_pre = torch.linalg.vector_norm(root_xy - p_pre, dim=-1)
        root_q = self.robot.data.root_quat_w
        v_to_w = torch.cat((0.30 * g, torch.zeros((self.num_envs, 1), device=self.device)), dim=-1)
        v_to_b = quat_rotate_inverse(root_q, v_to_w)[:, :2]
        vroot_b = self.robot.data.root_lin_vel_b[:, :2]
        no_contact = ~self.latest_metrics["c0_contact"]
        approach_raw = torch.exp(-torch.linalg.vector_norm(vroot_b - v_to_b, dim=-1).square() / (0.25 ** 2)) * no_contact.float()
        # Broad rectangular rear-face patch (diagnostic shaping only).
        sphere = self._sphere_centers()
        face_x = (box_xy[:, 0] - 0.70).unsqueeze(-1).expand(-1, 2)
        face_y = sphere[:, :, 1].clamp(box_xy[:, 1, None] - .25, box_xy[:, 1, None] + .25)
        face_z = sphere[:, :, 2].clamp(.10, .70)
        face = torch.stack((face_x, face_y, face_z), dim=-1)
        fd = torch.linalg.vector_norm(sphere - face, dim=-1)
        each = torch.exp(-fd.square() / (.30 ** 2))
        face_phi = 2 * each[:, 0] * each[:, 1] / (each.sum(-1) + 1e-8)
        face_raw = face_phi * no_contact.float()
        bil = self.latest_metrics["c0_bilateral"]
        self.v19_bilateral_run = torch.where(bil, self.v19_bilateral_run + .02, torch.zeros_like(self.v19_bilateral_run))
        persist_raw = (self.v19_bilateral_run.clamp(max=.5) / .5) * bil.float()
        scale = self.v19_anneal
        self.latest_terms.update({"pre_push_distance": d_pre, "approach_vel_raw": approach_raw,
                                  "face_patch_progress_raw": face_raw, "bilateral_persistence_raw": persist_raw,
                                  "v19_curriculum_scale": scale})
        # Replace V14’s fixed contact-progress contribution with the V19
        # annealed curriculum contribution; the VOFA main terms are untouched.
        prog = self.latest_terms.get("contact_goal_progress_raw", torch.zeros_like(face_raw))
        base = base - .5 * prog * .02 + scale * .5 * prog * .02
        return base + scale * (.25 * face_raw + .25 * persist_raw) * .02

    env._get_rewards = types.MethodType(reward_v19, env)
    env.reset(seed=args.seed)
    return paper, v9, v13, v6, env


def quat_rotate_inverse(q, v):
    import torch

    w, x, y, z = q.unbind(-1)
    qv = torch.stack((x, y, z), -1)
    uv = torch.cross(qv, v, dim=-1)
    uuv = torch.cross(qv, uv, dim=-1)
    return v - 2.0 * (w.unsqueeze(-1) * uv + uuv)


def run_nominal_gate(args):
    import torch

    out = args.run_root.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Local calibration around the approved OLD sphere reference.  The
    # vectors are deliberately tiny and symmetric; this is not an IK sweep.
    candidates = [
        ("OLD_ZERO", 0.0, np.zeros(8, dtype=np.float32)),
        ("WZ_PLUS_010", 0.10, np.zeros(8, dtype=np.float32)),
        ("UPPER_PLUS_010", 0.0, np.full(8, .10, dtype=np.float32)),
        ("UPPER_MINUS_010", 0.0, np.full(8, -.10, dtype=np.float32)),
        ("WZ_PLUS_010_UPPER_PLUS_015", 0.10, np.full(8, .15, dtype=np.float32)),
        ("WZ_PLUS_010_UPPER_MINUS_015", 0.10, np.full(8, -.15, dtype=np.float32)),
    ]
    rows = []
    best = None
    paper, v9, v13, v6, env = build_env(args, out, "gate")
    for cname, wz, du in candidates:
        for seed in (42, 43, 44):
            env.v19_fixed_case = (wz, du.tolist())
            # V9 owns a separate NumPy RNG for object/goal reset.  Reset all
            # RNG streams explicitly so seed labels are true independent seeds.
            env.v9_rng = np.random.default_rng(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            env.reset(seed=seed)
            obs = env._get_observations()
            first_l = first_r = first_b = None
            cur = longest = 0.0
            initial_goal = None
            illegal = False
            fall = False
            progress = 0.0
            contact_forces = []
            steps = int(round(args.seconds / .02))
            for k in range(steps):
                with torch.no_grad():
                    nxt, reward, term, trunc, _ = env.step(torch.zeros((1, 11), device=env.device))
                t = (k + 1) * .02
                met = env.latest_metrics
                left = bool(met["left_contact"][0]); right = bool(met["right_contact"][0]); bilateral = left and right
                if initial_goal is None:
                    initial_goal = float(met["goal_distance"][0])
                progress = initial_goal - float(met["goal_distance"][0])
                contact_forces.append((float(met["left_force"][0]), float(met["right_force"][0])))
                if left and first_l is None: first_l = t
                if right and first_r is None: first_r = t
                if bilateral and first_b is None: first_b = t
                if bilateral:
                    cur += .02; longest = max(longest, cur)
                else:
                    cur = 0.0
                ill = float(met["illegal_force"][0]) > v6.ILLEGAL_TERMINATION_FORCE_N
                illegal |= ill; fall |= bool(term[0])
                obs = nxt
                if bool((term | trunc)[0]):
                    break
            row = {"candidate": cname, "seed": seed, "wz": wz, "upper_delta": du.tolist(),
                   "duration_s": (k + 1) * .02, "first_left_s": first_l, "first_right_s": first_r,
                   "first_bilateral_s": first_b, "longest_bilateral_s": longest,
                   "bilateral_fraction": longest / max((k + 1) * .02, .02), "goal_progress_m": progress,
                   "peak_left_force_N": max((x[0] for x in contact_forces), default=0.),
                   "peak_right_force_N": max((x[1] for x in contact_forces), default=0.),
                   "illegal": illegal, "fall": fall}
            rows.append(row)
            if (not illegal and not fall and longest >= .30 and progress > 0):
                if best is None or longest > best["longest_bilateral_s"]:
                    best = row
    with (out / "bilateral_nominal_gate.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    result = {"status": "PASS" if best else "FAIL", "best": best,
              "candidates": rows, "seeds": [42, 43, 44],
              "required": {"longest_bilateral_s": ">=0.30", "goal_progress_m": ">0", "illegal": False, "fall": False},
              "v13_replay": "UNAVAILABLE_NO_UPPER_RESIDUAL_STATE",
              "selected_upper_scale": args.upper_scale}
    write(out / "V19_BILATERAL_NOMINAL_GATE.json", result)
    write(out / "V19_CONTRACT.json", {"gate": result, "source": str(V19_SRC),
                                      "old_reference": str(OLD_REF), "action_dim": 11,
                                      "code_fixes": {"base_frame_pre_push": True, "dynamic_p_pre": True,
                                                     "pre_reset_timeout_bootstrap": True, "full_rollout_metrics": True,
                                                     "bounded_action_logprob": True}})
    print(json.dumps(result, indent=2), flush=True)
    env.close(); v6.simulation_app.close()
    return bool(best)


def gae_per_transition(rewards, terminated, values, next_values, gamma, lam):
    import torch

    adv = torch.zeros_like(rewards)
    running = torch.zeros_like(next_values[-1])
    for t in reversed(range(rewards.shape[0])):
        mask = 1.0 - terminated[t]
        delta = rewards[t] + gamma * next_values[t] * mask - values[t]
        running = delta + gamma * lam * mask * running
        adv[t] = running
    return adv, adv + values


def train(args):
    """Fresh V19 PPO; guarded by the persisted nominal-gate result."""
    import torch
    from torch import optim

    out = args.run_root.resolve()
    gate_file = out / "V19_BILATERAL_NOMINAL_GATE.json"
    if not gate_file.exists() or json.loads(gate_file.read_text()).get("status") != "PASS":
        raise RuntimeError("V19_NOMINAL_GATE_REQUIRED_BEFORE_PPO")
    from falcon_g1.vofa_v19_contract import V19Actor, V19Critic, V19PPOConfig, ACTIVE_ACTION_INDICES, contract_snapshot

    paper, v9, v13, v6, env = build_env(args, out, "train")
    actor = V19Actor().to(env.device)
    critic = V19Critic().to(env.device)
    cfg = V19PPOConfig()
    oa = optim.Adam(actor.parameters(), lr=cfg.actor_lr)
    oc = optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    contract = contract_snapshot(selected_upper_scale=args.upper_scale, calibrated_wz=args.calibrated_wz,
                                 num_envs=args.num_envs, updates=args.updates)
    write(out / "V19_CONTRACT.json", contract)
    obs, _ = env.reset(seed=args.seed)
    torch.save({"update": 0, "actor": actor.state_dict(), "critic": critic.state_dict(), "contract": contract}, out / "checkpoint_update_0000.pt")
    metrics = out / "training_metrics.csv"
    for update in range(1, args.updates + 1):
        st = {k: [] for k in ("oa", "oc", "a", "lp", "v", "r", "term", "trunc", "next_v")}
        sums = {}
        with torch.no_grad():
            for _ in range(cfg.horizon):
                action, lp = actor.sample(obs["policy"])
                val = critic(obs["critic"])
                nxt, reward, term, trunc, _ = env.step(action)
                next_v = critic(nxt["critic"])
                if env.v19_terminal_obs is not None and bool(env.v19_terminal_timeout.any()):
                    ids = env.v19_terminal_timeout
                    next_v[ids] = critic(env.v19_terminal_obs["critic"])[ids]
                for k, x in (("oa", obs["policy"]), ("oc", obs["critic"]), ("a", action), ("lp", lp),
                             ("v", val), ("r", reward), ("term", term.float()), ("trunc", trunc.float()), ("next_v", next_v)):
                    st[k].append(x.detach().clone())
                for k, x in env.latest_terms.items():
                    if isinstance(x, torch.Tensor) and x.ndim == 1:
                        sums.setdefault(k, []).append(float(x.mean()))
                obs = nxt
        stack = {k: torch.stack(v) for k, v in st.items()}
        adv, ret = gae_per_transition(stack["r"], stack["term"], stack["v"], stack["next_v"], cfg.gamma, cfg.gae_lambda)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        flat = {k: v.reshape((-1,) + v.shape[2:]) for k, v in stack.items()}
        af, rf = adv.reshape(-1), ret.reshape(-1)
        n = af.numel(); last = {}
        for _ in range(cfg.mini_epochs):
            for idx in torch.randperm(n, device=env.device).chunk(cfg.mini_batches):
                logp = actor.log_prob(flat["oa"][idx], flat["a"][idx])
                ratio = (logp - flat["lp"][idx]).exp()
                surr = torch.minimum(ratio * af[idx], ratio.clamp(1 - cfg.clip_param, 1 + cfg.clip_param) * af[idx])
                actor_loss = -surr.mean()
                critic_loss = .5 * (critic(flat["oc"][idx]) - rf[idx]).square().mean()
                oa.zero_grad(set_to_none=True); actor_loss.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.); oa.step()
                oc.zero_grad(set_to_none=True); critic_loss.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.); oc.step()
                last = {"actor_loss": float(actor_loss.detach()), "critic_loss": float(critic_loss.detach()),
                        "actor_grad_finite": all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in actor.parameters()),
                        "critic_grad_finite": all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in critic.parameters())}
        # Anneal only after the rollout shows both real bilateral contact and
        # positive goal progress; otherwise retain the acquisition signal.
        bil_mean = float(np.mean(sums.get("c0_bilateral", [0.])))
        prog_mean = float(np.mean(sums.get("contact_goal_progress_raw", [0.])))
        if bil_mean >= 0.20 and prog_mean > 0.0:
            env.v19_anneal.mul_(0.95).clamp_(min=0.0)
        # Full horizon × env mean, never the final frame.
        row = {"update": update, "mean_reward_rollout": float(stack["r"].mean()),
               "actor_mean_vx_physical": float((.30 + .10 * actor.deterministic(stack["oa"].reshape(-1, 53))[:, 0]).mean()),
               "approach_vel_raw_rollout": float(np.mean(sums.get("approach_vel_raw", [0.]))),
               "face_patch_progress_raw_rollout": float(np.mean(sums.get("face_patch_progress_raw", [0.]))),
               "bilateral_persistence_raw_rollout": float(np.mean(sums.get("bilateral_persistence_raw", [0.]))),
               "bilateral_fraction_rollout": float(np.mean([float(x) for x in sums.get("c0_bilateral", [0.])])),
               "real_contact_rate_rollout": float(np.mean([float(x) for x in sums.get("c0_contact", [0.])])),
               "timeout_count_rollout": int(stack["trunc"].sum().item()),
               "curriculum_scale": float(env.v19_anneal.mean()), **last}
        with metrics.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row));
            if f.tell() == 0: w.writeheader()
            w.writerow(clean(row))
        if update % 10 == 0 or update == args.updates:
            torch.save({"update": update, "actor": actor.state_dict(), "critic": critic.state_dict(), "optimizer_actor": oa.state_dict(), "optimizer_critic": oc.state_dict(), "contract": contract}, out / f"checkpoint_update_{update:04d}.pt")
        print(json.dumps(clean(row)), flush=True)
    write(out / "V19_TRAIN_RESULT.json", {"status": "PASS", "updates": args.updates, "metrics": str(metrics), "fresh_initialization": True})
    env.close(); v6.simulation_app.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("nominal_gate", "train"), required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--updates", type=int, default=150)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--gap", type=float, default=.25)
    ap.add_argument("--friction", type=float, default=.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--upper-scale", type=float, default=.10)
    ap.add_argument("--calibrated-wz", type=float, default=0.0)
    args = ap.parse_args()
    if args.mode == "nominal_gate":
        run_nominal_gate(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
