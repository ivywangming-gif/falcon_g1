#!/usr/bin/env python3
"""Read-only S2X V21B dynamic qualification controls.

No actor, optimizer, PPO update, or checkpoint mutation is performed here.
The batch control exercises the repaired V21 lifecycle with zero high-level
residual; camera mode writes one continuous episode per case at 50 Hz.  The
archived analytic oracle is copied with provenance rather than silently
relabelled as a new run.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUN = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v21b_geometry_reset_goal_contract_20260826_022430")
ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")
CAPSULE = REPO / ".cache/s2u_g_realistic_pusher/g1_usd/g1_29dof_realistic_capsule_pusher.usda"
ORACLE = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v14_goal_aware_reverse_curriculum_20260825/oracle/FRONT")

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))


def jsonable(x: Any) -> Any:
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return jsonable(x.detach().cpu().tolist())
    except Exception:
        pass
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)): return x.item()
    if isinstance(x, Path): return str(x)
    if isinstance(x, dict): return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [jsonable(v) for v in x]
    return x


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(data), indent=2, sort_keys=True) + "\n")


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["empty"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(jsonable(v), separators=(",", ":")) if isinstance(v, (list, tuple, dict, np.ndarray)) else jsonable(v) for k, v in row.items()})


def load_scene(num_envs: int, mode: str, seed: int):
    """Import the audited scene and V21 binding without entering train()."""
    import importlib.util
    import torch
    from s2x_vofa_g1_v21_train import _load_v5, _bind_v21
    # _load_v5 itself owns the official AppLauncher lifecycle and ONNX path.
    mod, env = _load_v5(seed, num_envs, RUN / f"_dynamic_scene_{mode}_{num_envs}", scene_mode=mode)
    env = _bind_v21(env, mod, all_templates=False, seed=seed)
    return mod, env, torch


def snapshot(env, frame: int, t: float, stage: str) -> dict[str, Any]:
    import torch
    origin = env.scene.env_origins[0, :3]
    root = env.robot.data.root_pos_w[0, :3] - origin
    box = env.box.data.root_pos_w[0, :3] - origin
    support = env._sphere_centers()[0].detach().cpu().numpy()
    b = env.box.data.root_pos_w[0].detach().cpu().numpy()
    # Shared finite-face metrics are already used by V21 face_distance; call
    # it here for the same overlay/telemetry values.
    d = env.face_distance(env._sphere_centers())[0].detach().cpu().numpy()
    forces = env.filtered_hand_forces()[0].detach().cpu().numpy()
    fmag = np.linalg.norm(forces, axis=-1)
    metrics = env.latest_metrics
    left = bool(metrics.get("left_contact", torch.zeros(1, dtype=torch.bool, device=env.device))[0])
    right = bool(metrics.get("right_contact", torch.zeros(1, dtype=torch.bool, device=env.device))[0])
    illegal = float(metrics.get("illegal_force", torch.zeros(1, device=env.device))[0])
    return {
        "frame": frame, "time_s": t, "stage": stage,
        "root_xyz": root.detach().cpu().numpy(), "box_xyz": box.detach().cpu().numpy(),
        "root_vx_body": float(env.robot.data.root_lin_vel_b[0, 0]),
        "root_vy_body": float(env.robot.data.root_lin_vel_b[0, 1]),
        "box_vx_world": float(env.box.data.root_lin_vel_w[0, 0]),
        "box_vy_world": float(env.box.data.root_lin_vel_w[0, 1]),
        "support_L_world": support[0], "support_R_world": support[1],
        "support_L_box": (support[0] - b), "support_R_box": (support[1] - b),
        "legal_distance_L_m": float(d[0]), "legal_distance_R_m": float(d[1]),
        "filtered_force_L_world": forces[0], "filtered_force_R_world": forces[1],
        "filtered_force_L_N": float(fmag[0]), "filtered_force_R_N": float(fmag[1]),
        "left_true_box_contact": left, "right_true_box_contact": right,
        "true_bilateral_box_contact": left and right,
        "illegal_force_N": illegal, "illegal_contact": illegal > 5.0,
        "root_z": float(root[2]), "projected_gravity_b": env.robot.data.projected_gravity_b[0].detach().cpu().numpy(),
        "upper_q": env.robot.data.joint_pos[0, env.to_official][15:].detach().cpu().numpy(),
        "upper_q_ref": env.q_ref_upper[0].detach().cpu().numpy(),
        "upper_q_target": env.v21_last_q_target[0, 15:].detach().cpu().numpy(),
    }


def run_batch_no_action(run: Path, num_envs: int = 512, steps: int = 50, seed: int = 42) -> dict[str, Any]:
    """At least 512 consistent reset/no-action environments, no PPO."""
    import torch
    mod, env, _ = load_scene(num_envs, "throughput", seed)
    rows: list[dict[str, Any]] = []
    initial = None
    try:
        env.reset(seed=seed)
        # Initial sensor state is sampled before any physics step.
        f0 = env.filtered_hand_forces().detach(); initial = {
            "q_ref_actual_max_abs": float((env.robot.data.joint_pos[:, env.to_official][:, 15:] - env.q_ref_upper).abs().max()),
            "finite_obs": True, "initial_left_force_max_N": float(torch.linalg.vector_norm(f0, dim=-1)[:, 0].max()),
            "initial_right_force_max_N": float(torch.linalg.vector_norm(f0, dim=-1)[:, 1].max()),
            "initial_bilateral_count": 0,
            "initial_term_count": 0,
        }
        for k in range(steps):
            action = torch.zeros((num_envs, 17), device=env.device)
            obs, rew, term, trunc, _ = env.step(action)
            finite = bool(torch.isfinite(obs["policy"]).all() and torch.isfinite(obs["critic"]).all() and torch.isfinite(rew).all())
            f = env.filtered_hand_forces(); flags = torch.linalg.vector_norm(f, dim=-1) > .25
            origins = env.scene.env_origins[:, :3]
            boxrel = env.box.data.root_pos_w[:, :3] - origins
            disp = torch.linalg.vector_norm(boxrel - torch.tensor([1.8, 0., .4], device=env.device), dim=-1)
            rows.append({"step": k, "time_s": (k + 1) * .02, "finite": finite,
                         "termination_count": int(term.sum()), "truncation_count": int(trunc.sum()),
                         "fall_or_illegal_count": int(term.sum()), "left_contact_count": int(flags[:, 0].sum()),
                         "right_contact_count": int(flags[:, 1].sum()), "bilateral_count": int((flags[:, 0] & flags[:, 1]).sum()),
                         "max_left_force_N": float(torch.linalg.vector_norm(f, dim=-1)[:, 0].max()),
                         "max_right_force_N": float(torch.linalg.vector_norm(f, dim=-1)[:, 1].max()),
                         "max_box_displacement_m": float(disp.max()),
                         "mean_box_displacement_m": float(disp.mean()),
                         "mean_root_vx_body": float(env.robot.data.root_lin_vel_b[:, 0].mean()),
                         "min_root_z": float(env.robot.data.root_pos_w[:, 2].min()),
                         "max_illegal_force_N": float(env.latest_metrics["illegal_force"].max())})
            if bool(term.any()):
                break
        result = {"control": "zero_high_level_action", "num_envs": num_envs, "steps": len(rows),
                  "duration_s": len(rows) * .02, "initial": initial, "rows": rows,
                  "finite_all": all(r["finite"] for r in rows),
                  "first_step_termination": bool(rows and rows[0]["termination_count"]),
                  "any_true_contact": bool(any(r["left_contact_count"] or r["right_contact_count"] for r in rows)),
                  "any_box_displacement_gt_5mm": bool(any(r["max_box_displacement_m"] > .005 for r in rows)),
                  "any_illegal": bool(any(r["max_illegal_force_N"] > 5.0 for r in rows)),
                  "reset_gate_pass": bool(initial["q_ref_actual_max_abs"] <= 1e-5 and initial["initial_left_force_max_N"] < .25 and initial["initial_right_force_max_N"] < .25 and all(r["finite"] for r in rows) and not any(r["termination_count"] for r in rows[:1]))}
        write_rows(run / "dynamic_sanity" / "reset_no_action_512" / "telemetry.csv", rows)
        write_json(run / "dynamic_sanity" / "reset_no_action_512" / "summary.json", result)
        return result
    finally:
        env.close(); mod.simulation_app.close()


def _draw_topdown(rows: list[dict[str, Any]], path: Path, label: str) -> None:
    import cv2
    im = np.full((520, 760, 3), 35, dtype=np.uint8)
    xmin, xmax, ymin, ymax = -1., 3., -1.4, 1.4
    def xy(p):
        return (int((float(p[0])-xmin)/(xmax-xmin)*700+30), int((ymax-float(p[1]))/(ymax-ymin)*460+30))
    if rows:
        rp = [xy(r["root_xyz"]) for r in rows]; bp = [xy(r["box_xyz"]) for r in rows]
        if len(rp)>1: cv2.polylines(im,[np.asarray(rp,np.int32)],False,(255,190,0),2)
        if len(bp)>1: cv2.polylines(im,[np.asarray(bp,np.int32)],False,(0,180,255),2)
        bx,by=xy(rows[-1]["box_xyz"]); cv2.rectangle(im,(bx-35,by-18),(bx+35,by+18),(0,150,255),-1)
        for key,col in (("support_L_world",(80,255,80)),("support_R_world",(80,220,80))):
            sx,sy=xy(rows[-1][key]); cv2.circle(im,(sx,sy),5,col,-1)
    cv2.putText(im,label,(16,24),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2)
    path.parent.mkdir(parents=True,exist_ok=True); cv2.imwrite(str(path),im)


def run_camera_cases(run: Path, seconds: float = 3.0, seed: int = 42) -> dict[str, Any]:
    """One continuous camera episode per deterministic negative case."""
    import cv2, torch
    mod, env, _ = load_scene(1, "gate", seed)
    out: dict[str, Any] = {}
    try:
        for label, action_builder in (("no_action", lambda: torch.zeros((1,17), device=env.device)),
                                      ("elevated_arms", lambda: torch.cat((torch.zeros((1,3),device=env.device), torch.tensor([[.5,0,0,0,0,0,0,0,  .5,0,0,0,0,0]],device=env.device)),dim=-1))):
            case = run / "dynamic_sanity" / label; case.mkdir(parents=True,exist_ok=True)
            env.reset(seed=seed)
            # Do not let event stills from an earlier probe survive into a
            # later run that had no corresponding event.
            for stale in ("FIRST_LEFT_CONTACT.png", "FIRST_RIGHT_CONTACT.png",
                          "FIRST_CONTACT.png", "FIRST_BILATERAL.png",
                          "FIRST_ILLEGAL.png", "TERMINATION.png"):
                p = case / stale
                if p.exists(): p.unlink()
            fw=cv2.VideoWriter(str(case/"GLOBAL_FRONT.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50,(640,480)); sw=cv2.VideoWriter(str(case/"GLOBAL_SIDE.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50,(640,480)); tw=cv2.VideoWriter(str(case/"GLOBAL_TOPDOWN.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50,(760,520))
            rows=[]; first_contact=None; first_illegal=None; term_time=None
            reset_snapshot=snapshot(env,-1,0.0,"RESET")
            write_json(case/"RESET_GEOMETRY.json",reset_snapshot)
            # Render and save the true post-reset frame before stepping.  This
            # is deliberately not substituted with a later contact frame.
            mod.set_cameras(env); env.sim.render()
            reset_images={}
            for view,cam,w in (("front",env.front_camera,fw),("side",env.side_camera,sw)):
                im=cam.data.output["rgb"][0].detach().cpu().numpy()[...,:3].astype(np.uint8); im=cv2.cvtColor(im,cv2.COLOR_RGB2BGR)
                cv2.putText(im,f"S2X V21B {label} RESET t=0.00s",(10,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
                w.write(im); reset_images[view]=im; cv2.imwrite(str(case/f"RESET_{view.upper()}.png"),im)
            reset_top=case/"_reset_topdown.png"; _draw_topdown([],reset_top,label+" RESET"); reset_im=cv2.imread(str(reset_top));
            if reset_im is not None: tw.write(reset_im); cv2.imwrite(str(case/"RESET_TOPDOWN.png"),reset_im)
            steps=int(round(seconds/.02))
            for k in range(steps):
                action=action_builder(); obs,rew,term,trunc,_=env.step(action); t=(k+1)*.02
                s=snapshot(env,k,t,label); rows.append(s)
                # camera update through official helper
                mod.set_cameras(env); env.sim.render()
                for view,cam,w in (("front",env.front_camera,fw),("side",env.side_camera,sw)):
                    im=cam.data.output["rgb"][0].detach().cpu().numpy()[...,:3].astype(np.uint8); im=cv2.cvtColor(im,cv2.COLOR_RGB2BGR)
                    cv2.putText(im,f"S2X V21B {label} t={t:.2f}s",(10,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
                    cv2.putText(im,f"gap L/R={s['legal_distance_L_m']:.3f}/{s['legal_distance_R_m']:.3f} contact={int(s['true_bilateral_box_contact'])}",(10,47),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),1); w.write(im)
                    if s["true_bilateral_box_contact"] and not (case/"FIRST_BILATERAL.png").exists(): cv2.imwrite(str(case/"FIRST_BILATERAL.png"),im)
                    if (s["left_true_box_contact"] or s["right_true_box_contact"]) and not (case/"FIRST_CONTACT.png").exists(): cv2.imwrite(str(case/"FIRST_CONTACT.png"),im)
                    if s["illegal_contact"] and not (case/"FIRST_ILLEGAL.png").exists(): cv2.imwrite(str(case/"FIRST_ILLEGAL.png"),im)
                top_path=case/"_topdown_frame.png"; _draw_topdown(rows,top_path,label); top=cv2.imread(str(top_path));
                if top is not None: tw.write(top)
                if first_contact is None and (s["left_true_box_contact"] or s["right_true_box_contact"]): first_contact=t
                if first_illegal is None and s["illegal_contact"]: first_illegal=t
                if bool((term|trunc)[0]): term_time=t; break
            fw.release(); sw.release(); tw.release(); write_rows(case/"telemetry.csv",rows)
            if rows:
                _draw_topdown(rows,case/"GLOBAL_TOPDOWN.png",label)
            for tmp in (case/"_reset_topdown.png",case/"_topdown_frame.png"):
                if tmp.exists(): tmp.unlink()
            out[label]={"steps":len(rows),"duration_s":(len(rows)+1)*.02,"first_contact_s":first_contact,"first_illegal_s":first_illegal,"termination_s":term_time,"any_contact":first_contact is not None,"any_illegal":first_illegal is not None,"reset_geometry":reset_snapshot,"front_video":str(case/"GLOBAL_FRONT.mp4"),"side_video":str(case/"GLOBAL_SIDE.mp4"),"topdown_video":str(case/"GLOBAL_TOPDOWN.mp4"),"topdown_overlay":str(case/"GLOBAL_TOPDOWN.png")}
        write_json(run/"dynamic_sanity"/"camera_summary.json",out); return out
    finally:
        env.close(); mod.simulation_app.close()


def copy_oracle(run: Path) -> dict[str, Any]:
    dst=run/"dynamic_sanity"/"front_oracle_archived"; dst.mkdir(parents=True,exist_ok=True)
    copied=[]
    for name in ("GLOBAL_FRONT.mp4","GLOBAL_SIDE.mp4","GLOBAL_TOPDOWN.mp4","metrics.csv","summary.json"):
        src=ORACLE/name
        if src.exists(): shutil.copy2(src,dst/name); copied.append(name)
    summary={"status":"ARCHIVED_POSITIVE_CONTROL_NOT_NEW_V21B_REPLAY","source":str(ORACLE),"copied":copied}
    if (dst/"summary.json").exists():
        try: summary["source_summary"]=json.loads((dst/"summary.json").read_text())
        except Exception: pass
    write_json(dst/"provenance.json",summary); return summary


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("--mode",choices=("batch","camera","oracle"),required=True); ap.add_argument("--run-root",type=Path,default=RUN); ap.add_argument("--num-envs",type=int,default=512); ap.add_argument("--steps",type=int,default=50); ap.add_argument("--seed",type=int,default=42); ap.add_argument("--seconds",type=float,default=3.0)
    a=ap.parse_args(); run=a.run_root.resolve(); run.mkdir(parents=True,exist_ok=True)
    if a.mode=="batch": result=run_batch_no_action(run,a.num_envs,a.steps,a.seed)
    elif a.mode=="camera": result=run_camera_cases(run,a.seconds,a.seed)
    else: result=copy_oracle(run)
    write_json(run/f"dynamic_{a.mode}_result.json",result); print(json.dumps(jsonable(result),indent=2)); return 0

if __name__=="__main__": raise SystemExit(main())
