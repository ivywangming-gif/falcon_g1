#!/usr/bin/env python3
"""Deterministic V13 Stage-A evaluation (no optimizer, mean action only)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import types
from pathlib import Path

V13_PATH = Path(__file__).resolve().parent / "s2x_vofa_g1_v13_contact_transition.py"


def load_v13():
    spec = importlib.util.spec_from_file_location("s2x_v13_eval_base", V13_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("V13_EVAL_IMPORT_FAILED")
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod); return mod


def main():
    import torch, traceback
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=30.)
    ap.add_argument("--cases", default="FRONT,LEFT30,RIGHT30")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--observation-parity", type=Path, required=True)
    ap.add_argument("--face-capture", action="store_true")
    ap.add_argument("--face-margin-tangent-m", type=float, default=None)
    ap.add_argument("--face-margin-vertical-m", type=float, default=None)
    ap.add_argument("--base-to-pusher-reach-m", type=float, default=None)
    ap.add_argument("--face-pre-offset-m", type=float, default=0.15)
    args = ap.parse_args(); v13 = load_v13(); root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    v12 = v13.load_v12(); v11 = v12.load_v11(); v10 = v11.load_v10()
    ns = types.SimpleNamespace(num_envs=1, seed=args.seed, candidate="v11a")
    v9, v6, env = v11.build_env(ns, "eval", root, v10)
    env._v12_v9 = v9
    env._v12_simulation_app = v6.simulation_app
    if args.face_capture and (args.face_margin_tangent_m is None or args.face_margin_vertical_m is None or args.base_to_pusher_reach_m is None):
        raise RuntimeError("FACE_CAPTURE_REQUIRES_EXPLICIT_MARGIN_AND_REACH")
    env = v13.install_v13(
        env, v12,
        face_capture=args.face_capture,
        face_margin_tangent_m=args.face_margin_tangent_m,
        face_margin_vertical_m=args.face_margin_vertical_m,
        base_to_pusher_reach_m=args.base_to_pusher_reach_m,
        face_pre_offset_m=args.face_pre_offset_m,
    )
    payload = torch.load(args.checkpoint.resolve(), map_location=env.device, weights_only=False)
    contract = payload.get("contract", {})
    if not str(contract.get("campaign", "")).startswith("S2X_VOFA_G1_V13"):
        raise RuntimeError("V13_EVAL_REFUSED_NON_V13_CHECKPOINT")
    stage_b = str(contract.get("stage", "")).startswith("B_")
    actor = (v13.make_stage_b_actor(v9) if stage_b else v12.make_v12_actor(v9)).to(env.device)
    actor.load_state_dict(payload["actor"], strict=True); actor.eval()
    # Fixed-task placement must reset both V13 filter and shaping state.
    orig_set = v9._set_fixed_eval_task
    def set_task(e, obj_xy, goal_xy, mass=5., friction=.15):
        out = orig_set(e, obj_xy, goal_xy, mass, friction)
        cur_l, cur_a = e.robot.data.root_lin_vel_b, e.robot.data.root_ang_vel_b
        e.v13_lin_filter[:] = cur_l; e.v13_ang_filter[:] = cur_a
        geometry = (lambda ee: v13.face_contact_geometry(
            ee, args.face_margin_tangent_m, args.face_margin_vertical_m,
            args.base_to_pusher_reach_m, args.face_pre_offset_m
        )) if args.face_capture else v13.contact_geometry
        cd, face, _, _, _ = geometry(e); e.v13_prev_contact_d[:] = cd; e.v13_prev_face[:] = face
        if args.face_capture:
            e.v13_prev_face_phi[:] = e.v13_face_phi
        e.v13_prev_no_contact[:] = True; e.v13_prev_bilateral[:] = False
        return out
    v9._set_fixed_eval_task = set_task
    # Face-aware overlay and per-step trace.  The inherited V9 evaluator remains
    # responsible for lifecycle/termination/video timing; this wrapper only adds
    # selected-face markers and explicit event telemetry.
    active_out = {"path": None, "trace": [], "events": set()}
    original_images = v9._eval_images
    def face_images(e, sim, label, goal_xy, robot_xy, box_xy, traj_robot, traj_box):
        import cv2, numpy as np, traceback
        front, side, top = original_images(e, sim, label, goal_xy, robot_xy, box_xy, traj_robot, traj_box)
        if args.face_capture and hasattr(e, "v13_face_center_world"):
            top = top.copy()
            xmin, xmax, ymin, ymax = -3.8, 4.2, -3.8, 3.8
            def px(p):
                return (int((float(p[0])-xmin)/(xmax-xmin)*620+10), int((ymax-float(p[1]))/(ymax-ymin)*460+10))
            fc=e.v13_face_center_world[0].detach().cpu().numpy(); n=e.v13_face_normal_world[0].detach().cpu().numpy(); pc=e.v13_face_p_contact[0].detach().cpu().numpy(); pp=e.v13_face_p_pre[0].detach().cpu().numpy(); face_idx=int(e.v13_face_selected_idx[0].item())
            # Tangent is the local Y direction for +/-X faces and local X for +/-Y.
            half_t = .35 if face_idx < 2 else .70
            margin = args.face_margin_tangent_m or 0.; tw = e.v13_face_normal_world.new_tensor([0.,0.,0.])
            # Recover tangent from the face normal in the horizontal plane.
            if face_idx < 2: t=np.array([0.,1.,0.])
            else: t=np.array([1.,0.,0.])
            cv2.line(top, px(fc-t*(half_t-margin)), px(fc+t*(half_t-margin)), (0,220,0), 3)
            cv2.arrowedLine(top, px(fc), px(fc+n*.18), (0,0,255), 2, tipLength=.25)
            cv2.circle(top, px(pc), 6, (255,0,0), -1); cv2.circle(top, px(pp), 6, (0,140,255), -1)
            cv2.putText(top, f"face={('-X','+X','-Y','+Y')[face_idx]} green=patch blue=pre red=contact", (12,55), cv2.FONT_HERSHEY_SIMPLEX, .42, (20,20,20), 1)
            if active_out["path"] is not None:
                met=e.latest_metrics; left=bool(met.get("left_contact", torch.zeros(1,device=e.device,dtype=torch.bool))[0]); right=bool(met.get("right_contact", torch.zeros(1,device=e.device,dtype=torch.bool))[0]); bil=left and right
                dpre=float(e.v13_face_p_pre.new_tensor([0.]).item()) if False else float(torch.linalg.vector_norm(e.robot.data.root_pos_w[0,:2]-e.v13_face_p_pre[0,:2]).item())
                dcontact=float(torch.linalg.vector_norm(e.robot.data.root_pos_w[0,:2]-e.v13_face_p_contact[0,:2]).item())
                row={"time_s":float(len(active_out["trace"])+1)*.02,"selected_face":('-X','+X','-Y','+Y')[face_idx],"selected_face_index":face_idx,"d_pre":dpre,"d_contact":dcontact,"face_distance_L":float(e.v13_face_patch_distance[0,0].item()),"face_distance_R":float(e.v13_face_patch_distance[0,1].item()),"face_phi":float(e.v13_face_phi[0].item()),"surface_gap_L":float(e.v13_face_normal_gap[0,0].item()-0.032),"surface_gap_R":float(e.v13_face_normal_gap[0,1].item()-0.032),"left_contact":left,"right_contact":right,"bilateral":bil,"root_x":float(e.robot.data.root_pos_w[0,0].item()),"root_y":float(e.robot.data.root_pos_w[0,1].item()),"box_x":float(e.box.data.root_pos_w[0,0].item()),"box_y":float(e.box.data.root_pos_w[0,1].item()),"hl_vx":float(e.command[0,0].item()),"hl_wz":float(e.command[0,2].item())}
                active_out["trace"].append(row)
                events=active_out["events"]
                if dpre < .60 and not (left or right) and "CONTACT_STANCE_ENTER" not in events:
                    events.add("CONTACT_STANCE_ENTER"); cv2.imwrite(str(active_out["path"]/"CONTACT_STANCE_ENTER_TOPDOWN.png"), top)
                if (left or right) and "FIRST_CONTACT" not in events:
                    events.add("FIRST_CONTACT"); cv2.imwrite(str(active_out["path"]/"FIRST_CONTACT_FACE_TOPDOWN.png"), top)
                if bil and "FIRST_BILATERAL" not in events:
                    events.add("FIRST_BILATERAL"); cv2.imwrite(str(active_out["path"]/"FIRST_BILATERAL_FACE_TOPDOWN.png"), top)
        return front, side, top
    v9._eval_images = face_images
    cases = {
        "FRONT": ((1.8, 0.), (3., 0.)),
        "LEFT30": ((1.8, 0.), (3.*math.cos(math.radians(30)), 3.*math.sin(math.radians(30)))),
        "RIGHT30": ((1.8, 0.), (3.*math.cos(math.radians(-30)), 3.*math.sin(math.radians(-30)))),
    }
    summary = {"deterministic_mean": True, "eval_seconds_cap": args.seconds,
               "checkpoint": {"checkpoint": str(args.checkpoint.resolve()), "update": payload.get("update")},
               "face_geometry": {
                   "enabled": bool(args.face_capture),
                   "margin_tangent_m": args.face_margin_tangent_m,
                   "margin_vertical_m": args.face_margin_vertical_m,
                   "base_to_pusher_normal_reach_m": args.base_to_pusher_reach_m,
                   "pre_offset_m": args.face_pre_offset_m,
               },
               "cases": {}}
    try:
        with torch.no_grad():
            for i, label in enumerate([x.strip().upper() for x in args.cases.split(",") if x.strip()]):
                obj, goal = cases[label]; out = root / "evaluation" / f"u{int(payload.get('update', 0))}" / label
                active_out["path"] = out; active_out["trace"] = []; active_out["events"] = set()
                print(f"FACE_EVAL_START {label}", flush=True)
                try:
                    summary["cases"][label] = v9._eval_case(env, v6, actor, f"V13_{label}", obj, goal, out, args.seed+i, args.seconds, True)
                except BaseException:
                    traceback.print_exc()
                    raise
                print(f"FACE_EVAL_DONE {label}", flush=True)
                if args.face_capture and active_out["trace"]:
                    import csv
                    with (out/"face_metrics.csv").open("w",newline="") as f:
                        w=csv.DictWriter(f,fieldnames=list(active_out["trace"][0])); w.writeheader(); w.writerows(active_out["trace"])
                    (out/"FACE_EVENTS.json").write_text(json.dumps(sorted(active_out["events"]),indent=2)+"\n")
        (root / "V13_DETERMINISTIC_EVALUATION_SUMMARY.json").write_text(json.dumps(summary, indent=2, sort_keys=True, default=str)+"\n")
        print(json.dumps(summary, indent=2, default=str), flush=True)
    finally:
        try: env.close()
        finally: v6.simulation_app.close()


if __name__ == "__main__":
    main()
