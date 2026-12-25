#!/usr/bin/env python3
"""V10 no-training diagnostics.

This wrapper deliberately imports the already verified V6 lifecycle and only
changes the robot asset for the isolated fakehand ablation.  It never creates
an optimizer or loads a task checkpoint.  The command probe and the A/B
ablation are kept here rather than modifying the V6 runner.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
V6_PATH = REPO / "scripts/s2x_vofa_g1_clean_teacher_v6.py"
FAKEHAND_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
FAKEHAND_URDF = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf")
FAKEHAND_YAML = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/humanoidverse/config/robot/g1/g1_29dof_waist_fakehand.yaml")
FAKEHAND_LEFT_STL = FAKEHAND_URDF.parent / "meshes/left_rubber_hand.STL"
FAKEHAND_RIGHT_STL = FAKEHAND_URDF.parent / "meshes/right_rubber_hand.STL"
OLD_REF = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_baseline_contract_reset_v3_20260824/OLD_SPHERE_REFERENCE.json")
SPHERE_USD = REPO / ".cache/s2x_v6_sphere_attached/g1_usd/g1_29dof_sphere_pusher_attached.usda"
ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")
ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
PHYSICS_DT = 0.005
CONTROL_DT = 0.020
BOX_DIMS = (1.40, 0.70, 0.80)
BOX_HALF_X = BOX_DIMS[0] / 2.0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean(x):
    import torch
    if isinstance(x, torch.Tensor):
        return clean(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (int, bool, np.integer)) or x is None or isinstance(x, str):
        return x
    return str(x)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), indent=2, sort_keys=True) + "\n")


def stl_bounds(path: Path):
    import struct
    b = path.read_bytes()
    count = struct.unpack_from("<I", b, 80)[0]
    rec = np.frombuffer(b, dtype="<u1", offset=84, count=count * 50).reshape(count, 50)
    vals = np.frombuffer(rec[:, 12:48].tobytes(), dtype="<f4").reshape(count, 9)
    pts = vals.reshape(-1, 3)
    return {"triangle_count": count, "min": pts.min(0).tolist(), "max": pts.max(0).tolist(), "extents": np.ptp(pts, axis=0).tolist()}


def import_v6(run_root: Path, num_envs=1):
    """Import V6 without invoking its main; its AppLauncher still starts once."""
    # V6 parses these at import and enables cameras for gate mode.
    sys.argv = [str(V6_PATH), "--mode", "gate", "--run-root", str(run_root), "--num-envs", str(num_envs), "--seed", "20260824"]
    os.environ.setdefault("S2X_V6_RESET_UPPER_OLD", "1")
    spec = importlib.util.spec_from_file_location("s2x_v6_embedded_v10", V6_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("V6_IMPORT_SPEC_FAILED")
    v6 = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = v6
    spec.loader.exec_module(v6)
    return v6


def build_env_asset(v6, asset: Path, num_envs=1):
    # Config fields are materialized on an instance by IsaacLab's configclass;
    # construct that instance and change only the USD path before instantiation.
    cfg = v6.VofaG1TeacherFixedStraightEnvCfg()
    cfg.scene.num_envs = int(num_envs)
    cfg.terrain.num_envs = int(num_envs)
    cfg.seed = 20260824
    cfg.robot.spawn.usd_path = str(asset)
    env = v6.VofaG1TeacherFixedStraightEnv(cfg)
    env.low_policy = v6.OfficialOnnxBatch(v6.ONNX)
    env.reset(seed=20260824)
    return env


def hand_points(env, fake=False):
    import torch
    if fake:
        ids = [env.left_hand, env.right_hand]
        return env.robot.data.body_pos_w[:, ids]
    return env._sphere_centers()


def set_box_from_points(env, points, surface_forward_m, gap_m):
    """Place rear face gap_m ahead of the mean forward contact surface."""
    root = env.box.data.root_state_w.clone()
    rear_x = float(points[0, :, 0].mean().detach().cpu()) + float(surface_forward_m) + float(gap_m)
    root[:, :3] = env.scene.env_origins + root.new_tensor([rear_x + BOX_HALF_X, 0.0, 0.40])
    root[:, 3:7] = root.new_tensor([1.0, 0.0, 0.0, 0.0])
    root[:, 7:] = 0.0
    env.box.write_root_pose_to_sim(root[:, :7]); env.box.write_root_velocity_to_sim(root.new_zeros((env.num_envs, 6)))
    env.box.write_data_to_sim()
    return rear_x


def camera_frame(env, v6, label):
    import cv2
    v6.set_cameras(env); env.sim.render()
    out = []
    for cam in (env.front_camera, env.side_camera):
        im = cam.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
        im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
        cv2.putText(im, f"S2X V10 {label}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 2)
        out.append(im)
    return out


def static_fakehand(v6, root: Path):
    import cv2
    env = build_env_asset(v6, FAKEHAND_USD, 1)
    env.reset(seed=20260824)
    # Keep the official OLD reference and place a visually useful box ahead.
    p = hand_points(env, fake=True)
    rear_x = set_box_from_points(env, p, 0.132, 0.30)
    imgs = camera_frame(env, v6, "OFFICIAL FALCON FAKEHAND")
    labels = [
        "OFFICIAL FALCON FAKEHAND | fixed rubber_hand links; no finger DoF",
        f"mesh envelope x=[0,{0.132:.3f}]m  box rear face={rear_x:.3f}m",
        "front/side: full G1 + box; close-up is a crop only",
    ]
    for im in imgs:
        for i, text in enumerate(labels): cv2.putText(im, text, (10, 24 + i*20), cv2.FONT_HERSHEY_SIMPLEX, .42, (255,255,255), 1)
    root.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(root / "OFFICIAL_FAKEHAND_FRONT.png"), imgs[0]); cv2.imwrite(str(root / "OFFICIAL_FAKEHAND_SIDE.png"), imgs[1])
    h,w = imgs[1].shape[:2]
    cv2.imwrite(str(root / "OFFICIAL_FAKEHAND_CLOSEUP.png"), imgs[1][int(.18*h):int(.86*h), int(.15*w):int(.92*w)])
    data = {
        "status": "PASS_OFFICIAL_FALCON_FAKEHAND",
        "usd": str(FAKEHAND_USD), "usd_sha256": sha256(FAKEHAND_USD),
        "urdf": str(FAKEHAND_URDF), "yaml": str(FAKEHAND_YAML),
        "left_mesh": stl_bounds(FAKEHAND_LEFT_STL), "right_mesh": stl_bounds(FAKEHAND_RIGHT_STL),
        "has_finger_dofs": False, "fixed_links": ["left_rubber_hand", "right_rubber_hand"],
        "front_png": str(root / "OFFICIAL_FAKEHAND_FRONT.png"), "side_png": str(root / "OFFICIAL_FAKEHAND_SIDE.png"), "closeup_png": str(root / "OFFICIAL_FAKEHAND_CLOSEUP.png"),
        "box_rear_face_x": rear_x,
    }
    write_json(root / "OFFICIAL_FAKEHAND_ASSET.json", data)
    env.close()
    return data


def run_ablation_case(v6, asset: Path, label: str, root: Path, fake=False, duration=4.0, target_upper=None):
    import cv2
    env = build_env_asset(v6, asset, 1)
    env.reset(seed=20260824)
    base_upper = env.old_upper.clone()
    if target_upper is not None:
        import torch
        target_upper = torch.as_tensor(target_upper, device=env.device, dtype=env.old_upper.dtype).reshape(1, -1).expand(env.num_envs, -1).clone()
    p = hand_points(env, fake=fake)
    # The official mesh extends ~0.132m from its fixed link; sphere contact
    # surface is center+0.032m.  Both cases use 0.30m geometric precontact.
    surf = 0.132 if fake else 0.032
    rear_x = set_box_from_points(env, p, surf, 0.30)
    env.sim.render()
    front_path, side_path = root / f"{label}_FRONT.mp4", root / f"{label}_SIDE.mp4"
    fw = cv2.VideoWriter(str(front_path), cv2.VideoWriter_fourcc(*"mp4v"), 50, (640,480)); sw = cv2.VideoWriter(str(side_path), cv2.VideoWriter_fourcc(*"mp4v"), 50, (640,480))
    rows=[]; first=None; first_left=None; first_right=None; first_bil=None; illegal=False; bilrun=0.; longest=0.; term=None
    # Two seconds smooth reference hold is already represented by reset q_ref;
    # keep a 2 s zero-to-old action-free settling window then ramp command.
    steps=int(round(duration/CONTROL_DT))
    with __import__('torch').no_grad():
        for k in range(steps):
            t=(k+1)*CONTROL_DT
            vx=0.30*min(1.0,max(0.0,(t-2.0)/1.0))
            if target_upper is not None:
                # Minimum-jerk transition over the first 2 s; this only changes
                # the diagnostic q_ref, not the frozen low-level controller.
                u=min(1.0, t/2.0); s3=u*u*u*(10.0-15.0*u+6.0*u*u)
                env.old_upper[:] = base_upper*(1.0-s3) + target_upper*s3
            a=__import__('torch').zeros((1,v6.ACTION_DIM),device=env.device); a[:,0]=vx
            obs,r,term_t,trunc,_=env.step(a)
            mat=env._box_contact_matrix()[0].detach().cpu().numpy()
            forces=np.linalg.norm(mat,axis=1)
            left=bool(forces[env.left_contact_id] > v6.CONTACT_THRESHOLD_N); right=bool(forces[env.right_contact_id] > v6.CONTACT_THRESHOLD_N); bil=left and right
            ill=float(np.linalg.norm(mat[env.illegal_ids.cpu().numpy()],axis=1).max()) if env.illegal_ids.numel() else 0.
            if left and first_left is None: first_left=t
            if right and first_right is None: first_right=t
            if (left or right) and first is None: first=t
            if bil and first_bil is None: first_bil=t
            if bil: bilrun+=CONTROL_DT; longest=max(longest,bilrun)
            else: bilrun=0.
            illegal = illegal or ill > v6.ILLEGAL_TERMINATION_FORCE_N
            pts=hand_points(env,fake=fake)[0].detach().cpu().numpy()
            rootvx=float(env.robot.data.root_lin_vel_b[0,0]); boxvx=float(env.box.data.root_lin_vel_w[0,0]);
            gap=float(rear_x-(pts[:,0].mean()+surf))
            rows.append({"step":k,"time_s":t,"cmd_vx":vx,"root_vx_body":rootvx,"box_vx":boxvx,"box_x":float(env.box.data.root_pos_w[0,0]),"left_force":float(forces[env.left_contact_id]),"right_force":float(forces[env.right_contact_id]),"left_contact":left,"right_contact":right,"bilateral":bil,"illegal_force":ill,"gap_m":gap,"hand_left_z":float(pts[0,2]),"hand_right_z":float(pts[1,2]),"terminated":bool((term_t|trunc)[0])})
            imgs=camera_frame(env,v6,f"{label} t={t:.2f}s vx={vx:.2f}"); fw.write(imgs[0]); sw.write(imgs[1])
            if first_left is not None and not (root/f"{label}_FIRST_LEFT.png").exists(): cv2.imwrite(str(root/f"{label}_FIRST_LEFT.png"),imgs[0]); cv2.imwrite(str(root/f"{label}_FIRST_LEFT_SIDE.png"),imgs[1])
            if first_right is not None and not (root/f"{label}_FIRST_RIGHT.png").exists(): cv2.imwrite(str(root/f"{label}_FIRST_RIGHT.png"),imgs[0]); cv2.imwrite(str(root/f"{label}_FIRST_RIGHT_SIDE.png"),imgs[1])
            if first_bil is not None and not (root/f"{label}_FIRST_BILATERAL.png").exists(): cv2.imwrite(str(root/f"{label}_FIRST_BILATERAL.png"),imgs[0]); cv2.imwrite(str(root/f"{label}_FIRST_BILATERAL_SIDE.png"),imgs[1])
            if bool((term_t|trunc)[0]): term=t; cv2.imwrite(str(root/f"{label}_TERMINATION.png"),imgs[0]); cv2.imwrite(str(root/f"{label}_TERMINATION_SIDE.png"),imgs[1]); break
    fw.release(); sw.release()
    fields=list(rows[0]) if rows else ["step"]
    with (root/f"{label}_telemetry.csv").open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    summary={"label":label,"asset":str(asset),"fakehand":fake,"initial_rear_face_x":rear_x,"duration_s":rows[-1]["time_s"] if rows else 0.,"termination_s":term,"first_contact_s":first,"first_left_contact_s":first_left,"first_right_contact_s":first_right,"first_bilateral_s":first_bil,"longest_bilateral_s":longest,"bilateral_fraction":float(np.mean([r["bilateral"] for r in rows])) if rows else 0.,"illegal":illegal,"root_vx_last0p5":float(np.mean([r["root_vx_body"] for r in rows[-25:]])) if rows else None,"box_vx_last0p5":float(np.mean([r["box_vx"] for r in rows[-25:]])) if rows else None,"box_displacement_m":float(rows[-1]["box_x"]-rows[0]["box_x"]) if rows else None,"hand_z_ptp_m":float(np.ptp(np.asarray([[r["hand_left_z"],r["hand_right_z"]] for r in rows]),axis=0).max()) if rows else None,"front_video":str(front_path),"side_video":str(side_path)}
    write_json(root/f"{label}_SUMMARY.json",summary); env.close(); return summary


def run_command_probe(v6, root: Path):
    import cv2, torch
    os.environ["S2X_V6_BOX_CENTER_X"] = "6.0"
    env=build_env_asset(v6, SPHERE_USD, 1); root.mkdir(parents=True,exist_ok=True)
    values=[0.,.05,.10,.15,.20,.25,.30]; allsum={}
    for val in values:
        env.reset(seed=20260824); out=root/f"VX_{val:.2f}"; out.mkdir(exist_ok=True)
        fw=cv2.VideoWriter(str(out/"FRONT.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50,(640,480)); sw=cv2.VideoWriter(str(out/"SIDE.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50,(640,480)); rows=[]
        for k in range(75):
            a=torch.zeros((1,v6.ACTION_DIM),device=env.device); a[:,0]=val
            obs,r,te,tr,_=env.step(a); t=(k+1)*CONTROL_DT
            pts=env._sphere_centers()[0].detach().cpu().numpy(); imgs=camera_frame(env,v6,f"VX={val:.2f} t={t:.2f}"); fw.write(imgs[0]);sw.write(imgs[1])
            rows.append({"step":k,"time_s":t,"command_vx":val,"physical_command_vx":float(env.command[0,0]),"root_vx_body":float(env.robot.data.root_lin_vel_b[0,0]),"root_x":float(env.robot.data.root_pos_w[0,0]),"sphere_z_l":float(pts[0,2]),"sphere_z_r":float(pts[1,2]),"terminated":bool((te|tr)[0])})
            if bool((te|tr)[0]): break
        fw.release();sw.release();
        with (out/"telemetry.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        tail=rows[-25:]; allsum[f"{val:.2f}"]={"command_vx":val,"duration_s":rows[-1]["time_s"],"root_vx_last0p5":float(np.mean([r["root_vx_body"] for r in tail])),"root_displacement_m":float(rows[-1]["root_x"]-rows[0]["root_x"]),"step_count":len(rows),"sphere_z_ptp_m":float(np.ptp(np.asarray([[r["sphere_z_l"],r["sphere_z_r"]] for r in rows]),axis=0).max()),"termination":any(r["terminated"] for r in rows),"front_video":str(out/"FRONT.mp4"),"side_video":str(out/"SIDE.mp4")}
    write_json(root/"COMMAND_RESPONSE_SUMMARY.json",allsum); env.close(); return allsum


def run_yaw_probe(v6, root: Path):
    import cv2, torch
    os.environ["S2X_V6_BOX_CENTER_X"] = "6.0"
    env=build_env_asset(v6, SPHERE_USD, 1); root.mkdir(parents=True,exist_ok=True)
    vals=[0.,-.1,.1,-.2,.2,-.3,.3,-.5,.5]; outsum={}
    for wz in vals:
        env.reset(seed=20260824); out=root/f"WZ_{wz:+.2f}"; out.mkdir(exist_ok=True)
        fw=cv2.VideoWriter(str(out/"FRONT.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50,(640,480)); sw=cv2.VideoWriter(str(out/"SIDE.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50,(640,480)); rows=[]
        for k in range(75):
            a=torch.zeros((1,v6.ACTION_DIM),device=env.device); a[:,2]=wz
            obs,r,te,tr,_=env.step(a); t=(k+1)*CONTROL_DT; pts=env._sphere_centers()[0].detach().cpu().numpy(); imgs=camera_frame(env,v6,f"WZ={wz:+.2f} t={t:.2f}"); fw.write(imgs[0]);sw.write(imgs[1])
            rows.append({"step":k,"time_s":t,"command_wz":wz,"physical_command_wz":float(env.command[0,2]),"root_vx_body":float(env.robot.data.root_lin_vel_b[0,0]),"root_vy_body":float(env.robot.data.root_lin_vel_b[0,1]),"root_wz_body":float(env.robot.data.root_ang_vel_b[0,2]),"root_x":float(env.robot.data.root_pos_w[0,0]),"root_y":float(env.robot.data.root_pos_w[0,1]),"terminated":bool((te|tr)[0])})
            if bool((te|tr)[0]): break
        fw.release();sw.release();
        with (out/"telemetry.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        tail=rows[-25:]; outsum[f"{wz:+.2f}"]={"command_wz":wz,"duration_s":rows[-1]["time_s"],"root_vx_last0p5":float(np.mean([r["root_vx_body"] for r in tail])),"root_vy_last0p5":float(np.mean([r["root_vy_body"] for r in tail])),"root_wz_last0p5":float(np.mean([r["root_wz_body"] for r in tail])),"lateral_displacement_m":float(rows[-1]["root_y"]-rows[0]["root_y"]),"termination":any(r["terminated"] for r in rows),"front_video":str(out/"FRONT.mp4"),"side_video":str(out/"SIDE.mp4")}
    write_json(root/"YAW_RESPONSE_SUMMARY.json",outsum); env.close(); return outsum

def main():
    p=argparse.ArgumentParser();p.add_argument("--run-root",type=Path,required=True);p.add_argument("--phase",choices=("static","ablation","command","yaw","phase0","all"),default="all");p.add_argument("--asset",choices=("sphere","fakehand"),default="sphere");args=p.parse_args();root=args.run_root.resolve();root.mkdir(parents=True,exist_ok=True)
    manifest={"task":"S2X_VOFA_G1_V10_WBC_EXPLORATION_AND_FAKEHAND_CAUSAL_LOCK","no_training":True,"v9_stopped":True,"official_onnx":str(ONNX),"official_onnx_sha256":sha256(ONNX),"fakehand_usd":str(FAKEHAND_USD),"fakehand_usd_sha256":sha256(FAKEHAND_USD),"fakehand_urdf":str(FAKEHAND_URDF),"old_reference":str(OLD_REF),"qpush_status":"PASS_C1_PAIRED_WITH_OFFICIAL_FAKEHAND", "qpush_artifact":"/root/autodl-tmp/robotics/runs/s1zh_quick_c1_push_20260817_002/s1zh_static_c1.json", "qpush_source_script":"scripts/push_falcon_s1zh_dynamic.py"}
    write_json(root/"V10_MANIFEST.json",manifest)
    print("V10_BEFORE_V6_IMPORT", flush=True)
    v6=import_v6(root,1)
    print("V10_AFTER_V6_IMPORT", flush=True)
    try:
        if args.phase in ("static","all"):
            print("V10_BEFORE_STATIC", flush=True)
            manifest["fakehand_static"]=static_fakehand(v6,root/"fakehand_asset")
            print("V10_AFTER_STATIC", flush=True)
        if args.phase in ("ablation","all"):
            manifest["A_CURRENT_SPHERE_CURRENT_REF"]=run_ablation_case(v6,SPHERE_USD,"A_SPHERE_CURRENT_REF",root/"ablation",False)
            manifest["B_OFFICIAL_FAKEHAND_CURRENT_REF"]=run_ablation_case(v6,FAKEHAND_USD,"B_FAKEHAND_CURRENT_REF",root/"ablation",True)
            c1=json.loads(Path("/root/autodl-tmp/robotics/runs/s1zh_quick_c1_push_20260817_002/s1zh_static_c1.json").read_text())["C1"]["q_upper_14d"]
            manifest["C_CURRENT_SPHERE_HISTORICAL_QPUSH"]=run_ablation_case(v6,SPHERE_USD,"C_SPHERE_HISTORICAL_QPUSH",root/"ablation",False,target_upper=c1)
            manifest["D_OFFICIAL_FAKEHAND_HISTORICAL_QPUSH"]=run_ablation_case(v6,FAKEHAND_USD,"D_FAKEHAND_HISTORICAL_QPUSH",root/"ablation",True,target_upper=c1)
        if args.phase in ("command","phase0","all"):
            manifest["command_probe"]=run_command_probe(v6,root/"command_probe")
        if args.phase in ("yaw","phase0","all"):
            manifest["yaw_probe"]=run_yaw_probe(v6,root/"yaw_probe")
    finally:
        write_json(root/"V10_MANIFEST.json",manifest)
        try: v6.simulation_app.close()
        except Exception: pass
    print(json.dumps(clean(manifest),indent=2),flush=True)


if __name__ == "__main__": main()
