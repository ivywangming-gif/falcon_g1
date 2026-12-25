#!/usr/bin/env python3
"""S2X-v2 deterministic coupled-reach preflight (no network, no PPO).

This is intentionally a small read-only gate.  The recovered FALCON branches
are frozen and the two cases differ only in the bounded high-level upper
residual.  The runner uses the audited 200 Hz PhysX/PD and 50 Hz FALCON path;
one high-level command is applied per 20 ms control step.
"""
from __future__ import annotations

import argparse, csv, hashlib, json, math, os, sys, time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
CAPSULE = REPO / ".cache/s2u_g_realistic_pusher/g1_usd/g1_29dof_realistic_capsule_pusher.usda"
RECOVERED = RUNS / "stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts"
LOWER_PATH = RECOVERED / "lower_actor_recovered.pt"
UPPER_PATH = RECOVERED / "upper_actor_recovered.pt"
PREVIEW = RUNS / "s2u_g_realistic_pusher_precontact_preview_20260823/POSITION_ONLY_IK_PRECONTACT.json"
OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
PHYSICS_DT, CONTROL_DT = .005, .020
HL_HZ, FALCON_HZ, PD_HZ = 50, 50, 200
ACTION_SCALE = .25
CONTACT_THRESHOLD_N = .25
ILLEGAL_THRESHOLD_N = .25
GOAL_DISTANCE_M = 1.20
BOX_MASS, BOX_FRICTION = 5.0, .15
BOX_DIMS = (1.4, .7, .8)
# The authored Capsule is translated by +0.065 m and has an extent ending at
# local x=.130 m. The physical forward tip is therefore x=.195 m.
NOSE_LEFT = np.array([.195, -.01462729, .01], dtype=np.float32)
NOSE_RIGHT = np.array([.195, .01462729, .01], dtype=np.float32)
BEST_RESIDUAL = np.array([
    -.08241036402339136, .22542317402239337, .18278540017782136,
    -.1479774050100725, .03727812741303649, -.0692992025210481,
    .12922191265062022, -.17404501527825345, -.2280804948517975,
    -.24257495967088322, .15128748143307563, -.039140960571030115,
    -.0004063452189410066, -.13354068185825757,
], dtype=np.float32)


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20260823)
    p.add_argument("--seconds", type=float, default=10.)
    return p.parse_args()


ARGS = args(); ARGS.run_root = ARGS.run_root.resolve(); ARGS.run_root.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]

# Importing the base worker launches the same Isaac Lab app and scene.  It is
# explicitly put in video mode so both global cameras are available.
old_argv = list(sys.argv)
sys.argv = [str(REPO / "scripts/push_falcon_s1_worker.py"), "--mode", "video",
            "--run-root", str(ARGS.run_root / "_scene_bootstrap"), "--num-envs", "1",
            "--seed", str(ARGS.seed)]
try:
    import push_falcon_s1_worker as s1
finally:
    sys.argv = old_argv

import torch
from falcon_g1.cp1_7_training import build_actor_frame_torch
from falcon_g1.s1_push_training import recovered_actor_branch, sha256
from isaaclab.sensors import Camera, CameraCfg
import isaaclab.sim as sim_utils


def plain(v):
    if isinstance(v, torch.Tensor): return plain(v.detach().cpu().tolist())
    if isinstance(v, np.ndarray): return plain(v.tolist())
    if isinstance(v, dict): return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [plain(x) for x in v]
    if isinstance(v, (float, np.floating)): return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, (int, np.integer, bool)) or v is None or isinstance(v, str): return v
    return str(v)


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(plain(value), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def quat_inv_rotate(q, v):
    w, x, y, z = q.unbind(-1); qv = torch.stack((-x, -y, -z), -1)
    uv = torch.cross(qv, v, dim=-1); uuv = torch.cross(qv, uv, dim=-1)
    return v + 2 * (w.unsqueeze(-1) * uv + uuv)


def quat_rotate(q, v):
    w, x, y, z = q.unbind(-1); qv = torch.stack((x, y, z), -1)
    uv = torch.cross(qv, v, dim=-1); uuv = torch.cross(qv, uv, dim=-1)
    return v + 2 * (w.unsqueeze(-1) * uv + uuv)


@s1.configclass
class GateCfg(s1.S1EnvCfg):
    episode_length_s = 10.0


class GateEnv(s1.S1Env):
    def __init__(self, cfg):
        self._gate_constructing = True
        super().__init__(cfg)
        self._gate_constructing = False
        self.vofa_command = torch.zeros(self.num_envs, 3, device=self.device)
        self.vofa_upper_ref = torch.zeros(self.num_envs, 14, device=self.device)
        self.goal_world = torch.zeros(self.num_envs, 3, device=self.device)
        self.hl_prev = torch.zeros(self.num_envs, 17, device=self.device)
        self.history = torch.zeros(self.num_envs, 5, 115, device=self.device)
        self.torso = self.robot.body_names.index("torso_link")

    def _setup_scene(self):
        # Same lifecycle as the audited worker, with both cameras registered
        # before clone/reset so Isaac initializes their per-env views.
        from isaaclab.assets import Articulation, RigidObject
        from isaaclab.sensors import ContactSensor
        self.robot = Articulation(self.cfg.robot)
        self.box = RigidObject(self.cfg.box)
        self.box_robot_contact = ContactSensor(self.cfg.box_robot_contact)
        self.all_contacts = ContactSensor(self.cfg.all_robot_contact)
        self.scene.articulations["robot"] = self.robot
        self.scene.rigid_objects["box"] = self.box
        self.scene.sensors["box_robot_contact"] = self.box_robot_contact
        self.scene.sensors["all_contacts"] = self.all_contacts
        self.camera = Camera(CameraCfg(
            prim_path="/World/envs/env_.*/ReviewCamera", update_period=0.0,
            height=480, width=640, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0,
                horizontal_aperture=20.955, clipping_range=(.1, 30.0))))
        self.side_camera = Camera(CameraCfg(
            prim_path="/World/envs/env_.*/S2XSideCamera", update_period=0.0,
            height=480, width=640, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, focus_distance=4.0,
                horizontal_aperture=20.955, clipping_range=(.1, 30.0))))
        self.scene.sensors["camera"] = self.camera
        self.scene.sensors["s2x_side_camera"] = self.side_camera
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        sim_utils.DomeLightCfg(intensity=2000.0, color=(.75, .75, .75)).func("/World/Light", sim_utils.DomeLightCfg(intensity=2000.0, color=(.75, .75, .75)))

    def _actor_frame(self):
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        cmd = getattr(self, "vofa_command", torch.zeros(self.num_envs, 3, device=self.device))
        ref = getattr(self, "vofa_upper_ref", torch.zeros(self.num_envs, 14, device=self.device))
        return build_actor_frame_torch({
            "actions": self.previous_action,
            "base_ang_vel": self.robot.data.root_ang_vel_b,
            "command_ang_vel": cmd[:, 2:3],
            "command_base_height": torch.full((self.num_envs, 1), .75, device=self.device),
            "command_lin_vel": cmd[:, :2],
            "command_stand": torch.ones((self.num_envs, 1), device=self.device),
            "command_waist_dofs": torch.zeros(self.num_envs, 3, device=self.device),
            "dof_pos": q - self.default, "dof_vel": dq,
            "projected_gravity": self.robot.data.projected_gravity_b,
            "ref_upper_dof_pos": ref,
        })

    def _pre_physics_step(self, actions):
        self.actions = actions.clamp(-s1.ACTION_LIMIT, s1.ACTION_LIMIT)
        target = self.default + ACTION_SCALE * self.actions
        target[:, 15:] = self.vofa_upper_ref + ACTION_SCALE * self.actions[:, 15:]
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        self.processed_actions = target[:, self.to_isaac]
        self.actual_command.copy_(self.vofa_command)
        self.episode_step += 1

    def _get_rewards(self):
        self.latest_terms, self.latest_metrics = {}, {}
        self.previous_joint_vel = self.robot.data.joint_vel.clone()
        return torch.zeros(self.num_envs, device=self.device)

    def _reset_idx(self, env_ids=None):
        if getattr(self, "history", None) is not None and self.history.shape[-1] != 115:
            self.history = torch.zeros(self.num_envs, 5, 115, device=self.device)
        super()._reset_idx(env_ids)
        if self._gate_constructing or not hasattr(self, "vofa_command"):
            return
        ids = self.robot._ALL_INDICES if env_ids is None else env_ids.to(self.device, dtype=torch.long)
        self.vofa_command[ids] = 0.; self.vofa_upper_ref[ids] = 0.; self.hl_prev[ids] = 0.
        self.goal_world[ids] = self.box.data.root_pos_w[ids] + torch.tensor((GOAL_DISTANCE_M, 0., 0.), device=self.device)

    def nose_positions(self):
        pos = self.robot.data.body_pos_w[:, [self.left_hand, self.right_hand]]
        quat = self.robot.data.body_quat_w[:, [self.left_hand, self.right_hand]]
        off = torch.tensor(np.stack((NOSE_LEFT, NOSE_RIGHT)), device=self.device)
        return pos + quat_rotate(quat, off.unsqueeze(0).expand(self.num_envs, -1, -1))

    def body_relative_geometry(self):
        box = self.box.data.root_pos_w
        root = self.robot.data.root_pos_w; rq = self.robot.data.root_quat_w
        hand = self.robot.data.body_pos_w[:, [self.left_hand, self.right_hand]]
        obj_center_dist = torch.linalg.vector_norm(hand - box[:, None, :], dim=-1)
        fixed = torch.tensor([[.3540435313, .1794033396, .6766785182], [.3537263465, -.1796629797, .6764707461]], device=self.device)
        fixed_dist = torch.linalg.vector_norm(self.nose_positions() - fixed[None], dim=-1)
        nose = self.nose_positions(); rear = box[:, None, 0] - .70
        gap = rear - nose[:, :, 0]
        rel_box_base = quat_inv_rotate(rq, box - root)
        hand_obj_base = quat_inv_rotate(rq[:, None, :].expand(self.num_envs, 2, 4), hand - box[:, None, :])
        return obj_center_dist, fixed_dist, gap, rel_box_base, hand_obj_base

    def vofa_metrics(self):
        obj_dist, fixed_dist, gap, rel_box_base, hand_obj_base = self.body_relative_geometry()
        # Paper-faithful reach is object-centre based; fixed contact points are
        # reported independently and never enter this term.
        rr = torch.exp(-obj_dist.square() / (2.0 ** 2))
        reach_raw = 2 * rr[:, 0] * rr[:, 1] / (rr[:, 0] + rr[:, 1] + 1e-8)
        goal_dist = torch.linalg.vector_norm(self.goal_world - self.box.data.root_pos_w, dim=-1)
        push_raw = torch.exp(-goal_dist.square() / (10.0 ** 2))
        robot_obj = self.box.data.root_pos_w - self.robot.data.root_pos_w
        goal_obj = self.goal_world - self.box.data.root_pos_w
        cos = torch.nn.functional.cosine_similarity(robot_obj, goal_obj, dim=-1).clamp(-1., 1.)
        alignment_raw = torch.exp(-((1. - cos) / .25) ** 2)
        return {"reach_raw": reach_raw, "reach_weighted": 1.25 * reach_raw,
                "push_raw": push_raw, "push_weighted": 2.5 * push_raw,
                "alignment_raw": alignment_raw, "alignment_weighted": 2.0 * alignment_raw,
                "track_raw": torch.full_like(reach_raw, float("nan")), "track_weighted": torch.full_like(reach_raw, float("nan")),
                "ee_object_left_m": obj_dist[:, 0], "ee_object_right_m": obj_dist[:, 1],
                "fixed_target_left_m": fixed_dist[:, 0], "fixed_target_right_m": fixed_dist[:, 1],
                "pusher_box_gap_left_m": gap[:, 0], "pusher_box_gap_right_m": gap[:, 1],
                "object_rel_base_x_m": rel_box_base[:, 0], "object_rel_base_y_m": rel_box_base[:, 1],
                "hand_object_base_left_x_m": hand_obj_base[:, 0, 0], "hand_object_base_right_x_m": hand_obj_base[:, 1, 0]}


def load_frozen(device):
    lp = torch.load(LOWER_PATH, map_location="cpu", weights_only=False)
    up = torch.load(UPPER_PATH, map_location="cpu", weights_only=False)
    if lp.get("official_onnx_sha256") != OFFICIAL_SHA or up.get("official_onnx_sha256") != OFFICIAL_SHA:
        raise RuntimeError("S2X_V2_OFFICIAL_HASH_MISMATCH")
    low, upm = recovered_actor_branch(lp).to(device).eval(), recovered_actor_branch(up).to(device).eval()
    for m in (low, upm):
        for p in m.parameters(): p.requires_grad_(False)
    return low, upm, {"lower_file_sha256": sha256(LOWER_PATH), "upper_file_sha256": sha256(UPPER_PATH), "official_onnx_sha256": OFFICIAL_SHA}


def save_png(env, path, side=False, label=""):
    import cv2
    cam = env.side_camera if side else env.camera
    center = (env.robot.data.root_pos_w[0, :3] + env.box.data.root_pos_w[0, :3]) * .5
    eye = center + torch.tensor((2.8, 3.8 if side else -3.8, 1.65), device=env.device)
    target = center + torch.tensor((0., 0., .72), device=env.device)
    cam.set_world_poses_from_view(eye.unsqueeze(0), target.unsqueeze(0)); cam.update(CONTROL_DT); env.sim.render()
    rgb = cam.data.output["rgb"][0].detach().cpu().numpy()[..., :3].astype(np.uint8)
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.putText(image, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .55, (245,245,245), 2)
    path.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(path), image)


def run_case(env, low, up, case, residual, run_root):
    import cv2
    env.reset(seed=ARGS.seed)
    env.vofa_command.zero_(); env.vofa_upper_ref.zero_(); env.hl_prev.zero_()
    # Keep nominal upper centre unchanged; B only ramps the bounded audit
    # residual under the registered 0.01 rad/20 ms slew limit.
    target_res = torch.tensor(residual, device=env.device).view(1, 14)
    max_steps = int(math.ceil(ARGS.seconds / CONTROL_DT))
    out = run_root / case; out.mkdir(parents=True, exist_ok=True)
    # Warm both RTX cameras after reset.  Without this render warm-up Isaac
    # can leave the first camera encoder with a zero-frame MP4 while the
    # second camera is already valid; no physics step is taken here.
    for _ in range(3):
        for cam in (env.camera, env.side_camera): cam.update(CONTROL_DT)
        env.sim.render()
    front_frames=[]; side_frames=[]
    rows=[]; first_contact=None; first_bilateral=None; first_illegal=None; first_term=None; bil_run=0; bil_max=0; closest=None; events={}; event_frames={}
    start=time.monotonic()
    with torch.no_grad():
        for step in range(max_steps):
            t=step*CONTROL_DT
            cmd=min(.3, .012*step)
            env.vofa_command[0]=torch.tensor((cmd,0.,0.), device=env.device)
            if case == "NOMINAL_BASE_APPROACH": env.vofa_upper_ref.zero_()
            else:
                delta=(target_res-env.vofa_upper_ref).clamp(-.01,.01); env.vofa_upper_ref.add_(delta)
            low_obs=env.history.reshape(1,-1)
            native=torch.cat((low(low_obs), up(low_obs)), dim=-1)
            _, _, term, trunc, _ = env.step(native)
            gm=env.body_relative_geometry(); vm=env.vofa_metrics(); force=env._contact_forces()[0]
            fn=torch.linalg.vector_norm(force, dim=-1)
            # ContactSensor history can expose the reset write before its
            # first post-reset physics sample. Ignore only control step 0 for
            # legal-contact event/duration metrics and retain its raw force in
            # the CSV for audit.
            telemetry_valid = step > 0
            lc=bool(telemetry_valid and fn[env.box_left_contact_id] > CONTACT_THRESHOLD_N); rc=bool(telemetry_valid and fn[env.box_right_contact_id] > CONTACT_THRESHOLD_N); both=lc and rc
            illegal_vals=fn[env.illegal_ids]; illegal=bool(illegal_vals.numel() and illegal_vals.max() > ILLEGAL_THRESHOLD_N)
            root_vx=float(env.robot.data.root_lin_vel_b[0,0]); box_tw=env._box_twist_B()[0]
            if closest is None or float(gm[2].min()) < closest["gap_m"]:
                closest={"step":step,"time_s":t,"gap_m":float(gm[2].min())}
                events["closest_precontact"]=(step,t)
            if both: bil_run += 1; bil_max=max(bil_max,bil_run)
            else: bil_run=0
            if (lc or rc) and first_contact is None:
                first_contact=t; events["first_contact"]=(step,t)
            if both and first_bilateral is None:
                first_bilateral=t; events["first_bilateral"]=(step,t)
            if illegal and first_illegal is None:
                first_illegal=t; events["first_illegal"]=(step,t)
            done=bool(term[0] or trunc[0])
            if done and first_term is None:
                first_term=t; events["termination"]=(step,t)
            row={"case":case,"step":step,"time_s":t,"telemetry_valid":int(telemetry_valid),"hl_vx":cmd,"hl_vy":0.,"hl_wz":0.,"upper_ref_norm":float(torch.linalg.vector_norm(env.vofa_upper_ref)),"root_vx":root_vx,"box_vx":float(box_tw[0]),"box_vy":float(box_tw[1]),"box_wz":float(box_tw[2]),"box_x":float(env.box.data.root_pos_w[0,0]),"ee_object_left_m":float(vm["ee_object_left_m"][0]),"ee_object_right_m":float(vm["ee_object_right_m"][0]),"fixed_target_left_m":float(vm["fixed_target_left_m"][0]),"fixed_target_right_m":float(vm["fixed_target_right_m"][0]),"pusher_box_gap_left_m":float(vm["pusher_box_gap_left_m"][0]),"pusher_box_gap_right_m":float(vm["pusher_box_gap_right_m"][0]),"left_contact":int(lc),"right_contact":int(rc),"bilateral":int(both),"bilateral_run_s":bil_run*CONTROL_DT,"bilateral_max_s":bil_max*CONTROL_DT,"illegal":int(illegal),"fall_or_term":int(done),"left_force_n":float(fn[env.box_left_contact_id]),"right_force_n":float(fn[env.box_right_contact_id]),"illegal_force_max_n":float(illegal_vals.max()) if illegal_vals.numel() else 0.,"reach_raw":float(vm["reach_raw"][0]),"reach_weighted":float(vm["reach_weighted"][0]),"push_raw":float(vm["push_raw"][0]),"push_weighted":float(vm["push_weighted"][0]),"alignment_raw":float(vm["alignment_raw"][0]),"alignment_weighted":float(vm["alignment_weighted"][0]),"track_raw":None,"track_weighted":None}
            rows.append(row)
            # Camera pose is set before each render; one control frame is
            # encoded for one 20 ms step (no repeated slow-motion frames).
            center=(env.robot.data.root_pos_w[0,:3]+env.box.data.root_pos_w[0,:3])*.5; target=center+torch.tensor((0.,0.,.72),device=env.device)
            for cam, side in ((env.camera,False),(env.side_camera,True)):
                eye=center+torch.tensor((2.8,3.8 if side else -3.8,1.65),device=env.device); cam.set_world_poses_from_view(eye.unsqueeze(0),target.unsqueeze(0)); cam.update(CONTROL_DT)
            env.sim.render()
            current_frames={}
            for cam,key in ((env.camera,"front"),(env.side_camera,"side")):
                rgb=cam.data.output["rgb"][0].detach().cpu().numpy()[...,:3].astype(np.uint8); image=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
                cv2.putText(image,f"S2X-v2 {case}  t={t:.2f}s  root_vx={root_vx:+.3f}",(12,26),cv2.FONT_HERSHEY_SIMPLEX,.52,(245,245,245),2)
                cv2.putText(image,f"L/R={int(lc)}/{int(rc)} gap={float(gm[2].min()):+.3f}m",(12,50),cv2.FONT_HERSHEY_SIMPLEX,.46,(120,240,180),1); current_frames[key]=image.copy()
                (front_frames if key == "front" else side_frames).append(image.copy())
            for name in ("closest_precontact", "first_contact", "first_bilateral", "first_illegal", "termination"):
                if name in events and name not in event_frames: event_frames[name]=current_frames.copy()
            if done or (first_contact is not None and t-first_contact >= .5): break
    writer_f=cv2.VideoWriter(str(out / "GLOBAL_FRONT.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50.,(640,480))
    writer_s=cv2.VideoWriter(str(out / "GLOBAL_SIDE.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50.,(640,480))
    for image in front_frames: writer_f.write(image)
    for image in side_frames: writer_s.write(image)
    writer_f.release(); writer_s.release()
    for name,(st,_) in events.items():
        import cv2
        frames=event_frames.get(name, {})
        if "front" in frames: cv2.imwrite(str(out/f"{name}.png"), frames["front"])
        if "side" in frames: cv2.imwrite(str(out/f"{name}_SIDE.png"), frames["side"])
    with (out/"metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]) if rows else ["case"]); w.writeheader(); w.writerows(rows)
    valid_rows=[r for r in rows if r.get("telemetry_valid",0)]
    summary={"case":case,"steps":len(rows),"duration_s":len(rows)*CONTROL_DT,"first_contact_s":first_contact,"first_bilateral_s":first_bilateral,"first_illegal_s":first_illegal,"termination_s":first_term,"contact_at_reset":False,"contact_immediate_after_reset":bool(first_contact is not None and first_contact<=CONTROL_DT),"raw_reset_force_frame":{"left_n":rows[0]["left_force_n"] if rows else None,"right_n":rows[0]["right_force_n"] if rows else None},"bilateral_fraction":float(np.mean([r["bilateral"] for r in valid_rows])) if valid_rows else 0.,"longest_bilateral_duration_s":bil_max*CONTROL_DT,"peak_left_force_n":float(max((r["left_force_n"] for r in valid_rows),default=0.)),"peak_right_force_n":float(max((r["right_force_n"] for r in valid_rows),default=0.)),"root_vx_mean_last2s":float(np.mean([r["root_vx"] for r in rows if r["time_s"]>=max(0,rows[-1]["time_s"]-2)])) if rows else None,"box_vx_mean_last2s":float(np.mean([r["box_vx"] for r in rows if r["time_s"]>=max(0,rows[-1]["time_s"]-2)])) if rows else None,"box_displacement_m":float(rows[-1]["box_x"]-rows[0]["box_x"]) if rows else None,"vofa_reach_start":rows[0]["reach_raw"] if rows else None,"vofa_reach_end":rows[-1]["reach_raw"] if rows else None,"vofa_reach_delta":(rows[-1]["reach_raw"]-rows[0]["reach_raw"]) if rows else None,"video_fps":50,"video_frames":len(rows),"events":events,"closest_precontact":closest,"elapsed_wall_s":time.monotonic()-start}
    write_json(out/"summary.json",summary); return summary


def main():
    torch.manual_seed(ARGS.seed); np.random.seed(ARGS.seed)
    cfg=GateCfg(); cfg.scene.num_envs=1; cfg.terrain.num_envs=1; cfg.seed=ARGS.seed; cfg.robot.spawn.usd_path=str(CAPSULE)
    env=GateEnv(cfg); env.reset(seed=ARGS.seed); low,up,hashes=load_frozen(env.device)
    track_names=[n for n in env.robot.body_names if "head" in n.lower() or "camera" in n.lower()]
    pre=json.loads(PREVIEW.read_text()) if PREVIEW.is_file() else {}
    contract={"schema":"S2X_V2_PRETRAIN_COUPLED_REACH_GATE","training":False,"timing":{"physics_pd_hz":PD_HZ,"falcon_hz":FALCON_HZ,"high_level_hz":HL_HZ,"high_level_hold_falcon_steps":1,"control_dt_s":CONTROL_DT},"slew_per_20ms":{"dvx":.012,"dvy":.008,"dwz":.02,"dUpper_rad":.01},"obs":{"frame":"robot_base","fields":["EE-object relative position","object orientation relative robot base","relative goal","base velocities","projected gravity","upper14 q/dq","previous high-level action"],"actor_dim":"115-frame native low-level plus logged robot-base geometric block","head_tracking_status":"TRACK_ADAPTATION_UNAVAILABLE" if not track_names else "AVAILABLE","head_frames":track_names},"vofa_reward":{"reach":"harmonic_mean(exp(-||p_ee_i-p_obj||^2/2.0^2))","reach_weight":1.25,"push":"exp(-||p_goal-p_obj||^2/10.0^2)","push_weight":2.5,"alignment":"exp(-((1-cos(robot-object,object-goal))/0.25)^2)","alignment_weight":2.0,"tracking":"unavailable_without_explicit_G1_head_or_camera_frame","tracking_weight":1.0,"fixed_contact_targets":"metric_only"},"nominal_upper_center_14d":[0.]*14,"best_bounded_residual_14d":BEST_RESIDUAL.tolist(),"bounded_residual_range":[-.25,.25],"physics":{"box_dimensions_m":BOX_DIMS,"mass_kg":BOX_MASS,"floor_friction":BOX_FRICTION,"dynamic":True,"asset":str(CAPSULE),"capsule_sha256":hashlib.sha256(CAPSULE.read_bytes()).hexdigest() if CAPSULE.is_file() else None},"frozen_falcon_hashes":hashes,"history_dedup":"q0->qpush/frozen-FALCON failure routes not rerun","precontact_reference":pre.get("solved_nose_centers_world_m")}
    write_json(ARGS.run_root/"S2X_V2_PREFLIGHT_CONFIG.json",contract)
    summaries=[run_case(env,low,up,"NOMINAL_BASE_APPROACH",np.zeros(14,np.float32),ARGS.run_root),run_case(env,low,up,"BEST_BOUNDED_RESIDUAL_BASE_APPROACH",BEST_RESIDUAL,ARGS.run_root)]
    valid_acq=lambda s: (not s.get("contact_immediate_after_reset",False)) and s["longest_bilateral_duration_s"]>=.2
    reward_status="PASS_RECORDED_NO_OPTIMIZATION" if any((s["vofa_reach_delta"] or 0)>0 for s in summaries) else "FAIL_REACH_DECREASED_NO_OPTIMIZATION"
    verdict={"FULL_17D_COUPLED_REACHABILITY":"PASS" if any(valid_acq(s) and (s["vofa_reach_delta"] or 0)>0 for s in summaries) else "FAIL","NOMINAL_FALCON_MANIFOLD_STABILITY":"PASS" if summaries[0]["first_illegal_s"] is None and summaries[0]["termination_s"] is None else "FAIL","LEGAL_CONTACT_ACQUISITION":"PASS" if any(valid_acq(s) for s in summaries) else "FAIL","IMMEDIATE_POST_CONTACT_STABILITY":"PASS" if any(valid_acq(s) and s["first_illegal_s"] is None and s["termination_s"] is None for s in summaries) else "FAIL","VOFA_REWARD_GRADIENT_SANITY":reward_status,"S2X_V2_READY_FOR_PPO":"YES" if any(valid_acq(s) and (s["vofa_reach_delta"] or 0)>0 and s["first_illegal_s"] is None and s["termination_s"] is None for s in summaries) else "NO","failure_classification":"RESET_CONTACT_BEFORE_APPROACH" if all(s.get("contact_immediate_after_reset",False) for s in summaries) else None,"tracking_status":"TRACK_ADAPTATION_UNAVAILABLE" if not track_names else "AVAILABLE","cases":summaries}
    write_json(ARGS.run_root/"S2X_V2_PREFLIGHT_RESULT.json",verdict)
    print(json.dumps(plain(verdict),indent=2),flush=True)
    if hasattr(env,"close"): env.close()
    try: s1.simulation_app.close()
    except Exception: pass


if __name__=="__main__": main()
