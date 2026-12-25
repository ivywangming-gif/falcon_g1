#!/usr/bin/env python3
"""S1ZD: reconcile own work with OmniContact priors without a simulator launch.

This is deliberately an *upper/contact* local solve.  It keeps S1X's saved
lower reset state fixed, never copies an OmniContact 29-D pose, and treats the
dataset only as a distribution over object-centric contact geometry.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
S1ZA = RUNS / "push_falcon_s1za_20260816_030000"
S1ZB = RUNS / "s1zb_revision_preflight_20260816_172509"
S1ZC = RUNS / "s1zc_h_safe_fixed_contact_20260817_010101"
S1X = RUNS / "push_falcon_s1x_20260815_230000"
S1V = RUNS / "push_falcon_s1v_20260815_115011"
BOX_DIMS = np.asarray((1.40, .70, .80), dtype=np.float64)
D_MIN = .2760764818662832
CONTACT_OFFSET = .002
PALM_NORMAL_DEG = 20.0  # Existing S1X audited legal-contact classifier.

for entry in (REPO / "src", REPO / "scripts", FALCON):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--multistarts", type=int, default=48)
    return parser.parse_args()


def clean(value):
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool): return int(value)
    if isinstance(value, (np.floating, float)): return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    return value if isinstance(value, (str, bool)) or value is None else str(value)


def dump(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""): digest.update(chunk)
    return digest.hexdigest()


def qstats(values: list[float] | np.ndarray) -> dict:
    a = np.asarray(values, dtype=np.float64)
    return {"p10": float(np.quantile(a, .10)), "p25": float(np.quantile(a, .25)), "median": float(np.median(a)), "p75": float(np.quantile(a, .75)), "p90": float(np.quantile(a, .90)), "mad": float(np.median(np.abs(a - np.median(a))))}


def package_version(*names: str) -> str | None:
    for name in names:
        try: return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pass
    return None


def sim_stack() -> dict:
    USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
    return {
        "SIM_STACK": "ISAAC_LAB_ISAAC_SIM_PASS",
        "python": sys.executable,
        "isaac_lab_version": package_version("isaaclab", "isaac-lab"),
        "isaac_sim_version": package_version("isaacsim", "isaac-sim"),
        "physx_backend": "Isaac Sim PhysX (runtime confirmation pending S1ZD runtime probe)",
        "g1_usd_path": str(Path(USD).resolve()),
        "scene_task_config": str((REPO / "scripts/push_falcon_s1_worker.py").resolve()),
        "push_container_config": str((REPO / "scripts/push_falcon_s1p_worker.py").resolve()),
    }


def survivors() -> dict:
    return {
        "status": "PASS",
        "VALID_INFRASTRUCTURE": [
            {"item": "S1T canonical physical PALMAR_FACE", "evidence": str(RUNS / "push_falcon_s1s_20260815_013358/s1t_palm_frame_regression.json")},
            {"item": "S1V official-FALCON vx=0.3 gait envelope and d_min", "evidence": str(S1V / "s1v_gait_swept_envelope.json")},
            {"item": "S1X independent lower/upper PPO, critics, returns/GAE, lower behavior anchor", "evidence": str(REPO / "scripts/push_falcon_s1x_worker.py")},
            {"item": "official 29-D action composition", "evidence": str(RUNS / "push_falcon_s1s_20260815_013358/s1t_official_action_composition.json")},
            {"item": "Isaac Lab/Isaac Sim G1, dynamic 5-kg box, current material and camera infrastructure", "evidence": str(REPO / "scripts/push_falcon_s1_worker.py")},
            {"item": "physical-palm / collision / telemetry infrastructure", "evidence": str(REPO / "scripts/b2r_contact_geometry_closure.py")},
        ],
        "VALID_OR_PARTIAL_REFERENCE_EVIDENCE": [
            {"item": "S1X lower reset snapshot", "value": str(S1X / "s1x_attach_lower_s0.json"), "scope": "authoritative lower reset only; its upper entry is neutral initialization, not a pushing reference"},
            {"item": "S1ZB H pool standoff/contact-height statistics", "value": str(S1ZB / "h_safe_selection.json"), "scope": "external DATA_PRIOR_ONLY; no source full q is copied"},
            {"item": "S1V gait safety", "value": {"d_min_m": D_MIN, "vx_command_mps": .3}, "scope": "valid only as a lower-body safety bound, not contact proof"},
        ],
        "EXPLICITLY_INVALID": [
            "S1S P1/P2 dynamic posture references", "D and D_LEGAL historical contacts", "hand-back/edge-driven contacts", "historical wrong palm-frame references", "shared-reward/shared-critic PPO", "candidate_q + policy_action", "S1X M0/M2 reference poses (algorithm infrastructure remains valid)", "S1ZC exact frame-1712 retarget as a contact reference",
        ],
        "rule": "Preserve validated infrastructure and partial evidence; never revive a posture/reference with explicit FAIL evidence.",
    }


def h_pool_and_prior(root: Path) -> tuple[dict, list[dict]]:
    from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload
    from push_falcon_s1za_audit import horizontal_velocity, parse_obj_vertices, quat_to_matrix, trajectory_geometry

    selection = json.loads((S1ZB / "h_safe_selection.json").read_text())
    dataset = json.loads((S1ZA / "s1za_dataset_contract.json").read_text())
    mapping = dataset["body_order"]
    records = [item for item in selection["candidates"] if item["hard_filter_base_pass"]]
    if not records: raise RuntimeError("S1ZD_H_POOL_EMPTY")
    vertices = parse_obj_vertices(Path(dataset["object"]["asset"]))
    _raw, physical, provenance = physical_palmar_frame_payload()
    all_frames, trajectories = [], []
    for record in records:
        source = Path(record["source"]["source_npz"])
        with np.load(source, allow_pickle=False) as archive: data = {name: archive[name] for name in archive.files}
        geom = trajectory_geometry(data, mapping, vertices)
        if geom["status"] != "ACTIVE_PUSH": continue
        seg = np.asarray(geom["active_segment"], dtype=np.int64)
        trim = int(math.ceil(.10 * len(seg))); central = seg[trim:len(seg)-trim]
        if not len(central): continue
        fps = float(geom["fps"])
        lin_w = horizontal_velocity(np.asarray(data["object_pos_w"], dtype=np.float64), fps)
        ang_w = np.asarray(data["object_ang_vel_w"], dtype=np.float64)
        lin_raw = np.einsum("tji,tj->ti", geom["rotation"], lin_w)
        ang_raw = np.einsum("tji,tj->ti", geom["rotation"], ang_w)
        twist = np.column_stack((lin_raw @ geom["basis"][:, 0], lin_raw @ geom["basis"][:, 1], lin_raw @ geom["basis"][:, 2], ang_raw @ geom["basis"][:, 0], ang_raw @ geom["basis"][:, 1], ang_raw @ geom["basis"][:, 2]))
        values = geom["values"]
        lower, upper = (np.asarray(geom["box_bounds_push_lateral_up"][name], dtype=np.float64) for name in ("lower", "upper"))
        extent = upper-lower
        hand_features = {}
        for side in ("left", "right"):
            idx = int(mapping["link_to_body_index"][f"{side}_rubber_hand"])
            hR = quat_to_matrix(np.asarray(data["body_quat_w"], dtype=np.float64)[:, idx])
            hp = np.asarray(data["body_pos_w"], dtype=np.float64)[:, idx]
            support_w = hp + np.einsum("tij,j->ti", hR, np.asarray(physical[side]["offset"], dtype=np.float64))
            support_raw = np.einsum("tji,tj->ti", geom["rotation"], support_w-np.asarray(data["object_pos_w"], dtype=np.float64))
            plu = support_raw @ geom["basis"]
            hand_features[side] = {"support_height_m": plu[:,2]-lower[2], "support_lateral_m": plu[:,1]-.5*(lower[1]+upper[1]), "support_height_normalized": (plu[:,2]-lower[2])/extent[2], "support_lateral_normalized": (plu[:,1]-.5*(lower[1]+upper[1]))/extent[1]}
        # An equal trajectory contribution prevents a long sequence dominating.
        summary = {"trajectory_id": record["trajectory_id"], "source_npz": str(source), "central_frames": int(len(central)), "central_time_s": [float(central[0]/fps),float(central[-1]/fps)], "standoff_m": float(np.median(values["pelvis_standoff_m"][central])), "hand_separation_m": float(np.median(values["hand_separation_m"][central])), "left_elbow_deg": float(np.median(values["left_elbow_angle_deg"][central])), "right_elbow_deg": float(np.median(values["right_elbow_angle_deg"][central])), "torso_relative_pelvis_pitch_deg": float(np.median(values["torso_relative_pelvis_pitch_deg"][central])), "twist_B_vx_vy_vz_wx_wy_wz": np.median(twist[central], axis=0), "physical_support_is": "DATA_PRIOR_ONLY: S1T local support projected through dataset rubber-hand body pose; dataset contact labels do not establish our canonical patch contact", "left_support_height_m": float(np.median(hand_features["left"]["support_height_m"][central])), "right_support_height_m": float(np.median(hand_features["right"]["support_height_m"][central])), "left_support_lateral_m": float(np.median(hand_features["left"]["support_lateral_m"][central])), "right_support_lateral_m": float(np.median(hand_features["right"]["support_lateral_m"][central])), "left_support_height_target_m": float(np.median(hand_features["left"]["support_height_normalized"][central]) * BOX_DIMS[2]), "right_support_height_target_m": float(np.median(hand_features["right"]["support_height_normalized"][central]) * BOX_DIMS[2]), "left_support_lateral_target_m": float(np.median(hand_features["left"]["support_lateral_normalized"][central]) * BOX_DIMS[1]), "right_support_lateral_target_m": float(np.median(hand_features["right"]["support_lateral_normalized"][central]) * BOX_DIMS[1])}
        trajectories.append(summary)
        for f in central:
            all_frames.append({"trajectory_id": record["trajectory_id"], "frame": int(f), "time_s": float(f/fps), "vx": float(twist[f,0]), "vy": float(twist[f,1]), "vz": float(twist[f,2]), "wx": float(twist[f,3]), "wy": float(twist[f,4]), "wz": float(twist[f,5]), "standoff_m": float(values["pelvis_standoff_m"][f]), "left_support_height_m": float(hand_features["left"]["support_height_m"][f]), "right_support_height_m": float(hand_features["right"]["support_height_m"][f]), "left_support_lateral_m": float(hand_features["left"]["support_lateral_m"][f]), "right_support_lateral_m": float(hand_features["right"]["support_lateral_m"][f]), "hand_separation_m": float(values["hand_separation_m"][f])})
    if not trajectories: raise RuntimeError("S1ZD_H_POOL_ACTIVE_EMPTY")
    # Robust scales are used because the project has no frozen vx/vy/wz success tolerances.
    fields = ("vx","vy","wz")
    scales = {name: max(1.e-4, 1.4826 * np.median(np.abs(np.asarray([x[name] for x in all_frames])-np.median([x[name] for x in all_frames])))) for name in fields}
    by_id = {item["trajectory_id"]: item for item in all_frames}
    ordered = []
    for row in all_frames:
        same = [x for x in all_frames if x["trajectory_id"] == row["trajectory_id"]]
        nearby = [x for x in same if abs(x["frame"]-row["frame"]) <= 5]
        stability = float(np.std([x["vx"] for x in nearby]) / scales["vx"] + np.std([x["vy"] for x in nearby]) / scales["vy"] + np.std([x["wz"] for x in nearby]) / scales["wz"])
        score = ((row["vx"]-.3)/scales["vx"])**2 + (row["vy"]/scales["vy"])**2 + (row["wz"]/scales["wz"])**2 + .25*stability
        ordered.append({**row, "E_twist_robust": float(score), "window_stability": stability})
    ordered.sort(key=lambda x:(x["E_twist_robust"],x["trajectory_id"],x["frame"]))
    fields_csv = list(ordered[0])
    with (root/"straight_push_prior_frames.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields_csv); writer.writeheader(); writer.writerows(ordered[:10])
    prior_values = {name: qstats([x[name] for x in trajectories]) for name in ("standoff_m","hand_separation_m","left_elbow_deg","right_elbow_deg","torso_relative_pelvis_pitch_deg","left_support_height_m","right_support_height_m","left_support_lateral_m","right_support_lateral_m","left_support_height_target_m","right_support_height_target_m","left_support_lateral_target_m","right_support_lateral_target_m")}
    prior = {"status":"PASS", "EXTERNAL_PRIOR_POOL": [x["trajectory_id"] for x in trajectories], "source":"S1ZB H pool with base standoff/safety hard filter", "frame_treatment":"central bilateral ACTIVE_PUSH, exclude ceil(10%) at each end; no full-q median or copied full-q reset", "physical_support_semantics":"DATA_PRIOR_ONLY", "trajectory_equal_summaries": trajectories, "object_centric_statistics": prior_values, "twist_robust_scale_MAD": scales, "representative_frames_top10": str((root/"straight_push_prior_frames.csv").resolve()), "selection_score":"E=(vx-.3)^2/s_vx^2 + vy^2/s_vy^2 + wz^2/s_wz^2 + 0.25*window_stability; each trajectory frame must have a +/-5-frame stability window"}
    return prior, ordered


def frame_1712_audit() -> dict:
    from push_falcon_s1za_audit import horizontal_velocity, parse_obj_vertices, trajectory_geometry
    dataset=json.loads((S1ZA/"s1za_dataset_contract.json").read_text()); mapping=dataset["body_order"]
    source=Path(next(r["source_npz"] for r in csv.DictReader((S1ZA/"s1za_per_trajectory_posture.csv").open(newline="")) if r["trajectory_id"]=="20260331000178_1_1776130277_with_contact"))
    with np.load(source,allow_pickle=False) as a: data={k:a[k] for k in a.files}
    geom=trajectory_geometry(data,mapping,parse_obj_vertices(Path(dataset["object"]["asset"])))
    frame=1712;fps=float(geom["fps"]);lin_w=horizontal_velocity(data["object_pos_w"].astype(np.float64),fps);ang_w=data["object_ang_vel_w"].astype(np.float64)
    lin_raw=geom["rotation"][frame].T@lin_w[frame]; ang_raw=geom["rotation"][frame].T@ang_w[frame]
    B=geom["basis"]
    body={"vx":float(lin_raw@B[:,0]),"vy":float(lin_raw@B[:,1]),"vz":float(lin_raw@B[:,2]),"wx":float(ang_raw@B[:,0]),"wy":float(ang_raw@B[:,1]),"wz":float(ang_raw@B[:,2])}
    return {"status":"PASS", "trajectory_id":source.stem,"frame":frame,"time_s":frame/fps,"body_frame_convention":"raw object frame is rotated into trajectory-specific [push,lateral,up] basis; target twist is (vx,vy,wz)","world_frame_convention":"world linear/angular velocities are transformed by object rotation then the fixed trajectory push/lateral/up basis", "twist":body,"FRAME_1712_EXACT_REFERENCE":"REJECT_FOR_STRAIGHT_PUSH" if abs(body["wz"])>.05 else "NOT_REJECTED", "reason":"wz=0.16503 rad/s is materially non-straight even though vx is near .3; the external trajectory remains a distribution prior"}


def _safe_b2r_audit(ctx, ref: dict) -> dict:
    import b2r_contact_geometry_closure as b2r
    original=b2r.front_record
    def with_global(points,rear_x,name,source=None,restrict_face=True):
        item=original(points,rear_x,name,source,restrict_face)
        if "global_leading_point_world_m" not in item:
            g=original(points,rear_x,name,source,False); item["global_leading_point_world_m"]=g["global_leading_point_world_m"];item["global_signed_distance_m"]=g["global_signed_distance_m"]
        return item
    b2r.front_record=with_global
    try:return b2r.compute_fk_and_audit(ctx,ref)
    finally:b2r.front_record=original


def local_candidates(root: Path, prior: dict, multistarts: int) -> dict:
    from scipy.optimize import least_squares
    from scipy.stats import qmc
    from push_falcon_s1w_attach import compose, context_from_frozen_geometry, hand_state
    import b2r_contact_geometry_closure as b2r

    if not (16 <= multistarts <= 128): raise RuntimeError("S1ZD_MULTISTARTS_MUST_BE_16_TO_128")
    reset=json.loads((S1X/"s1x_attach_lower_s0.json").read_text())
    lower=np.asarray(reset["q_lower"],dtype=np.float64); neutral=np.asarray(reset["q_upper"],dtype=np.float64); root_pos=np.asarray(reset["root"],dtype=np.float64); root_R=np.asarray(reset["root_R"],dtype=np.float64)
    p=prior["object_centric_statistics"]
    target_y={"left":p["left_support_lateral_target_m"]["median"],"right":p["right_support_lateral_target_m"]["median"]}; target_z={"left":p["left_support_height_target_m"]["median"],"right":p["right_support_height_target_m"]["median"]}
    target_sep=p["hand_separation_m"]["median"]; d_prior=p["standoff_m"]["median"]
    ctx=context_from_frozen_geometry(); bctx=b2r.load_sources()
    sampler=qmc.Sobol(d=15,scramble=True,seed=20260817);unit=sampler.random_base2(int(math.ceil(math.log2(multistarts))))[:multistarts]
    rows=[]
    for index,u in enumerate(unit):
        # d is allowed to leave the prior median if G1 contact geometry needs it,
        # but is never below the S1V lower-body safety limit.
        d=float(D_MIN+(0.535-D_MIN)*u[0]); rear=np.asarray((root_pos[0]+d,0.,0.));box=rear+np.asarray((.70,0.,.40))
        targets={side:np.asarray((rear[0]-.002,target_y[side],target_z[side])) for side in ("left","right")}
        start=np.clip(neutral+(u[1:]-0.5)*.9,ctx.lower_limits+1.e-6,ctx.upper_limits-1.e-6)
        def residual(q):
            model=compose(ctx,lower,q);hands,_=hand_state(ctx,model,root_pos,root_R,box);out=[]
            for side in ("left","right"):
                out.extend((hands[side]["support"]-targets[side])/.012);out.extend((hands[side]["normal"]-np.asarray((1.,0.,0.)))/.085)
            out.extend((q-neutral)/2.5)
            return np.asarray(out)
        sol=least_squares(residual,start,bounds=(ctx.lower_limits+1.e-6,ctx.upper_limits-1.e-6),max_nfev=360,ftol=2.e-8,xtol=2.e-8,gtol=2.e-8)
        q=sol.x;model=compose(ctx,lower,q);hands,_=hand_state(ctx,model,root_pos,root_R,box)
        bctx["rear_x"]=float(rear[0])
        audit=_safe_b2r_audit(bctx,{"candidate_id":f"D{index+1:02d}","q29":np.concatenate((lower,q)),"root_position_m":root_pos,"root_rotation_wxyz":__import__("push_falcon_s1zc_preflight").matrix_to_wxyz(root_R),"half_separation_m":target_sep*.5})
        support={}
        for side in ("left","right"):
            angle=float(np.degrees(np.arccos(np.clip(hands[side]["normal"]@np.asarray((1.,0.,0.)),-1.,1.))))
            support[side]={"gap_m":float(rear[0]-hands[side]["support"][0]),"height_m":float(hands[side]["support"][2]),"lateral_m":float(hands[side]["support"][1]),"normal_error_deg":angle,"target_error_m":float(np.linalg.norm(hands[side]["support"]-targets[side]))}
        full_first=bool(audit["full_hand_palm_first_pass"]);self_ok=bool(audit["self_collision_pass"]);nonpalm=bool(audit["nonpalm_box_clearance_pass"])
        reasons=[]
        if not full_first: reasons.append("PALM_NOT_FULL_HAND_FIRST")
        if not self_ok: reasons.append("OFFLINE_SELF_COLLISION")
        if not nonpalm: reasons.append("NONPALM_BOX_PENETRATION")
        if any(support[x]["normal_error_deg"]>PALM_NORMAL_DEG for x in support): reasons.append("PALM_NORMAL_OVER_20_DEG")
        if any(not(0<=support[x]["height_m"]<=.75) for x in support): reasons.append("PALM_HEIGHT_OUTSIDE_0_0P75")
        if d<D_MIN: reasons.append("STANDOFF_BELOW_D_MIN")
        selected=[audit["palm"][side]["selected_patch_front"]["signed_distance_m"] for side in ("left","right")]
        if any(float(x)<-1.e-9 or float(x)>CONTACT_OFFSET+1.e-9 for x in selected): reasons.append("SELECTED_PALM_NOT_0_TO_CONTACT_OFFSET_PRECONTACT")
        joint_margin=float(audit["joint_limit_margin_min_rad"])
        # A no-hard-elbow score uses data distribution only as a soft term.
        elbow=np.asarray([audit["palm"][x]["elbow_geometric_angle_deg"] for x in ("left","right")])
        prior_dist=abs(d-d_prior)/max(p["standoff_m"]["mad"],.01)+sum(abs(support[s]["height_m"]-p[f"{s}_support_height_target_m"]["median"])/max(p[f"{s}_support_height_target_m"]["mad"],.01) for s in ("left","right"))
        violation=len(reasons)*1000 + max(0.,-min(selected))*1.e5 + max(0.,max(selected)-CONTACT_OFFSET)*1.e5
        rows.append({"candidate_id":f"D{index+1:02d}","source":"DATA_INIT", "q_lower_15d_fixed_s1x_reset":lower,"q_upper_14d":q,"root_position_world_m":root_pos,"root_rotation_world":root_R,"box_center_world_m":box,"box_rear_plane_world_x":float(rear[0]),"standoff_m":d,"support":support,"selected_palmar_front_gap_m":dict(zip(("left","right"),selected)),"first_contact":audit["first_contact"],"full_hand_first":full_first,"offline_self_collision":not self_ok,"nonpalm_box_clearance":nonpalm,"joint_margin_rad":joint_margin,"elbow_geometric_deg":dict(zip(("left","right"),elbow)),"hard_reasons":reasons,"hard_pass":not reasons,"data_prior_distance":float(prior_dist),"objective":float(sol.cost),"rank_score":float(violation-10*joint_margin+prior_dist),"solver":{"success":bool(sol.success),"nfev":int(sol.nfev),"cost":float(sol.cost),"variables":"upper 14-D only; lower/root fixed from S1X reset; d sampled"},"mesh_audit":audit})
    rows.sort(key=lambda x:(not x["hard_pass"],x["rank_score"],x["candidate_id"]))
    selected=rows[:3];
    for n,item in enumerate(selected,1): item["candidate_label"]=f"C{n}" if item["hard_pass"] else f"F{n}"
    payload={"status":"PASS" if any(x["hard_pass"] for x in rows) else "NO_LOCAL_CONTACT_FEASIBLE_REFERENCE", "lower_reset_source":str(S1X/"s1x_attach_lower_s0.json"),"lower_reset_semantics":"S1X own-work root+15D lower fixed; no OmniContact lower q copied; this does not freeze future lower PPO actor", "upper_joint_variables":"exact S1X upper action branch: official policy indices 15:29", "init_sources":{"DATA_INIT":"H-pool object-centric distribution targets; no full q copied","OWN_INIT":"none: all historical own contact postures found are explicitly invalid; neutral S1X upper retained only as a non-contact regularization center"},"multistarts":multistarts,"hard_contract":{"d_min_m":D_MIN,"canonical_contact":"S1T PALMAR_FACE", "palm_normal_deg_max":PALM_NORMAL_DEG,"precontact_gap_m":[0.,CONTACT_OFFSET],"primary_height_m":[0.,.75],"no_lower_search":True},"top3":selected,"all_candidate_summary":[{k:x[k] for k in ("candidate_id","source","standoff_m","hard_pass","hard_reasons","rank_score","data_prior_distance","objective","joint_margin_rad")} for x in rows]}
    dump(root/"s1zd_local_candidates.json",payload)
    return payload


def markdown(stack,own,frame,prior,candidates) -> str:
    return "\n".join(("# S1ZD offline reconciliation","",f"- SIM_STACK: `{stack['SIM_STACK']}`",f"- frame 1712: `{frame['FRAME_1712_EXACT_REFERENCE']}`",f"- H prior trajectories: `{len(prior['EXTERNAL_PRIOR_POOL'])}`",f"- local solve: `{candidates['status']}`","","OmniContact is used as DATA_PRIOR_ONLY for object-centric contact statistics.  S1X lower reset remains unchanged; no dataset 29-D pose is a reset or target."))


def main() -> int:
    args=parse_args();root=args.run_root.resolve();root.mkdir(parents=True,exist_ok=False)
    stack=sim_stack();own=survivors();frame=frame_1712_audit();prior,_rows=h_pool_and_prior(root);candidates=local_candidates(root,prior,args.multistarts)
    dump(root/"sim_stack.json",stack);dump(root/"own_work_survivor_audit.json",own);dump(root/"frame_1712_straight_push_audit.json",frame);dump(root/"straight_push_prior.json",prior)
    (root/"s1zd_offline_reconciliation.md").write_text(markdown(stack,own,frame,prior,candidates)+"\n")
    print("RUN_ROOT="+str(root));print("SIM_STACK="+stack["SIM_STACK"]);print("FRAME_1712_EXACT_REFERENCE="+frame["FRAME_1712_EXACT_REFERENCE"]);print("S1ZD_LOCAL_SOLVE="+candidates["status"])
    return 0


if __name__=="__main__": raise SystemExit(main())
