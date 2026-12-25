#!/usr/bin/env python3
"""S1ZE bounded direct-palm solve on real S1V gait snapshots (no Isaac/PPO).

This follows the S1ZE contract literally: lower/root states are sampled from
the recorded official 0.3-m/s gait, only current upper-branch 14-D coordinates
move, and collision adjudication uses the same B2R current-payload geometry as
S1ZD.  It never copies a dataset joint pose or creates a whole-body IK state.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
S1V = RUNS / "push_falcon_s1v_20260815_115011"
S1ZD = RUNS / "s1zd_runtime_contact_reference_20260817_011934"
S1ZA = RUNS / "push_falcon_s1za_20260816_030000"
D_MIN = .2760764818662832
BOX_DIMS = np.asarray((1.40, .70, .80), dtype=np.float64)
CONTACT_GAP = .001
MAX_SOLVES = 200
for entry in (REPO / "src", REPO / "scripts", FALCON):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    return parser.parse_args()


def clean(value):
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, (np.floating, float)): return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool): return int(value)
    return value if isinstance(value, (str, bool)) or value is None else str(value)


def dump(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    return vector / max(float(np.linalg.norm(vector)), 1.e-12)


def angle(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(float(unit(first) @ unit(second)), -1., 1.))))


def matrix_to_wxyz(matrix: np.ndarray) -> np.ndarray:
    from push_falcon_s1zc_preflight import matrix_to_wxyz as impl
    return impl(np.asarray(matrix, dtype=np.float64))


def rpy(matrix: np.ndarray) -> np.ndarray:
    import pinocchio as pin
    return np.asarray(pin.rpy.matrixToRpy(np.asarray(matrix, dtype=np.float64)), dtype=np.float64)


def select_snapshots(root: Path) -> list[dict]:
    from falcon_g1.verified_push_executor import rotation_wxyz
    with np.load(S1V / "s1v_official_vx030_gait_cycle.npz", allow_pickle=False) as archive:
        gait = {name: np.asarray(archive[name]) for name in archive.files}
    rows = list(csv.DictReader((S1V / "s1v_official_vx030_gait_timeseries.csv").open(newline="")))
    candidates = []
    for index in range(100, len(rows)):
        row = rows[index]
        vx = float(row["base_vx_b"])
        if row["fall"] != "0" or abs(vx - .3) > .07:
            continue
        candidates.append(index)
    if len(candidates) < 8:
        raise RuntimeError("S1ZE_S1V_STEADY_GAIT_SNAPSHOT_INSUFFICIENT")
    bins = np.array_split(np.asarray(candidates, dtype=np.int64), 8)
    body_names = tuple(str(x) for x in gait["body_names"].tolist())
    feet = {side: body_names.index(f"{side}_ankle_roll_link") for side in ("left", "right")}
    result = []
    for phase, group in enumerate(bins):
        idx = int(group[np.argmin(np.abs(np.asarray([float(rows[i]["base_vx_b"]) for i in group]) - .3))])
        root_R = rotation_wxyz(gait["root_quaternion_wxyz"][idx])
        roll, pitch, yaw = rpy(root_R)
        foot_rows = {}
        for side, body_index in feet.items():
            p = np.asarray(gait["body_position_world"][idx, body_index], dtype=np.float64)
            if idx == 0:
                speed = np.nan
            else:
                prev = np.asarray(gait["body_position_world"][idx - 1, body_index], dtype=np.float64)
                speed = float(np.linalg.norm(p - prev) / .02)
            # The archive has no binary ContactSensor channel.  This is only a
            # explicitly labeled kinematic ground-proximity proxy, never used
            # as a hard contact gate.
            foot_rows[side] = {"position_world_m": p, "kinematic_ground_contact_proxy": bool(p[2] <= .035 and (not np.isfinite(speed) or speed <= .25)), "proxy_rule": "foot_z<=0.035m and finite 50Hz speed<=0.25m/s; S1V archive has no binary contact telemetry", "contact_sensor_observed": None}
        result.append({"snapshot_id": f"G{phase+1}", "frame": idx, "time_s": float(gait["time_s"][idx]), "q_lower_15d": gait["joint_pos_29"][idx, :15], "q_upper_original_14d": gait["joint_pos_29"][idx, 15:], "root_position_world_m": gait["root_position_world"][idx], "root_rotation_world": root_R, "root_rpy_rad": {"roll": float(roll), "pitch": float(pitch), "yaw": float(yaw)}, "root_velocity_body_mps": {"vx": float(rows[idx]["base_vx_b"]), "vy": 0.0, "wz": 0.0}, "root_height_m": float(rows[idx]["root_height"]), "feet": foot_rows})
    return result


def data_orientation() -> dict[str, np.ndarray]:
    """Use only H-pool hand orientation directions, never source q values."""
    from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload
    from push_falcon_s1za_audit import parse_obj_vertices, quat_to_matrix, trajectory_geometry
    prior = json.loads((S1ZD / "straight_push_prior.json").read_text())
    contract = json.loads((S1ZA / "s1za_dataset_contract.json").read_text())
    mapping = contract["body_order"]
    vertices = parse_obj_vertices(Path(contract["object"]["asset"]))
    _raw, physical, _provenance = physical_palmar_frame_payload()
    values = {"left": [], "right": []}
    for item in prior["trajectory_equal_summaries"]:
        source = Path(item["source_npz"])
        with np.load(source, allow_pickle=False) as archive:
            data = {name: archive[name] for name in archive.files}
        geom = trajectory_geometry(data, mapping, vertices)
        seg = np.asarray(geom["active_segment"], dtype=np.int64)
        trim = int(math.ceil(.10 * len(seg))); central = seg[trim:len(seg)-trim]
        for side in ("left", "right"):
            body_index = int(mapping["link_to_body_index"][f"{side}_rubber_hand"])
            hand_R = quat_to_matrix(np.asarray(data["body_quat_w"], dtype=np.float64)[central, body_index])
            distal_w = np.einsum("tij,j->ti", hand_R, np.asarray(physical[side]["distal_local"], dtype=np.float64))
            push_basis_w = np.einsum("tij,jk->tik", geom["rotation"][central], geom["basis"])
            distal_plu = np.einsum("tji,tj->ti", push_basis_w, distal_w)
            values[side].append(distal_plu)
    result = {}
    for side, blocks in values.items():
        direction = np.concatenate(blocks, axis=0).mean(axis=0)
        direction[0] = 0.0
        if np.linalg.norm(direction) < 1.e-8:
            direction = np.asarray((0., 0., -1.))
        result[side] = unit(direction)
    return result


def _safe_b2r_audit(context: dict, row: dict) -> dict:
    import b2r_contact_geometry_closure as b2r
    original = b2r.front_record
    def global_front(points, rear_x, name, source=None, restrict_face=True):
        result = original(points, rear_x, name, source, restrict_face)
        if "global_leading_point_world_m" not in result:
            whole = original(points, rear_x, name, source, False)
            result["global_leading_point_world_m"] = whole["global_leading_point_world_m"]
            result["global_signed_distance_m"] = whole["global_signed_distance_m"]
        return result
    b2r.front_record = global_front
    try:
        return b2r.compute_fk_and_audit(context, row)
    finally:
        b2r.front_record = original


def solve(context, b2r_context: dict, snapshot: dict, family: str, distal_target: dict[str, np.ndarray], z_level: str, sep_level: str, d: float) -> dict:
    from scipy.optimize import least_squares
    from push_falcon_s1w_attach import compose, hand_state, elbows
    prior = json.loads((S1ZD / "straight_push_prior.json").read_text())["object_centric_statistics"]
    z = {side: float(prior[f"{side}_support_height_target_m"][z_level]) for side in ("left", "right")}
    separation = float(prior["hand_separation_m"][sep_level])
    root = np.asarray(snapshot["root_position_world_m"], dtype=np.float64)
    root_R = np.asarray(snapshot["root_rotation_world"], dtype=np.float64)
    lower = np.asarray(snapshot["q_lower_15d"], dtype=np.float64)
    upper0 = np.asarray(snapshot["q_upper_original_14d"], dtype=np.float64)
    rear = np.asarray((root[0] + d, root[1], 0.), dtype=np.float64)
    box = rear + np.asarray((.70, 0., .40), dtype=np.float64)
    targets = {"left": np.asarray((rear[0]-CONTACT_GAP, rear[1]+separation*.5, z["left"])), "right": np.asarray((rear[0]-CONTACT_GAP, rear[1]-separation*.5, z["right"]))}
    def residual(upper: np.ndarray) -> np.ndarray:
        model = compose(context, lower, upper)
        hands, data = hand_state(context, model, root, root_R, box)
        value: list[float] = []
        for side in ("left", "right"):
            value.extend((hands[side]["support"] - targets[side]) / .012)
            value.extend((hands[side]["normal"] - np.asarray((1.,0.,0.))) / .075)
            value.extend((hands[side]["distal"] - distal_target[side]) / .16)
        # This is a weak regularizer only.  It is the S1V original upper state,
        # not an own-work pushing reference.
        value.extend((upper-upper0)/2.5)
        return np.asarray(value, dtype=np.float64)
    result = least_squares(residual, np.clip(upper0, context.lower_limits+1e-6, context.upper_limits-1e-6), bounds=(context.lower_limits+1e-6,context.upper_limits-1e-6), max_nfev=220, ftol=3e-8, xtol=3e-8, gtol=3e-8)
    upper = result.x; q29=np.concatenate((lower, upper)); model=compose(context,lower,upper)
    hands,data = hand_state(context,model,root,root_R,box); e=elbows(context,data,root,root_R)
    b2r_context["rear_x"] = float(rear[0])
    audit = _safe_b2r_audit(b2r_context,{"candidate_id":"pending","q29":q29,"root_position_m":root,"root_rotation_wxyz":matrix_to_wxyz(root_R),"half_separation_m":separation*.5})
    support, reasons = {}, []
    for side in ("left","right"):
        h=hands[side]; gap=float(rear[0]-h["support"][0]); normal=angle(h["normal"],(1.,0.,0.)); distal=angle(h["distal"],distal_target[side])
        support[side]={"target_world_m":targets[side],"support_world_m":h["support"],"target_error_m":float(np.linalg.norm(h["support"]-targets[side])),"support_gap_m":gap,"height_m":float(h["support"][2]),"palm_normal_error_deg":normal,"orientation_family_distal_error_deg":distal}
        selected_gap=float(audit["palm"][side]["selected_patch_front"]["signed_distance_m"])
        if not (0. <= selected_gap <= .002 + 1.e-9): reasons.append(f"{side.upper()}_SELECTED_PALM_NOT_0_TO_2MM_PRECONTACT")
        if normal > 20.: reasons.append(f"{side.upper()}_PALM_NORMAL_OVER_20DEG")
        if not (0. <= h["support"][2] <= .75): reasons.append(f"{side.upper()}_PALM_HEIGHT_OUTSIDE_0_TO_0P75")
        if not audit["first_contact"][side]["selected_patch_is_first_or_tied"]: reasons.append(f"{side.upper()}_PALM_NOT_FIRST")
    if not audit["nonpalm_box_clearance_pass"]: reasons.append("NONPALM_BOX_CONTACT_OR_PENETRATION")
    if not audit["joint_limits_pass"]: reasons.append("JOINT_LIMIT")
    if d < D_MIN: reasons.append("STANDOFF_BELOW_D_MIN")
    # S1ZE uses active PhysX self-collision only.  The offline FCL result is
    # retained as a diagnostic but deliberately not added to hard_reasons.
    all_illegal=[record["min_signed_distance_to_box_m"] for record in audit["all_robot_link_minimums"].values() if record["group"] != "full_rubber_hand"]
    margin = min(float(audit["first_contact"][side]["full_hand_ahead_of_selected_m"])*-1. for side in ("left","right"))
    prior_dist=abs(d-float(prior["standoff_m"]["median"]))/max(float(prior["standoff_m"]["mad"]),.01)
    prior_dist += abs(separation-float(prior["hand_separation_m"]["median"]))/max(float(prior["hand_separation_m"]["mad"]),.01)
    prior_dist += sum(abs(z[s]-float(prior[f"{s}_support_height_target_m"]["median"]))/max(float(prior[f"{s}_support_height_target_m"]["mad"]),.01) for s in ("left","right"))
    objective=len(reasons)*1e3 + sum(item["target_error_m"] for item in support.values())*100 + max(0.,-margin)*1e5 - float(audit["joint_limit_margin_min_rad"])*10 + prior_dist
    return {"snapshot_id":snapshot["snapshot_id"],"source_s1v_frame":snapshot["frame"],"source_s1v_time_s":snapshot["time_s"],"orientation_family":family,"height_level":z_level,"separation_level":sep_level,"q_lower_15d":lower,"q_upper_14d":upper,"q_ref_29":q29,"root_position_world_m":root,"root_rotation_world":root_R,"box_rear_plane_world_x":float(rear[0]),"box_center_world_m":box,"standoff_m":d,"contact_height_target_m":z,"hand_separation_m":separation,"support":support,"elbow_angle_deg":e,"selected_palmar_front_gap_m":{side:float(audit["palm"][side]["selected_patch_front"]["signed_distance_m"]) for side in ("left","right")},"first_contact":audit["first_contact"],"first_contact_region":"S1T_SELECTED_PATCH_ONLY (PALMAR_REGION_REPAIR=NOT_APPLICABLE)","minimum_illegal_clearance_m":float(min(all_illegal)),"joint_margin_rad":float(audit["joint_limit_margin_min_rad"]),"offline_self_collision_diagnostic":bool(not audit["self_collision_pass"]),"hard_reasons":sorted(set(reasons)),"hard_pass":not reasons,"prior_distance":float(prior_dist),"standoff_prior_residual_m":float(d-float(prior["standoff_m"]["median"])),"solver":{"success":bool(result.success),"nfev":int(result.nfev),"cost":float(result.cost),"variables":"upper 14D only; fixed S1V lower/root; fixed d per hierarchical target"},"objective":float(objective),"mesh_audit":audit}


def rank_key(item: dict):
    full = min(float(item["first_contact"][s]["full_hand_ahead_of_selected_m"])*-1 for s in ("left","right"))
    return (not item["hard_pass"], -full, -item["minimum_illegal_clearance_m"], -item["joint_margin_rad"], item["prior_distance"], item["objective"])


def write_snapshots(path: Path, snapshots: list[dict]) -> None:
    fields=("snapshot_id","frame","time_s","root_vx_mps","root_height_m","root_roll_rad","root_pitch_rad","root_yaw_rad","left_foot_position_world_m","left_foot_contact_proxy","right_foot_position_world_m","right_foot_contact_proxy","lower_15d","upper_original_14d")
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for s in snapshots:
            writer.writerow({"snapshot_id":s["snapshot_id"],"frame":s["frame"],"time_s":s["time_s"],"root_vx_mps":s["root_velocity_body_mps"]["vx"],"root_height_m":s["root_height_m"],"root_roll_rad":s["root_rpy_rad"]["roll"],"root_pitch_rad":s["root_rpy_rad"]["pitch"],"root_yaw_rad":s["root_rpy_rad"]["yaw"],"left_foot_position_world_m":s["feet"]["left"]["position_world_m"],"left_foot_contact_proxy":s["feet"]["left"]["kinematic_ground_contact_proxy"],"right_foot_position_world_m":s["feet"]["right"]["position_world_m"],"right_foot_contact_proxy":s["feet"]["right"]["kinematic_ground_contact_proxy"],"lower_15d":s["q_lower_15d"],"upper_original_14d":s["q_upper_original_14d"]})


def main() -> int:
    args=parse_args();root=args.run_root.resolve();root.mkdir(parents=True,exist_ok=False)
    from push_falcon_s1w_attach import context_from_frozen_geometry
    snapshots=select_snapshots(root);write_snapshots(root/"s1v_gait_snapshots.csv",snapshots)
    prior=json.loads((S1ZD/"straight_push_prior.json").read_text())["object_centric_statistics"]
    data_distal=data_orientation();families={"O1_DATA_ORIENTATION":data_distal,"O2_FINGERS_DOWN_PALM":{"left":np.asarray((0.,0.,-1.)),"right":np.asarray((0.,0.,-1.))}}
    # Hierarchical pruning: 8 gait phases x 2 orientations x 3 data-derived
    # heights at median separation/standoff = 48.  Only the strongest four
    # branches then receive the remaining data-derived d/separation settings.
    d_levels={"p25":float(prior["standoff_m"]["p25"]),"median":float(prior["standoff_m"]["median"]),"p75":float(prior["standoff_m"]["p75"])}
    ctx=context_from_frozen_geometry();import b2r_contact_geometry_closure as b2r;bctx=b2r.load_sources()
    stage_a=[]
    for snap in snapshots:
        for name,distal in families.items():
            for z_level in ("p25","median","p75"):
                stage_a.append(solve(ctx,bctx,snap,name,distal,z_level,"median",d_levels["median"]))
                if len(stage_a)>MAX_SOLVES:raise RuntimeError("S1ZE_SOLVE_LIMIT")
    stage_a.sort(key=rank_key);branches=[]
    seen=set()
    for item in stage_a:
        key=(item["snapshot_id"],item["orientation_family"],item["height_level"])
        if key not in seen:seen.add(key);branches.append(item)
        if len(branches)==4:break
    stage_b=[]
    for anchor in branches:
        snap=next(s for s in snapshots if s["snapshot_id"]==anchor["snapshot_id"]);distal=families[anchor["orientation_family"]]
        for sep_level in ("p25","median","p75"):
            for d_name,d in d_levels.items():
                if sep_level=="median" and d_name=="median":continue
                stage_b.append(solve(ctx,bctx,snap,anchor["orientation_family"],distal,anchor["height_level"],sep_level,d))
                if len(stage_a)+len(stage_b)>MAX_SOLVES:raise RuntimeError("S1ZE_SOLVE_LIMIT")
    all_rows=stage_a+stage_b;all_rows.sort(key=rank_key)
    for n,item in enumerate([x for x in all_rows if x["hard_pass"]][:3],1):item["candidate_label"]=f"C{n}"
    counter=Counter(reason for item in all_rows for reason in item["hard_reasons"])
    result={"status":"PASS" if any(item["hard_pass"] for item in all_rows) else "FAIL","PALMAR_REGION_REPAIR":"NOT_APPLICABLE","direct_palm_contract":{"target":"existing S1T selected physical patch at 0-2mm precontact; no wrist-centre objective","families":{"O1_DATA_ORIENTATION":data_distal,"O2_FINGERS_DOWN_PALM":{"left":[0.,0.,-1.],"right":[0.,0.,-1.]},"O3_OWN_WORK_SURVIVING_ORIENTATION":"OMITTED: no non-invalid historical own-work pushing orientation"},"lower_body":"fixed measured S1V official vx=0.3 gait snapshots; no leg/root solve","upper_variables":"official indices 15:29 only","max_solve_contract":MAX_SOLVES},"solve_count":{"stage_a":len(stage_a),"stage_b":len(stage_b),"total":len(all_rows)},"gait_snapshot_count":len(snapshots),"d_levels_m":d_levels,"candidates":[item for item in all_rows if item["hard_pass"]][:3],"closest_failed":[item for item in all_rows if not item["hard_pass"]][:3],"all_candidate_summary":[{key:item[key] for key in ("snapshot_id","source_s1v_frame","orientation_family","height_level","separation_level","standoff_m","hard_pass","hard_reasons","minimum_illegal_clearance_m","joint_margin_rad","prior_distance","objective")} for item in all_rows],"failure_histogram":dict(counter),"primary_failure":"PALM_NOT_FIRST" if sum(v for k,v in counter.items() if k.endswith("PALM_NOT_FIRST"))>=.8*len(all_rows)*2 else "MIXED"}
    dump(root/"s1ze_direct_palm_solve.json",result)
    dump(root/"s1ze_failure_histogram.json",{"candidate_count":len(all_rows),"histogram":dict(counter),"palm_not_first_fraction_of_candidates":float(sum(1 for x in all_rows if any(r.endswith("PALM_NOT_FIRST") for r in x["hard_reasons"]))/len(all_rows)),"interpretation":">=0.80 indicates hand/palm orientation or legal-region semantics; reach limit is considered only if it dominates without PALM_NOT_FIRST."})
    print("RUN_ROOT="+str(root));print("S1ZE_STATIC_CANDIDATES="+str(sum(x["hard_pass"] for x in all_rows)));print("S1ZE_STATIC_STATUS="+result["status"])
    return 0


if __name__=="__main__":raise SystemExit(main())
