#!/usr/bin/env python3
"""Candidate Q2 runner with the final station derived from the Engage target.

The robot starts once from the archived independent Q2 initial transform. It
then follows four body-frame motion primitives with a measured brake margin,
settles, and checks the physical pose after each leg. No state restore,
teleport,
external wrench, or C4 call occurs before Engage. C4 is invoked only after
the existing Engage gate transitions to PUSH, for a short Rear push probe.
"""
from __future__ import annotations

import argparse, csv, hashlib, json, math, os, shutil, subprocess, sys
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "campaign/matched_2m"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/home/ivy/robotics/audit/deployment_original/g1_box_push_deploy_u300_three_package_wiring_v2")
from scene_contract import C4, CONFIG, ROOT as PROJECT, SOURCE_SCENE, mc, orig, sha, write_json
from adapt_adapter import AdaptAdapter, CHECKPOINT_SHA, GOLDEN_SHA, ONNX_SHA
from isolation_runner import initialize, no_box_contacts
import mujoco_stages_isaac_gate_phase_candidate as historical
from runtime.reposition_controller import RepositionExecutor, wrap_angle

PLAN_PATH = Path("/home/ivy/robotics/runs/G1_NEW_BOX_ACCESS_AWARE_FIG3_20261109T171450+0800/NEW_BOX_ACCESS_AWARE_PLAN_OPTIMIZED.json")
INITIAL_DIAG = ROOT / "results/matched_2m/reposition_q2_adapt_u8500_seed4046_vectorcap_mj336/Q2_REPOSITION_DIAGNOSTIC.json"
GEOMETRY = ROOT / "results/q2_feasible_speed/Q2_SEGMENTED_ROUTE_GEOMETRY_PREFLIGHT.json"
MEASURED_FIRST_STOP = ROOT / "results/q2_feasible_speed/segmented_q2_yawhold_seed4046/Q2_SEGMENTED_PHYSICS_RESULT.json"
DT = 0.005
POLICY_STRIDE = 4
HIGH_STRIDE = 20
MAX_FORCE = 1.0
BOX_NAMES = ("left_wrist_yaw_link", "right_wrist_yaw_link")
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
BRAKE = {"lateral_left": 0.065, "lateral_right": 0.089, "forward": 0.105, "turn_negative": 0.025}

def wrap(x): return math.atan2(math.sin(float(x)), math.cos(float(x)))
def rot(y): return np.array([[math.cos(y), -math.sin(y)], [math.sin(y), math.cos(y)]])
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def jval(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, (np.floating, np.integer)): return x.item()
    if isinstance(x, Path): return str(x)
    if isinstance(x, dict): return {str(k): jval(v) for k,v in x.items()}
    if isinstance(x, (tuple,list)): return [jval(v) for v in x]
    return x

def save_csv(path, rows):
    if rows:
        with Path(path).open("w", newline="") as f:
            w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def state(plant):
    robot, box = historical.planar_states(plant)
    return robot, box

def contacts(plant):
    detail = historical.detailed_box_contacts(plant)
    allowed = {n:0.0 for n in BOX_NAMES}; forbidden={}
    for c in detail["contacts"]:
        body=str(c["other_body"]); f=float(c["normal_force_N"])
        if body in allowed: allowed[body]+=f
        elif body not in ("world", "") and f>0.01: forbidden[body]=forbidden.get(body,0.0)+f
    ground = historical.detailed_ground_contacts(plant)
    foot_force={n:0.0 for n in FEET}; slip={n:0.0 for n in FEET}
    for c in ground["foot_contacts"]:
        b=str(c["other_body"])
        if b in foot_force:
            foot_force[b]+=float(c["normal_force_N"])
            slip[b]=max(slip[b],float(c["tangential_slip_speed_mps"]))
    obs=historical.obstacle_contacts(plant)
    return detail,allowed,forbidden,ground,foot_force,slip,obs

def row(plant, adapter, command, target, phase, step):
    robot,box=state(plant); root=plant.root_pos(); q=plant.q(); dq=plant.dq()
    d, wrists, forbidden, ground, feet, slip, obs=contacts(plant)
    tel=adapter.telemetry; torque=np.asarray(tel.get("torque_Nm",np.zeros(29)))
    qtarget=np.asarray(tel.get("target_q_29",target))
    row={"time_s":float(plant.data.time),"step":int(step),"phase":phase,
         "cmd_vx_mps":float(command[0]),"cmd_vy_mps":float(command[1]),"cmd_wz_rad_s":float(command[2]),
         "root_x_m":float(robot.world_xy_m[0]),"root_y_m":float(robot.world_xy_m[1]),"root_yaw_rad":float(robot.yaw_rad),
         "pelvis_z_m":float(root[2]),"root_vx_body_mps":float(robot.velocity_body_mps[0]),
         "root_vy_body_mps":float(robot.velocity_body_mps[1]),"root_wz_body_rad_s":float(robot.yaw_rate_radps),
         "box_x_m":float(box.center_world_xy_m[0]),"box_y_m":float(box.center_world_xy_m[1]),"box_yaw_rad":float(box.yaw_rad),
         "box_vx_world_mps":float(box.velocity_world_mps[0]),"box_vy_world_mps":float(box.velocity_world_mps[1]),
         "box_wz_rad_s":float(box.yaw_rate_radps),"left_wrist_N":wrists[BOX_NAMES[0]],"right_wrist_N":wrists[BOX_NAMES[1]],
         "forbidden_box_body_contact_N":float(sum(forbidden.values())),"forbidden_box_bodies":json.dumps(forbidden),
         "left_foot_N":feet[FEET[0]],"right_foot_N":feet[FEET[1]],"left_foot_slip_mps":slip[FEET[0]],
         "right_foot_slip_mps":slip[FEET[1]],"obstacle_robot_contact":bool(obs["robot_contact"]),
         "obstacle_box_contact":bool(obs["box_contact"]),"fall":bool(plant.health()["fall"]),
         "finite":bool(plant.health()["finite"]),"torque_saturated_count":int(np.count_nonzero(tel.get("torque_saturated",[]))),
         "upper_target_error_rad":float(tel.get("upper_actuator_target_error_rad",0.0)),
         "c4_actor_called":phase.startswith("PUSH")}
    for i in range(29):
        row[f"q_{i:02d}_rad"]=float(q[i]); row[f"dq_{i:02d}_radps"]=float(dq[i])
        row[f"qtarget_{i:02d}_rad"]=float(qtarget[i]); row[f"tau_{i:02d}_Nm"]=float(torque[i])
    for b in BOX_NAMES:
        bi=plant.model.body(b).id
        for ax,idx in zip("xyz",range(3)): row[f"{b}_{ax}_m"]=float(plant.data.xpos[bi,idx])
    return row,d,ground,obs

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=ROOT/"results/q2_feasible_speed/target_consistent_seed4046")
    ap.add_argument("--seed",type=int,default=4046)
    ap.add_argument("--max-seconds",type=float,default=90.0)
    ap.add_argument("--probe-m",type=float,default=0.15)
    ap.add_argument("--no-video",action="store_true",help="do not invoke a renderer during the physics run")
    args=ap.parse_args(); out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    if any(p.name not in ("run.log",) for p in out.iterdir()):
        raise FileExistsError(f"output already contains trial artifacts: {out}")
    if mj.__version__!="3.3.6": raise RuntimeError(f"expected MuJoCo 3.3.6, found {mj.__version__}")
    shutil.copyfile(SOURCE_SCENE,out/"scene.xml")
    config=mc.load_yaml(CONFIG); plant=mc.Plant(out/"scene.xml",config,include_box=True)
    model=plant.model; boxid=model.body("push_box").id; boxgeom=model.geom("push_box_geom").id
    pair=model.pair("floor_push_box").id
    np.testing.assert_allclose(2*model.geom_size[boxgeom],[1.12,.545,.97],atol=1e-12,rtol=0)
    assert abs(float(model.body_mass[boxid])-2.0)<1e-12 and np.isclose(model.opt.timestep,DT)
    assert len([i for i in range(model.ngeom) if str(model.geom(i).name).startswith("obstacle_")])==3
    init_payload=json.loads(INITIAL_DIAG.read_text())
    boxstart=init_payload["actual_box_start_pose"]
    adapter=AdaptAdapter(plant,args.seed)
    init=initialize(plant,adapter,4046,True,INITIAL_DIAG)
    source_root=np.asarray(init["root_pose"],dtype=np.float64)
    source_box=np.asarray(init["source_initial_state"]["box_pose"],dtype=np.float64)
    rng=np.random.default_rng(args.seed)
    initial_delta=np.zeros(3) if args.seed==4046 else rng.uniform([-.003,-.004,-.004],[.001,.004,.004])
    perturbed_root=source_root.copy()
    perturbed_root[:2]+=initial_delta[:2]
    perturbed_root[3:7]=orig.quat_mul(orig.zquat(initial_delta[2]),source_root[3:7])
    if np.any(initial_delta):
        plant.reset(perturbed_root[:3],perturbed_root[3:7],adapter.initial_q,
                    box_center=source_box[:3],box_yaw=orig.quat_yaw(source_box[3:]))
    init["common_stance_perturbation_xy_yaw"]=initial_delta.tolist()
    init["seed"]=int(args.seed)
    init["root_pose_after_perturbation"]=perturbed_root.tolist()
    init["box_pose_held_fixed"]=source_box.tolist()
    adapter.reset(); plant.disable_support()
    if plant.band.enable: raise RuntimeError("unexpected compliant support is enabled")
    # Confirm the initial state has no box or obstacle force before beginning.
    init_contacts,init_wrist,init_forbidden,_,_,_,init_obs=contacts(plant)
    if max(init_wrist.values(),default=0)>MAX_FORCE or init_forbidden or init_obs["robot_contact"] or init_obs["box_contact"]:
        raise RuntimeError(f"unsafe initial state: wrist={init_wrist}, forbidden={init_forbidden}, obstacle={init_obs}")
    geom=json.loads(GEOMETRY.read_text())
    waypoints=geom["route_contract"]["waypoints_box_local"]
    robot0,box0=state(plant)
    boxxy=np.asarray(box0.center_world_xy_m,dtype=np.float64)
    byaw=float(box0.yaw_rad)
    np.testing.assert_allclose(boxxy,[boxstart["x"],boxstart["y"]],atol=1e-9,rtol=0)
    assert abs(wrap(byaw-float(boxstart["yaw"])))<=1e-9
    pts=[boxxy+rot(byaw)@np.asarray(w["box_local_xy_m"],float) for w in waypoints]
    target_yaws=[wrap(byaw+float(w["box_local_yaw_rad"])) for w in waypoints]
    route=np.asarray(pts[1:],dtype=np.float64)
    executor=RepositionExecutor(); executor.begin(np.asarray(route),"right","rear")
    c4=mc.C4Pipeline(C4,CONFIG,PROJECT/"frozen_c4/config/golden_q_upper.json"); c4.reset()
    tangent=rot(box0.yaw_rad)@np.asarray(mc.SOURCE_FACE_TANGENTS["rear"],float)
    historical.build_c4_reference(c4,"rear",box0.center_world_xy_m,box0.yaw_rad,3.8,box0,
                                  current_robot=robot0,path_tangent_world=tangent)
    # Segment-specific proven primitives. Stop trigger is the target minus the
    # observed same-seed braking envelope and a 2 cm tracking margin.
    stop_cal=json.loads(MEASURED_FIRST_STOP.read_text())
    calibrated_stop=np.asarray(stop_cal["final_pose"]["root_xy"],dtype=np.float64)
    calibrated_stop_yaw=float(stop_cal["final_pose"]["root_yaw"])
    plan_payload=json.loads(PLAN_PATH.read_text())
    preattach_world,preattach_yaw,preattach_target_axes=historical.fig3_template_target(
        plant,plan_payload,"rear",outward_offset_m=.16)
    preattach_local=rot(-byaw)@(np.asarray(preattach_world,dtype=np.float64)-boxxy)
    rear_template=plan_payload["physical_template"]["rear"]
    legacy_preattach_local=np.asarray([
        float(rear_template["measured_rel_xy_median"][0])-.16,
        float(rear_template["measured_rel_xy_median"][1]),
    ])
    # Keep the box-global Planner destination. Add transit points that follow
    # the measured stop and the statically checked clearance lane.
    outer_lane=boxxy+rot(byaw)@np.asarray([-1.188,.42])
    clearance_lane=boxxy+rot(byaw)@np.asarray([-1.35,.42])
    rear_approach=boxxy+rot(byaw)@np.asarray([preattach_local[0],.42])
    waypoints_world=[calibrated_stop,outer_lane,clearance_lane,clearance_lane,rear_approach,
                     boxxy+rot(byaw)@preattach_local]
    waypoint_yaws=[calibrated_stop_yaw,calibrated_stop_yaw,calibrated_stop_yaw,
                   preattach_yaw,preattach_yaw,preattach_yaw]
    specs=[
      {"name":"WALK_LATERAL_LEFT_TO_MEASURED_INTERMEDIATE","kind":"translation","command":np.array([0.,.30,.04]),"index":0,"brake":BRAKE["lateral_left"],"axis":"lateral_left_yaw_004"},
      {"name":"WALK_FORWARD_TO_OUTER_LANE","kind":"translation","command":np.array([.30,0.,.04]),"index":1,"brake":BRAKE["forward"],"axis":"forward_yaw_004"},
      {"name":"WALK_LATERAL_TO_CLEARANCE_LANE","kind":"translation","command":np.array([0.,.30,.04]),"index":2,"brake":BRAKE["lateral_left"],"axis":"lateral_left_yaw_004"},
      {"name":"TURN_NEGATIVE_TO_REAR_HEADING","kind":"turn","command":np.array([0.,0.,-.20]),"index":3,"brake":BRAKE["turn_negative"],"axis":"turn_negative"},
      {"name":"WALK_FORWARD_TO_REAR_APPROACH","kind":"translation","command":np.array([.30,0.,.04]),"index":4,"brake":BRAKE["forward"],"axis":"forward_yaw_004"},
      {"name":"WALK_LATERAL_RIGHT_TO_REAR_PREATTACH","kind":"translation","command":np.array([0.,-.30,0.]),"index":5,"brake":BRAKE["lateral_right"],"axis":"lateral_right"},
    ]
    # State machine and evidence streams.
    segments=[]; commands=[]; trace=[]; contacts_log=[]; frames=[plant.data.qpos.copy()]; times=[0.0]
    high=0; phys=0; infer=0; c4calls=0; failure=None; events=[]
    target=adapter.initial_q.copy(); command=np.zeros(3); phase="STAND"; current_spec=None
    seg_started=None; seg_origin=None; seg_unit=None; requested_stop=False; settle_count=0; engage_ticks=0
    stage_index=0; stage="STAND"; push_start=None
    stop_speed=.04; stop_yaw=.10; settle_required=100 # 0.5 s at 200 Hz
    max_steps=int(args.max_seconds/DT)

    def pose_measure():
        r,b=state(plant); return r,b

    for tick in range(max_steps):
        if tick%HIGH_STRIDE==0:
            high+=1; robot,box=pose_measure()
            if stage=="STAND":
                command=np.zeros(3); phase="STAND"
                if plant.data.time>=1.0:
                    stage="WALK"; current_spec=specs[0]; stage_index=0
                    seg_started=float(plant.data.time); seg_origin=robot.world_xy_m.copy()
                    delta=waypoints_world[current_spec["index"]]-seg_origin; seg_unit=delta/max(np.linalg.norm(delta),1e-9)
                    requested_stop=False; settle_count=0; executor.phase="REPOSITION"
                    events.append({"time_s":float(plant.data.time),"event":"FIRST_WALK_START","primitive":current_spec["name"]})
            elif stage=="WALK":
                spec=current_spec; phase=spec["name"]
                if spec["kind"]=="translation":
                    # Recompute remaining distance from actual pose each command;
                    # preserve the route's first checked axis while following the
                    # measured body primitive. Never issue a sub-threshold P speed.
                    targetxy=waypoints_world[spec["index"]]
                    remaining=float(np.dot(targetxy-robot.world_xy_m,seg_unit))
                    brake_point=spec["brake"]+0.025
                    if remaining<=brake_point: requested_stop=True
                    command=np.zeros(3) if requested_stop else spec["command"]
                else:
                    goal=waypoint_yaws[spec["index"]]
                    signed=math.copysign(1.0,float(spec["command"][2]))
                    remaining=signed*wrap(goal-robot.yaw_rad)
                    if remaining<=spec["brake"]+math.radians(.5): requested_stop=True
                    command=np.zeros(3) if requested_stop else spec["command"]
                if requested_stop:
                    phase="BRAKE_STOP_"+spec["name"]
                    v=float(np.linalg.norm(robot.velocity_body_mps[:2])); w=abs(float(robot.yaw_rate_radps))
                    if v<=stop_speed and w<=stop_yaw: settle_count+=HIGH_STRIDE
                    else: settle_count=0
                    if settle_count>=settle_required:
                        actual_error=float(np.linalg.norm(targetxy-robot.world_xy_m)) if spec["kind"]=="translation" else abs(wrap(waypoint_yaws[spec["index"]]-robot.yaw_rad))
                        tol=.15 if spec["kind"]=="translation" else math.radians(7)
                        clear,wr,forb,gc,ff,sl,ob=contacts(plant)
                        boxdrift=float(np.linalg.norm(box.center_world_xy_m-boxxy))
                        rec={"name":spec["name"],"start_s":seg_started,"settle_s":float(plant.data.time),
                             "target_world_xy_m":targetxy.tolist() if spec["kind"]=="translation" else None,
                             "actual_world_xy_m":robot.world_xy_m.tolist(),"target_yaw_rad":waypoint_yaws[spec["index"]] if spec["kind"]=="turn" else None,
                             "actual_yaw_rad":robot.yaw_rad,"target_error":actual_error,"target_tolerance":tol,
                             "passed_local_pose_gate":actual_error<=tol,"settle_speed_mps":v,"settle_yaw_radps":w,
                             "box_drift_m":boxdrift,"wrist_contact_N":wr,"forbidden_body_contact_N":forb,
                             "obstacle_robot_contact":ob["robot_contact"],"obstacle_box_contact":ob["box_contact"],
                             "brake_envelope_m":spec["brake"],"stop_margin_m":.025}
                        segments.append(rec)
                        if clear["contacts"] and max(wr.values(),default=0)>MAX_FORCE:
                            failure="FAIL_CONTACT_DURING_REPOSITION"; break
                        if forb or ob["robot_contact"] or ob["box_contact"] or boxdrift>.015:
                            failure="FAIL_SAFETY_OR_UNPLANNED_BOX_MOTION"; break
                        if actual_error>tol:
                            failure="STANCE_NOT_REACHABLE_WITH_CURRENT_LOCOMOTION_PRIMITIVES"; break
                        if stage_index+1<len(specs):
                            stage_index+=1; current_spec=specs[stage_index]; robot,box=pose_measure()
                            if current_spec["kind"]=="translation":
                                targetxy=waypoints_world[current_spec["index"]]; delta=targetxy-robot.world_xy_m
                                seg_unit=delta/max(np.linalg.norm(delta),1e-9); seg_origin=robot.world_xy_m.copy()
                            seg_started=float(plant.data.time); requested_stop=False; settle_count=0
                            events.append({"time_s":float(plant.data.time),"event":"NEXT_PRIMITIVE","primitive":current_spec["name"]})
                            command=np.zeros(3)
                        else:
                            stage="CHECK"; phase="SETTLE_CHECK"
                            events.append({"time_s":float(plant.data.time),"event":"WALK_BRAKE_SETTLE_COMPLETE"})
                else: settle_count=0
            elif stage=="CHECK":
                phase="SETTLE_CHECK"; command=np.zeros(3)
                # The base goal is the original rear pre-attach station.
                preattach,pre_yaw,_=historical.fig3_template_target(plant,plan_payload,"rear",outward_offset_m=.16)
                actual_box_error=float(np.linalg.norm(robot.world_xy_m-preattach))
                template_error=historical.fig3_template_error(plant,plan_payload,"rear")
                if (actual_box_error<=.08 and abs(wrap(robot.yaw_rad-pre_yaw))<=math.radians(6)
                    and abs(template_error["tangent_error_m"])<=.06 and max(contacts(plant)[1].values())<=MAX_FORCE):
                    stage="ENGAGE"; executor.phase="ENGAGE"; engage_ticks=0
                    push_start=box.center_world_xy_m.copy()
                    events.append({"time_s":float(plant.data.time),"event":"CHECK_PASS_ENTER_ENGAGE",
                                   "preattach_error_m":actual_box_error,"template_error":template_error})
                else:
                    failure="STANCE_NOT_REACHABLE_WITH_CURRENT_LOCOMOTION_PRIMITIVES"; break
            elif stage=="ENGAGE":
                phase="ENGAGE"; command,phase_after,info=_engage_step(plant,executor,engage_ticks,push_start,robot,box)
                engage_ticks+=1
                if phase_after=="PUSH":
                    stage="PUSH_REAR"; phase=stage
                    push_start=box.center_world_xy_m.copy()
                    result=c4.step(robot,box,(float(plant.data.time)/1.6)%1.0)
                    command=np.asarray(result["effective_command"],dtype=np.float32); c4calls+=1
                    c4obs=result["observation_320"]
                    events.append({"time_s":float(plant.data.time),"event":"ENGAGE_TO_REAR_PUSH",
                                   "box_progress_at_gate_m":float(np.dot(box.center_world_xy_m-push_start,tangent)),"template_error":info,
                                   "first_frozen_c4_action":result["raw_action_3"].tolist(),
                                   "first_frozen_c4_command":command.tolist()})
                else: phase="ENGAGE"
            elif stage=="PUSH_REAR":
                phase=stage
                result=c4.step(robot,box,(float(plant.data.time)/1.6)%1.0)
                command=np.asarray(result["effective_command"],dtype=np.float32); c4calls+=1
                c4obs=result["observation_320"]
            elif stage=="DONE": command=np.zeros(3); phase="DONE"
            if stage!="PUSH_REAR":
                # Preserve the frozen C4 history contract on every supervisor
                # tick even though its Actor is intentionally not called yet.
                historical.direct_c4_history_tick(c4,robot,box,(float(plant.data.time)/1.6)%1.0)

        # 50 Hz ADAPT inference, 200 Hz torque/physics owner, observer refresh
        # once per policy period. No external force is installed in this trial.
        if tick%POLICY_STRIDE==0:
            target=np.asarray(adapter.infer(command),dtype=np.float64); infer+=1
        if np.any(plant.data.xfrc_applied) or np.any(plant.data.qfrc_applied):
            failure="UNEXPECTED_APPLIED_WRENCH"; break
        outer="PUSH" if stage=="PUSH_REAR" else "REPOSITION"
        # All contact gates are fail-closed during transit. Engage only admits
        # target-face wrist contact through the original face-aware gate.
        before_box=plant.box_body_force_map()
        maxc=float(max(before_box.values(),default=0.0))
        if maxc>MAX_FORCE:
            face_contacts=historical.contact_rows_with_box_face(plant)
            inner="ENGAGE" if stage=="ENGAGE" else None
            if historical.reposition_contact_gate_fails(outer_phase=outer,inner_phase=inner,
                 max_contact_force_n=maxc,target_face="rear",contacts=face_contacts,
                 allowed_body_tokens=plant.allowed_push_body_tokens,threshold_n=MAX_FORCE):
                failure="FAIL_SAFETY_CONTACT_GATE"; break
        prevel=plant.data.qvel.copy()
        adapter.step(target)
        phys+=1
        if tick%POLICY_STRIDE==POLICY_STRIDE-1: adapter.after_tick(target)
        r,d,gr,obs=row(plant,adapter,command,target,phase,phys)
        trace.append(r); frames.append(plant.data.qpos.copy()); times.append(float(plant.data.time))
        if d["contacts"] or gr["foot_contacts"]:
            contacts_log.append({"time_s":float(plant.data.time),"phase":phase,"contacts":jval(d["contacts"]),
                                 "ground_contacts":jval(gr["foot_contacts"])})
        if float(r["forbidden_box_body_contact_N"])>MAX_FORCE:
            failure="FAIL_FORBIDDEN_ROBOT_BOX_CONTACT"; break
        if obs["robot_contact"] or obs["box_contact"]:
            failure="FAIL_OBSTACLE_CONTACT"; break
        h=plant.health()
        if not h["finite"] or h["fall"] or h["dq_max_radps"]>45:
            failure="FAIL_PHYSICS_FALL_OR_DQ"; break
        if stage=="PUSH_REAR" and push_start is not None:
            b=plant.box_state(); progress=float(np.dot(b["xy"]-push_start,tangent))
            if progress>=args.probe_m:
                stage="DONE"; phase="DONE"; command=np.zeros(3)
                events.append({"time_s":float(plant.data.time),"event":"REAR_PUSH_PROBE_REACHED","progress_m":progress})
                break
    if failure is None and stage!="DONE": failure="TIMEOUT"
    # Save full real-physics trajectory and all native state needed for replay.
    np.savez_compressed(out/"frames.npz",time_s=np.asarray(times),qpos=np.asarray(frames))
    save_csv(out/"trace_200hz.csv",trace); save_csv(out/"events_10hz.csv",commands)
    with (out/"contacts_200hz.jsonl").open("w") as f:
        for c in contacts_log: f.write(json.dumps(c,allow_nan=False)+"\n")
    final_robot,final_box=state(plant)
    summary={"status":"PASS_Q2_ENGAGE_C4_REAR_PUSH_PROBE_0P15M" if stage=="DONE" else failure,
      "failure":failure,"case":"Q2_RIGHT_TO_REAR_SEGMENTED_PRIMITIVE","source_initialization":init,
      "seed":int(args.seed),"stance_perturbation_xy_yaw":initial_delta.tolist(),
      "initial_pose":{"root_xy":robot0.world_xy_m.tolist(),"root_yaw":robot0.yaw_rad,"box_xy":box0.center_world_xy_m.tolist(),"box_yaw":box0.yaw_rad},
      "final_pose":{"root_xy":final_robot.world_xy_m.tolist(),"root_yaw":final_robot.yaw_rad,"box_xy":final_box.center_world_xy_m.tolist(),"box_yaw":final_box.yaw_rad},
      "segment_records":segments,"events":events,"final_stage":stage,"physics_steps":phys,"high_level_ticks":high,
      "route_target_contract":{"source":"historical.fig3_template_target",
        "outward_offset_m":0.16,"world_xy_m":np.asarray(preattach_world).tolist(),
        "yaw_rad":float(preattach_yaw),"box_local_xy_m":preattach_local.tolist(),
        "target_axes":preattach_target_axes,
        "legacy_median_box_local_xy_m":legacy_preattach_local.tolist(),
        "legacy_to_exact_delta_m":(preattach_local-legacy_preattach_local).tolist(),
        "candidate_runner_sha256":digest(Path(__file__))},
      "execution_backend":{"mujoco_version":mj.__version__,"physics_backend":"CPU_MUJOCO",
        "cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES","UNSET"),
        "onnx_providers":["CPUExecutionProvider"],"render_gl":os.environ.get("MUJOCO_GL","UNSET"),
        "libgl_always_software":os.environ.get("LIBGL_ALWAYS_SOFTWARE","UNSET"),
        "mesa_loader_driver_override":os.environ.get("MESA_LOADER_DRIVER_OVERRIDE","UNSET")},
      "measured_first_stop_calibration":{"source":str(MEASURED_FIRST_STOP),"sha256":sha(MEASURED_FIRST_STOP),"root_xy":calibrated_stop.tolist(),"yaw":calibrated_stop_yaw},
      "adapt_inferences":infer,"c4_actor_calls":c4calls,"simulation_time_s":float(plant.data.time),
      "box_dimensions_m":(2*model.geom_size[boxgeom]).tolist(),"box_mass_kg":float(model.body_mass[boxid]),
      "box_floor_friction_5d":model.pair_friction[pair].tolist(),"box_floor_condim":int(model.pair_dim[pair]),
      "source_scene_sha256":sha(SOURCE_SCENE),"runtime_scene_sha256":sha(out/"scene.xml"),
      "weights":{"adapt_checkpoint_sha256":CHECKPOINT_SHA,"adapt_onnx_sha256":ONNX_SHA,
                  "golden_14d_sha256":GOLDEN_SHA,"frozen_c4_sha256":sha(C4)},
      "control":{"physics_hz":200,"adapt_hz":50,"high_level_hz":10,
                  "primitives":{s["name"]:{"command":s["command"].tolist(),"brake_envelope_m":s["brake"]} for s in specs},
                  "observed_braking_margins":{"left_lateral":BRAKE["lateral_left"],"forward":BRAKE["forward"],"negative_yaw_rad":BRAKE["turn_negative"]},
                  "c4_actor_called_during_reposition":False,"external_wrench":False},
      "no_reset_or_teleport_after_start":True,"real_g1_low_cmd_sent":False,
      "files":{"trace":str(out/"trace_200hz.csv"),"frames":str(out/"frames.npz"),"contacts":str(out/"contacts_200hz.jsonl")}}
    write_json(out/"Q2_SEGMENTED_PHYSICS_RESULT.json",summary)
    (out/"trial.json").write_text(json.dumps({"mode":"ADAPT_SEGMENTED_Q2_PHYSICS","checkpoint_sha256":CHECKPOINT_SHA,
       "c4_sha256":sha(C4),"face":"rear","distance_m":0.5,"box_pose_q":{"x":float(boxstart["x"]),
       "y":float(boxstart["y"]),"yaw":float(boxstart["yaw"])},"seed":int(args.seed),
       "stance_perturbation_xy_yaw":initial_delta.tolist(),"status":summary["status"]},indent=2)+"\n")
    if len(frames)>1 and not args.no_video:
      proc=subprocess.run([sys.executable,str(ROOT/"campaign/matched_2m/render_rollout.py"),"--trial",str(out),
         "--label","ADAPT U8500 segmented Q2 · real MuJoCo","--out",str(out/"videos")],cwd=ROOT,text=True,capture_output=True)
      (out/"render.log").write_text(proc.stdout+proc.stderr)
      if proc.returncode: summary["render_error"]=proc.stderr[-3000:]; write_json(out/"Q2_SEGMENTED_PHYSICS_RESULT.json",summary)
    elif args.no_video:
      summary["video_status"]="NOT_RENDERED_CPU_ONLY_RUN"
      write_json(out/"Q2_SEGMENTED_PHYSICS_RESULT.json",summary)
    print(json.dumps(jval(summary),indent=2),flush=True)

def _engage_step(plant,executor,ticks,push_start,robot,box):
    plan=json.loads(PLAN_PATH.read_text())
    offset=-.05 if ticks>=20 else 0.0
    target_xy,target_yaw,_=historical.fig3_template_target(plant,plan,"rear",outward_offset_m=offset)
    terr=historical.fig3_template_error(plant,plan,"rear")
    progress=0.0 if push_start is None else float(np.dot(box.center_world_xy_m-push_start,
        rot(box.yaw_rad)@np.asarray(mc.SOURCE_FACE_TANGENTS["rear"],float)))
    cmd,phase,info=executor.step(robot_xy=robot.world_xy_m,robot_yaw=robot.yaw_rad,
      box_speed_mps=float(np.linalg.norm(box.velocity_world_mps)),box_yaw_rate_radps=box.yaw_rate_radps,
      command=np.zeros(3),robot_box_contact_max_n=float(max(plant.box_body_force_map().values(),default=0.0)),
      target_xy=target_xy,target_yaw=target_yaw,template_error=terr,engage_progress_m=progress)
    return np.asarray(cmd,dtype=np.float32),str(phase),terr

if __name__=="__main__":
    # Bind helper outside the main simulator loop without changing the external controller.
    main()
