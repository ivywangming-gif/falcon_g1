#!/usr/bin/env python3
"""100 frozen-map A/B/C planner benchmark for the ICRA package.

The maps are generated once before any planner runs.  A and B intentionally
omit one accessibility condition; every returned plan is then audited by the
full external validator before it contributes to the valid-plan metric.
"""
from __future__ import annotations
import csv, json, math, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

WT = Path("/root/autodl-tmp/robotics/worktrees/fig3_golden_replay_source")
sys.path.insert(0, str(WT / "scripts")); sys.path.insert(0, str(WT / "src"))
from run_planner_100map_benchmark import map_scenes
from run_spatial_primitive_planner_ablation import make_planner, primitives, BOX, physical_template, jsonable
from falcon_g1.access_aware_planner import PlannerEdge, PlannerState, RepositionCertificate, box_footprint_clear, sample_box_poses, wrap_angle

ENV = Path("/root/autodl-tmp/robotics/runs/access_aware_semantics_recovery_20260907/Z_REPOSITION_DYNAMIC_ENVELOPE.json")
OUT = Path("/root/autodl-tmp/robotics/runs/icra_paper_package_20260911/planner_benchmark")


def target_only_reposition(planner, state, target_face):
    if target_face not in planner.relative_yaw_by_face or target_face == state.face:
        return None
    source = planner._stance(state.q_box, state.face)
    target = planner._stance(state.q_box, target_face)
    if not planner.stance_validator(state.q_box, source) or not planner.stance_validator(state.q_box, target):
        return None
    target_state = PlannerState(state.q_box, {"rear":0,"front":1,"right":2,"left":3}[target_face], state.previous_primitive)
    chord = float(np.linalg.norm(target.pose.xy-source.pose.xy))
    return PlannerEdge(
        edge_id=f"target_only_{state.face}_to_{target_face}", edge_type="REPOSITION", source=state, target=target_state,
        source_face=state.face, target_face=target_face, base_path_xy=[tuple(source.pose.xy), tuple(target.pose.xy)],
        checks={"target_stance_validity_pass":True,"astar_connectivity_pass":False,"full_g1_replay_pass":False,"target_stance_only":True,"box_q_exactly_fixed":True},
        cost=float(planner.reposition_fixed_cost_m + chord))


def box_only_push(planner, state, primitive, *, terminal_goal_connector=False):
    if primitive.source_face != state.face:
        return None
    poses = sample_box_poses(state.q_box, primitive)
    if not all(box_footprint_clear(p, planner.geometry, planner.obstacles)[0] for p in poses):
        return None
    cost, comps = planner._push_cost(state, primitive)
    target = PlannerState(poses[-1], state.interaction_lambda, primitive.family_id)
    return PlannerEdge(edge_id=primitive.primitive_id, edge_type="PUSH", source=state, target=target, source_face=primitive.source_face, target_face=primitive.source_face, box_poses=poses, checks={"box_footprint_collision_pass":True,"stance_validity_pass":False,"complete_intermediate_path_checked":True,"lambda_unchanged":True,"terminal_goal_connector":bool(terminal_goal_connector),"L_m":float(primitive.length_m),"kappa_m_inv":float(primitive.curvature_m_inv),"direction_local":list(primitive.direction_local),"q_start":state.q_box,"q_ref":poses,"q_goal":poses[-1],"face":primitive.source_face,"cost_components":comps}, cost=cost)


def audit_external(scene, edges, envelope):
    full = make_planner(scene, envelope)
    for edge in edges:
        if edge.edge_type == "PUSH":
            for pose in edge.box_poses:
                if not box_footprint_clear(pose, BOX, scene.obstacles)[0]: return "BOX_COLLISION_FAIL"
                stance = full._stance(pose, edge.source_face)
                if not full.stance_validator(pose, stance): return "PUSH_ACCESS_FAIL"
        elif edge.edge_type == "REPOSITION":
            if edge.source is None or edge.target_face is None: return "REPOSITION_CONNECTIVITY_FAIL"
            valid = full.reposition_successor(edge.source, edge.target_face)
            if valid is None: return "REPOSITION_CONNECTIVITY_FAIL"
    return "VALID_EXECUTABLE_PLAN"


def run_one(task):
    scene_id, method, repeat = task
    scene = next(s for s in map_scenes() if s.scene_id == scene_id)
    envelope = json.loads(ENV.read_text())
    planner = make_planner(scene, envelope)
    if method in ("BOX_FIRST_POST_HOC", "TARGET_STANCE_ONLY"):
        planner.reposition_successor = lambda state, target_face: target_only_reposition(planner, state, target_face)
    if method == "BOX_FIRST_POST_HOC":
        planner.push_successor = lambda state, primitive, terminal_goal_connector=False: box_only_push(planner, state, primitive, terminal_goal_connector=terminal_goal_connector)
    lib = primitives((0.35,0.70))
    def goal(state): return bool(np.linalg.norm(state.q_box.xy-scene.goal.xy)<=.11 and abs(wrap_angle(state.q_box.yaw-scene.goal.yaw))<=.02 and (scene.goal_face is None or state.face==scene.goal_face))
    def heuristic(state): return float(np.linalg.norm(state.q_box.xy-scene.goal.xy)+.30*abs(wrap_angle(state.q_box.yaw-scene.goal.yaw)))
    started=time.perf_counter()
    edges, raw = planner.search(start_box=scene.start,start_face=scene.start_face,initial_template_mode=scene.initial_template_mode,primitives=lib,goal_test=goal,goal_pose=scene.goal,goal_position_tolerance_m=.11,goal_yaw_tolerance_rad=.02,terminal_connector_max_m=.70,max_expansions=2000,heuristic=heuristic,weighted_astar_weight=8.0,lazy_reposition_validation=False,max_lazy_restarts=0)
    elapsed=time.perf_counter()-started
    audit = audit_external(scene, edges, envelope) if raw.get("passed") else "SEARCH_FAIL / TIMEOUT"
    pushes=[e for e in edges if e.edge_type=="PUSH"]; reps=[e for e in edges if e.edge_type=="REPOSITION"]
    return {"scene_id":scene.scene_id,"family":scene.group,"method":method,"repeat":repeat,"raw_plan_returned":bool(raw.get("passed")),"external_class":audit,"valid_executable_plan":audit=="VALID_EXECUTABLE_PLAN","planning_time_s":elapsed,"expanded_nodes":int(raw.get("expanded_nodes",0)),"generated_successors":int(raw.get("generated_successors",0)),"box_path_length_m":float(sum(e.checks.get("L_m",0.0) for e in pushes)),"template_switch_count":len(reps),"reposition_path_length_m":float(sum(sum(np.linalg.norm(np.asarray(b)-np.asarray(a)) for a,b in zip(e.base_path_xy[:-1],e.base_path_xy[1:])) for e in reps)),"raw_failure_reason":raw.get("reason","NONE"),"edge_count":len(edges)}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    scenes=map_scenes()
    manifest={"schema":"ICRA_FROZEN_100_MAPS.v1","seed":20260908,"map_count":len(scenes),"family_counts":{g:sum(s.group==g for s in scenes) for g in sorted(set(s.group for s in scenes))},"generated_before_planner":True,"map_generator":"run_planner_100map_benchmark.map_scenes","maps":[{"scene_id":s.scene_id,"family":s.group,"description":s.description,"provenance":s.provenance,"start":jsonable(s.start),"goal":jsonable(s.goal),"obstacles":jsonable(s.obstacles),"bounds":s.bounds} for s in scenes]}
    (OUT/"PLANNER_100MAP_FROZEN_MANIFEST.json").write_text(json.dumps(manifest,indent=2)+"\n")
    methods=("BOX_FIRST_POST_HOC","TARGET_STANCE_ONLY","FULL_ACCESS_AWARE")
    tasks=[(s.scene_id,m,r) for s in scenes for m in methods for r in range(5)]
    rows=[]
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i,row in enumerate(pool.map(run_one,tasks),1):
            rows.append(row)
            if i%50==0: print(i,"/",len(tasks),flush=True)
    rows.sort(key=lambda r:(r["scene_id"],r["method"],r["repeat"]))
    fields=list(rows[0])
    with (OUT/"TABLE_I_PLANNER_BENCHMARK.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    summary=[]
    for method in methods:
        rr=[r for r in rows if r["method"]==method]; valid=sum(r["valid_executable_plan"] for r in rr); n=len(rr)
        # Wilson interval for map-level valid rate across the 100 maps using repeat-mean vote.
        bymap=[]
        for s in scenes:
            sr=[r["valid_executable_plan"] for r in rr if r["scene_id"]==s.scene_id]; bymap.append(float(np.mean(sr)>=.5))
        k=sum(bymap); nn=len(bymap); z=1.96; ph=k/nn; den=1+z*z/nn; ci=((ph+z*z/(2*nn)-z*math.sqrt(ph*(1-ph)/nn+z*z/(4*nn*nn)))/den,(ph+z*z/(2*nn)+z*math.sqrt(ph*(1-ph)/nn+z*z/(4*nn*nn)))/den)
        summary.append({"method":method,"map_valid_plan_rate":ph,"wilson95_low":ci[0],"wilson95_high":ci[1],"trial_rows":n,"median_wall_time_s":float(np.median([r["planning_time_s"] for r in rr])),"p10_wall_time_s":float(np.quantile([r["planning_time_s"] for r in rr],.1)),"p90_wall_time_s":float(np.quantile([r["planning_time_s"] for r in rr],.9)),"median_expanded":float(np.median([r["expanded_nodes"] for r in rr])),"median_box_path_length_m":float(np.median([r["box_path_length_m"] for r in rr if r["valid_executable_plan"]] or [float('nan')])),"failure_taxonomy":{c:sum(r["external_class"]==c for r in rr) for c in sorted(set(r["external_class"] for r in rr))}})
    (OUT/"TABLE_I_PLANNER_BENCHMARK.json").write_text(json.dumps({"schema":"TABLE_I_PLANNER_BENCHMARK.v1","methods":summary,"timing_processes_per_map":5,"external_audit":"same full accessibility audit for all planners"},indent=2)+"\n")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),dpi=220)
    labels=["BOX-FIRST\nPOST-HOC","TARGET-STANCE\nONLY","FULL\nACCESS-AWARE"]
    vals=[x["map_valid_plan_rate"] for x in summary]; colors=["#dc2626","#d97706","#16803c"]
    axes[0].bar(labels,vals,color=colors); axes[0].set_ylim(0,1.05); axes[0].set_ylabel("valid executable plans"); axes[0].set_title("100 frozen maps")
    for i,x in enumerate(summary): axes[0].errorbar(i,x["map_valid_plan_rate"],yerr=[[x["map_valid_plan_rate"]-x["wilson95_low"]],[x["wilson95_high"]-x["map_valid_plan_rate"]]],fmt="none",ecolor="black",capsize=4)
    for method,label,color in zip(methods,labels,colors): axes[1].boxplot([r["planning_time_s"] for r in rows if r["method"]==method],positions=[methods.index(method)],widths=.5,patch_artist=True,boxprops={"facecolor":color})
    axes[1].set_xticks(range(3),labels); axes[1].set_ylabel("planning wall time (s)"); axes[1].set_yscale("log"); axes[1].grid(alpha=.2)
    fig.tight_layout(); fig.savefig(OUT/"FIG3_PLANNER_BENCHMARK.png",dpi=320); fig.savefig(OUT/"FIG3_PLANNER_BENCHMARK.pdf"); fig.savefig(OUT/"FIG3_PLANNER_BENCHMARK.svg"); plt.close(fig)
    tex=[r"\begin{tabular}{lrrrrrr}",r"Method & Valid plan \% & 95\% CI & Median time (s) & Expanded & Box length (m) & Switches\\",r"\hline"]
    for x in summary: tex.append(f"{x['method'].replace('_','\\_')} & {100*x['map_valid_plan_rate']:.1f} & [{100*x['wilson95_low']:.1f},{100*x['wilson95_high']:.1f}] & {x['median_wall_time_s']:.4f} & {x['median_expanded']:.0f} & {x['median_box_path_length_m']:.3f} & --\\")
    tex.append(r"\end{tabular}"); (OUT/"TABLE_I_PLANNER_BENCHMARK.tex").write_text("\n".join(tex)+"\n")
    print("wrote",OUT)

if __name__=="__main__": main()
