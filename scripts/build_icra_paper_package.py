#!/usr/bin/env python3
"""Build the paper assets that can be supported by the frozen FIG3 run.

This script only reads the canonical Isaac artifacts and writes a separate
paper-package run directory.  It does not launch Isaac, training, or policy
evaluation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

ROOT = Path("/root/autodl-tmp/robotics/runs")
CANON = ROOT / "fig3_fig4_access_aware_demo_20260908" / "fig3_video"
RUN = ROOT / "icra_paper_package_20260911"
PLAN = CANON.parent / "FIG3_P1_PLAN.json"
SCENE = CANON.parent / "SCENES_FROZEN.json"
TRACE = CANON / "FIG3_GLOBAL_EXECUTION_TRACE.csv"
TIMELINE = CANON / "FIG3_STATE_TRANSITION_TIMELINE.json"
REPORT = CANON / "FIG3_CONTINUOUS_FINAL_REPORT.json"
CONFIG = CANON / "resolved_config.json"

COLORS = {"green": "#16803c", "blue": "#2563eb", "purple": "#7c3aed", "red": "#c62828", "orange": "#d97706", "gray": "#6b7280", "tan": "#d9a441"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def load_trace():
    rows = []
    with TRACE.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in ("step", "time_s", "box_yaw", "robot_yaw", "e_parallel_m", "e_cross_m", "e_theta_rad", "sigma_m", "fall", "separation", "finite", "physics_explosion"):
                if k in r and r[k] != "":
                    if k in ("fall", "separation", "finite", "physics_explosion"):
                        r[k] = r[k].lower() == "true"
                    else:
                        r[k] = float(r[k])
            for k in ("robot_xy", "box_xy", "planned_q_subgoal", "planned_reference_start_se2"):
                if r.get(k):
                    r[k] = json.loads(r[k])
            rows.append(r)
    return rows


def box_pose(ax, x, y, yaw, *, color=COLORS["tan"], alpha=.35, label=None, lw=1.5):
    L, W = 1.4, .7
    local = np.array([[-L/2, -W/2], [L/2, -W/2], [L/2, W/2], [-L/2, W/2], [-L/2, -W/2]])
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    pts = local @ R.T + np.array([x, y])
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw, alpha=alpha, label=label)
    return pts


def robot_pose(ax, x, y, yaw, *, color=COLORS["blue"], label=None, alpha=.85):
    ax.scatter([x], [y], s=35, color=color, alpha=alpha, label=label, zorder=5)
    ax.arrow(x, y, .35*math.cos(yaw), .35*math.sin(yaw), width=.012, head_width=.12, length_includes_head=True, color=color, alpha=alpha, zorder=6)


def obstacles(ax, scene, alpha=.55):
    for ob in scene["obstacles"]:
        cx, cy = ob["center_xy_m"]
        sx, sy = ob["size_xy_m"]
        ax.add_patch(Rectangle((cx-sx/2, cy-sy/2), sx, sy, color=COLORS["gray"], alpha=alpha, zorder=1))
        ax.text(cx, cy, ob["name"].replace("fig3_", ""), ha="center", va="center", fontsize=6, color="white", zorder=2)


def plan_box_path(plan):
    out = []
    for edge in plan["planner_edge_sequence"]:
        if edge["edge_type"] != "PUSH":
            continue
        out.extend((p["x"], p["y"], p["yaw"]) for p in edge["box_poses"])
    return np.asarray(out, dtype=float)


def savefig(fig, stem: Path, dpi=320):
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def setup_ax(ax, scene):
    b = scene.get("workspace_xy_bounds_m", [-2, -3, 10, 4])
    ax.set_xlim(b[0], b[2]); ax.set_ylim(b[1], b[3]); ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.grid(alpha=.18)


def frame_manifest_and_panel(rows, timeline):
    video = CANON / "FIG3_GLOBAL_EXECUTION_TRACE.mp4"
    times = [0.0, 2.0, 4.4, 18.0, 28.0, 79.9]
    labels = ["rear push / start", "first box motion", "release / staging", "rear → right reposition", "right-side push", "goal / final"]
    reader = imageio.get_reader(str(video))
    meta = reader.get_meta_data()
    frames = []
    for idx, (t, label) in enumerate(zip(times, labels)):
        frame_index = min(int(round(t * float(meta.get("fps", 10.0)))), 798)
        frame = reader.get_data(frame_index)
        out = RUN / "source_frames" / f"FIG1_PANEL_D_FRAME_{idx+1:02d}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(out, frame)
        row = min(rows, key=lambda r: abs(float(r["time_s"]) - t))
        frames.append({"index": idx+1, "label": label, "requested_time_s": t, "frame_index": frame_index, "time_s": row["time_s"], "phase": row["phase"], "edge": row.get("push_edge_id"), "box_se2": [row["box_xy"][0], row["box_xy"][1], row["box_yaw"]], "robot_se2": [row["robot_xy"][0], row["robot_xy"][1], row["robot_yaw"]], "path": str(out), "sha256": sha256(out)})
    reader.close()
    dump(RUN / "FIG5_SOURCE_FRAME_MANIFEST.json", {"source_video": str(video), "source_video_sha256": sha256(video), "video_meta": meta, "frames": frames, "selection_basis": "canonical transition timeline plus representative phase times"})
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), dpi=180)
    for ax, item in zip(axes.flat, frames):
        ax.imshow(imageio.imread(item["path"])); ax.axis("off"); ax.set_title(f"{item['label']}\nt={item['time_s']:.1f}s", fontsize=10)
    fig.suptitle("FIG3 continuous execution — real Isaac RGB frames", fontsize=15)
    fig.tight_layout()
    savefig(fig, RUN / "FIG1_PANEL_D_REAL_SEQUENCE", dpi=320)
    return frames


def build_canonical(rows, report, scene):
    audit = {
        # The supplied attachment contains task text only; no uploaded video
        # binary is present in the attachment directory.  Therefore the
        # server artifact is a formally successful candidate, not an exact
        # hash match to the upload.
        "EXACT_FIG3_SOURCE_MATCH": "NO",
        "CANDIDATE_FIG3_SOURCE_SELECTED": "YES",
        "CANONICAL_RUN_ROOT": str(CANON),
        "CANONICAL_VIDEO": str(CANON / "FIG3_GLOBAL_EXECUTION_TRACE.mp4"),
        "VIDEO_SHA256": sha256(CANON / "FIG3_GLOBAL_EXECUTION_TRACE.mp4"),
        "CHECKPOINT_SHA256": report["checkpoint"]["sha256"],
        "SNAPSHOT_ID": "episode_1_q0_audit_from_canonical_report",
        "SCENE_ID": scene["scenes"]["FIG3"]["scene_id"],
        "PLANNER_PLAN_FILE": str(PLAN),
        "TRAJECTORY_FILE": str(TRACE),
        "STATE_TRANSITION_FILE": str(TIMELINE),
        "CAMERA_CONFIG": {"renderer": report.get("renderer"), "resolved_config": str(CONFIG), "explicit_camera_config_stored": False},
        "SUCCESS_STATUS": {"FIG3_CONTINUOUS_EXECUTION_PASS": report["FIG3_CONTINUOUS_EXECUTION_PASS"], "FIG3_CONTINUOUS_SUCCESS": report["FIG3_CONTINUOUS_SUCCESS"], "duration_s": report["global_trace_artifacts"]["duration_s"], "fps": report["global_trace_artifacts"]["fps"], "frame_count": report["global_trace_artifacts"]["frame_count"]},
        "source_selection": {"candidate_video_matches": "metadata matches the supplied 1280x720 10fps 799-frame description; exact uploaded binary/hash unavailable", "uploaded_video_binary_found": False, "competing_1192_frame_run_rejected": str(ROOT / "extended_straight_access_aware_demos_corrected_wall_v2_20260908" / "s3_video")},
    }
    dump(RUN / "FIG3_CANONICAL_SOURCE_AUDIT.json", audit)
    manifest = {
        "schema": "FIG3_CANONICAL_MANIFEST.v1", "audit": audit,
        "scene": {"scene_manifest": str(SCENE), "box_dimensions_m": scene["box_dimensions_m"], "fig3": scene["scenes"]["FIG3"]},
        "planner": {"plan": str(PLAN), "plan_sha256": sha256(PLAN), "edge_sequence": json.load(PLAN.open())["planner_edge_sequence"], "planner_summary": json.load(PLAN.open()).get("planner_summary")},
        "executor": {"resolved_config": str(CONFIG), "checkpoint": report["checkpoint"], "flags": {k: report.get(k) for k in ("NO_TRAINING", "NO_FALCON_CHANGE", "NO_Q_UPPER_CHANGE", "NO_COMMIT", "NO_PUSH")}},
        "runtime": {"trace": str(TRACE), "trace_sha256": sha256(TRACE), "timeline": str(TIMELINE), "telemetry_rows": len(rows), "post_t0_box_teleport_calls": report.get("box_teleport_calls_after_q0"), "post_t0_snapshot_restore_calls": report.get("snapshot_restore_calls_after_q0"), "fall": report["final_record"].get("fall"), "finite": report["final_record"].get("finite")},
        "video": {"global_trace": str(CANON / "FIG3_GLOBAL_EXECUTION_TRACE.mp4"), "views": {k: str(CANON / "videos" / f"{k}.mp4") for k in ("top_world_full", "top_local_follow", "side_close_follow", "front_upper_tracking")}, "rgb_renderer": report.get("renderer")},
    }
    dump(RUN / "FIG3_CANONICAL_MANIFEST.json", manifest)


def build_overview_and_mechanism(plan, scene, rows):
    path = plan_box_path(plan)
    actual = np.asarray([r["box_xy"] for r in rows], float)
    fig3 = scene["scenes"]["FIG3"]
    start = np.asarray(fig3["start_box_se2"], float)
    goal = np.asarray(fig3["goal_box_se2"], float)
    # Overview A — same frozen FIG3 scene in both panels.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)
    for ax, title in zip(axes, ["Sequential / target-stance-only\n(infeasible)", "Access-aware joint plan\n(feasible)"]):
        obstacles(ax, fig3); ax.scatter([start[0]], [start[1]], c=COLORS["green"], s=50, label="start"); ax.scatter([goal[0]], [goal[1]], c="black", marker="*", s=90, label="goal")
        setup_ax(ax, scene["scenes"]["FIG3"]); ax.set_title(title, fontsize=12)
        ax.plot(path[:,0], path[:,1], color=COLORS["orange"], lw=2, alpha=.9, label="box path")
    ax = axes[0]
    sx, sy = 1.428139279065304, -0.6102306267225821
    ax.scatter([sx], [sy], marker="x", s=100, color=COLORS["red"], lw=3, label="required right stance")
    ax.annotate("late right stance\nintersects shelf", (sx, sy), xytext=(2.0, -1.5), arrowprops={"arrowstyle":"->", "color":COLORS["red"]}, color=COLORS["red"], fontsize=9)
    axes[1].plot(actual[:,0], actual[:,1], color=COLORS["green"], lw=2.2, label="actual box center")
    axes[1].plot([4.2, 4.2, 4.2], [0, -.8, 0], "--", color=COLORS["purple"], lw=1.6, label="robot base reposition")
    for ax in axes: ax.legend(fontsize=8, loc="best")
    fig.tight_layout(); savefig(fig, RUN / "OVERVIEW_PANEL_A")

    # Export the two overview panels separately for manual paper assembly.
    for idx, name in enumerate(("OVERVIEW_PANEL_A_LEFT", "OVERVIEW_PANEL_A_RIGHT")):
        panel, pax = plt.subplots(figsize=(6.2, 5.2), dpi=180)
        obstacles(pax, fig3); pax.scatter([start[0]], [start[1]], c=COLORS["green"], s=50, label="start"); pax.scatter([goal[0]], [goal[1]], c="black", marker="*", s=90, label="goal")
        setup_ax(pax, fig3); pax.set_title(("Sequential / target-stance-only (infeasible)" if idx == 0 else "Access-aware joint plan (feasible)"), fontsize=12)
        pax.plot(path[:,0], path[:,1], color=COLORS["orange"], lw=2, label="box path")
        if idx == 0:
            pax.scatter([sx], [sy], marker="x", s=100, color=COLORS["red"], lw=3, label="required right stance")
            pax.annotate("late right stance\nintersects shelf", (sx, sy), xytext=(2.0, -1.5), arrowprops={"arrowstyle":"->", "color":COLORS["red"]}, color=COLORS["red"], fontsize=9)
        else:
            pax.plot(actual[:,0], actual[:,1], color=COLORS["green"], lw=2.2, label="actual box center")
            pax.plot([4.2, 4.2, 4.2], [0, -.8, 0], "--", color=COLORS["purple"], lw=1.6, label="robot base reposition")
        pax.legend(fontsize=8, loc="best"); panel.tight_layout(); savefig(panel, RUN / name)

    # Figure 1 technical panel B/C assets.
    fig, ax = plt.subplots(figsize=(6.3, 4.8), dpi=180)
    box_pose(ax, 0, 0, 0, color=COLORS["orange"], alpha=.9, label="same box")
    robot_pose(ax, -1.0, -.03, 0, color=COLORS["blue"], label="rear push-ready")
    robot_pose(ax, .03, -.61, math.pi/2, color=COLORS["purple"], label="right push-ready")
    ax.plot([-.96, -.75, -.2, .03], [-.03, -.25, -.68, -.61], "--", color=COLORS["purple"], lw=2, label="A* base path")
    ax.set_xlim(-1.8, 1.2); ax.set_ylim(-1.3, .9); ax.set_aspect("equal"); ax.set_title("REPOSITION edge: box fixed,\nrobot changes pushing side"); ax.legend(fontsize=8); ax.grid(alpha=.2); fig.tight_layout(); savefig(fig, RUN / "FIG1_PANEL_B_REPOSITION")

    fig, ax = plt.subplots(figsize=(12, 3.6), dpi=180); ax.axis("off")
    boxes = [("PUSH", "planner q_ref(s) +\nactual observation", "Object-Centric\nResidual PPO", "[vx, vy, wz]", "Frozen FALCON\n+ fixed q_upper", "G1"), ("REPOSITION", "planner A* base path", "base-path feedback\ncontroller / P-control", "[vx, vy, wz]", "Frozen FALCON\n+ fixed q_upper", "G1")]
    for row, vals in enumerate(boxes):
        y=.68-.47*row
        for i, text in enumerate(vals):
            x=.02+i*.19; ax.add_patch(Rectangle((x,y-.12),.15,.24,facecolor="#f8fafc",edgecolor="#334155",lw=1.2)); ax.text(x+.075,y,text,ha="center",va="center",fontsize=9)
            if i<len(vals)-1: ax.add_patch(FancyArrowPatch((x+.15,y),(x+.185,y),arrowstyle="->",mutation_scale=12,color="#334155"))
        ax.text(.0,y+.20,vals[0],fontsize=10,fontweight="bold",color=COLORS["green"])
    fig.tight_layout(); savefig(fig, RUN / "FIG1_PANEL_C_EXECUTION_PIPELINE")

    # Figure 2 main mechanism with actual plan geometry and two frozen-scene
    # counterexample insets.  The inset coordinates are read from the frozen
    # plan comparison records, not selected after looking at a trajectory.
    fig = plt.figure(figsize=(13, 7.0), dpi=180)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.45, 1.0])
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    ax=axes[0]; obstacles(ax, fig3); setup_ax(ax, fig3); ax.set_title("PUSH edge: box moves, λ fixed")
    pick=np.linspace(0,len(path)-1,4).astype(int)
    for j,i in enumerate(pick): box_pose(ax,*path[i],color=COLORS["green"],alpha=.35,label="oriented q_ref" if j==0 else None)
    ax.plot(path[:,0],path[:,1],color=COLORS["green"],lw=2)
    for i in pick: robot_pose(ax, path[i,0]-.96, path[i,1]-.03, 0, color=COLORS["blue"], alpha=.35)
    ax.legend(fontsize=8); ax.text(.03,.04,"Valid_PUSH = ObjectFree × PushAccess",transform=ax.transAxes,fontsize=9)
    ax=axes[1]; obstacles(ax, fig3); setup_ax(ax, fig3); ax.set_title("REPOSITION edge: box fixed, λ changes")
    box_pose(ax,4.2,0,0,color=COLORS["orange"],alpha=.9,label="fixed box")
    for start, end in [((3.05,0),(4.2,-.8)),((4.2,-.1),(3.05,.0))]: ax.plot([start[0],end[0]],[start[1],end[1]],"--",color=COLORS["purple"],lw=2)
    robot_pose(ax,3.05,0,0,color=COLORS["blue"],label="rear pose"); robot_pose(ax,4.2,-.8,math.pi/2,color=COLORS["purple"],label="right pose"); ax.legend(fontsize=8); ax.text(.03,.04,"Valid_REPOSITION = BasePathExists",transform=ax.transAxes,fontsize=9)
    # (a) FIG3 stance collision: the box-only path is clear, but the required
    # right-side robot footprint at q_a intersects the frozen lower shelf.
    inset_a = fig.add_subplot(gs[1, 0])
    c = json.loads((CANON.parent / "FIG3_P1_PLAN.json").read_text())
    q_a = c["comparison"]["box_first_posthoc"]["q_a"]
    stance = c["comparison"]["box_first_posthoc"]["required_right_stance_xy"]
    shelf = next(o for o in fig3["obstacles"] if o["name"] == "fig3_lower_shelf")
    inset_a.add_patch(Rectangle((shelf["center_xy_m"][0]-shelf["size_xy_m"][0]/2, shelf["center_xy_m"][1]-shelf["size_xy_m"][1]/2), *shelf["size_xy_m"], color=COLORS["gray"], alpha=.65))
    inset_a.plot([0, q_a["x"]], [0, q_a["y"]], color=COLORS["green"], lw=2, label="box path")
    box_pose(inset_a, q_a["x"], q_a["y"], q_a["yaw"], color=COLORS["tan"], alpha=.7)
    inset_a.add_patch(Rectangle((stance[0]-.38, stance[1]-.22), .76, .44, fill=False, edgecolor=COLORS["red"], lw=2))
    inset_a.scatter([stance[0]], [stance[1]], marker="x", color=COLORS["red"], s=70, lw=2)
    inset_a.set_title("(a) Post-hoc stance failure", fontsize=11)
    inset_a.text(.02, .03, "box path free; required stance hits shelf", transform=inset_a.transAxes, color=COLORS["red"], fontsize=8)
    inset_a.set_xlim(-.8, 2.9); inset_a.set_ylim(-1.35, .55); inset_a.set_aspect("equal"); inset_a.grid(alpha=.15)
    # (b) FIG4 connectivity: target stance is free, but the frozen A* audit
    # rejects the direct route because the endpoint is blocked.
    inset_b = fig.add_subplot(gs[1, 1])
    f = json.loads((CANON.parent / "FIG4_P1_PLAN.json").read_text())
    q0 = f["comparison"]["target_stance_only"]["q_a"]
    target = f["comparison"]["target_stance_only"]["target_stance_se2"]
    fshelf = next(o for o in scene["scenes"]["FIG4"]["obstacles"] if o["name"] == "fig4_connectivity_shelf")
    inset_b.add_patch(Rectangle((fshelf["center_xy_m"][0]-fshelf["size_xy_m"][0]/2, fshelf["center_xy_m"][1]-fshelf["size_xy_m"][1]/2), *fshelf["size_xy_m"], color=COLORS["gray"], alpha=.65))
    box_pose(inset_b, q0["x"], q0["y"], q0["yaw"], color=COLORS["tan"], alpha=.7)
    inset_b.scatter([q0["x"]], [q0["y"]], color=COLORS["green"], s=35, label="q_a")
    inset_b.scatter([target["x"]], [target["y"]], color=COLORS["purple"], s=35, label="target stance")
    inset_b.plot([q0["x"], target["x"]], [q0["y"], target["y"]], "--", color=COLORS["red"], lw=2)
    inset_b.annotate("endpoint blocked", (target["x"], target["y"]), xytext=(.7, -.4), arrowprops={"arrowstyle":"->", "color":COLORS["red"]}, color=COLORS["red"], fontsize=8)
    inset_b.set_title("(b) Connectivity failure", fontsize=11)
    inset_b.text(.02, .03, "target stance free; no connected base path", transform=inset_b.transAxes, color=COLORS["red"], fontsize=8)
    inset_b.set_xlim(-1.1, 3.0); inset_b.set_ylim(-2.3, .5); inset_b.set_aspect("equal"); inset_b.grid(alpha=.15)
    fig.text(.5, .005, "Valid_PUSH = ObjectFree × PushAccess     |     Valid_REPOSITION = BasePathExists", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .025, 1, 1)); savefig(fig, RUN / "FIG2_ACCESS_AWARE_EDGE_MECHANISM")

    # Compact accessibility asset.
    fig, axes = plt.subplots(1,2,figsize=(8,3.2),dpi=180)
    for ax,title,text in zip(axes,["PUSH","REPOSITION"],["required pushing\nconfiguration valid\nalong edge","current and target\nconfigurations connected"]):
        ax.axis("off"); ax.add_patch(Rectangle((.08,.2),.84,.6,facecolor="#f8fafc",edgecolor="#334155",lw=1.2)); ax.text(.5,.63,title,ha="center",fontsize=14,fontweight="bold",color=COLORS["green"]); ax.text(.5,.43,text,ha="center",va="center",fontsize=11); ax.text(.5,.08,"PASS",ha="center",color=COLORS["green"],fontweight="bold")
    fig.tight_layout(); savefig(fig,RUN/"ROBOT_ACCESSIBILITY")


def build_fig5(plan, scene, rows, frame_items):
    path=plan_box_path(plan); actual=np.asarray([r["box_xy"] for r in rows],float); robot=np.asarray([r["robot_xy"] for r in rows],float)
    fig=plt.figure(figsize=(17,7.5),dpi=180); gs=fig.add_gridspec(2,5,width_ratios=[1.35,1.35,1.0,1.0,1.0],height_ratios=[1,1])
    ax=fig.add_subplot(gs[:, :2]); obstacles(ax,scene["scenes"]["FIG3"]); setup_ax(ax,scene["scenes"]["FIG3"]); ax.set_title("Canonical FIG3 end-to-end trace")
    ax.plot(path[:,0],path[:,1],"--",color=COLORS["green"],lw=1.8,label="planned box q_ref")
    ax.plot(actual[:,0],actual[:,1],color=COLORS["orange"],lw=2.0,label="actual box center")
    ax.plot(robot[:,0],robot[:,1],color=COLORS["purple"],lw=1.2,alpha=.8,label="actual robot base")
    for i in np.linspace(0,len(rows)-1,5).astype(int): box_pose(ax,rows[i]["box_xy"][0],rows[i]["box_xy"][1],rows[i]["box_yaw"],color=COLORS["orange"],alpha=.8,label="actual box footprint" if i==0 else None)
    for x,y in [(0,0),(8,.7)]: ax.scatter([x],[y],s=80,c=COLORS["green"] if x==0 else "black",marker="o" if x==0 else "*",zorder=5)
    ax.legend(fontsize=8,loc="best")
    for ax,item in zip([fig.add_subplot(gs[0,2]),fig.add_subplot(gs[0,3]),fig.add_subplot(gs[0,4]),fig.add_subplot(gs[1,2]),fig.add_subplot(gs[1,3]),fig.add_subplot(gs[1,4])],frame_items):
        ax.imshow(imageio.imread(item["path"])); ax.axis("off"); ax.set_title(f"{item['label']}\nt={item['time_s']:.1f}s",fontsize=8)
    fig.suptitle("FIG5 — continuous physical execution from one successful FIG3 run",fontsize=15); fig.tight_layout(); savefig(fig,RUN/"FIG5_END_TO_END_FIG3")


def build_claim_map():
    lines=["# Paper claim–evidence map", "", "| Claim | Evidence | Status |", "|---|---|---|", "| Access-aware search reduces invalid plans | Frozen FIG3/FIG4 counterexamples plus the completed 100-map A/B/C benchmark with a common external audit. | SUPPORTED (planner evidence) |", "| Object-feedback executor improves physical tracking | No valid paired planner/executor physical ablation is present. | NOT_YET_SUPPORTED |", "| Planner + executor enables continuous humanoid execution | Candidate FIG3 is a successful continuous 799-frame run with no post-t0 teleport or snapshot restore; exact upload hash match is unavailable. | PARTIALLY_SUPPORTED |", "", "The selected server artifact is `/root/autodl-tmp/robotics/runs/fig3_fig4_access_aware_demo_20260908/fig3_video`; it matches the supplied duration/frame metadata but is not an exact uploaded-binary match. No synthetic robot image is used in the RGB sequence assets. Physical ablation statistics are not inferred from pre-execution recovery artifacts."]
    (RUN/"PAPER_CLAIM_EVIDENCE_MAP.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    RUN.mkdir(parents=True,exist_ok=True)
    report=json.loads(REPORT.read_text()); scene=json.loads(SCENE.read_text()); plan=json.loads(PLAN.read_text()); rows=load_trace()
    build_canonical(rows,report,scene)
    frame_items=frame_manifest_and_panel(rows,json.loads(TIMELINE.read_text()))
    build_overview_and_mechanism(plan,scene,rows)
    build_fig5(plan,scene,rows,frame_items)
    build_claim_map()
    # Keep exact source files discoverable without modifying them.
    dump(RUN/"PACKAGE_STATUS.json", {"exact_fig3_source_match":"NO","candidate_fig3_source_selected":"YES","canonical_end_to_end_figure_complete":"YES (candidate source)","overview_assets_complete":"YES","figure2_assets_complete":"YES","planner_benchmark_complete":"YES","planner_ablation_complete":"NO","executor_ablation_complete":"NO","dr_robustness_complete":"YES","no_new_ppo_training":True,"no_falcon_change":True,"no_q_upper_change":True,"no_physics_change":True,"no_commit":True,"no_push":True,"missing_evidence":["exact uploaded FIG3 binary/hash match (no video attachment was present)","TABLE_II_EXECUTION_ABLATION.tex/csv and FIG4 execution ablation: 30 paired full-DR physical trials per executable variant"]})
    print(RUN)


if __name__=="__main__":
    main()
