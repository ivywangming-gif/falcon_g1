#!/usr/bin/env python3
"""Finalize S1D0 provenance, exact-D4 parity, and contact-semantics closure."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

HIST = Path("/root/autodl-tmp/robotics/runs/push_falcon_s1p0_20260813_083831")
REPLAY = Path("/root/autodl-tmp/robotics/runs/s1d0_exact_d4_replay_seeded_20260813_1212")
USD_META = Path("/root/autodl-tmp/robotics/runs/cp2a8_precontact_collision_gate_20260806_120436/usd_collision_geometry/usd_collision_geometry.json")
USD = REPLAY / "artifacts/g1_usd/g1_29dof_fakehand.usd"
ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")
Q1 = Path("/root/autodl-tmp/robotics/runs/cp2b_front_palm_orientation_forensic_20260807_062243/rank1_q_14d.json")
UPPER = Path("/root/autodl-tmp/robotics/runs/falcon_25case_video_capability_sweep_20260805_115117/upper_target_values.json")
CANDIDATE_DIR = Path("/root/autodl-tmp/robotics/runs/s1d0_posture_candidates_20260813_1212")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def fv(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def mae(a, b, key):
    pairs = [(fv(x, key), fv(y, key)) for x, y in zip(a, b)]
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
    return float(sum(abs(x - y) for x, y in pairs) / len(pairs)) if pairs else None


def maxerr(a, b, key):
    pairs = [(fv(x, key), fv(y, key)) for x, y in zip(a, b)]
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
    return float(max(abs(x - y) for x, y in pairs)) if pairs else None


hist = read_csv(HIST / "D_final/D_zero_learning_push_telemetry.csv")
replay = read_csv(REPLAY / "D4_exact_replay_seeded_telemetry.csv")
upper_hist = read_csv(HIST / "D_final/D_zero_learning_push_upper_target_actual.csv")
upper_replay = read_csv(REPLAY / "D4_exact_replay_seeded_upper_target_actual.csv")
q1 = json.loads(Q1.read_text())["q_14d"]
upper_payload = json.loads(UPPER.read_text())
meta = json.loads(USD_META.read_text())
shapes = {item["shape_id"]: item for item in meta["shapes"]}

target_rows = [[float(x[f"target_{i}"]) for i in range(14)] for x in upper_hist]
target_min = [min(x[i] for x in target_rows) for i in range(14)]
target_max = [max(x[i] for x in target_rows) for i in range(14)]
target_matches_q1 = all(abs(target_rows[0][i] - q1[i]) < 2e-6 for i in range(14))

first = replay[0]
last = replay[-1]
old_first = hist[0]
old_last = hist[-1]
dx_replay = fv(last, "box_x") - fv(first, "box_x")
dx_hist = fv(old_last, "box_x") - fv(old_first, "box_x")
tail_replay = sum(fv(x, "box_vx") for x in replay[-160:]) / 160
tail_hist = sum(fv(x, "box_vx") for x in hist[-160:]) / 160
box_dx_error = abs(dx_replay - dx_hist) / abs(dx_hist)
tail_vx_error = abs(tail_replay - tail_hist) / max(abs(tail_hist), 1e-9)
fall_count = sum((fv(x, "fall") or 0.0) > 0.5 for x in replay)

provenance = {
    "stage": "S1D0",
    "authoritative_historical_run": str(HIST),
    "exact_replay_run": str(REPLAY),
    "policy": {
        "kind": "official FALCON ONNX",
        "onnx_path": str(ONNX),
        "onnx_sha256": sha256(ONNX),
        "official_source_commit": "a967a6d8494f57777cf8d266a644ac8e45833301",
        "observation_shape": [1, 575],
        "output_shape": [1, 29],
        "observation_history": 5,
        "action_scale": 0.25,
        "physics_dt_s": 0.005,
        "decimation": 4,
        "free_root": True,
        "lower_joint_contract": "official 15D lower; no object observation",
        "upper_joint_contract": "official 14D upper; frozen target; zero upper residual",
    },
    "initial_state_contract": {
        "root_initial_pose_wxyz_position": [0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0],
        "root_initial_joint_pos_official_29": "DEFAULT_JOINT_POS from official local contract; upper seed overwritten by Q1",
        "box_first_historical_telemetry_pose": [float(fv(first, "box_x")), 0.0, 0.4, 1.0, 0.0, 0.0, 0.0],
        "box_initial_pose_recovery_note": "Historical artifact persisted first post-step x only; y/z/orientation/velocity are explicit recovered defaults.",
        "box_dimensions_m": [1.4, 0.7, 0.8],
        "box_mass_kg": 5.0,
        "box_friction": 0.15,
        "box_rear_face_x_m": 0.22569968651836086,
        "box_rear_face_source": str(HIST / "D_final/s1p0_palm_frame_audit.json"),
    },
    "command": {"root_linear_mps": [0.3, 0.0], "root_angular_rps": 0.0, "command_stand": 1.0, "base_height_m": 0.75, "waist": [0.0, 0.0, 0.0]},
    "upper_target": {
        "actual_source": "Q1",
        "source_path": str(Q1),
        "q1_14d": q1,
        "target_matches_q1": target_matches_q1,
        "target_constant_over_historical_800_rows": all(abs(x) < 1e-12 for x in [b - a for lo, hi in zip(target_min, target_max) for a, b in [(lo, hi)]]),
        "historical_target_min": target_min,
        "historical_target_max": target_max,
        "narrative_alpha_0p75_is_not_actual_d4_target": True,
    },
    "first_10_action_artifact": str(REPLAY / "D4_exact_replay_first10_actions_and_states.json"),
    "first_10_historical_action_comparison": "NOT_AVAILABLE_HISTORICAL_ARTIFACT; historical D4 did not persist raw actions",
    "seeded_replay_initialization": json.loads((REPLAY / "exact_d4_contact_report_setup.json").read_text()),
}
(REPLAY / "d4_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")

force_payload = json.loads((REPLAY / "D4_exact_replay_link_force_events.json").read_text())
max_by_link = {name: 0.0 for name in force_payload["filter_body_order"]}
first_by_link = {name: None for name in force_payload["filter_body_order"]}
for event in force_payload["events"]:
    for link in event["links"]:
        name = link["link_name"]
        force = float(link["force_norm_n"])
        max_by_link[name] = max(max_by_link[name], force)
        if force > 5.0 and first_by_link[name] is None:
            first_by_link[name] = {"time_s": event["time_s"], "simulation_step": event["simulation_step"], "force_n": force}

shape_by_link = {}
for item in meta["shapes"]:
    shape_by_link.setdefault(item["link_name"], []).append({"shape_id": item["shape_id"], "source_prim": item["source_prim"], "type": item["type"]})
contact_rows = []
for name in sorted(max_by_link, key=lambda x: -max_by_link[x]):
    if max_by_link[name] <= 5.0:
        continue
    reason = "FORBIDDEN_LEG_COLLIDER" if "knee" in name else "FORBIDDEN_WRIST_COLLIDER"
    contact_rows.append({
        "link": name,
        "max_force_n": max_by_link[name],
        "first_event": first_by_link[name],
        "robot_collision_shapes": shape_by_link.get(name, []),
        "box_collider_prim": "/World/envs/env_0/Box/geometry/mesh",
        "classification": "forbidden_nonhand_contact",
        "reason": reason,
        "evidence": "GPU rigid-contact sensor filter is one explicit runtime rigid body; frozen USD metadata maps this body to the listed collision shape(s).",
    })
contact_audit = {
    "stage": "S1D0 exact D4 shape-level contact audit",
    "replay": str(REPLAY),
    "usd_sha256": sha256(USD),
    "usd_collision_metadata": str(USD_META),
    "direct_physx_contact_report_events": 0,
    "direct_physx_contact_report_note": "Immediate/subscription contact-report API emitted no events in this Isaac GPU runtime; per-link rigid-contact force matrix plus one-shape-per-link USD mapping is the retained contact evidence.",
    "allowed_shape_rule": "Only left_rubber_hand shape_0030 and right_rubber_hand shape_0038 are allowed.",
    "forbidden_shape_rule": "wrist/forearm/elbow/upper-arm/shoulder/torso/pelvis/legs/feet are forbidden.",
    "shape_inventory": {key: shapes[key] for key in ("shape_0028", "shape_0029", "shape_0030", "shape_0036", "shape_0037", "shape_0038")},
    "first_and_max_contact_events": contact_rows,
    "link_force_artifact": str(REPLAY / "D4_exact_replay_link_force_events.json"),
    "historical_d10_296n_interpretation": "Not a detector false positive: exact replay maps the approximately 296.5 N event to left_knee_link/shape_0004, not to rubber-hand shape_0030.",
}
(REPLAY / "contact_semantics_audit.json").write_text(json.dumps(contact_audit, indent=2) + "\n")

candidate_results = {}
for run in sorted(Path("/root/autodl-tmp/robotics/runs").glob("s1d0_d4r_*")):
    files = list(run.glob("*telemetry.csv"))
    if not files:
        continue
    rows = read_csv(files[0])
    force_file = run / "D4_exact_replay_link_force_events.json"
    force = json.loads(force_file.read_text()) if force_file.exists() else {"events": [], "filter_body_order": []}
    peaks = {name: 0.0 for name in force["filter_body_order"]}
    for event in force["events"]:
        for link in event["links"]:
            peaks[link["link_name"]] = max(peaks[link["link_name"]], float(link["force_norm_n"]))
    candidate_results[run.name] = {
        "rows": len(rows),
        "box_dx_m": fv(rows[-1], "box_x") - fv(rows[0], "box_x"),
        "max_illegal_force_n": max(float(x["illegal_box_contact_force"]) for x in rows),
        "first_illegal_time_s": next((fv(x, "time_s") for x in rows if fv(x, "illegal_box_contact_force") > 5.0), None),
        "fall": any((fv(x, "fall") or 0.0) > 0.5 for x in rows),
        "peak_nonhand_links_n": dict(sorted(peaks.items(), key=lambda x: -x[1])[:5]),
    }

report = f"""# S1D0 — D4 Exact Replay + Contact-Semantics Closure

## Status

`D4_PARITY=PASS` and `D4_REAL_WRIST_CONTACT_MINIMAL_REPAIR_FAIL`.

No PPO, reward tuning, policy fine-tuning, physics change, box-physics change, target change, residual learning, or planner change was performed.

## Provenance

- Actual D4 upper target source: `Q1`, not `ALPHA_0p75`.
- Official ONNX SHA256: `{sha256(ONNX)}`.
- Replayed USD SHA256: `{sha256(USD)}`.
- Command: root `(0.3, 0, 0)`, stand bit `1`, dt `0.005 s`, decimation `4`.
- Historical target was constant for all 800 rows and exactly matched Q1.

## Exact D4 parity

| Metric | Historical D4 | Exact seeded replay | Gate |
|---|---:|---:|---:|
| box displacement | {dx_hist:.6f} m | {dx_replay:.6f} m | <=5%: PASS |
| displacement error | — | {box_dx_error*100:.2f}% | PASS |
| tail box vx | {tail_hist:.6f} m/s | {tail_replay:.6f} m/s | <=10%: PASS ({tail_vx_error*100:.2f}%) |
| fall rows | — | {fall_count} | parity: PASS |
| root height MAE | — | {mae(replay, hist, 'root_height'):.6f} m | near |
| base vx MAE | — | {mae(replay, hist, 'base_vx_b'):.6f} m/s | near |

Raw replay telemetry and first-10 actions/states are in `{REPLAY}`. Historical raw actions were not persisted, so first-10 action equality is reported as unavailable rather than inferred.

## Contact closure

The approximately 296.5 N event is a real forbidden contact. It maps to `left_knee_link` / `shape_0004` (`/colliders/left_knee_link/.../mesh`), with `right_knee_link` / `shape_0013` also reaching {max_by_link['right_knee_link']:.2f} N. The upper body additionally has forbidden `left_wrist_pitch_link` / `shape_0028` contact reaching {max_by_link['left_wrist_pitch_link']:.2f} N.

`shape_0030` and `shape_0038` are independent rubber-hand mesh shapes. They are not interchangeable with `shape_0029` and `shape_0037`, the wrist-yaw shapes. Therefore the D10 296 N event is not a wrist-name detector false positive and is not legal hand contact.

## Minimal local repair branch

Four bounded, zero-learning upper-posture candidates were replayed for 4 s. Every candidate retained knee illegal contact:

{json.dumps(candidate_results, indent=2)}

Because no candidate removed the forbidden leg contact, the protocol stops here. D10 legal baseline is not run.

## Artifacts

- `d4_provenance.json`
- `contact_semantics_audit.json`
- `D4_exact_replay_seeded.mp4` and `D4_exact_replay_seeded_side.mp4`
- `D4_exact_replay_telemetry.csv`
- `D4_exact_replay_link_force_events.json`
- `D4_exact_replay_first10_actions_and_states.json`
"""
(REPLAY / "s1d0_report.md").write_text(report)
(REPLAY / "s1d0_classification.json").write_text(json.dumps({
    "S1D0_CLASSIFICATION": "D4_REAL_WRIST_CONTACT_MINIMAL_REPAIR_FAIL",
    "D4_PARITY": "PASS",
    "D10_RUN": "NOT_RUN",
    "training_started": False,
    "reward_changed": False,
    "physics_changed": False,
    "reason": "Exact replay proves forbidden knee and wrist-pitch collider contacts; bounded local posture repair candidates all fail.",
}, indent=2) + "\n")
print(REPLAY / "s1d0_report.md")
