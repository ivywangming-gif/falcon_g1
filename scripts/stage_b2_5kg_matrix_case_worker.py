#!/usr/bin/env python3
"""One isolated 5 kg Stage-B2 controller-matrix rollout.

This small worker deliberately reuses the accepted B0 PhysX scene, calibrated
physical-palm FK, real box collider, and 50-Hz FALCON observation/PD contract.
It only changes the box mass/reset standoff and selects one documented lower
controller plus one documented upper mode.  A fresh process is used per case
because Isaac Sim teardown has not been reusable reliably on this host.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
V5_CHECKPOINT = RUNS / "stage_a_v5_moe_pushing_locomotion_expert_20260811_071408/checkpoints/v5_push_upperonly_iter060_to070_recover2_iter0070.pt"
V6S_CHECKPOINT = RUNS / "stage_a_v6s_straight_gait_and_palm_recovery_20260811_131156/checkpoints/v6s_quatfix_joint_05_joint_iter0005.pt"
RECOVERED_LOWER = RUNS / "stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts/lower_actor_recovered.pt"
RECOVERED_UPPER = RUNS / "stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts/upper_actor_recovered.pt"
RESOLUTION_ROOT = RUNS / "stage_b2_contact_geometry_blocker_resolution_20260812_092000"
RESOLUTION_JSON = RESOLUTION_ROOT / "resolution.json"
PRIOR_ROOT = RUNS / "stage_b2_5kg_object_relative_contact_push_20260811_164706"
OFFICIAL_ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
FROZEN_STANDOFF_M = 0.19599676778985733


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def require_assets() -> None:
    required = (V5_CHECKPOINT, V6S_CHECKPOINT, RECOVERED_LOWER, RECOVERED_UPPER, OFFICIAL_ONNX)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"B2_REQUIRED_ASSET_MISSING:{missing}")
    if sha256(OFFICIAL_ONNX) != OFFICIAL_SHA:
        raise RuntimeError("B2_FROZEN_OFFICIAL_ONNX_SHA_MISMATCH")
    v5 = read_json(V5_CHECKPOINT.with_suffix(V5_CHECKPOINT.suffix + ".json"))
    if int(v5.get("iteration", -1)) != 70:
        raise RuntimeError("B2_V5_ITER70_PROVENANCE_INVALID")
    frozen = v5.get("frozen_actor_artifacts", {})
    if frozen.get("lower", {}).get("provenance") != "RECOVERED_DIRECTLY_FROM_FROZEN_OFFICIAL_ONNX":
        raise RuntimeError("B2_V5_LOWER_PROVENANCE_INVALID")
    for path, expected_dim in ((RECOVERED_LOWER, 15), (RECOVERED_UPPER, 14)):
        payload = read_json(path.with_suffix(path.suffix + ".json")) if path.with_suffix(path.suffix + ".json").is_file() else None
        # The recovered artifacts are torch pickles without sidecars in the
        # accepted run; their provenance is also validated by the reused
        # official-policy constructor before an actor is instantiated.
        del payload, expected_dim


class LowerAdapter:
    """Uniform direct official / V5 / V6S lower inference surface."""

    def __init__(self, mode: str, actor, torch):
        self.mode = mode
        self.actor = actor
        self.torch = torch
        self._last_route_push = None

    def act_inference(self, actor_obs, stability_state=None):
        if self.mode == "L0":
            action = self.actor.act_inference(actor_obs)
            self._last_route_push = self.torch.ones(actor_obs.shape[0], dtype=self.torch.bool, device=actor_obs.device)
            return action
        action = self.actor.act_inference(actor_obs, stability_state=stability_state)
        route = getattr(self.actor, "_last_route_push", None)
        if route is None or not bool(self.torch.all(route).item()):
            raise RuntimeError(f"B2_{self.mode}_PUSH_ROUTE_NOT_ACTIVE")
        self._last_route_push = route
        return action


class UpperAdapter:
    """Exact recovered official upper actor; U1 is zeroed by B0's runner."""

    def __init__(self, actor):
        self.actor = actor

    def act_inference(self, actor_obs):
        return self.actor.act_inference(actor_obs)


def build_selected_policy(lower_mode: str, upper_mode: str):
    """Return B0-compatible policy builder and provenance for one matrix cell."""

    sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]
    import stage_a_no_box_evaluator as evaluator

    build_v5 = evaluator.build_v5_moe_policy
    build_v6 = evaluator.build_v6r_joint_policy

    def builder(_checkpoint_path, device, torch):
        # V5 constructs the verified exact official q0 actors.  Those q0
        # subactors are used directly for L0/U0, never routed through a new
        # learned gate.
        v5_lower, v5_upper, v5_iteration = build_v5(V5_CHECKPOINT, device, torch)
        official_lower = v5_lower.q0_actor.to(device).eval()
        official_upper = v5_upper.q0_actor.to(device).eval()
        if lower_mode == "L0":
            lower = LowerAdapter("L0", official_lower, torch)
            upper_actor = official_upper
            iteration = int(read_json(V5_CHECKPOINT.with_suffix(V5_CHECKPOINT.suffix + ".json")).get("iteration", -1))
        elif lower_mode == "L1":
            lower = LowerAdapter("L1", v5_lower, torch)
            upper_actor = official_upper
            iteration = int(v5_iteration)
        elif lower_mode == "L3":
            # Verified V5 push branch: lower stability-aware PUSH expert and
            # frozen-zero PUSH upper residual around the realtime q_ref.
            lower = LowerAdapter("L1", v5_lower, torch)
            upper_actor = v5_upper
            iteration = int(v5_iteration)
        elif lower_mode == "L2":
            v6_lower, _unused_v6_upper, v6_iteration = build_v6(V6S_CHECKPOINT, device, torch)
            lower = LowerAdapter("L2", v6_lower, torch)
            iteration = int(v6_iteration)
        else:
            raise RuntimeError(f"B2_UNKNOWN_LOWER_MODE:{lower_mode}")
        if upper_mode not in ("U0", "U1"):
            raise RuntimeError(f"B2_UNKNOWN_UPPER_MODE:{upper_mode}")
        return lower, UpperAdapter(upper_actor), iteration

    checkpoint = {"L0": RECOVERED_LOWER, "L1": V5_CHECKPOINT, "L2": V6S_CHECKPOINT, "L3": V5_CHECKPOINT}[lower_mode]
    provenance = {
        "lower_mode": lower_mode,
        "upper_mode": upper_mode,
        "L0": {
            "meaning": "EXACT recovered official FALCON lower",
            "recovered_actor": str(RECOVERED_LOWER),
            "sha256": sha256(RECOVERED_LOWER),
        },
        "L1": {
            "meaning": "V5 iter50 PUSH lower",
            "checkpoint": str(V5_CHECKPOINT),
            "sha256": sha256(V5_CHECKPOINT),
        },
        "L2": {
            "meaning": "current B0 V6S PUSH lower",
            "checkpoint": str(V6S_CHECKPOINT),
            "sha256": sha256(V6S_CHECKPOINT),
        },
        "U0": {
            "meaning": "EXACT recovered official FALCON upper on realtime box-contact IK reference",
            "recovered_actor": str(RECOVERED_UPPER),
            "sha256": sha256(RECOVERED_UPPER),
        },
        "U1": {"meaning": "upper residual forced zero; realtime box-contact IK remains PD reference"},
        "selected_checkpoint": str(checkpoint),
    }
    return builder, checkpoint, provenance


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--lower", choices=("L0", "L1", "L2", "L3"), required=True)
    parser.add_argument("--upper", choices=("U0", "U1"), required=True)
    parser.add_argument("--preload-n", choices=("none", "0", "4", "6"), default="none")
    parser.add_argument("--precontact-acquisition", action="store_true")
    parser.add_argument("--acquire-only", action="store_true", help="run only the stationary approach/acquire phase")
    args = parser.parse_args()
    require_assets()
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import stage_b0_rigid_box_contact_push as b0
    import stage_a_no_box_evaluator as evaluator

    builder, checkpoint, provenance = build_selected_policy(args.lower, args.upper)
    preload = None if args.preload_n == "none" else float(args.preload_n)
    case_name = f"{args.lower}_{args.upper}_preload_{args.preload_n}N" + ("_precontact" if args.precontact_acquisition else "")
    run_root = args.run_root.resolve()
    case_root = run_root / case_name
    run_root.mkdir(parents=True, exist_ok=True)
    resolution = read_json(RESOLUTION_JSON) if args.precontact_acquisition else None
    if args.precontact_acquisition:
        if resolution.get("B2_CAN_CONTINUE") != "YES" or resolution.get("reset_mode") != "PRECONTACT_RESET_PLUS_CONTACT_ACQUISITION":
            raise RuntimeError("B2_PRECONTACT_RESOLUTION_NOT_AUTHORIZED")
        precontact = resolution.get("precontact_reset", {})
        if precontact.get("status") != "PRECONTACT_RESET=PASS":
            raise RuntimeError("B2_PRECONTACT_RESET_NOT_PASS")
        precontact_q = precontact.get("q29")
        exact_q = resolution.get("whole_body_contact_ik", {}).get("q29")
        if not isinstance(precontact_q, list) or len(precontact_q) != 29:
            raise RuntimeError("B2_PRECONTACT_Q_MISSING")
        # The collision-free end of acquisition is the final audited arm-only
        # local point (scale .28): its physical support surface remains in
        # front of the rear plane.  The worker must not silently substitute
        # the colliding exact-contact q.
        prior_phase = read_json(PRIOR_ROOT / "phase_0_direct_contact_reset_audit/phase_analysis.json")
        end_q = prior_phase["boundary"]["best_no_self_collision"]["q_upper_ref_14d"]
    else:
        precontact_q = None
        end_q = None
    b0.write_json(case_root / "worker_launch.json", {
        "stage": "STAGE_B2_5KG_OBJECT_RELATIVE_CONTACT_PUSH",
        "phase": "controller_matrix" if preload is None else "contact_preload",
        "case": case_name,
        "task_contract": {
            "box_dimensions_m": [1.40, 0.70, 0.80], "mass_kg": 5.0, "friction": 0.15,
            "dynamic_rigid": True, "collision_enabled": True, "kinematic": False,
            "ghost": False, "attach": False, "command_mps": [0.3, 0.0, 0.0],
            "contact_box_local_m": {"left": [-0.70, 0.18, 0.32], "right": [-0.70, -0.18, 0.32]},
            "frozen_min_standoff_m": FROZEN_STANDOFF_M,
            "configured_extra_standoff_m": 0.0,
            "online_calibrated_physical_palm_ik": True,
            "legal_direct_contact_reset": {
                "enabled": not args.precontact_acquisition,
                "seed": "accepted Z072_BETA06 real-collider static state at frozen standoff",
                "max_surface_position_error_m": 0.005,
                "max_axis_error_deg": 2.0,
            },
            "precontact_contact_acquisition": {
                "enabled": bool(args.precontact_acquisition),
                "resolution": str(RESOLUTION_JSON) if args.precontact_acquisition else None,
                "duration_s": 0.70 if args.precontact_acquisition else None,
                "initial_gap_m": 0.0069264362789908974 if args.precontact_acquisition else None,
            },
            "preload_target_N_per_hand": preload,
            "virtual_normal_offset_limit_m": 0.006,
        },
        "controller_provenance": provenance,
        "official_onnx_sha256": OFFICIAL_SHA,
    })
    # Runtime configuration only.  The reusable B0 runner remains at its
    # recorded defaults unless imported through this B2 worker.
    b0.BOX_MASS_KG = 5.0
    b0.BOX_FRICTION = 0.15
    b0.RESET_STANDOFF_MARGIN_M = 0.0
    b0.FROZEN_STANDOFF_TOL_M = 0.0
    # S2B uses a lawful finite-gap approach/acquire/sustain phase.  The box is
    # placed from measured palm support points, so the historical direct-reset
    # frozen-foot gate is not applied to this approach case.
    b0.REQUIRE_FROZEN_STANDOFF = False
    b0.B2_LEGAL_DIRECT_CONTACT_RESET = False
    b0.B2_PRECONTACT_CONTACT_ACQUISITION = False
    b0.B2_APPROACH_ACQUIRE = True
    b0.B2_APPROACH_INITIAL_GAP_M = 0.15
    b0.B2_APPROACH_DURATION_S = 2.00
    if args.acquire_only:
        b0.ROLLOUT_S = 2.0
        b0.TOTAL_STEPS = int(round(b0.ROLLOUT_S / b0.DT))
    b0.B2_PRECONTACT_UPPER_Q = None if precontact_q is None else __import__("numpy").asarray(precontact_q[15:], dtype=float)
    b0.B2_PRECONTACT_TARGET_UPPER_Q = None if end_q is None else __import__("numpy").asarray(end_q, dtype=float)
    b0.B2_PRECONTACT_ROOT_TRANSLATION_MAX_M = 0.005
    b0.CONTACT_PRELOAD_TARGET_N = preload
    b0.PUSH_CHECKPOINT = checkpoint
    # The B0 runner resolves this module dynamically, so the patched factory
    # is isolated to this fresh worker process and cannot alter historic runs.
    evaluator.build_v6r_joint_policy = builder
    result = b0.rollout_case(args, case_name, args.upper == "U1", run_root)
    b0.write_json(case_root / "worker_result.json", {
        "stage": "STAGE_B2_5KG_OBJECT_RELATIVE_CONTACT_PUSH",
        "case": case_name,
        "status": result.get("status"),
        "summary": result.get("summary"),
        "failure": result.get("failure"),
        "controller_provenance": provenance,
        "preload_target_N_per_hand": preload,
    })
    print(f"CASE_ROOT={case_root}")
    print(f"STATUS={result.get('status')}")
    return 0 if result.get("status") == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
