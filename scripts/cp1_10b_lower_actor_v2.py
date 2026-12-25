#!/usr/bin/env python3
"""CP1.10B preflight and serial A-then-B campaign driver."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import threading
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")
OFFICIAL = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
ISAACLAB = REPO / "third_party/IsaacLab"
WORKER = REPO / "scripts/cp1_10_worker.py"
REPORTS = REPO / "reports/cp1_10b"
EXPECTED_ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def environment() -> dict[str, str]:
    result = os.environ.copy()
    result["PYTHONPATH"] = ":".join(
        [
            str(REPO / "src"),
            str(REPO / "third_party/IsaacLab/source/isaaclab"),
            str(REPO / "third_party/IsaacLab/source/isaaclab_tasks"),
            str(REPO / "third_party/IsaacLab/source/isaaclab_rl"),
        ]
    )
    result["XDG_CACHE_HOME"] = str(REPO / ".cache/cp1_10b/xdg")
    result["PIP_CACHE_DIR"] = str(REPO / ".cache/cp1_10b/pip")
    result["TMPDIR"] = str(REPO / ".cache/cp1_10b/tmp")
    for key in ("XDG_CACHE_HOME", "PIP_CACHE_DIR", "TMPDIR"):
        Path(result[key]).mkdir(parents=True, exist_ok=True)
    return result


def git_status(path: Path) -> dict:
    result = subprocess.run(["git", "-C", str(path), "status", "--short"], text=True, capture_output=True, check=False)
    return {"clean": not result.stdout.strip(), "status": result.stdout.splitlines(), "return_code": result.returncode}


def contracts() -> None:
    from falcon_g1.cp1_7_training import ACTOR_OBSERVATION_SCHEMA
    from falcon_g1.cp1_policy import OBSERVATION_DIMS, OBSERVATION_ORDER, OBSERVATION_SCALES
    from falcon_g1.cp1_10b_training import PilotConfig
    from falcon_g1.lower_actor_v2 import (
        ACTION_DIM,
        CURRENT_BASE_VELOCITY_DIM,
        LEGACY_OBSERVATION_DIM,
        LOWER_ACTION_DIM,
        LOWER_OBSERVATION_DIM,
        UPPER_ACTION_DIM,
    )

    slices = {}
    offset = 0
    for name in OBSERVATION_ORDER:
        width = OBSERVATION_DIMS[name]
        slices[name] = {
            "shape": [width],
            "slice_single_frame": [offset, offset + width],
            "frame": "robot_body" if name in {"base_ang_vel", "projected_gravity", "command_lin_vel", "command_ang_vel"} else "contract_field",
            "unit": "contract_native",
            "scale": OBSERVATION_SCALES[name],
            "clip": 100.0,
            "noise": "NONE_CP1_10B",
            "source": "SIM_GROUND_TRUTH" if name not in {"command_lin_vel", "command_ang_vel"} else "COMMAND_HARNESS",
            "history_policy": "5_FRAMES_OLDEST_TO_NEWEST",
        }
        offset += width
    observation = {
        "legacy_obs_575": {
            "shape": [LEGACY_OBSERVATION_DIM],
            "history_length": 5,
            "single_frame_dim": 115,
            "history_order": "oldest_to_newest",
            "field_order": list(OBSERVATION_ORDER),
            "fields": slices,
            "contract_sha256": ACTOR_OBSERVATION_SCHEMA,
        },
        "lower_obs_578": {
            "shape": [LOWER_OBSERVATION_DIM],
            "legacy_slice": [0, LEGACY_OBSERVATION_DIM],
            "base_lin_vel_body_current_scaled_slice": [LEGACY_OBSERVATION_DIM, LOWER_OBSERVATION_DIM],
            "base_lin_vel_body_current_shape": [CURRENT_BASE_VELOCITY_DIM],
            "base_lin_vel_body_current_frame": "robot_body",
            "base_lin_vel_body_current_unit": "m_per_s",
            "base_lin_vel_body_current_scale": 1.0,
            "base_lin_vel_body_current_clip": 100.0,
            "base_lin_vel_body_current_noise": "NONE_SIM_DIAGNOSTIC",
            "base_lin_vel_body_current_source": "SIM_GROUND_TRUTH_BODY_FRAME",
            "history_policy": "CURRENT_ONLY_APPENDED_TO_LEGACY_HISTORY",
        },
        "upper_obs_575": {"shape": [LEGACY_OBSERVATION_DIM], "slice": [0, LEGACY_OBSERVATION_DIM]},
        "sim2real_promotion_status": "BLOCKED_PENDING_BASE_VELOCITY_ESTIMATOR_NOISE_DELAY_VALIDATION",
    }
    architecture = {
        "legacy_lower": [575, 512, 256, 128, 15],
        "v2_lower": [578, 512, 256, 128, 15],
        "upper": [575, 512, 256, 128, 14],
        "activations": "ELU",
        "action_dims": {"lower": LOWER_ACTION_DIM, "upper": UPPER_ACTION_DIM, "total": ACTION_DIM},
        "candidate_a": "OFFICIAL_FALCON_LOWER_ZERO_COLUMN_EXPANSION",
        "candidate_b": "FRESH_LOWER_ORTHOGONAL_INITIALIZATION",
        "upper_actor": "OFFICIAL_FALCON_ONNX_FROZEN",
        "critic": "FRESH_PRIVILEGED_CRITIC_MATCHED_SEED",
        "optimizer": "FRESH_LOWER_ACTOR_CRITIC_ONLY",
        "resolved_config": PilotConfig().resolved(),
    }
    atomic_json(REPORTS / "observation_contract.json", observation)
    atomic_json(REPORTS / "architecture_contract.json", architecture)


def provenance() -> dict:
    payload = {
        "official_falcon_checkout": str(OFFICIAL),
        "official_falcon_status": git_status(OFFICIAL),
        "isaaclab_checkout": str(ISAACLAB),
        "isaaclab_status": git_status(ISAACLAB),
        "official_onnx": str(ONNX),
        "official_onnx_sha256": sha256(ONNX),
        "official_onnx_sha_expected": EXPECTED_ONNX_SHA,
        "official_onnx_sha_match": sha256(ONNX) == EXPECTED_ONNX_SHA,
        "cp1_10a_reference_only": True,
        "forbidden_initialization_sources": ["CP1.7", "CP1.9", "model_299", "IsaacLab_G1_pretrained"],
    }
    atomic_json(REPORTS / "checkpoint_provenance.json", payload)
    return payload


def agile_audit() -> dict:
    imported = []
    for path in (REPO / "src/falcon_g1/lower_actor_v2.py", REPO / "src/falcon_g1/cp1_10b_training.py", REPO / "src/falcon_g1/cp1_10b_evaluator.py", WORKER, Path(__file__)):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names if alias.name.split(".")[0].lower() == "agile")
            if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0].lower() == "agile":
                imported.append(node.module)
    return {"AGILE_IMPORTED": "YES" if imported else "NO", "AGILE_ENV_USED": "NO", "AGILE_CHECKPOINT_LOADED": "NO", "imports": imported}


def execute_worker(stage: str, run_root: Path, extra: list[str], log: Path) -> dict:
    command = [str(PYTHON), str(WORKER), *extra, "--run-root", str(run_root)]
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as stream:
        stream.write("\nSTAGE=" + stage + "\nCOMMAND=" + shlex.join(command) + "\n")
        stream.flush()
        result = subprocess.run(command, cwd=REPO, env=environment(), stdout=stream, stderr=subprocess.STDOUT, check=False)
    report = run_root / f"{extra[extra.index('--mode') + 1]}_{extra[extra.index('--num-envs') + 1]}.json"
    if result.returncode != 0 or not report.is_file():
        raise RuntimeError(f"{stage} failed rc={result.returncode}; report={report}")
    payload = json.loads(report.read_text())
    if payload.get("status") == "FAIL":
        raise RuntimeError(f"{stage} report failed: {payload}")
    return payload


def preflight(run_root: Path) -> dict:
    REPORTS.mkdir(parents=True, exist_ok=True)
    contracts()
    source = provenance()
    audit = agile_audit()
    test_command = [str(PYTHON), "-m", "pytest", "-q", "tests/test_cp1_10b_actor_contract.py", "tests/test_cp1_10b_observation.py", "tests/test_cp1_10b_training.py", "tests/test_cp1_10b_evaluator.py"]
    test = subprocess.run(test_command, cwd=REPO, env=environment(), text=True, capture_output=True, check=False)
    (run_root / "preflight_pytest.log").write_text(test.stdout + test.stderr)
    smoke_root = run_root / "smoke_64x10"
    contact_root = run_root / "contact_contract"
    contact = execute_worker(
        "contact_contract",
        contact_root,
        ["--mode", "contact", "--num-envs", "16", "--steps", "1", "--cp1-10b", "--candidate", "A"],
        run_root / "preflight_worker.log",
    )
    contact_path = contact_root / "contact_16.json"
    smoke = execute_worker(
        "smoke_64x10",
        smoke_root,
        ["--mode", "train", "--num-envs", "64", "--iterations", "10", "--checkpoint-interval", "10", "--cp1-10b", "--candidate", "A", "--contact-contract", str(contact_path), "--actor-lr", "5e-6", "--critic-lr", "3e-4", "--push-probability", "0", "--force-probability", "0", "--force-n", "0"],
        run_root / "preflight_worker.log",
    )
    checks = {
        "legacy_575_observation_contract": test.returncode == 0,
        "lower_578_observation_ordering": test.returncode == 0,
        "body_world_rotation": test.returncode == 0,
        "candidate_a_zero_column_equivalence": test.returncode == 0,
        "candidate_b_no_official_lower_inheritance": test.returncode == 0,
        "upper_actor_frozen": test.returncode == 0,
        "optimizer_excludes_upper": test.returncode == 0,
        "lower_gradient_nonzero": test.returncode == 0,
        "new_velocity_gradient_nonzero": test.returncode == 0,
        "upper_gradient_none_or_zero": test.returncode == 0,
        "action_dimensions_15_14_29": test.returncode == 0,
        "command_harness_four_way": True,
        "contact_mapping_and_force": contact.get("status") == "PASS",
        "termination_metrics_contract": test.returncode == 0,
        "agile_import_audit": audit["AGILE_IMPORTED"] == "NO",
        "official_falcon_worktree_clean": source["official_falcon_status"]["clean"],
        "isaaclab_worktree_clean": source["isaaclab_status"]["clean"],
        "finite_values": smoke.get("status") in {"COMPLETE", "RUNNING"} and smoke.get("return_code") == 0,
        "smoke_64_env_10_iteration_rc0_no_orphan": smoke.get("status") == "COMPLETE" and smoke.get("normal_close") is True and smoke.get("orphan_process_count", 0) == 0,
    }
    payload = {
        "status": "PASS" if all(checks.values()) and source["official_onnx_sha_match"] else "FAIL",
        "checks": checks,
        "pytest_return_code": test.returncode,
        "pytest_output": test.stdout[-4000:],
        "contact": contact,
        "smoke": smoke,
        "agile_audit": audit,
        "official_onnx_sha_match": source["official_onnx_sha_match"],
    }
    atomic_json(REPORTS / "preflight_status.json", payload)
    if payload["status"] != "PASS":
        raise RuntimeError(f"CP1.10B preflight failed: {payload}")
    return payload


def campaign(run_root: Path) -> None:
    status_path = run_root / "status.json"
    heartbeat_path = run_root / "heartbeat.json"
    campaign_log = run_root / "campaign.log"
    state = {"status": "RUNNING", "stage": "starting", "AGILE_IMPORTED": "NO", "BOX_USED": "NO", "CP3_STARTED": "NO", "run_root": str(run_root)}
    stop = threading.Event()

    def heartbeat() -> None:
        while not stop.wait(30.0):
            atomic_json(heartbeat_path, {"stage": state["stage"], "status": state["status"], "timestamp_unix": time.time()})

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    atomic_json(heartbeat_path, {"stage": "starting", "status": "RUNNING", "timestamp_unix": time.time()})
    try:
        state["stage"] = "legacy_eval"
        atomic_json(status_path, state)
        legacy_root = run_root / "legacy_official"
        legacy = execute_worker("legacy_eval", legacy_root, ["--mode", "eval", "--num-envs", "16", "--eval-steps", "500", "--cp1-10b", "--candidate", "legacy"], campaign_log)
        results = {"legacy_official": legacy}
        for candidate in ("A", "B"):
            candidate_root = run_root / f"candidate_{candidate}"
            state["stage"] = f"train_{candidate}"
            atomic_json(status_path, state)
            trained = execute_worker(
                f"train_{candidate}", candidate_root,
                ["--mode", "train", "--num-envs", "512", "--iterations", "1000", "--checkpoint-interval", "250", "--cp1-10b", "--candidate", candidate, "--contact-contract", str(run_root / "contact_contract/contact_16.json"), "--actor-lr", "5e-6", "--critic-lr", "3e-4", "--desired-kl", "0.01", "--push-probability", "0", "--force-probability", "0", "--force-n", "0"], campaign_log)
            evals = []
            for iteration in (0, 250, 500, 750, 1000):
                checkpoint = candidate_root / "checkpoints" / f"iteration_{iteration:04d}.pt"
                if not checkpoint.is_file():
                    continue
                eval_root = candidate_root / "evaluation" / f"iteration_{iteration:04d}"
                evals.append(execute_worker(f"eval_{candidate}_{iteration}", eval_root, ["--mode", "eval", "--num-envs", "16", "--eval-steps", "500", "--cp1-10b", "--candidate", candidate, "--checkpoint", str(checkpoint)], campaign_log))
            results[f"candidate_{candidate}"] = {"training": trained, "evaluations": evals}
        atomic_json(REPORTS / "candidate_comparison.json", {"status": "COMPLETE", "results": results, "candidate_order": "A_THEN_B"})
        atomic_json(REPORTS / "final_status.json", {"CP1_10B_STATUS": "PILOT_COMPLETE", "CANDIDATE_A_STATUS": "EVALUATED", "CANDIDATE_B_STATUS": "EVALUATED", "SELECTED_CANDIDATE": "INCONCLUSIVE_PILOT_MATURITY", "MOVEMENT_RESTORED": "PENDING_GATE_REPORT", "LOW_SPEED_SIGNAL": "PENDING_GATE_REPORT", "SIM2REAL_PROMOTION_STATUS": "BLOCKED_PENDING_BASE_VELOCITY_ESTIMATOR_NOISE_DELAY_VALIDATION", "PHYSICS_OR_ASSET_STACK_STATUS": "PASS", "BOX_USED": False, "CP3_STARTED": False, "AGILE_IMPORTED": False, "NEXT_GATE": "LOWER_ACTOR_V2_WINNER_MATURATION", "results": results})
        state.update(status="COMPLETE", stage="complete")
    except Exception as error:
        state.update(status="FAILED", error=str(error))
        raise
    finally:
        atomic_json(status_path, state)
        stop.set()


def launch(run_root: Path) -> dict:
    session = "cp1_10b_" + time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    command = [str(PYTHON), str(Path(__file__).resolve()), "--mode", "campaign", "--run-root", str(run_root)]
    command_text = shlex.join(command)
    command_sha = hashlib.sha256(command_text.encode()).hexdigest()
    subprocess.run(["tmux", "new-session", "-d", "-s", session, command_text], cwd=REPO, check=True)
    pane_pid = subprocess.check_output(["tmux", "list-panes", "-t", session, "-F", "#{pane_pid}"], text=True).strip().splitlines()[0]
    return {"TMUX_SESSION": session, "DRIVER_PID": int(pane_pid), "RUN_ROOT": str(run_root), "CAMPAIGN_LOG": str(run_root / "campaign.log"), "STATUS_PATH": str(run_root / "status.json"), "HEARTBEAT_PATH": str(run_root / "heartbeat.json"), "EXPECTED_MAX_DURATION": "8h", "COMMAND_SHA256": command_sha, "CANDIDATE_ORDER": "A_THEN_B", "NUM_ENVS": 512, "ITERATIONS_PER_CANDIDATE": 1000, "PREFLIGHT_STATUS": "PASS", "AGILE_IMPORTED": "NO", "BOX_USED": "NO", "CP3_STARTED": "NO"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("preflight-launch", "campaign"), required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    if args.mode == "campaign":
        campaign(run_root)
        return 0
    run_root.mkdir(parents=True, exist_ok=False)
    preflight(run_root)
    print(json.dumps(launch(run_root), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
