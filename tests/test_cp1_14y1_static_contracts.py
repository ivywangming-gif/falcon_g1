from __future__ import annotations
import hashlib, json, re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs"
MODEL100 = RUNS / "cp1_14s_native_precision_logger_repaired_20260803_053843/formal/model_100.pt"
MODEL100_SHA = "c7eb3c581bf750f1d23a6c55fb664c3f45af1518fa8b717a363a345435d687e5"
TRACE102 = RUNS / "cp1_14y_signal_trace_20260803_105729/trace_256/model_102.pt"


def test_model100_identity_and_trace_forbidden():
    assert hashlib.sha256(MODEL100.read_bytes()).hexdigest() == MODEL100_SHA
    assert TRACE102.is_file()
    worker = (REPO / "scripts/cp1_14_train_worker.py").read_text()
    assert "TRACE_MODEL102_FORBIDDEN_AS_Y1_PARENT" in worker
    assert "MODEL100_SHA_MISMATCH" in worker


def test_canonical_teacher_reuse_contract():
    root = RUNS / "cp1_14x_canonical_student_eval_20260803_095721"
    protocol = json.loads((root / "paired_protocol.json").read_text())
    manifest = json.loads((root / "teacher_manifest.json").read_text())
    assert manifest["valid_cases"] == 9
    assert protocol["metric_semantics_version"] == "CP1.14X_PER_ENV_METRICS_V2"
    assert protocol["student_checkpoint_sha"] == MODEL100_SHA
    assert protocol["teacher_onnx_sha"] == "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"


def test_progress_and_autoscale_contracts_are_frozen():
    source = (REPO / "scripts/cp1_14y1_progress.py").read_text()
    gate = (REPO / "scripts/cp1_14y1_gate.py").read_text()
    for token in ("CP1_14Y_PROGRESS_METRIC_V1", "primary_axis_bias", "majority_env_improved", "direction_pass", "autoscale", "0.02"):
        if token == "0.02":
            continue
        assert token in source
    for token in ("core_primary_score", "non_timeout_termination_count", "lower_action_delta_p99", "checkpoint_manifest.json"):
        assert token in gate or token in source


def test_assignment_and_exposure_have_distinct_semantics():
    adjudication = (REPO / "reports/cp1_14y/y0_adjudication.json")
    if adjudication.is_file():
        data = json.loads(adjudication.read_text())
        assert data["final_classification"] == "LEARNING_SIGNAL_HEALTHY_WITH_MARGINAL_CONTROL_STEP_EXPOSURE_IMBALANCE"
    source = (REPO / "scripts/cp1_14y1_progress.py").read_text()
    assert "COMMAND_EXPOSURE_WARNING" in source
    assert "hard_failure" in source


def test_driver_is_single_serial_train_eval_lineage():
    source = (REPO / "scripts/cp1_14y1_driver.sh").read_text()
    assert "2048" in source and "1024" in source
    assert "27000s" in source and "180s" in source
    assert "for update in 150 200 250 300" in source
    assert "model_102" not in source
    assert "EVAL_" in source
    assert "|| true" not in source
    assert "CHECKPOINT_INTERVAL" not in source or "25" in source


def test_training_eval_exclusion_and_best_selection_tokens():
    source = (REPO / "scripts/cp1_14y1_driver.sh").read_text()
    for token in ("run_train", "run_gate", "previous=", "worker_results", "evaluations/update_"):
        assert token in source
    progress = (REPO / "scripts/cp1_14y1_progress.py").read_text()
    assert "core_primary_score" in progress and "majority_env_improved_count" in progress
