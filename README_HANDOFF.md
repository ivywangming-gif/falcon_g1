# ADAPT FIG3 research handoff, 2026-12-15

This branch contains a continuous research MuJoCo run. Use `reproduce.py` for simulation only. No robot or DDS connection is needed. This result does not establish hardware readiness, force safety, real-time performance or Windows execution.

## Reproduction

Use Python 3.11 in a clean environment and a short checkout path. The reference used Linux x86-64, Python 3.11.15, Torch 2.7.0+cu128 and CPU simulation. Use a new output directory on every run. On Windows use a short output path such as `C:\a1`. The first command checks all archived bytes without loading model files.

```sh
python reproduce.py
python -m pip install -r requirements.txt
python reproduce.py ../adapt-run-01
```

See `stdout.log` and `work/experiments/c4_cross_wbc/results/fig3_finish_v1/nominal/` in the output. Frozen Linux absolute paths in archived reports are provenance. The launcher materializes copies with local paths, including a short robot XML path, and updates the affected path-dependent hashes. The candidate manifest contains only plus1500 and runtime dependencies. A non-runtime correspondence entry was excluded from both identity lists. The relocated runner has a different source digest. `MODEL_MANIFEST.json` identifies original bytes. The launcher checks the archived files before relocation. Cross-platform floating-point variations can affect this physical trajectory.

## Selection

Both series use C4_ADAPT V3 U100 with ADAPT U8500 +1500 updates. The original 03 runner is `run_selected.py`. Its nominal and three disturbed runs finished in 112.4, 116.5, 110.4 and 110.7 s. The later `run_q2_simplified.py` finished in 68.3, 68.5, 69.3 and 69.1 s respectively. Nominal seed 7401 also passed the original path criteria. Seeds 4045, 4046 and 4047 missed the strict right-push criterion. Only nominal was rerun for this handoff. See `evidence/history` for individual reports.

The C4 actor NPZ holds the exported weights and normalization arrays. The original C4 checkpoint supplies the runtime observation and history contract. The candidate adapter binds the matched +1500 checkpoint, ONNX and deployment JSON before creating the native observer. The U8500 upper-hold reference is retained for provenance. `EXECUTION_CONTRACT.json` records the 29-joint order, Lower15, Golden14D, gains, limits, scales and observation history. The frozen tree includes the planner, optimized map and plan, 03 and simplified Q2 supervisors, command boundaries, local route and release logic, observer, meshes, initialization and XML.

## Nominal results

MuJoCo 3.3.6 ran 13,660 physics steps at 200 Hz with 3,415 lower inferences at 50 Hz. C4 runs at 10 Hz during pushes. The 2 kg box measures 1.120 x 0.545 x 0.970 m. All recorded floor contacts used `[0.5,0.5,0.0001,0.0001,0.0001]`. Static initialization was followed by a continuous simulation without mid-run restoration or box overrides.

| Segment | Progress m | Settled center error m | Strict path |
|---|---:|---:|---|
| Rear 4.2 | 4.22585 | 0.02634 | PASS |
| Right 0.7 | 0.71690 | 0.02702 | PASS |
| Rear 3.8 | 3.80185 | 0.02104 | PASS |

The FALCON whole-body simulation cross-check **fails** its reposition contact rule. Both route gates and reattachments succeeded, all three settled endpoints were within 0.18 m along, 0.15 m across and 15 degrees yaw, and final stop completed without falls or obstacle contacts. However Q1 ALIGN_ROUTE (16.0 to 21.7 s) included left hand contact at 18.975 to 19.110 s, 10 samples above 1 N, 50 ms total, peak 8.60 N. This violates the FALCON reposition rule even excluding withdrawal and intentional engagement. The failure concerns the phase, not the body part. `summarize.py` reads the archived physics log to generate `evidence/contact_events.json`.

The original ADAPT path check requires progress within 0.05 m of target or beyond, peak cross-track at most 0.08 m, peak yaw at most 8 degrees, final yaw at most 5 degrees and center error at most 0.05 m. No evaluator was changed.

The final pose was (8.001855 m, 0.720961 m, +1.6996 degrees). Peak box speed was 0.090247 m/s over the last second including deceleration and 0.000000480 m/s during the final half-second. No torque saturation was recorded. The native verdict remains `PASS_TASK_DIAGNOSTIC_UNQUALIFIED_SAFETY`. Contact and actuator safety limits are uncalibrated.

`evidence/nominal` includes the original report, events, frames, initialization, scene, 10 Hz commands and 200 Hz logs. Decompress `.gz` files with gzip. `evidence/reproduced_sha256.json` lists uncompressed identities. Telemetry, contact records and state frames match the historical nominal bytes. `evidence/videos` holds the three offline renders from these frames and the render manifest. The physics run itself disabled video. Rendering requires FFmpeg and ffprobe.
