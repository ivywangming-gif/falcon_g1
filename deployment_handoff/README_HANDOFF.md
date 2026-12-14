# FALCON FIG3 Deployment Handoff

## Selected verified system

The latest confirmed full continuous FALCON FIG3 physics replay in this handoff is the 2026-11-07 Isaac replay `G1_ISAAC_F050_FIG3_REPRO_20261107T153752+0800`.
It completed Rear 4.2 m, Q1, Right 0.7 m, Q2, Rear 3.8 m, and Final Stop in 81.9 simulated seconds. The report records `FIG3_CONTINUOUS_SUCCESS=3/3`, no fall, and final box pose `(8.0666866, 0.6869592, -0.0190042 rad)`.

The selected lower controller is frozen FALCON (`g1_29dof.onnx`, SHA256 `8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0`) with C4-3100 object feedback (`C4_checkpoint_3100.pt`, SHA256 `1af2fec531d3d1898ff2594b972c57605a49d848126ab7694997b37c71122d71`). The C4 checkpoint carries its actor normalization state; use the accompanying 32D frame / 320D history and action contracts. The successful replay's Golden upper source is `evidence/G1_ISAAC_F050_FIG3_REPRO_20261107/GOLDEN_UPPER_REFERENCE_USED.json` (SHA256 `35a1078c9b72aed52dbe33764dd63f5834d62cfed369e1155271fee7fdae1453`). The deployment package's `G1_F3_Deployment/config/golden_q_upper.json` is the runtime container for the same 14 angles (SHA256 `453a336b23be659a721bdfbadb3565bed0a6a833be904f6fd08f9e38e9d6197c`). The successful replay used `RUBBER_HAND_PALM_FORWARD_DOWN_V2`.

## Historical source and package boundaries

`G1_F3_Deployment/` is the existing V3 offline/deployment preparation package, copied with its models, planner/runtime modules, SDK2 bridge sources, and safety defaults. It defaults to MOCK and does not publish LowCmd. Its demo contract is Rear 4.2 m -> Q1 -> Right 0.7 m -> Q2 -> Rear 3.0 m; this is a 3 m demo package, not the 3.8 m final segment in the successful 2026-11-07 run.

`historical_research_source/` contains the recorded C4/FALCON runner, its corresponding policy source/configs, and original model input manifest. Historical source commit recorded in the successful report: `7938e34bacd2648fec60b6e739b7cf25a4eaad51`. It is a research/Isaac runner, not a ready real-robot runtime. The deployment package and historical replay are supplied side by side; do not infer that the deployment package's 3 m demo or mock trace is the successful 3.8 m replay.

## Physics and map identity

The successful F050 replay used a 1.40 x 0.70 x 0.80 m, 5 kg box, nominal box-floor friction 0.5, zero CoM offset, and goal `(8.0, 0.7, 0.0)`. Its actual final pose is in the evidence report and differed slightly from the goal. This historical box is not the current deployment target of 1.120 x 0.545 x 0.970 m. The latter has not been validated by this success record. The V3 package also includes its own 3 m demo map/profile; preserve each configuration's stated scope.

## Evidence

The full machine-readable result, exact resolved physics, box tuple, action/observation contracts, transition timeline, trace, Golden source, matching MuJoCo reference XML, and two videos are under `evidence/G1_ISAAC_F050_FIG3_REPRO_20261107/`. `MULTIVIEW_OVERVIEW.mp4` and `FULL_WORLD_UNOCCLUDED.mp4` are rendered from the completed replay. The report records all three pushes, both reposition phases, final stop, and no fall. The MuJoCo XML is the physics source used to reconstruct and match the Isaac startup tuple; the recorded success itself is an Isaac physics replay.

## Windows deployment migration

Use the separately reviewed `FALCON-deploy` `final-deployment` branch as the SDK2/hardware shell for a new FALCON pushing deployment project. Reuse its C++ SDK2 communication, READY/startup handling, controller ownership, remote control, authorization gate, 50 Hz loop, stop/fault behavior, and logging. Preserve this handoff's C4 actor and observation history, FALCON policy contract, Golden upper reference, access-aware planner, reposition/Q1/Q2 logic, box feedback, and velocity mapping. Replace old hardware bindings only after review; site sensors and calibration remain pending. Do not enable real LowCmd as part of importing this handoff.

Suggested Windows clone:

```powershell
git clone --branch handoff/falcon-pushing-latest-20261214 https://github.com/ivywangming-gif/falcon_g1.git
```

The run report's `base_commit` is the source lineage identifier; the GitHub handoff commit additionally contains the existing research branch plus this self-contained transfer directory. See `MODEL_MANIFEST.json`, `EXECUTION_CONTRACT.json`, and `SHA256SUMS` for exact file identities.
