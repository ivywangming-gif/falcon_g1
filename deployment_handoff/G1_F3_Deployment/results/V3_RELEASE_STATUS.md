# G1 F3 Deployment V3 Final Release

This release is offline-complete and hardware-unverified. The fixed task is
`Rear 4.2 m -> Q1 -> Right 0.7 m -> Q2 -> Rear 3.0 m`, goal `(7.2, 0.7, 0)`.

## Software release status

The final values are recorded in `results/V3_OFFLINE_RELEASE_STATUS.json` after
the clean extraction test and final ZIP hash are generated.

- Frozen C4/FALCON/q_upper/Normalizer/PD/planner assets are copied unchanged.
- `DEMO_TASK` and `STRICT` evaluation profiles remain separate.
- Official SDK2 DDS bridge was compiled against the exact commit in
  `manifests/unitree_sdk2_provenance.json`; this is a compile result, not a
  live robot result.
- Shadow tests use mock sensor-shaped data and are labeled
  `PASS_INTERFACE_ONLY`.
- Default motor output is disabled and no LowCmd was sent.

## Hardware boundary

`UWB_REAL_HARDWARE_TEST=NOT_RUN`, `G1_REAL_LOWSTATE_TEST=NOT_RUN`,
`REAL_WALK_TEST=NOT_RUN`, `REAL_PUSH_TEST=NOT_RUN`, and
`REAL_F3_TEST=NOT_RUN` are intentional because no UWB or G1 hardware was
available during this release.

