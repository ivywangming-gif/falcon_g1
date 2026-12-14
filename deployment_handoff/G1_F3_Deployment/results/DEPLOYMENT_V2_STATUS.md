# G1 F3 Deployment V2 Status

Prepared: 2026-11-10 (Asia/Hong_Kong)

## Fixed task contract

`Rear 4.2 m -> Q1 -> Right 0.7 m -> Q2 -> Rear 3.0 m`, goal
`(7.2, 0.7, 0)`, task position tolerance `0.15 m`.

## Offline evidence

- `OFFLINE_PACKAGE_PASS=YES`
- `UWB_HARDWARE_TEST=NOT_RUN`
- `G1_READONLY_TEST=NOT_RUN`
- `REAL_MOTOR_TEST=NOT_RUN`
- `LOWCMD_PUBLISHED=NO`
- Python compile-only check: PASS
- Mock UWB protocol check: PASS for NodeFrame1, AnchorFrame0, NodeFrame2
- Mock C4 observation replay: PASS, 320-D x 10 history, D-zero contact fields
- Frozen FALCON interface check: PASS, 575 -> 29
- P-control interface check: PASS
- SDK2 no-SDK bridge/IPC compile and smoke: PASS

The SDK2 compile check proves the local bridge and read-only IPC contract only;
it is not a DDS or robot test. No serial device, DDS participant, G1, or motor
interface was opened while preparing this archive.

## Frozen asset hashes

- C4 checkpoint: `1af2fec531d3d1898ff2594b972c57605a49d848126ab7694997b37c71122d71`
- FALCON ONNX: `8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0`
- q_upper source: `35a1078c9b72aed52dbe33764dd63f5834d62cfed369e1155271fee7fdae1453`
- q_upper runtime file: `453a336b23be659a721bdfbadb3565bed0a6a833be904f6fd08f9e38e9d6197c`

The runtime q_upper file is a wrapper/provenance representation; self-check
compares its 14 values with the source vector and does not replace either file.
