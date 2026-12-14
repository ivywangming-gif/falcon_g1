# Nooploop LinkTrack UWB Protocol Audit

Status: software contract implemented; `UWB_HARDWARE_TEST=NOT_RUN`.

## Authoritative source

The parser contract is based on the public Nooploop parser at
`https://github.com/nooploop-dev/nlink_parser`, revision
`77a3238a5b73e7545a032570606492e2b7642b78`. The exact source file list and
field offsets are recorded in `manifests/nooploop_protocol_manifest.json`.

## Supported frames

`runtime/uwb_provider.py` accepts mixed frames from one serial receiver:

- `NODE_FRAME1` (`0x55 0x03`): variable length, 27-byte fixed part, 18-byte
  records, signed 24-bit position in millimeters, byte-sum checksum.
- `ANCHOR_FRAME0` (`0x55 0x00`): fixed 896 bytes, 30 possible 27-byte node
  records, signed 24-bit position in millimeters, `0xee` tail marker.
- `NODE_FRAME2` (`0x55 0x04`): the previously validated 119-byte single-node
  frame, including position, velocity, and quaternion.

The incremental parser validates framing, bounds, checksum/tail, and recovers
at the next frame after a malformed packet. It does not open a serial device.

## One-receiver aggregation

`LinkTrackTagAggregator` consumes a frame containing the configured robot tag
and two box tags. It applies the site calibration `Rz(yaw) * p + translation`,
computes the box geometric center from the calibrated tag offsets, derives box
yaw from the rigid tag baseline, and estimates velocity/yaw rate causally.

A single UWB tag cannot measure robot yaw. The deployment therefore takes robot
yaw from the G1 IMU/LowState path. `uwb_state_to_planar_states()` adapts the
result to the existing `GeneralObservationBuilder`; no second observation
builder or PPO interface is introduced.

## Hardware boundary

`tools/uwb_monitor.py` is the only package entrypoint that opens the configured
serial device, and it does so only when explicitly invoked. The mock self-check
uses synthetic NodeFrame1 and AnchorFrame0 frames and never opens a device.
Tag IDs, rigid mounting offsets, serial path, and UWB-to-WORLD calibration stay
`PENDING` in the profile until the laboratory site procedure fills them.
