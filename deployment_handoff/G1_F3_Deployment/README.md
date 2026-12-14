# G1 F3 Deployment Package V3 FINAL

This is the portable offline/deployment package for the frozen G1 box-push
software. It does not retrain PPO, alter C4/FALCON/q_upper/PD, or redesign the
planner.

## Fixed F3 contract

```text
Rear 4.2 m -> Q1 -> Right 0.7 m -> Q2 -> Rear 3.0 m
goal = (7.2, 0.7, 0), task position tolerance = 0.15 m
```

The plan and evaluation profiles are included under `plan/` and `config/`.
`STRICT` remains the historical evaluator. `DEMO_TASK` is a separate task
profile and does not overwrite STRICT results or physics.
The Chinese laboratory procedure is `LAB_DAY1_GUIDE.md`.
The completed offline MuJoCo demo summary is in
`results/F3_3M_DEMO_TASK_RESULT.json`; its videos remain in the external run
directory listed by `results/F3_3M_DEMO_TASK_VIDEO_INDEX.md`.

## Safety boundary

The archive defaults to `MOCK`, `publish_lowcmd: false`, and
`real_mode_authorized: false`. Offline commands never open serial, DDS, or a
G1 transport. The SDK2 bridge is compiled with LowCmd publication disabled by
default. The read-only monitor only subscribes to `rt/lowstate`; it never sends
a command or releases motion service.

The package does not claim that UWB or G1 hardware has been tested:

```text
OFFLINE_PACKAGE_PASS=<reported by self-check>
UWB_HARDWARE_TEST=NOT_RUN
G1_READONLY_TEST=NOT_RUN
REAL_MOTOR_TEST=NOT_RUN
```

## Clean Ubuntu installation

From the extracted package directory:

```bash
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip build-essential cmake git
G1_F3_ALLOW_NETWORK_INSTALL=1 ./install.sh
.venv/bin/python tools/self_check.py
.venv/bin/python tools/offline_validation.py
```

The default install uses `requirements-deploy.txt` for frozen inference and
hardware interfaces. MuJoCo is optional:

```bash
G1_F3_ALLOW_NETWORK_INSTALL=1 G1_F3_INSTALL_SIM=1 ./install.sh
```

The network flag is explicit. For an offline laboratory mirror, install
`requirements-deploy.txt` from the approved wheelhouse and run:

```bash
G1_F3_SKIP_INSTALL=1 ./install.sh
python3 tools/self_check.py
python3 tools/offline_validation.py
```

`SHA256SUMS.txt` covers immutable package inputs. The JSON files named
`results/*_report.json` are intentionally runtime reports and are regenerated
by self-check/validation commands, so they are not part of the immutable list.

`./install.sh --check-only` performs a dependency-free Python compilation
check. No command in installation or self-check connects to hardware.

## Supported package commands

Run from the package root:

```bash
python3 -m g1_box_push_deploy self-check
python3 -m g1_box_push_deploy offline-validation
python3 -m g1_box_push_deploy replay --trace data/mock_f3_trace.json
python3 -m g1_box_push_deploy uwb-monitor --config config/hardware_config.yaml --duration 10
python3 -m g1_box_push_deploy g1-readonly-monitor --profile config/hardware_profile.yaml --duration 10
python3 -m g1_box_push_deploy shadow --mode full --samples 20
python3 -m g1_box_push_deploy straight-walk-shadow --samples 20
python3 -m g1_box_push_deploy p-control-shadow
python3 -m g1_box_push_deploy f3-supervisor-shadow
python3 -m g1_box_push_deploy shadow --mode full --samples 20 --fault-test
```

The first eight commands are offline/interface checks. The UWB and LowState
commands are explicit hardware readers and must not be run until field
configuration and safety review are complete. Deprecated historical
entrypoints are intentionally absent.

## Nooploop UWB binding

`runtime/uwb_provider.py` implements official NodeFrame1, AnchorFrame0, and
NodeFrame2 parsing. One receiver can report the robot tag and two box tags in a
single frame. The aggregator computes:

- robot position and causal velocity from the robot tag;
- box geometric center and yaw from the two calibrated box-tag offsets;
- box velocity and yaw rate from packet velocity or finite differences.

One UWB tag cannot measure robot yaw. The real deployment takes yaw from the
G1 IMU/LowState path before calling the existing C4 observation builder. Tag
IDs, serial path, rigid offsets, and UWB-to-WORLD calibration remain pending in
the profile until measured at the laboratory site.

### First UWB-only command

After setting `uwb_provider: NOOPLOOP_LINKTRACK_SERIAL` and filling
`config/hardware_config.yaml` with the real serial path, tag IDs, box offsets,
and calibration:

```bash
python3 -m g1_box_push_deploy uwb-monitor \
  --config config/hardware_config.yaml --duration 10 --max-samples 100
```

This command prints aggregated robot/box state only. It does not read G1
state, publish LowCmd, or run F3.

## SDK2 read-only preparation

The official SDK2 source is external and pinned by
`manifests/unitree_sdk2_provenance.json`. Fetch it only from a reviewed mirror:

```bash
G1_F3_ALLOW_NETWORK_INSTALL=1 ./scripts/fetch_unitree_sdk2_pinned.sh
UNITREE_SDK2_ROOT="$PWD/vendor/unitree_sdk2" \
  UNITREE_SDK2_SOURCE_DIR="$PWD/vendor/unitree_sdk2" \
  ./scripts/build_g1_sdk2_official.sh
```

The default build is a no-SDK compile/smoke build. The DDS-backed read-only
binary requires `UNITREE_SDK2_ROOT` and the official SDK2 libraries. After the
field profile has a resolved network interface, DDS domain, and bridge path,
the first read-only command is:

```bash
python3 -m g1_box_push_deploy g1-readonly-monitor \
  --profile config/hardware_profile.yaml --duration 10 --max-samples 100
```

Set `sdk2.bridge_command` in the profile to the built binary, for example
`[build/sdk2_readonly/g1_sdk2_bridge_stdio]`; the monitor adds the strict
`--readonly` flag
handled by the monitor. The monitor reports CRC, mode, joint, and IMU fields.
It never invokes `send_low_cmd_target`.

## Unified Shadow and offline observation/control checks

`tools/offline_validation.py` uses the existing `GeneralObservationBuilder`
with 32-D frames, 10-frame history, frozen normalization, raw D-zero contact
slots, frozen C4-3100, FALCON 575-D/29-DoF inference, and P-control interface
checks. Synthetic NodeFrame1 and AnchorFrame0 packets are included in that
check. The V3 Shadow chain is:

```text
UWB three tags + G1 LowState/IMU
 -> Tag-to-Root transform
 -> original C4 320-D x 10 builder/normalizer
 -> frozen C4 command map
 -> frozen FALCON 575-D x 5
 -> 29-D joint target (dry-run only)
```

The validation report also records measured CPU wall-time for the frozen C4
actor call at the 10 Hz contract and the FALCON call at the 50 Hz contract;
these are interface/inference timings, not a real-time guarantee on the lab
computer.

For a future field read-only Shadow run, after resolving the lab profile and
building the official SDK2 bridge:

```bash
python3 -m g1_box_push_deploy shadow --mode full --live \
  --profile config/hardware_profile.lab.yaml --duration 30 \
  --output results/live_shadow.json
```

Live Shadow opens only the configured UWB serial reader and SDK2 LowState
subscriber. It keeps output disabled, never sends an IPC command frame, and
latches SAFE_STOP on stale, duplicate, invalid, or non-finite input. These
results prove software interfaces only, not UWB accuracy, walking, or pushing
performance.

## Official SDK2 build distinction

`manifests/unitree_sdk2_provenance.json` records the exact official SDK2
commit used for the release bridge build. `SDK2_OFFICIAL_DDS_BUILD=PASS`
means the bridge linked against the external official SDK library. A build
without `UNITREE_SDK2_ROOT` is only a no-SDK smoke build and reports
`SDK2_OFFICIAL_DDS_BUILD=NOT_RUN`; neither result is a live robot test.

## Required statuses for the lab handoff

The package is ready for hardware bring-up only when the offline check reports
`OFFLINE_PACKAGE_PASS=YES`. The first physical tests remain explicitly:

```text
UWB_HARDWARE_TEST=NOT_RUN
G1_READONLY_TEST=NOT_RUN
REAL_MOTOR_TEST=NOT_RUN
```

No real G1 LowCmd is sent by this package version.
