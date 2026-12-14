# G1 SDK2 bridge

This C++17 seam is the only package component that includes Unitree DDS
types.  It uses the pinned official `unitree_hg::msg::dds_::LowState_` and
`LowCmd_`, `ChannelSubscriber`, `ChannelPublisher`, and B2
`MotionSwitcherClient` APIs.  The versioned IPC boundary is documented in
`manifests/sdk2_ipc_contract.json`.

The bridge subscribes to `rt/lowstate` for read-only state and emits semantic
29-joint snapshots.  The output translation writes only the active 29 of the
official 35 HG motor slots.  Slots `[29,35)` remain generated default/
disabled values.  Output initialization requires fresh CRC-valid finite state,
live mode fields, and the independent authorization gates.

The package default and all tests compile with
`G1_ENABLE_LOWCMD_PUBLISH=OFF`.  The official build script separately compiles
the output translation unit with that option ON, then runs only a pure
command-builder binary.  That binary does not initialize DDS, open a robot
interface, call MotionSwitcher, or call `Write()`.

Use the exact SDK2 source revision and isolated build procedure in
`scripts/fetch_unitree_sdk2_pinned.sh` and
`scripts/build_g1_sdk2_official.sh`; the revision is recorded in
`manifests/unitree_sdk2_provenance.json`.  The archive intentionally does not
embed the external SDK source or build products.

The V3 release was compiled against the official external SDK2 commit recorded
in that manifest.  `SDK2_OFFICIAL_DDS_BUILD=PASS` means the DDS bridge and
read-only IPC translation units linked against the official SDK library; it
does not mean a robot was connected or that a DDS packet was received.  A
missing `UNITREE_SDK2_ROOT` deliberately reports `SDK2_OFFICIAL_DDS_BUILD=NOT_RUN`
and only exercises the no-SDK smoke path.

No read-only monitor automatically releases motion service.  Release, if ever
authorized in a later staged task, has bounded attempts, a wall-clock timeout,
and explicit error logging.  Raw all-zero LowCmd is not a generic emergency
action.
