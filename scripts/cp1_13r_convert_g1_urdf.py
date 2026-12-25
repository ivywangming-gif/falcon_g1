#!/usr/bin/env python3
"""Convert the pinned official G1 URDF into a private CP1.13R USD cache."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


EXPECTED_URDF_SHA = "3a561056e659cdcaaadeee6e650c2cff7ad0a11f27a43c3909c98ccb31e06a1a"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--usd-root", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    urdf = args.urdf.resolve()
    usd_root = args.usd_root.resolve()
    usd_root.mkdir(parents=True, exist_ok=True)
    if not urdf.is_file():
        raise FileNotFoundError(urdf)
    source_sha = sha256(urdf)
    if source_sha != EXPECTED_URDF_SHA:
        raise RuntimeError(f"unexpected URDF sha256: {source_sha}")

    from isaaclab.app import AppLauncher

    simulation_app = AppLauncher(headless=True, enable_cameras=False).app
    try:
        from isaac_utils import __file__ as isaac_utils_file
        from isaacsim.core.utils.extensions import enable_extension
        from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

        enable_extension("isaacsim.asset.importer.urdf")
        config = UrdfConverterCfg(
            asset_path=str(urdf),
            usd_dir=str(usd_root),
            usd_file_name="g1_29dof_fakehand.usd",
            fix_base=False,
            merge_fixed_joints=True,
            force_usd_conversion=bool(args.force),
            make_instanceable=True,
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                drive_type="force",
                target_type="position",
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                    stiffness=0.0, damping=0.0
                ),
            ),
        )
        converter = UrdfConverter(config)
        usd_path = Path(converter.usd_path).resolve()
        if not usd_path.is_file():
            raise RuntimeError(f"converter did not create USD: {usd_path}")
        manifest = {
            "source_urdf_path": str(urdf),
            "source_urdf_sha256": source_sha,
            "isaac_utils_file": str(Path(isaac_utils_file).resolve()),
            "isaaclab_version": "0.48.0",
            "converter_class": "isaaclab.sim.converters.UrdfConverter",
            "converter_config": {
                "asset_path": str(urdf),
                "usd_dir": str(usd_root),
                "usd_file_name": "g1_29dof_fakehand.usd",
                "fix_base": False,
                "merge_fixed_joints": True,
                "force_usd_conversion": bool(args.force),
                "make_instanceable": True,
                "joint_drive": {"drive_type": "force", "target_type": "position", "stiffness": 0.0, "damping": 0.0},
            },
            "output_usd_path": str(usd_path),
            "output_usd_sha256": sha256(usd_path),
            "creation_time_utc": datetime.now(timezone.utc).isoformat(),
            "mesh_dependency_root": str(urdf.parent / "meshes"),
            "mesh_dependencies": sorted(str(p) for p in (urdf.parent / "meshes").rglob("*") if p.is_file()),
        }
        (usd_root / "conversion_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        (usd_root / "converter_config.json").write_text(json.dumps(manifest["converter_config"], indent=2, sort_keys=True) + "\n")
        (usd_root / "SHA256SUMS").write_text(f"{source_sha}  {urdf}\n{manifest['output_usd_sha256']}  {usd_path}\n")
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return 0
    finally:
        simulation_app.close()


if __name__ == "__main__":
    raise SystemExit(main())
