"""Single source of truth for the calibrated G1 physical PALMAR_FACE frame.

The calibration JSON stores a mesh-local frame.  The verified CP2C physical
contact convention is its proper x/y sign flip: x points from the palm toward
the rear face and z remains the calibrated distal direction.  Every posture,
runtime, reward, termination, and overlay path must use this module rather
than applying an ad-hoc sign change.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[2]
FRAME_JSON = REPO.parent / "runs" / "cp2b_physical_palm_frame_calibration_20260807_040343" / "physical_palm_frame.json"
FRAME_CONVENTION = "CP2C_PHYSICAL_PALMAR_FACE: calibrated mesh frame with x/y columns negated exactly once"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def physical_palmar_frame_payload() -> tuple[dict, dict, dict]:
    """Return raw calibration, physical frames, and immutable provenance.

    ``physical[side]["rotation"]`` is a 3x3 matrix whose first column is the
    one and only PALMAR_FACE normal used in the running G1 scene.
    """
    payload = json.loads(FRAME_JSON.read_text())
    physical = {}
    for side in ("left", "right"):
        frame = np.asarray(payload[side]["frame_from_link"], dtype=np.float64).copy()
        frame[:, 0] *= -1.0
        frame[:, 1] *= -1.0
        if not np.allclose(frame.T @ frame, np.eye(3), atol=2.0e-6) or np.linalg.det(frame) <= 0.0:
            raise RuntimeError(f"PHYSICAL_PALMAR_FRAME_INVALID:{side}")
        physical[side] = {
            "rotation": frame,
            "offset": np.asarray(payload[side]["p_palm_local"], dtype=np.float64),
            "normal_local": frame[:, 0].copy(),
            "distal_local": frame[:, 2].copy(),
        }
    return payload, physical, {
        "frame_json": str(FRAME_JSON),
        "frame_json_sha256": _sha256(FRAME_JSON),
        "convention": FRAME_CONVENTION,
        "single_sign_operation": "frame[:, 0] *= -1; frame[:, 1] *= -1",
    }


def get_physical_palmar_frame(side: str) -> dict:
    """Get the physical PALMAR_FACE frame for ``left`` or ``right`` hand."""
    if side not in ("left", "right"):
        raise ValueError(f"PHYSICAL_PALMAR_SIDE_INVALID:{side}")
    _raw, physical, _provenance = physical_palmar_frame_payload()
    return physical[side]


__all__ = ["FRAME_CONVENTION", "FRAME_JSON", "get_physical_palmar_frame", "physical_palmar_frame_payload"]
