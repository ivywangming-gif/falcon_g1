"""Contract placeholder for the confirmed fixed-camera AprilTag source.

The source selection is known, but camera intrinsics, tag configuration,
calibration, and a live transport are laboratory inputs.  Keeping this
adapter explicit prevents an accidental fallback to an uncalibrated pose.
"""

from .base import PendingDeviceBindingError


class FixedCameraAprilTagProvider:
    name = "FIXED_CAMERA_APRILTAG"

    def __init__(self, *args, **kwargs):
        raise PendingDeviceBindingError(
            "FIXED_CAMERA_APRILTAG requires pending camera/tag parameters, "
            "calibration, and live-data binding"
        )
