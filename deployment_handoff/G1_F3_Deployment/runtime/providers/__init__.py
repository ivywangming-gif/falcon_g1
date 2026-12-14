"""Source-agnostic robot-localization and box-tracking providers."""

from .base import (
    BoxStateProvider,
    MockBoxStateProvider,
    MockRobotLocalizationProvider,
    RobotLocalizationProvider,
    ReplayBoxStateProvider,
    ReplayRobotLocalizationProvider,
    create_provider,
)
from .fixed_camera_apriltag_provider import FixedCameraAprilTagProvider

__all__ = [
    "BoxStateProvider",
    "MockBoxStateProvider",
    "MockRobotLocalizationProvider",
    "RobotLocalizationProvider",
    "ReplayBoxStateProvider",
    "ReplayRobotLocalizationProvider",
    "FixedCameraAprilTagProvider",
    "create_provider",
]
