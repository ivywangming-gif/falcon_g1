"""Template only: pending device-specific camera/tag binding."""

from .base import PendingDeviceBindingError


class VisionTagProviderTemplate:
    name = "VISION_TAG"

    def __init__(self, *args, **kwargs):
        raise PendingDeviceBindingError("PENDING DEVICE-SPECIFIC BINDING: VISION_TAG")
