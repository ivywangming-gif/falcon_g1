"""Template only: pending device-specific Fast-LIO binding."""

from .base import PendingDeviceBindingError


class FastLioProviderTemplate:
    name = "FAST_LIO"

    def __init__(self, *args, **kwargs):
        raise PendingDeviceBindingError("PENDING DEVICE-SPECIFIC BINDING: FAST_LIO")
