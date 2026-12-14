"""Template only: pending device-specific MOCAP binding.

Do not add a NatNet/Vicon endpoint until the laboratory selects the system.
"""

from .base import PendingDeviceBindingError


class MocapProviderTemplate:
    name = "MOCAP"

    def __init__(self, *args, **kwargs):
        raise PendingDeviceBindingError("PENDING DEVICE-SPECIFIC BINDING: MOCAP")
