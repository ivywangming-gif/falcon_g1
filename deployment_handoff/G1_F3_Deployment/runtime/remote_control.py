"""Remote/external stop latch used by the hardware integration seam."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RemoteControlState:
    enabled: bool = False
    external_stop_latched: bool = True
    motion_control_released: bool = True

    def arm(self) -> None:
        if self.external_stop_latched or self.motion_control_released:
            raise RuntimeError("remote arm requires cleared stop and claimed motion control")
        self.enabled = True

    def stop(self, reason: str = "external_stop") -> str:
        self.enabled = False; self.external_stop_latched = True
        return str(reason)

    def clear_stop_for_review(self) -> None:
        self.external_stop_latched = False

