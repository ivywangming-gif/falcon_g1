"""Compressed, automatic 10-Hz/50-Hz deployment logging."""

from __future__ import annotations

from pathlib import Path
import json
import time
from typing import Any

import numpy as np


class DeploymentLogger:
    def __init__(self, root: str | Path):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)
        self.high = []; self.low = []; self.transitions = []

    def transition(self, old: str, new: str, reason: str, timestamp_s: float | None = None) -> None:
        self.transitions.append({"timestamp_s": time.time() if timestamp_s is None else float(timestamp_s), "from": old, "to": new, "reason": reason})

    def log_10hz(self, **values: Any) -> None: self.high.append(self._clean(values))
    def log_50hz(self, **values: Any) -> None: self.low.append(self._clean(values))

    @staticmethod
    def _clean(values: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for key, value in values.items():
            if isinstance(value, np.ndarray): out[key] = value.astype(np.float32, copy=False)
            elif isinstance(value, (np.floating, np.integer)): out[key] = value.item()
            else: out[key] = value
        return out

    def close(self) -> Path:
        def pack(rows):
            if not rows: return np.asarray([], dtype=np.float32)
            return np.asarray([json.dumps(row, default=lambda x: np.asarray(x).tolist(), separators=(",", ":")) for row in rows], dtype=object)
        np.savez_compressed(self.root / "deployment_log.npz", log_10hz=pack(self.high), log_50hz=pack(self.low))
        (self.root / "mode_transitions.json").write_text(json.dumps(self.transitions, indent=2) + "\n")
        return self.root / "deployment_log.npz"

