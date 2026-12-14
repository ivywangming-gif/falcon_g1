"""Compatibility wrapper for the portable tools/self_check.py entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from self_check import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
