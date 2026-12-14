"""Portable command line entrypoint for the offline/deployment package."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


COMMANDS = {
    "self-check": ("self_check", "validate the package without opening hardware"),
    "offline-validation": ("offline_validation", "run mock UWB, C4, FALCON, and P-control checks"),
    "replay": ("replay", "replay a recorded mock trace through frozen C4"),
    "uwb-monitor": ("uwb_monitor", "read Nooploop UWB only; opens serial when explicitly invoked"),
    "g1-readonly-monitor": ("g1_readonly_monitor", "read SDK2 LowState only; never publishes LowCmd"),
    "shadow": ("shadow", "run the complete UWB + LowState -> C4 -> FALCON dry-run chain"),
    "straight-walk-shadow": ("straight_walk_shadow", "run frozen FALCON straight-walk interface shadow"),
    "p-control-shadow": ("p_control_shadow", "run existing waypoint P-control interface shadow"),
    "f3-supervisor-shadow": ("f3_supervisor_shadow", "run F3 phase supervisor interface shadow"),
}


def main() -> int:
    if len(sys.argv) == 1 or sys.argv[1] in {"-h", "--help"}:
        print("usage: python -m g1_box_push_deploy {" + ",".join(COMMANDS) + "}")
        for name, (_module, help_text) in COMMANDS.items():
            print(f"  {name:<24} {help_text}")
        return 0
    parser = argparse.ArgumentParser(prog="python -m g1_box_push_deploy", add_help=False)
    parser.add_argument("command", choices=tuple(COMMANDS))
    args, rest = parser.parse_known_args()
    module_name = COMMANDS[args.command][0]
    tools_root = Path(__file__).resolve().parents[1] / "tools"
    if str(tools_root) not in sys.path:
        sys.path.insert(0, str(tools_root))
    sys.argv = [sys.argv[0], *rest]
    module = __import__(module_name, fromlist=["main"])
    return int(module.main())


if __name__ == "__main__":
    raise SystemExit(main())
