"""Minimal namespace compatibility needed by the pinned FALCON source snapshot.

The current simulation executable is Isaac Sim / Isaac Lab.  The pinned
FALCON Python snapshot still imports the predecessor ``omni.isaac.lab``
namespace and a small subset of IsaacGym math symbols.  This file provides
only import aliases; it never changes observations, actions, assets, PD, or
policy weights.
"""

from __future__ import annotations

import importlib
import os
import sys
import types


def _alias(old: str, new: str) -> None:
    try:
        sys.modules[old] = importlib.import_module(new)
    except Exception:
        return


try:
    import omni.client  # type: ignore
except Exception:
    client = types.ModuleType("omni.client")
    client.Result = types.SimpleNamespace(OK=0, ERROR_NOT_FOUND=1)
    client.CopyBehavior = types.SimpleNamespace(OVERWRITE=0)
    client.stat = lambda path: (client.Result.OK if os.path.isfile(path) else client.Result.ERROR_NOT_FOUND, None)
    sys.modules["omni.client"] = client

for suffix in (
    "", "app", "sim", "sim.converters", "actuators", "assets", "assets.articulation",
    "envs", "envs.mdp", "scene", "sensors", "sensors.patterns", "terrains",
    "terrains.config.rough", "utils", "utils.assets", "utils.math", "utils.timer", "managers",
):
    _alias("omni.isaac.lab" + ("." + suffix if suffix else ""), "isaaclab" + ("." + suffix if suffix else ""))

omni_root = sys.modules.get("omni")
omni_client = sys.modules.get("omni.client")
if omni_root is not None and omni_client is not None:
    defaults = {
        "set_hang_detection_time_ms": lambda _timeout_ms: None,
        "stat_async": None,
        "list_async": None,
    }
    if not hasattr(omni_client, "Result"):
        omni_client.Result = types.SimpleNamespace(OK=0, ERROR_NOT_FOUND=1)
    if not hasattr(omni_client, "set_hang_detection_time_ms"):
        omni_client.set_hang_detection_time_ms = defaults["set_hang_detection_time_ms"]
    if not hasattr(omni_client, "stat_async"):
        async def stat_async(path):
            return (omni_client.Result.OK if os.path.isfile(path) else omni_client.Result.ERROR_NOT_FOUND), None
        omni_client.stat_async = stat_async
    if not hasattr(omni_client, "list_async"):
        async def list_async(_path):
            return omni_client.Result.ERROR_NOT_FOUND, []
        omni_client.list_async = list_async
    setattr(omni_root, "client", omni_client)

try:
    import warp
    if not hasattr(warp, "context"):
        warp.context = importlib.import_module("warp._src.context")
    if not hasattr(warp.types, "array"):
        warp.types.array = warp.array
    if not hasattr(warp.types, "indexedarray"):
        warp.types.indexedarray = warp.indexedarray
except Exception:
    pass

# The snapshot imports this unused fallback config while creating the G1 task.
assets = types.ModuleType("omni.isaac.lab_assets")
assets.H1_CFG = None
sys.modules["omni.isaac.lab_assets"] = assets

if "omni.isaac.lab" in sys.modules:
    if omni_root is None:
        omni_root = types.ModuleType("omni")
        sys.modules["omni"] = omni_root
    isaac = sys.modules.get("omni.isaac")
    if isaac is None:
        isaac = types.ModuleType("omni.isaac")
        sys.modules["omni.isaac"] = isaac
    setattr(omni_root, "isaac", isaac)
    setattr(isaac, "lab", sys.modules["omni.isaac.lab"])

try:
    torch_utils_source = importlib.import_module("humanoidverse.utils.torch_utils")
    gym = types.ModuleType("isaacgym")
    gym.__path__ = []
    torch_utils = types.ModuleType("isaacgym.torch_utils")
    for name in (
        "quat_mul", "quat_apply", "quat_rotate", "quat_rotate_inverse", "get_euler_xyz",
        "torch_rand_float", "tensor_clamp", "scale", "unscale", "to_torch",
    ):
        if hasattr(torch_utils_source, name):
            setattr(torch_utils, name, getattr(torch_utils_source, name))
    sys.modules["isaacgym"] = gym
    sys.modules["isaacgym.torch_utils"] = torch_utils
    setattr(gym, "torch_utils", torch_utils)
    for suffix in ("gymtorch", "gymapi", "gymutil", "terrain_utils"):
        module = types.ModuleType("isaacgym." + suffix)
        sys.modules["isaacgym." + suffix] = module
        setattr(gym, suffix, module)
except Exception:
    pass
