"""Personal CP1.13R import compatibility bootstrap; never loads policy weights."""
from __future__ import annotations
import importlib
import sys
import types

# IsaacLab 0.48 optionally imports omni.client for Nucleus paths; local USD runs do not need it.
try:
    import omni.client  # type: ignore
except Exception:
    client = types.ModuleType("omni.client")
    client.Result = types.SimpleNamespace(OK=0)
    client.CopyBehavior = types.SimpleNamespace(OVERWRITE=0)
    client.stat = lambda path: (1, None)
    sys.modules["omni.client"] = client
    # IsaacSim extension loading resolves this as an attribute on omni too.
    omni_root = sys.modules.get("omni")
    if omni_root is not None:
        setattr(omni_root, "client", client)

def _alias(old: str, new: str) -> None:
    try:
        module = importlib.import_module(new)
    except Exception:
        return
    sys.modules[old] = module

# HumanoidVerse snapshot predates the current Isaac Lab package namespace.
for suffix in ("", "app", "sim", "sim.converters", "actuators", "assets", "assets.articulation", "envs", "envs.mdp", "scene", "sensors", "sensors.patterns", "terrains", "terrains.config.rough", "utils", "utils.assets", "utils.math", "utils.timer", "managers"):
    _alias("omni.isaac.lab" + ("." + suffix if suffix else ""), "isaaclab" + ("." + suffix if suffix else ""))

# IsaacSim accesses omni.client as an attribute on the root omni module.
omni_root = sys.modules.get("omni")
omni_client = sys.modules.get("omni.client")
if omni_root is not None and omni_client is not None:
    if not hasattr(omni_client, "set_hang_detection_time_ms"):
        omni_client.set_hang_detection_time_ms = lambda _timeout_ms: None
    if not hasattr(omni_client, "Result"):
        omni_client.Result = types.SimpleNamespace(OK=0, ERROR_NOT_FOUND=1)
    elif not hasattr(omni_client.Result, "ERROR_NOT_FOUND"):
        omni_client.Result.ERROR_NOT_FOUND = 1
    if not hasattr(omni_client, "ListEvent"):
        omni_client.ListEvent = types.SimpleNamespace(UNKNOWN=0, CREATED=1, UPDATED=2, DELETED=3, METADATA=4, LOCKED=5, UNLOCKED=6, OBLITERATED=7)
    if not hasattr(omni_client, "ListEntry"):
        omni_client.ListEntry = type("ListEntry", (), {})
    if not hasattr(omni_client, "AuthDeviceFlowParams"):
        omni_client.AuthDeviceFlowParams = type("AuthDeviceFlowParams", (), {})
    if not hasattr(omni_client, "AccessFlags"):
        omni_client.AccessFlags = types.SimpleNamespace(READ=1, WRITE=2)
    if not hasattr(omni_client, "ConnectionStatus"):
        omni_client.ConnectionStatus = types.SimpleNamespace(DISCONNECTED=0, CONNECTING=1, CONNECTED=2, SIGNED_OUT=3)
    if not hasattr(omni_client, "stat_async"):
        async def _local_stat_async(path):
            result = omni_client.Result.OK if __import__("os").path.isfile(path) else omni_client.Result.ERROR_NOT_FOUND
            return result, None
        omni_client.stat_async = _local_stat_async
        omni_client.stat = lambda path: (omni_client.Result.OK if __import__("os").path.isfile(path) else omni_client.Result.ERROR_NOT_FOUND, None)
    if not hasattr(omni_client, "list_async"):
        async def _local_list_async(_path):
            return omni_client.Result.ERROR_NOT_FOUND, []
        omni_client.list_async = _local_list_async
    setattr(omni_root, "client", omni_client)

# Isaac Sim 5.1 compatibility: Warp 1.15 exposes these classes at the
# top level while older IsaacLab modules reference warp.types.*.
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

# The snapshot imports H1_CFG for an unused fallback; local G1 config does not use it.
assets = types.ModuleType("omni.isaac.lab_assets")
assets.H1_CFG = None
sys.modules["omni.isaac.lab_assets"] = assets

if "omni.isaac.lab" in sys.modules:
    omni = sys.modules.get("omni")
    if omni is None:
        omni = types.ModuleType("omni"); sys.modules["omni"] = omni
    isaac = sys.modules.get("omni.isaac")
    if isaac is None:
        isaac = types.ModuleType("omni.isaac"); sys.modules["omni.isaac"] = isaac
    setattr(omni, "isaac", isaac); setattr(isaac, "lab", sys.modules["omni.isaac.lab"])

# The FALCON locomotion module imports a small IsaacGym math namespace.
try:
    t = importlib.import_module("humanoidverse.utils.torch_utils")
    gym = types.ModuleType("isaacgym")
    gym.__path__ = []
    torch_utils = types.ModuleType("isaacgym.torch_utils")
    names = ("quat_mul", "quat_apply", "quat_rotate", "quat_rotate_inverse", "get_euler_xyz", "torch_rand_float", "tensor_clamp", "scale", "unscale", "to_torch")
    for name in names:
        if hasattr(t, name): setattr(torch_utils, name, getattr(t, name))
    sys.modules["isaacgym"] = gym
    sys.modules["isaacgym.torch_utils"] = torch_utils
    setattr(gym, "torch_utils", torch_utils)
    for subname in ("gymtorch", "gymapi", "gymutil", "terrain_utils"):
        sub = types.ModuleType("isaacgym." + subname)
        sys.modules["isaacgym." + subname] = sub
        setattr(gym, subname, sub)
except Exception:
    pass
