#!/usr/bin/env python3
"""Replay a single continuous FIG3 MuJoCo trajectory with telemetry HUDs.

Input directory must contain scene.xml, frames.npz (time_s, qpos at 200 Hz),
and trace_200hz.csv with matching physical times. Rendering replays recorded
poses; it does not re-integrate or alter the physics trajectory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 25
PHYSICS_HZ = 200
WIDTH = 960
HEIGHT = 540
HUD = 150
BACKGROUND = "#101820"
TEXT = "#f1f5f8"
MUTED = "#9fb1bf"
ACCENT = "#9edcff"
FORCE = "#ffd27a"

ALIASES = {
    "phase": ("phase", "stage", "supervisor_phase"),
    "event": ("event", "last_event", "event_name"),
    "event_age_s": ("event_age_s",),
    "cmd_vx": ("cmd_vx_mps", "cmd_vx", "effective_vx", "requested_vx", "c4_vx"),
    "cmd_vy": ("cmd_vy_mps", "cmd_vy", "effective_vy", "requested_vy", "c4_vy"),
    "cmd_wz": ("cmd_wz_rad_s", "cmd_wz", "effective_wz", "requested_wz", "c4_wz"),
    "vx": ("root_vx_body_mps", "actual_vx_mps", "root_vx_mps", "root_vx"),
    "vy": ("root_vy_body_mps", "actual_vy_mps", "root_vy_mps", "root_vy"),
    "wz": ("root_wz_body_rad_s", "actual_wz_rad_s", "root_wz_rad_s", "root_wz"),
    "pelvis": ("pelvis_z_m", "root_z_m", "pelvis_height_m"),
    "progress": ("box_progress_m", "directional_progress_m", "path_progress_m", "reference_progress_m"),
    "cross": ("cross_track_m", "box_cross_track_m", "path_cross_track_m", "e_cross_m"),
    "yaw_error": ("box_yaw_error_rad", "yaw_error_rad", "path_yaw_error_rad", "e_yaw_rad"),
    "left_wrist": ("left_wrist_N", "left_wrist_force_N", "wrist_left_normal_N"),
    "right_wrist": ("right_wrist_N", "right_wrist_force_N", "wrist_right_normal_N"),
    "left_palm": ("left_palm_N", "left_palm_force_N", "left_rubber_hand_N"),
    "right_palm": ("right_palm_N", "right_palm_force_N", "right_rubber_hand_N"),
    "fall": ("fall", "fallen", "fell"),
    "cross_contact": ("forbidden_box_contact_N", "forbidden_body_contact_N", "forbidden_box_bodies"),
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def field(row: dict[str, str], key: str) -> str:
    for name in ALIASES[key]:
        value = row.get(name)
        if value not in (None, ""):
            return str(value)
    return ""


def scalar(row: dict[str, str], key: str, default: float | None = None) -> float | None:
    raw = field(row, key)
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if math.isfinite(value) else default


def display(value: float | None, precision: int = 2) -> str:
    return "n/a" if value is None else f"{value:+.{precision}f}"


def yaw_from_quat(q: np.ndarray) -> float:
    w, x, y, z = [float(v) for v in q]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def make_font(size: int, bold: bool = False):
    base = Path("/usr/share/fonts/truetype/dejavu")
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(base / name), size)


FONT_TITLE = make_font(18, True)
FONT_LINE = make_font(15)
FONT_SMALL = make_font(12)


def locate_body(model: mj.MjModel, name: str) -> int:
    value = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)
    if value < 0:
        raise ValueError(f"scene lacks body {name!r}")
    return value


class Replay:
    def __init__(self, run_dir: Path, translucent_obstacles: bool = False):
        self.run_dir = run_dir.resolve()
        self.scene_path = self.run_dir / "scene.xml"
        self.frames_path = self.run_dir / "frames.npz"
        self.trace_path = self.run_dir / "trace_200hz.csv"
        for path in (self.scene_path, self.frames_path, self.trace_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        self.model = mj.MjModel.from_xml_path(str(self.scene_path))
        self.translucent_obstacles = bool(translucent_obstacles)
        if self.translucent_obstacles:
            # Rendering-only alpha: the saved scene and physical trajectory
            # remain unchanged, including all obstacle collisions.
            for geom in range(self.model.ngeom):
                if str(self.model.geom(geom).name or "").startswith("obstacle_"):
                    self.model.geom_rgba[geom, 3] = 0.18
        self.data = mj.MjData(self.model)
        with np.load(self.frames_path) as data:
            self.times = np.asarray(data["time_s"], dtype=np.float64)
            self.qpos = np.asarray(data["qpos"], dtype=np.float64)
        with self.trace_path.open(newline="") as stream:
            self.rows = list(csv.DictReader(stream))
        if self.qpos.shape != (len(self.times), self.model.nq):
            raise ValueError(f"qpos shape {self.qpos.shape} does not match time/model {(len(self.times), self.model.nq)}")
        if len(self.rows) == len(self.times) - 1 and len(self.times) > 1:
            # Common recorder contract: qpos contains the initial t=0 pose,
            # while telemetry starts after the first 5 ms physics step.
            initial = {key: "" for key in self.rows[0]}
            initial.update(time_s=str(float(self.times[0])), phase="INITIAL_STATE")
            self.rows.insert(0, initial)
        if len(self.rows) != len(self.times):
            raise ValueError(f"trace rows ({len(self.rows)}) must match recorded frames ({len(self.times)}) or omit only t=0")
        if not len(self.times) or not np.isfinite(self.times).all() or not np.isfinite(self.qpos).all():
            raise ValueError("empty or non-finite physical replay")
        if abs(self.times[0]) > 1e-8 or np.any(np.diff(self.times) <= 0):
            raise ValueError("replay times must be strictly increasing from t=0")
        if self.times[-1] > 0 and not np.allclose(np.diff(self.times), 1.0 / PHYSICS_HZ, atol=1e-7, rtol=0):
            raise ValueError("poses must be recorded on the 200 Hz physics grid")
        trace_times = np.asarray([float(row.get("time_s", "nan")) for row in self.rows])
        if not np.allclose(trace_times, self.times, atol=1e-7, rtol=0):
            raise ValueError("trace and qpos timestamps do not match exactly")
        self.box = locate_body(self.model, "push_box")
        self.pelvis = locate_body(self.model, "pelvis")
        self.wrists = [locate_body(self.model, name) for name in ("left_wrist_yaw_link", "right_wrist_yaw_link")]
        self.box_qadr = int(self.model.jnt_qposadr[self.model.body_jntadr[self.box]])
        self.bounds = self._world_bounds()
        self.renderer = None

    def _world_bounds(self):
        points = []
        for row in self.rows:
            for names in (("root_x_m", "root_y_m"), ("box_x_m", "box_y_m")):
                if row.get(names[0]) and row.get(names[1]):
                    points.append((float(row[names[0]]), float(row[names[1]])))
        if not points:
            return np.array([-2.0, -2.0]), np.array([2.0, 2.0])
        values = np.asarray(points)
        lo, hi = values.min(axis=0), values.max(axis=0)
        pad = np.maximum((hi - lo) * 0.18, 1.2)
        return lo - pad, hi + pad

    def camera(self, view: str, row: dict[str, str]):
        cam = mj.MjvCamera()
        mj.mjv_defaultCamera(cam)
        cam.type = mj.mjtCamera.mjCAMERA_FREE
        box = self.data.xpos[self.box]
        pelvis = self.data.xpos[self.pelvis]
        heading_deg = math.degrees(yaw_from_quat(self.data.xquat[self.pelvis]))
        lo, hi = self.bounds
        center = 0.5 * (lo + hi)
        span = float(np.max(hi - lo))
        if view == "FULL_WORLD_3P":
            cam.lookat[:] = [center[0], center[1], 0.48]
            cam.distance = max(5.0, span * 1.05)
            cam.azimuth, cam.elevation = 90.0, -38.0
        elif view == "TOP_DOWN_TRAJECTORY":
            cam.lookat[:] = [center[0], center[1], 0.2]
            cam.distance = max(4.0, span * 1.05)
            cam.azimuth, cam.elevation, cam.orthographic = 90.0, -89.9, 1
        elif view == "FOLLOW_ROBOT_BOX":
            cam.lookat[:] = [0.52 * box[0] + 0.48 * pelvis[0], 0.52 * box[1] + 0.48 * pelvis[1], 0.6]
            cam.distance = 3.2
            cam.azimuth, cam.elevation = heading_deg + 90.0, -20.0
        else:
            left, right = [self.data.xpos[body] for body in self.wrists]
            cam.lookat[:] = [0.25 * (left[0] + right[0] + 2 * box[0]),
                             0.25 * (left[1] + right[1] + 2 * box[1]), 0.92]
            cam.distance = 2.0
            cam.azimuth, cam.elevation = heading_deg + 90.0, -15.0
        return cam

    def hud(self, index: int, view: str) -> Image.Image:
        row = self.rows[index]
        frame = Image.new("RGB", (WIDTH, HUD), BACKGROUND)
        draw = ImageDraw.Draw(frame)
        time_s = float(self.times[index])
        phase = field(row, "phase") or "PHASE_UNKNOWN"
        event = field(row, "event")
        event_age = scalar(row, "event_age_s", 0.0)
        fall = field(row, "fall").lower() in ("1", "true", "yes")
        title = f"CONTINUOUS FIG3  |  {view.replace('_', ' ')}"
        draw.text((14, 8), title, font=FONT_TITLE, fill=TEXT)
        status = f"t={time_s:6.2f}s   {phase}" + ("  FALL" if fall else "")
        draw.text((14, 35), status[:100], font=FONT_LINE, fill="#ff8585" if fall else ACCENT)
        if event and event_age <= 0.75:
            draw.text((14, 58), f"Event: {event[:100]} ({event_age:.2f}s ago)", font=FONT_SMALL, fill=FORCE)
        cmd = " ".join(display(scalar(row, key), 2) for key in ("cmd_vx", "cmd_vy", "cmd_wz"))
        actual = " ".join(display(scalar(row, key), 2) for key in ("vx", "vy", "wz"))
        pelvis = scalar(row, "pelvis", float(self.data.xpos[self.pelvis, 2]))
        progress = scalar(row, "progress")
        cross = scalar(row, "cross")
        yaw_error = scalar(row, "yaw_error")
        left = (scalar(row, "left_wrist", 0.0) or 0.0) + (scalar(row, "left_palm", 0.0) or 0.0)
        right = (scalar(row, "right_wrist", 0.0) or 0.0) + (scalar(row, "right_palm", 0.0) or 0.0)
        line1 = f"cmd(vx,vy,wz)=({cmd})   root=({actual})   pelvis z={pelvis:.3f}m"
        line2 = f"box progress={display(progress, 3)}m   cross={display(cross, 3)}m   yaw err={display(yaw_error, 3)}rad   wrist/palm L/R={left:.1f}/{right:.1f}N"
        draw.text((14, 78), line1[:118], font=FONT_SMALL, fill=TEXT)
        draw.text((14, 101), line2[:128], font=FONT_SMALL, fill=FORCE)
        visibility = "  obstacles translucent (collisions unchanged)" if self.translucent_obstacles else ""
        draw.text((14, 126), "2.000kg | box 1.120 x 0.545 x 0.970m | explicit floor-pair mu=0.50" + visibility,
                  font=FONT_SMALL, fill=MUTED)
        return frame

    def render_view(self, view: str, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".partial.mp4")
        command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
                   "-video_size", f"{WIDTH}x{HEIGHT + HUD}", "-framerate", str(FPS), "-i", "-",
                   "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(tmp)]
        proc = subprocess.Popen(command, stdin=subprocess.PIPE)
        try:
            self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, WIDTH)
            self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, HEIGHT)
            self.renderer = mj.Renderer(self.model, width=WIDTH, height=HEIGHT)
            indices = list(range(0, len(self.times), PHYSICS_HZ // FPS))
            if indices[-1] != len(self.times) - 1:
                indices.append(len(self.times) - 1)
            for index in indices:
                self.data.qpos[:] = self.qpos[index]
                self.data.time = float(self.times[index])
                mj.mj_kinematics(self.model, self.data)
                camera = self.camera(view, self.rows[index])
                self.renderer.update_scene(self.data, camera=camera)
                scene_image = Image.fromarray(self.renderer.render()).convert("RGB")
                frame = Image.new("RGB", (WIDTH, HEIGHT + HUD))
                frame.paste(self.hud(index, view), (0, 0))
                frame.paste(scene_image, (0, HUD))
                assert proc.stdin is not None
                proc.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
            if proc.stdin:
                proc.stdin.close()
            return_code = proc.wait()
            if return_code:
                raise RuntimeError(f"ffmpeg failed ({return_code}) writing {tmp}")
            tmp.replace(path)
        finally:
            if self.renderer is not None:
                self.renderer.close()
                self.renderer = None
            if proc.poll() is None:
                if proc.stdin:
                    proc.stdin.close()
                proc.terminate()
                proc.wait()
            tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="Separate render directory; preserves earlier videos")
    parser.add_argument("--translucent-obstacles", action="store_true")
    parser.add_argument("--views", nargs="+", choices=("FULL_WORLD_3P", "TOP_DOWN_TRAJECTORY", "FOLLOW_ROBOT_BOX", "WRIST_CONTACT_CLOSE"))
    args = parser.parse_args()
    replay = Replay(args.run_dir, args.translucent_obstacles)
    output_dir = (args.output_dir or replay.run_dir / "videos").resolve()
    views = args.views or ("FULL_WORLD_3P", "TOP_DOWN_TRAJECTORY", "FOLLOW_ROBOT_BOX", "WRIST_CONTACT_CLOSE")
    outputs = []
    for view in views:
        target = output_dir / f"{view}.mp4"
        replay.render_view(view, target)
        probe = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                         "-of", "json", str(target)], text=True)
        duration = float(json.loads(probe)["format"]["duration"])
        outputs.append({"path": str(target), "sha256": digest(target), "duration_s": duration,
                        "bytes": target.stat().st_size})
    manifest = {
        "schema": "CONTINUOUS_FIG3_REPLAY_RENDER.v1",
        "classification": "RECORDED_PHYSICS_REPLAY_NOT_REINTEGRATED",
        "renderer_source_sha256": digest(Path(__file__)),
        "render_only_obstacle_alpha": 0.18 if args.translucent_obstacles else 1.0,
        "collision_model_or_physics_changed": False,
        "scene_xml": str(replay.scene_path), "scene_sha256": digest(replay.scene_path),
        "frames_npz": str(replay.frames_path), "frames_sha256": digest(replay.frames_path),
        "trace_csv": str(replay.trace_path), "trace_sha256": digest(replay.trace_path),
        "mujoco_version": mj.__version__, "physics_hz": PHYSICS_HZ, "video_hz": FPS,
        "physical_duration_s": float(replay.times[-1]), "rendered_views": outputs,
        "telemetry_fields": {key: list(names) for key, names in ALIASES.items()},
    }
    path = output_dir / "REPLAY_RENDER_MANIFEST.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
