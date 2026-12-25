#!/usr/bin/env python3
"""Create a sequential comparison using only decoded real-Isaac RGB frames."""
from __future__ import annotations
import argparse, hashlib, json, os
from pathlib import Path
import cv2
import numpy as np


def atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model100", type=Path, required=True)
    parser.add_argument("--adapter50", type=Path, required=True)
    parser.add_argument("--adapter100", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    inputs = (("model100", args.model100), ("adapter50", args.adapter50), ("adapter100", args.adapter100))
    if not all(path.resolve().is_file() for _, path in inputs):
        raise FileNotFoundError("CP1.14ZA comparison source missing")
    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    writer = None
    source_frames = {}
    width = height = 0
    fps = 0.0
    try:
        for label, path in inputs:
            capture = cv2.VideoCapture(str(path.resolve()))
            source_fps = float(capture.get(cv2.CAP_PROP_FPS))
            source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if writer is None:
                width, height, fps = source_width, source_height, source_fps
                writer = cv2.VideoWriter(str(args.output.resolve()), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                if not writer.isOpened():
                    raise RuntimeError("COMPARISON_VIDEO_WRITER_OPEN_FAILED")
            count = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))
                cv2.rectangle(frame, (width - 170, 8), (width - 8, 40), (0, 0, 0), -1)
                cv2.putText(frame, label, (width - 158, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
                writer.write(frame)
                count += 1
            capture.release()
            if count < 10:
                raise RuntimeError(f"COMPARISON_SOURCE_TOO_SHORT:{label}")
            source_frames[label] = count
    finally:
        if writer is not None:
            writer.release()
    capture = cv2.VideoCapture(str(args.output.resolve()))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    checks = []
    frames = []
    for position in (0, max(frame_count // 2, 0), max(frame_count - 1, 0)):
        capture.set(cv2.CAP_PROP_POS_FRAMES, position)
        ok, frame = capture.read()
        checks.append(bool(ok))
        if ok:
            frames.append(frame)
    capture.release()
    report = {
        "status": "PASS" if all(checks) else "FAILED",
        "result_complete": all(checks),
        "output": str(args.output.resolve()),
        "sha256": sha256(args.output.resolve()),
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": frame_count,
        "duration_s": frame_count / fps,
        "source_frames": source_frames,
        "decode_first_frame": checks[0],
        "decode_middle_frame": checks[1],
        "decode_last_frame": checks[2],
        "mean_pixel": float(np.mean([frame.mean() for frame in frames])) if frames else 0.0,
        "sources": {label: {"path": str(path.resolve()), "sha256": sha256(path.resolve())} for label, path in inputs},
    }
    atomic(args.report.resolve(), report)
    if not (report["result_complete"] and width >= 640 and height >= 360 and frame_count == sum(source_frames.values()) and report["mean_pixel"] > 2.0):
        raise RuntimeError("COMPARISON_VIDEO_CONTENT_CONTRACT_FAILED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
