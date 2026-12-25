#!/usr/bin/env python3
"""Make a side-by-side decoded RGB comparison for vx=0.1 and vx=0.5."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vx01", type=Path, required=True)
    parser.add_argument("--vx05", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    sources = [("vx=+0.1", args.vx01.resolve()), ("vx=+0.5", args.vx05.resolve())]
    if not all(path.is_file() for _, path in sources):
        raise FileNotFoundError("comparison source video missing")
    captures = [(label, cv2.VideoCapture(str(path))) for label, path in sources]
    try:
        fps = min(float(cap.get(cv2.CAP_PROP_FPS)) for _, cap in captures)
        width = max(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) for _, cap in captures)
        height = max(int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) for _, cap in captures)
        count = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) for _, cap in captures)
        if fps <= 0 or count < 10 or width <= 0 or height <= 0:
            raise RuntimeError("invalid source video metadata")
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width * 2, height))
        if not writer.isOpened():
            raise RuntimeError("COMPARISON_VIDEO_WRITER_OPEN_FAILED")
        frames_written = 0
        try:
            while frames_written < count:
                frames = []
                for label, cap in captures:
                    ok, frame = cap.read()
                    if not ok:
                        frames = []
                        break
                    frame = cv2.resize(frame, (width, height))
                    cv2.rectangle(frame, (8, 8), (160, 40), (0, 0, 0), -1)
                    cv2.putText(frame, label, (18, 31), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2, cv2.LINE_AA)
                    frames.append(frame)
                if len(frames) != 2:
                    break
                writer.write(np.concatenate(frames, axis=1))
                frames_written += 1
        finally:
            writer.release()
    finally:
        for _, cap in captures:
            cap.release()
    check_capture = cv2.VideoCapture(str(args.output.resolve()))
    out_count = int(check_capture.get(cv2.CAP_PROP_FRAME_COUNT))
    checks = []
    means = []
    for position in (0, max(out_count // 2, 0), max(out_count - 1, 0)):
        check_capture.set(cv2.CAP_PROP_POS_FRAMES, position)
        ok, frame = check_capture.read()
        checks.append(bool(ok))
        if ok:
            means.append(float(frame.mean()))
    check_capture.release()
    report = {
        "status": "PASS" if frames_written == count and all(checks) else "FAILED",
        "result_complete": bool(frames_written == count and all(checks)),
        "output": str(args.output.resolve()),
        "sha256": sha256(args.output.resolve()),
        "width": width * 2,
        "height": height,
        "fps": fps,
        "frame_count": out_count,
        "source_frame_count": count,
        "duration_s": out_count / fps,
        "decode_checks": checks,
        "mean_pixel": float(np.mean(means)) if means else 0.0,
        "sources": {label: {"path": str(path), "sha256": sha256(path)} for label, path in sources},
    }
    atomic(args.report.resolve(), report)
    return 0 if report["result_complete"] and report["mean_pixel"] > 2.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
