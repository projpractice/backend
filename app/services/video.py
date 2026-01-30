from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2

from app.services.detector import BoundingBox, MuzzleDetector


def annotate_video_file(
        detector: MuzzleDetector,
        source_path: Path,
        target_path: Path,
        frame_limit: int = 0,
        detection_callback: Optional[Callable[[List[BoundingBox]], None]] = None,
) -> Tuple[int, float, int, int]:
    """
    Read a video file frame-by-frame, annotate it, and persist the result.

    Returns a tuple ``(processed_frames, fps, width, height)``.
    """
    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        raise ValueError("Не удалось открыть видеофайл для чтения.")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(target_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise ValueError("Не удалось создать выходной видеофайл.")

    frame_count = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break

        annotated, detections = detector.annotate(frame)
        if detection_callback:
            detection_callback(detections)
        writer.write(annotated)
        frame_count += 1

        if frame_limit and frame_count >= frame_limit:
            break

    capture.release()
    writer.release()
    return frame_count, fps, width, height
