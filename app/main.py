from __future__ import annotations

import asyncio
import logging
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import cv2
from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.config import Settings, get_settings
from app.schemas import BoundingBoxSchema, ImageDetectionsResponse
from app.services.detector import BoundingBox, MuzzleDetector, decode_image
from app.services.video import annotate_video_file

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

app = FastAPI(
    title="Dog Muzzle Detector",
    description="REST API для определения наличия намордника у собаки.",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

settings: Settings = get_settings()
detector: Optional[MuzzleDetector] = None


@app.on_event("startup")
def load_model() -> None:
    global detector
    try:
        detector = MuzzleDetector(settings)
        logger.info("Модель успешно загружена из %s", settings.model_path)
    except FileNotFoundError as exc:
        detector = None
        logger.error("%s", exc)


def require_detector() -> MuzzleDetector:
    if detector is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Модель не загружена. Поместите веса в models/ и перезапустите сервис.",
        )
    return detector


def _cleanup_file(path: Path) -> None:
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _box_to_schema(boxes: list[BoundingBox]) -> list[BoundingBoxSchema]:
    return [BoundingBoxSchema(**asdict(box)) for box in boxes]


@app.post(
    "/detect/image",
    response_model=ImageDetectionsResponse,
    summary="Загрузить фотографию и получить bounding-box + confidence",
)
async def detect_on_image(image: UploadFile = File(...)) -> ImageDetectionsResponse:
    detector_instance = require_detector()
    payload = await image.read()
    if not payload:
        raise HTTPException(status_code=400, detail="Пустой файл изображения.")

    try:
        frame = decode_image(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    boxes = await asyncio.to_thread(detector_instance.detect, frame)
    return ImageDetectionsResponse(detections=_box_to_schema(boxes))


@app.post(
    "/detect/video",
    summary="Загрузить видео и получить размеченный файл (кадр за кадром).",
    response_description="Видео файл с нанесенными bounding-box.",
)
async def detect_on_video(
    background_tasks: BackgroundTasks, video: UploadFile = File(...)
) -> FileResponse:
    detector_instance = require_detector()
    if not video.filename:
        raise HTTPException(status_code=400, detail="Неизвестное имя видео файла.")

    file_suffix = Path(video.filename).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix) as input_tmp:
        while chunk := await video.read(4 * 1024 * 1024):
            input_tmp.write(chunk)
        input_path = Path(input_tmp.name)

    output_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    output_path = Path(output_tmp.name)
    output_tmp.close()

    try:
        await asyncio.to_thread(
            annotate_video_file,
            detector_instance,
            input_path,
            output_path,
            settings.max_video_frames,
        )
    finally:
        _cleanup_file(input_path)

    background_tasks.add_task(_cleanup_file, output_path)
    safe_name = f"annotated_{Path(video.filename).stem}.mp4"
    return FileResponse(
        path=str(output_path),
        filename=safe_name,
        media_type="video/mp4",
    )


@app.websocket("/ws/stream")
async def webcam_stream(websocket: WebSocket) -> None:
    detector_instance: MuzzleDetector
    try:
        detector_instance = require_detector()
    except HTTPException as exc:
        await websocket.accept()
        await websocket.close(code=status.WS_1011_INTERNAL_ERROR, reason=exc.detail)
        return

    await websocket.accept()
    try:
        while True:
            message = await websocket.receive()
            frame_bytes: Optional[bytes] = None
            if "bytes" in message and message["bytes"] is not None:
                frame_bytes = message["bytes"]
            elif "text" in message and message["text"]:
                # Позволяем отправлять ping/pong текстом.
                if message["text"].lower() == "ping":
                    await websocket.send_text("pong")
                continue

            if not frame_bytes:
                continue

            try:
                frame = decode_image(frame_bytes)
            except ValueError:
                await websocket.send_text("invalid_frame")
                continue

            annotated, _ = await asyncio.to_thread(detector_instance.annotate, frame)
            ok, buffer = cv2.imencode(".jpg", annotated)
            if not ok:
                await websocket.send_text("encode_error")
                continue
            await websocket.send_bytes(buffer.tobytes())
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected")
