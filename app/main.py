from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import tempfile
from dataclasses import asdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from time import perf_counter
from typing import Optional
from uuid import uuid4

import cv2
from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.config import Settings, get_settings
from app.db import (
    HistoryFilters,
    get_request,
    get_summary,
    init_db,
    list_history,
    save_inference_request,
)
from app.schemas import (
    BoundingBoxSchema,
    DetectionStatsSchema,
    HistoryDetailResponse,
    HistoryItemSchema,
    HistoryListResponse,
    ImageDetectionsResponse,
    StatsSummaryResponse,
)
from app.services.detector import BoundingBox, MuzzleDetector, decode_image
from app.services.video import annotate_video_file
from app.stats import compute_stats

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
    init_db(settings.database_url)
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


def _date_to_utc(value: Optional[date], *, end_of_day: bool) -> Optional[datetime]:
    if value is None:
        return None
    target_time = time.max if end_of_day else time.min
    return datetime.combine(value, target_time, tzinfo=timezone.utc)


def _normalize_filter_value(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    normalized = value.strip().lower()
    if normalized == "all":
        return None
    return value


def _history_item_from_model(entry) -> HistoryItemSchema:
    return HistoryItemSchema(
        id=entry.id,
        created_at=entry.created_at,
        source_type=entry.source_type,
        filename=entry.filename,
        dogs_total=entry.dogs_total,
        dogs_nomuzzle=entry.dogs_nomuzzle,
        dogs_muzzle=entry.dogs_muzzle,
        nomuzzle_rate=entry.nomuzzle_rate,
        inference_time_ms=entry.inference_time_ms,
        status=entry.status,
    )


def _history_detail_from_model(entry, include_raw: bool) -> HistoryDetailResponse:
    payload = {
        "id": entry.id,
        "created_at": entry.created_at,
        "source_type": entry.source_type,
        "filename": entry.filename,
        "content_hash": entry.content_hash,
        "conf_threshold": entry.conf_threshold,
        "image_width": entry.image_width,
        "image_height": entry.image_height,
        "dogs_total": entry.dogs_total,
        "dogs_nomuzzle": entry.dogs_nomuzzle,
        "dogs_muzzle": entry.dogs_muzzle,
        "nomuzzle_rate": entry.nomuzzle_rate,
        "conf_mean_nomuzzle": entry.conf_mean_nomuzzle,
        "conf_median_nomuzzle": entry.conf_median_nomuzzle,
        "low_conf_nomuzzle_count": entry.low_conf_nomuzzle_count,
        "bbox_area_median_dog": entry.bbox_area_median_dog,
        "small_dog_count": entry.small_dog_count,
        "inference_time_ms": entry.inference_time_ms,
        "status": entry.status,
        "error_message": entry.error_message,
    }
    if include_raw:
        payload["raw_result_json"] = entry.raw_result_json
    return HistoryDetailResponse(**payload)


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

    height, width = frame.shape[:2]
    start_time = perf_counter()
    boxes = await asyncio.to_thread(detector_instance.detect, frame)
    inference_time_ms = (perf_counter() - start_time) * 1000

    detection_schemas = _box_to_schema(boxes)
    stats_payload = compute_stats(
        detection_schemas,
        image_width=width,
        image_height=height,
        conf_threshold=settings.confidence_threshold,
        config=settings,
    )
    stats_payload.update(
        inference_time_ms=inference_time_ms,
        status="success",
        error_message=None,
    )

    stats_schema = DetectionStatsSchema(**stats_payload)
    request_id = str(uuid4())
    response = ImageDetectionsResponse(
        request_id=request_id,
        detections=detection_schemas,
        stats=stats_schema,
    )

    content_hash = hashlib.sha256(payload).hexdigest()
    raw_json = response.model_dump_json()

    try:
        await run_in_threadpool(
            save_inference_request,
            request_id=request_id,
            source_type="image",
            filename=image.filename,
            content_hash=content_hash,
            conf_threshold=settings.confidence_threshold,
            image_width=width,
            image_height=height,
            stats=stats_schema.model_dump(),
            inference_time_ms=inference_time_ms,
            status="success",
            error_message=None,
            raw_result_json=raw_json,
        )
    except Exception:
        logger.exception("Не удалось сохранить историю инференса.")

    return response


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
    hasher = hashlib.sha256()
    with tempfile.NamedTemporaryFile(delete=False, suffix=file_suffix) as input_tmp:
        while chunk := await video.read(4 * 1024 * 1024):
            input_tmp.write(chunk)
            hasher.update(chunk)
        input_path = Path(input_tmp.name)

    output_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    output_path = Path(output_tmp.name)
    output_tmp.close()

    collected_boxes: list[BoundingBoxSchema] = []

    def collect_boxes(detections: list[BoundingBox]) -> None:
        collected_boxes.extend(_box_to_schema(detections))

    start_time = perf_counter()
    try:
        processed_frames, fps, frame_width, frame_height = await asyncio.to_thread(
            annotate_video_file,
            detector_instance,
            input_path,
            output_path,
            settings.max_video_frames,
            collect_boxes,
        )
    finally:
        _cleanup_file(input_path)
    inference_time_ms = (perf_counter() - start_time) * 1000

    background_tasks.add_task(_cleanup_file, output_path)
    safe_name = f"annotated_{Path(video.filename).stem}.mp4"
    stats_payload = compute_stats(
        collected_boxes,
        image_width=frame_width,
        image_height=frame_height,
        conf_threshold=settings.confidence_threshold,
        config=settings,
    )
    stats_payload.update(
        inference_time_ms=inference_time_ms,
        status="success",
        error_message=None,
    )
    if processed_frames > 0:
        for field in ("dogs_total", "dogs_nomuzzle", "dogs_muzzle"):
            value = stats_payload.get(field)
            if value is not None:
                stats_payload[field] = int(round(value / processed_frames))
    stats_schema = DetectionStatsSchema(**stats_payload)
    request_id = str(uuid4())

    raw_payload = {
        "request_id": request_id,
        "filename": video.filename,
        "processed_frames": processed_frames,
        "fps": fps,
        "stats": stats_schema.model_dump(),
    }
    raw_json = json.dumps(raw_payload)

    try:
        await run_in_threadpool(
            save_inference_request,
            request_id=request_id,
            source_type="video",
            filename=video.filename,
            content_hash=hasher.hexdigest(),
            conf_threshold=settings.confidence_threshold,
            image_width=frame_width,
            image_height=frame_height,
            stats=stats_schema.model_dump(),
            inference_time_ms=inference_time_ms,
            status="success",
            error_message=None,
            raw_result_json=raw_json,
        )
    except Exception:
        logger.exception("Не удалось сохранить историю инференса для видео.")

    response = FileResponse(
        path=str(output_path),
        filename=safe_name,
        media_type="video/mp4",
    )
    response.headers["X-Request-Id"] = request_id
    response.headers["X-Processed-Frames"] = str(processed_frames)
    return response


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


@app.get(
    "/api/v1/history",
    response_model=HistoryListResponse,
    summary="Получить историю запросов инференса.",
)
async def history_list(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    date_from: Optional[date] = Query(None, alias="from"),
    date_to: Optional[date] = Query(None, alias="to"),
    status_filter: Optional[str] = Query(None, alias="status"),
    source_type: Optional[str] = Query(None),
) -> HistoryListResponse:
    filters = HistoryFilters(
        date_from=_date_to_utc(date_from, end_of_day=False),
        date_to=_date_to_utc(date_to, end_of_day=True),
        status=_normalize_filter_value(status_filter),
        source_type=_normalize_filter_value(source_type),
    )
    total, entries = await run_in_threadpool(list_history, filters, limit, offset)
    items = [_history_item_from_model(entry) for entry in entries]
    return HistoryListResponse(total=total, items=items)


@app.get(
    "/api/v1/history/{request_id}",
    response_model=HistoryDetailResponse,
    summary="Получить подробности конкретного инференса.",
)
async def history_detail(
    request_id: str,
    include_raw: bool = Query(False),
) -> HistoryDetailResponse:
    entry = await run_in_threadpool(get_request, request_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Запрос не найден.")
    return _history_detail_from_model(entry, include_raw)


@app.get(
    "/api/v1/stats/summary",
    response_model=StatsSummaryResponse,
    summary="Агрегированная статистика за период.",
)
async def stats_summary(
    date_from: Optional[date] = Query(None, alias="from"),
    date_to: Optional[date] = Query(None, alias="to"),
    source_type: Optional[str] = Query(None),
) -> StatsSummaryResponse:
    today_utc = datetime.now(timezone.utc).date()
    resolved_to_date = date_to or today_utc
    default_from_date = resolved_to_date - timedelta(days=6)
    resolved_from_date = date_from or default_from_date
    if resolved_from_date > resolved_to_date:
        resolved_from_date = resolved_to_date

    filters = HistoryFilters(
        date_from=_date_to_utc(resolved_from_date, end_of_day=False),
        date_to=_date_to_utc(resolved_to_date, end_of_day=True),
        source_type=_normalize_filter_value(source_type),
    )
    summary = await run_in_threadpool(get_summary, filters)
    return StatsSummaryResponse(
        period={"from": resolved_from_date, "to": resolved_to_date},
        requests=summary["requests"],
        dogs=summary["dogs"],
        performance=summary["performance"],
    )
