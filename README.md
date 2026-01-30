# Dog Muzzle Backend

FastAPI-бекенд, который загружает предобученную модель для определения наличия намордника у собаки. Поддерживаются три сценария:

1. **Фото** — загрузить изображение и получить список bounding-box + confidence score для каждой собаки.
2. **Видео** — отправить видео и получить размеченный mp4 файл, где каждый кадр содержит подпись.
3. **WebSocket-стрим** — отправлять кадры с камеры и получать обратно поток размеченных кадров в реальном времени.

## Быстрый старт

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Перед запуском поместите веса модели в `models/best.pt` или укажите путь через переменную среды `MODEL_PATH`. Веса должны поддерживаться библиотекой [Ultralytics YOLO](https://docs.ultralytics.com/).

Дополнительные переменные:

- `CONFIDENCE_THRESHOLD` — минимальный confidence (по умолчанию 0.25).
- `NMS_THRESHOLD` — IoU-порог Non-Maximum Suppression (по умолчанию 0.5).
- `DOG_LABELS` — список лейблов, считающихся просто собакой (по умолчанию `["dog"]`).
- `DOG_NOMUZZLE_LABELS` — лейблы “без намордника”.
- `DOG_MUZZLE_LABELS` — лейблы “с намордником”.
- `CONF_THRESHOLD_DEFAULT` — минимальный порог для статистики (по умолчанию 0.25).
- `LOW_CONF_THRESHOLD` — порог “низкой уверенности” (по умолчанию 0.6).
- `SMALL_DOG_AREA_THR` — нормализованная площадь для маленькой собаки (по умолчанию 0.02).
- `DATABASE_URL` — строка подключения к БД (по умолчанию `sqlite:///app.db`).
- `DEVICE` — `cpu`, `cuda`, `cuda:0` и т.д.
- `MAX_VIDEO_FRAMES` — ограничение на количество обрабатываемых кадров (0 = весь файл).

## Endpoint'ы

Подробный контракт, согласованный с фронтендом, описан в `backend.md`. Ниже — краткое описание основных ручек.

### `POST /detect/image`
`multipart/form-data` с полем `image`. Возвращает JSON:

```json
{
  "request_id": "4e0680a9-1a8e-4e7f-8ddf-2c019e04e781",
  "detections": [
    {
      "label": "dog_nomuzzle",
      "confidence": 0.91,
      "x_min": 123,
      "y_min": 77,
      "x_max": 344,
      "y_max": 280
    }
  ],
  "stats": {
    "dogs_total": 1,
    "dogs_nomuzzle": 1,
    "dogs_muzzle": 0,
    "nomuzzle_rate": 1.0,
    "conf_mean_nomuzzle": 0.91,
    "conf_median_nomuzzle": 0.91,
    "low_conf_nomuzzle_count": 0,
    "bbox_area_median_dog": 0.18,
    "small_dog_count": 0,
    "inference_time_ms": 37.2,
    "status": "success",
    "error_message": null
  }
}
```

### `POST /detect/video`
`multipart/form-data` с полем `video`. В ответе — mp4 файл c нанесёнными прямоугольниками (каждый кадр обрабатывается YOLO). Имя файла: `annotated_<original>.mp4`. Статистика по всем кадрам сохраняется в БД; в заголовках ответа возвращаются `X-Request-Id` (для ручек history) и `X-Processed-Frames`.

### `WS /ws/stream`
WebSocket принимает байтовые сообщения (каждое — JPEG-кадр с камеры) и отправляет обратно JPEG c разметкой. Текстовые сообщения `ping` → `pong`. Пример на JavaScript:

```js
const socket = new WebSocket('ws://localhost:8000/ws/stream');
socket.binaryType = 'arraybuffer';

// Отправка кадра
function sendFrame(blob) {
  blob.arrayBuffer().then(buffer => socket.send(buffer));
}

socket.onmessage = (event) => {
  const blob = new Blob([event.data], { type: 'image/jpeg' });
  // отобразить blob в <img>
};
```

### `GET /api/v1/history`

Возвращает пагинированную историю запросов. Поддерживаются фильтры `from`, `to`, `status`, `source_type`, а также `limit`/`offset`.

### `GET /api/v1/history/{request_id}`

Полная информация по конкретному инференсу. Параметр `include_raw=true` добавляет сырой JSON ответа.

### `GET /api/v1/stats/summary`

Агрегированная статистика за период (по умолчанию последние 7 дней) с блоками `requests`, `dogs`, `performance`.

## Проверка

- Используйте [httpie](https://httpie.io/) или `curl` для изображений: `http -f POST :8000/detect/image image@dog.jpg`.
- Для видео можно воспользоваться `ffmpeg` для записи с камеры, затем отправить файл на `/detect/video`.
- Для WebSocket подойдёт [websocat](https://github.com/vi/websocat) или собственный фронтенд.

## Структура проекта

```
app/
├── config.py           # настройки (путь к модели, пороги и т.п.)
├── main.py             # FastAPI-приложение и хендлеры
├── schemas.py          # Pydantic-схемы ответов
└── services/
    ├── detector.py     # загрузка модели и inference
    └── video.py        # посткадровая обработка видеофайлов
models/
└── best.pt            # веса (не входят в репозиторий)
```
