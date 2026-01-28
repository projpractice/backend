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
- `DEVICE` — `cpu`, `cuda`, `cuda:0` и т.д.
- `MAX_VIDEO_FRAMES` — ограничение на количество обрабатываемых кадров (0 = весь файл).

## Endpoint'ы

### `POST /detect/image`
`multipart/form-data` с полем `image`. Возвращает JSON:

```json
{
  "detections": [
    {
      "label": "muzzle",
      "confidence": 0.91,
      "x_min": 123,
      "y_min": 77,
      "x_max": 344,
      "y_max": 280
    }
  ]
}
```

### `POST /detect/video`
`multipart/form-data` с полем `video`. В ответе — mp4 файл c нанесёнными прямоугольниками (каждый кадр обрабатывается YOLO). Имя файла: `annotated_<original>.mp4`.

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
