# HTTP-сервис KNP

Сервис прогноза температуры CPU на минуту вперёд для гибридной v2. CNN работает через ONNX Runtime, спайковое ядро — в KNP, декодер — в NumPy. PyTorch в контейнере не нужен. Обучение и пакетная оценка остаются в [`packages/knp_forecast/`](../packages/knp_forecast/).

## Запуск

Если корневого `.env` ещё нет, скопируйте в него [`.env.example`](../.env.example). Положите экспорт из `train_m100_hybrid_v2.py` в `runs/m100_cpu_hybrid_v2/` или укажите другую папку в `KNP_MODEL_HOST_DIR` в `.env`. Для сервиса нужны четыре файла: `run.json`, `hybrid_host.onnx`, `altai_spec.npz` и `hybrid_host_meta.npz`. Папка не включается в образ и монтируется только для чтения.

Из корня репозитория:

```bash
docker compose up --build -d knp-inference
curl -fsS http://127.0.0.1:8001/health
```

Адрес с хоста — `http://127.0.0.1:8001` (порт `KNP_HOST_PORT`), из сети Compose — `http://knp-inference:8001`. Остальные параметры — в [`.env.example`](../.env.example). Если `KNP_RUNTIME_IMAGE` пуст, используется образ из [Dockerfile](Dockerfile).

## Маршруты API

Для обоих `POST` указывайте `Content-Type: application/json`.

### `GET /health` — готовность сервиса

Тело запроса не нужно. **Ответ `200 OK`:**

```json
{
  "status": "ok",
  "model_name": "knp_snn",
  "model_version": "snn-m100-apr2022-hybrid-v2",
  "ready": true
}
```

### `POST /predict` — прогноз на следующую минуту

**Запрос:** один замер на устройство за минуту.

```json
{
  "device_id": "pc2",
  "timestamp": "2026-11-07T09:35:00Z",
  "features": {
    "cpu_temp_c": 88.0,
    "cpu_temp_rel_c": 38.6,
    "cpu_util_pct": 40.0,
    "mem_used_pct": 32.0
  },
  "history_reset": false
}
```

- Обязательны `device_id`, `timestamp` с часовым поясом и `features.cpu_temp_c` в °C.
- `cpu_temp_rel_c` — `T − T_base` после калибровки; для известных узлов M100 сервис может взять `T_base` из модели. `cpu_util_pct` и `mem_used_pct` — проценты (`40.0` означает 40%). Недоступный признак можно опустить или передать как `null`.
- `history_reset: true` очищает историю устройства перед прогнозом; поле можно опустить.

**Ответ `200 OK`:**

```json
{
  "device_id": "pc2",
  "timestamp": "2026-11-07T09:35:00Z",
  "target_timestamp": "2026-11-07T09:36:00Z",
  "pred_cpu_temp_c": 88.4,
  "pred_gpu_temp_c": null,
  "model_name": "knp_snn",
  "model_version": "snn-m100-apr2022-hybrid-v2",
  "inference_ms": 2.1
}
```

`pred_cpu_temp_c` — прогноз температуры в °C, **не дельта**. `target_timestamp` — на минуту позже `timestamp`; `pred_gpu_temp_c` всегда `null`.

### `POST /reset` — сброс истории устройства

**Запрос:**

```json
{"device_id": "pc2"}
```

**Ответ `200 OK`:**

```json
{"status": "ok", "device_id": "pc2"}
```

**Ошибки API:** `422` — некорректное тело запроса; `409` — запрос не продвигает время и не повторяет последний замер; `503` — ошибка инференса.

Сервис ведёт отдельное 16-минутное окно для каждого устройства. Разрыв минутной последовательности начинает новое окно. Пропуск признака заполняется последним наблюдением или значением из `run.json`, при этом маска пропуска сохраняется.

## Тесты

```bash
python -m pip install numpy==2.5.4 -r knp_inference/requirements.txt
PYTHONPATH=knp_inference:packages/knp_forecast/src python -m unittest discover -s knp_inference/tests -v
```
