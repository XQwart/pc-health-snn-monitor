# Итоговый отчёт о выполненной работе: архитектуры «Алтай-2» (Ветка A vs Ветка B)

Настоящий документ фиксирует всё, что было проанализировано, реализовано, обучено и верифицировано для архитектур «Алтай-2» (Ветка A vs Ветка B) на выборке `20-03`.

---

## 1. Цель и аппаратные ограничения

**Задача:** прогнозирование минутных изменений (`deltas`) по `84` телеметрическим датчикам узла `979` кластера M100 на датасете `data/train_test_20-03` (`fit`: `13,369` пар, `val`: `3,341` пар, `test`: `4,531` пар) с исполнением спайковой части в **KNP 2.0** (`knp==2.0.0`, `libknp-cpu-single-threaded-backend.so.2.0.0`) при строгом соблюдении ограничений нейроморфного процессора **«Алтай-2»**:

- тип нейрона: только `AltAILIF` (`AltAILIFPopulation`, 16-битный потенциал `[-32768, 32767]`, смещение `potential_leak` в `[-16384, 16383]`, порог `>= 1`);
- веса синапсов: целые 8-битные магнитуды `[1..255]` со знаком (`+`/`-`, суммарно 9 синаптических операций с пустой операцией);
- ограничение уникальных весов: **не более 4 уникальных значений `|w|`** на каждый постсинаптический нейрон;
- лимиты ядра: `<= 512` нейронов на ядро, `<= 512` входных линий на ядро, `88 КБ` SRAM (`16 КБ` параметры нейронов + `72 КБ` синапсы), `<= 262,144` операций/тик/ядро, частота до `2000 Гц`; прототип чипа — `16` ядер (`8,192` нейрона), полный кристалл — `256` ядер (`131,072` нейрона).

---

## 2. Аудит среды и базовой модели `perceptron_v3`

1. **Среда выполнения KNP 2.0:** использовалось окружение Python 3.14 с `knp==2.0.0`, `numpy==2.5.4`, `pyarrow==26.0.1`, `psutil==7.2.2`, `torch`, `scipy` и бэкендом `libknp-cpu-single-threaded-backend.so.2.0.0`. Подтверждён нативный запуск `AltAILIFPopulation`.
2. **Аудит бейзлайна `runs/perceptron_v3`:**
   - Точность в KNP (`eval_all/summary.json`): `fit mean_mae_ratio = 0.8860`, `val = 0.9798`, `test = 0.9412`.
   - Причины несовместимости с «Алтай-2»: используются нейроны `BLIFATNeuron` (не `AltAILIF`), вещественные веса (`max |w| = 0.772`), а число уникальных `|w|` на нейрон составляет `91 / 184 / 232` (`min / median / max`) при пороге `<= 4`.

---

## 3. Реализованные модули и архитектуры

### 3.1 Аппаратный слой «Алтай-2» — [../src/altai_hardware.py](../src/altai_hardware.py) (`695` строк)
- `quantize_neuron_weights_4w` — понейронное 1D k-means квантование `|w|` до `<= 4` целых магнитуд в `[1..255]` и перевод смещения в целочисленный `potential_leak`.
- `simulate_altai_network` — потактовая целочисленная NumPy-эмуляция `AltAILIF` (утечка `leak_rev`, насыщение `saturate`, сброс, буферизация `delay >= 1`, отслеживание `min_potential` / `max_potential` в 16-битном диапазоне).
- `run_knp_altai_network` — трансляция `AltAINetworkSpec` в KNP (`Network`, `AltAILIFPopulation`, `DeltaSynapseProjection` через `OutputType.EXCITATORY` / `OutputType.INHIBITORY_CURRENT`) и исполнение через `BackendLoader` + `ModelExecutor`.
- `audit_altai_network` — проверка всех аппаратных инвариантов и расчёт числа ядер двумя способами: по формуле из документации KNP 2.0 (`ceil((N/512) * (In/512 + 1))`) и с учётом упаковки `<= 512` нейронов/линий и `88 КБ` SRAM.

---

### 3.2 Ветка A («Чистый Алтай») — [../src/train_pure_altai.py](../src/train_pure_altai.py) (`334` строки)
Чисто спайковая сеть без нейросетей на хосте:
- **Хост:** только детерминированное кодирование каждой минуты через `TelemetryEncoder` (`n_level_neurons=16`, `n_inputs=1391`) и декодирование выходных спайков через `DeltaOutputCode`.
- **Чип «Алтай-2» (2 слоя `AltAILIF`):**
  1. Скрытая популяция временной памяти `leaky` (`build_leaky_spec`): `336` нейронов `AltAILIF` (`2` временные шкалы `(thr=18, leak=-4)` и `(thr=36, leak=-2)` × `2` знака × `84` метрики, `do_not_save=False`, `leak_rev=True`, `w_delta=12`, `1,008` синапсов), интегрирующая поток дельта-спайков прямо на чипе.
  2. Выходная популяция `output`: `384` нейрона `AltAILIF` (`do_not_save=True`), получающая skip-проекцию `input -> output` (`delay=2`) и проекцию `leaky -> output` (`delay=1`) с маской связности `own+deltas+own_leaky` (`176,690` синапсов, `<= 4` уникальных `|w|`).
- **Обучение:** `8` эпох `AdamW` (`BCEWithLogitsLoss`, `lr=5e-3`, `weight_decay=5e-2`) + усреднение весов (SWA), лучший чекпойнт на 7-й эпохе (`59.2 с`), локальные артефакты — в `runs/pure_altai/`.

---

### 3.3 Ветка B («Гибрид Host 1D-CNN + Алтай-2») — [../src/hybrid_model.py](../src/hybrid_model.py), [../src/train_hybrid_altai.py](../src/train_hybrid_altai.py) (`252` строки)
- **Хост-фронтенд (`HybridAltAINet`, `build_hybrid_inputs`):**
  - Входное окно длиной `W = 16` мин формирует по каждому датчику `4` инвариантных к сдвигу признака (`build_hybrid_inputs`): нормированную на `d_mad` минутную дельту, локальную траекторию к моменту `t`, отклонение от скользящего среднего окна и индикатор наличия измерения `obs_mask` с каузальным forward-fill от медианы `fit` (`v_fill`).
  - Общая по датчикам каузальная `1D-CNN` (`Conv1d(4 -> 16, k=3)` -> `Conv1d(16 -> 16, k=3)`), эмбеддинги метрик (`emb_dim=16`) и глобальный контекст (`Linear(336 -> 16)` + `tanh`) сжимаются в `f_m = 24` признака на метрику и квантуются в `b_bits = 3` битовых уровня термометра (`alpha1 = 1.2`, итого `6,048` бинарных входов хоста, по `72` на метрику).
- **SNN-сердцевина на «Алтай-2»:** блочно-разреженный слой `output` (`384` нейрона `AltAILIF`, `25,344` синапсов, `max fan-in = 72`, ровно `4` уникальных `|w|` на нейрон, `max |w| = 34`).
- **Обучение и декодер:**
  - `10` эпох Stage 1 (непрерывный проход, `lr=2e-3`) + `8` эпох Stage 2 (STE-квантование термометра и 4-уровневых весов через `QuantClipSTE` / `quant_w4_ste`, `lr=4e-4`) с аугментацией пропусков датчиков (на `25%` батчей маскируется `15%` метрик). Лучшая эпоха `10` (`110.0 с`).
  - Покомпонентный обучаемый L1-декодер `fit_learnable_decoder` (`BFGS`, строго на `fit`, дающий ровно `0.0` при отсутствии спайков). Локальные артефакты — в `runs/hybrid_altai/`.

---

### 3.4 Офлайн STDP-доадаптация Ветки B — [../src/adapt_hybrid_stdp.py](../src/adapt_hybrid_stdp.py) (`448` строк)
Смоделирован режим адаптации SNN-головы под сдвиг нагрузки (на сплите `val`, без доступа к `test` и без переобучения хост-CNN):
- Реализованы правила `SynapticResourceSTDPDeltaSynapse` (кривая `resource_from_weight` / `weight_from_resource` и коэффициент пластичности `2^(-stability)` из `stdp.h`, `blifat_stdp.h`, `resource_from_weight.h`) и `AdditiveSTDPDeltaSynapse`.
- **Нюанс KNP 2.0 Python wheel:** свойства `SynapticResourceSTDPDeltaSynapseParameters` (`weight`, `rule.*`) объявлены read-only в `resource_stdp_delta.cpp` без сеттеров, а `AdditiveSTDPDeltaSynapseParameters` не экспортирован в Python. Поэтому шаг пластичности выполняется на CPU по формулам KNP, затем веса переквантовываются в `<= 4` уникальных `|w|` без сдвига масштаба потенциала (`requantize_4w_preserve_scale`), а инференс доадаптированной модели верифицируется на реальном бэкенде KNP `AltAILIFPopulation`.
- **Исправление правила дофамина в ходе отладки:** первоначальный вариант с положительным дофамином на верных спайках (`TP`) и перемасштабированием разрушал калиброванные веса (`val`: `0.9270 -> 1.4451`). Переход на векторизованный трёхфакторный сигнал строго по вкладу нейрона в ошибку MAE метрики (`TP` повышает `stability` без сдвига веса, `FP`/`FN` меняют ресурс) и `1` эпоха прохода по `val` (`29.35 с` CPU, `2,136,016` обновлений ресурса) изменили `716` квантованных весов и улучшили `val` (`0.9270 -> 0.9261`). Локальные артефакты сохранены в `runs/hybrid_altai_adapted/`.

---

### 3.5 Единая оценка и 4-блочный бенчмарк — [../src/evaluate_forecaster.py](../src/evaluate_forecaster.py), [../src/compare_runs.py](../src/compare_runs.py)
- `evaluate_forecaster.py` поддерживает все три типа запусков (`legacy_blifat`, `pure_altai`, `hybrid_altai`), прогоняет `SingleThreadedCPUBackend`, сверяет спайки KNP и NumPy (`0` допущенных расхождений) и сохраняет `RUN/eval/`.
- `compare_runs.py --full-report runs/compare_pure_vs_hybrid.md` формирует сводку по 4 критериям, замеряет время CPU в 1 поток (`B=1` и `B=256`) и пиковую память (`tracemalloc`), делит метрики на плавные (`RMSE₀/MAE₀ < 2.5`) и всплески (`>= 2.5`), моделирует пропуски по профилям `data/minute_20-03/node_metric_coverage.csv` и оценивает дрейф на окнах `test` и пост-трейн сегментах 29–31 марта (`2,264` пар).

---

## 4. Сводные результаты верификации в KNP 2.0

### Блок 1. Точность прогноза (`val` и `test`)
Все AltAI-модели прошли проверку `knp_vs_numpy_mismatched_spikes = 0`:

| Модель | Набор | `MAE / MAE(Δ̂=0)` сред. | Медиана | `RMSE / RMSE(Δ̂=0)` сред. | Метрик лучше 0 | Метрик хуже 0 |
|---|---|---:|---:|---:|---:|---:|
| `perceptron_v3` | `val` | `0.9798` | `0.9959` | `0.9893` | `47` | `33` |
| `pure_altai` | `val` | `0.9793` | `0.9860` | `0.9846` | `59` | `21` |
| `hybrid_altai` | `val` | `0.9270` | `0.9472` | `0.9677` | `59` | `22` |
| `hybrid_altai_adapted` | `val` | **`0.9261`** | `0.9535` | **`0.9674`** | `59` | `23` |
| `perceptron_v3` | `test` | `0.9412` | `0.9613` | `0.9509` | `82` | `0` |
| `pure_altai` | `test` | `0.9546` | `0.9633` | `0.9676` | `82` | `1` |
| `hybrid_altai` | `test` | **`0.9176`** | **`0.9136`** | **`0.9524`** | `78` | `4` |
| `hybrid_altai_adapted` | `test` | `0.9177` | `0.9136` | `0.9524` | `78` | `4` |

*(Примечание: на `hybrid_altai` без обучаемого декодера, с базовым `DeltaOutputCode`, получено `0.9442` на `val` и `0.9314` на `test`.)*

- **Плавные ряды (`36` метрик) vs всплески (`48` метрик):**
  - `pure_altai` (`test`): плавные `0.9656` (`MAE ratio`), всплески `0.9463`.
  - `hybrid_altai` (`test`): плавные **`0.8858`** (`-7.98` п.п. к Ветке A; CPU ядра: `0.875` против `0.971`), всплески `0.9415`. На спокойных минутах (`<= Q75`, `3,398` мин) `hybrid_altai` даёт `0.9201` против `0.9894` у `pure_altai`.

### Блок 2. Аппаратный бюджет «Алтай-2»

| Модель | Нейрон | Совм. | Нейронов | Синапсов | Уник. `|w|` (`min/med/max`) | `max |w|` | Потенциал на `test` | Тики / задержка | Ядер (форм. / упак.) | Прототип `<=16` |
|---|---|---|---:|---:|---|---:|---|---|---:|---|
| `perceptron_v3` | `BLIFATNeuron` | **Нет** | `384` | `195,724` | `91 / 184 / 232` | `0.772` | — | `1` (`0.5 мс`) | `3 / 3` | Нет |
| `pure_altai` | `AltAILIF` | **Да** | `720` | `177,698` | `1 / 4 / 4` | `32` | `[-2548..647]` | `1` (`1.0 мс`) | `5 / 10` | **Да** |
| `hybrid_altai` | `AltAILIF` | **Да** | `384` | `25,344` | `4 / 4 / 4` | `34` | `[-1013..450]` | `1` (`0.5 мс`) | `10 / 12` | **Да** |
| `hybrid_altai_adapted` | `AltAILIF` | **Да** | `384` | `25,327` | `4 / 4 / 4` | `34` | `[-1012..450]` | `1` (`0.5 мс`) | `10 / 12` | **Да** |

### Блок 3. Стоимость хоста (CPU 1 поток и RAM)

| Характеристика | Ветка A (`pure_altai` хост) | Ветка B (`hybrid_altai` хост) |
|---|---:|---:|
| Время CPU, потоковый режим `B=1` | `3.169 мс / узел / мин` | `0.957 мс / узел / мин` |
| Время CPU, батч `256` мин | `95.09 мс` (`0.3714 мс/узел`) | `76.09 мс` (`0.2972 мс/узел`) |
| Пик аллокаций Python (`tracemalloc`) | `0.23 МБ` | `9.70 МБ` |
| Размер весов и состояния на 1 узел | `32.7 КБ` | `49.1 КБ` |
| Пропускная способность 1 ядра CPU при шаге `60 с` | `~18,931` узлов | `~62,673` (поток) / `~201,856` (батч) |

### Блок 4. Устойчивость к пропускам и временному дрейфу
- **Пропуски датчиков (моделирование пачечных пропусков по профилям `node_metric_coverage.csv` на `test`, т.к. сырые ряды в parquet есть только для узла `979`):**
  - `node_857` (`10%`): `pure_altai = 0.9636` (`+0.0090`), `hybrid_altai = 0.9346` (`+0.0170`).
  - `node_73` (`15%`): `pure_altai = 0.9696` (`+0.0151`), `hybrid_altai = 0.9417` (`+0.0241`).
  - `severe_30` (`30%`): `pure_altai = 0.9779` (`+0.0233`), `hybrid_altai = 0.9630` (`+0.0454`).
  - `severe_50` (`50%`): `pure_altai = 0.9852` (`+0.0307`), `hybrid_altai = 0.9790` (`+0.0614`).
  Во всех сценариях Ветка B остаётся точнее по абсолютному `MAE ratio`, хотя её относительная деградация от чистой базы выше.
- **Дрейф по времени (`test` и пост-трейн 29–31 марта, `4` сегмента, `2,264` пар):**
  - `test Q1 -> Q4`: `pure_altai` `0.9577 -> 0.9545`, `hybrid_altai` `0.9115 -> 0.9210`, `hybrid_altai_adapted` `0.9116 -> 0.9206`.
  - Пост-трейн (29–31 марта): `pure_altai = 0.9671`, `hybrid_altai = 0.9398`, `hybrid_altai_adapted = 0.9395`.

---

## 5. Перечень созданных и обновлённых файлов

### Исходный код ([../src/](../src/))
- [`../src/altai_hardware.py`](../src/altai_hardware.py) — аппаратные ограничения, 4w-квантователь, эмулятор, KNP-раннер для `AltAILIF` и аудит ядер.
- [`../src/train_pure_altai.py`](../src/train_pure_altai.py) — обучение Ветки A (`pure_altai`).
- [`../src/hybrid_model.py`](../src/hybrid_model.py) — хост-CNN `HybridAltAINet`, построитель окон `build_hybrid_inputs`, экспорт `AltAINetworkSpec` и декодер.
- [`../src/train_hybrid_altai.py`](../src/train_hybrid_altai.py) — двухэтапное STE-обучение Ветки B (`hybrid_altai`) и обучение L1-декодера на `fit`.
- [`../src/adapt_hybrid_stdp.py`](../src/adapt_hybrid_stdp.py) — офлайн CPU-доадаптация `SynapticResourceSTDPDeltaSynapse` / `AdditiveSTDPDeltaSynapse` и переквантование в 4 уровня.
- [`../src/evaluate_forecaster.py`](../src/evaluate_forecaster.py) — единая верификация `legacy_blifat`, `pure_altai` и `hybrid_altai` в реальном бэкенде KNP.
- [`../src/compare_runs.py`](../src/compare_runs.py) — сравнение моделей, аудит чипа, замер хост-ресурсов, тесты на пропуски/дрейф и генерация отчёта.

### Локальные артефакты экспериментов (`runs/`, исключены из Git)
- `runs/pure_altai/` (`altai_spec.npz`, `run.json`, `altai_audit.json`, `history.csv`, `eval/summary.json`)
- `runs/hybrid_altai/` (`hybrid_host.pt`, `altai_spec.npz`, `run.json`, `altai_audit.json`, `history.csv`, `eval/summary.json`)
- `runs/hybrid_altai_adapted/` (`altai_spec.npz`, `stdp_adaptation_report.json`, `run.json`, `eval/summary.json`)
- `runs/compare_pure_vs_hybrid.md`, `runs/compare_pure_vs_hybrid.csv`, `runs/compare_pure_vs_hybrid_groups.csv`

---

## 6. Команды воспроизведения

```bash
export KNP_CPU_BACKEND="/path/to/libknp-cpu-single-threaded-backend.so.2.0.0"

# 1. Обучение Ветки A (Pure AltAI-2) и Ветки B (Hybrid Host + AltAI-2)
python packages/knp_forecast/src/train_pure_altai.py --data data/train_test_20-03 --output runs/pure_altai
python packages/knp_forecast/src/train_hybrid_altai.py --data data/train_test_20-03 --output runs/hybrid_altai

# 2. Офлайн-доадаптация SNN-головы на val через SynapticResourceSTDPDeltaSynapse
python packages/knp_forecast/src/adapt_hybrid_stdp.py --source-run runs/hybrid_altai --output runs/hybrid_altai_adapted --adapt-split val --stdp-rule synaptic_resource --epochs 1

# 3. Верификация всех веток в реальном бэкенде KNP SingleThreadedCPUBackend
python packages/knp_forecast/src/evaluate_forecaster.py --run runs/pure_altai --splits val test --overwrite
python packages/knp_forecast/src/evaluate_forecaster.py --run runs/hybrid_altai --splits val test --overwrite
python packages/knp_forecast/src/evaluate_forecaster.py --run runs/hybrid_altai_adapted --splits val test --overwrite

# 4. Полный 4-блочный бенчмарк и генерация runs/compare_pure_vs_hybrid.md
python packages/knp_forecast/src/compare_runs.py --runs runs/perceptron_v3 runs/pure_altai runs/hybrid_altai runs/hybrid_altai_adapted --output runs/compare_pure_vs_hybrid --splits val test --full-report runs/compare_pure_vs_hybrid.md
```
