# Нативное обучение классификатора силы нагрева в KNP CPU — отчёт по этапам 0–5

## Итог

Прототип нативного обучения в KNP CPU собран и воспроизводимо запущен на
`data/train_test_20-03`:

- пластичные веса `memory -> class_head` реально изменяются внутри KNP
  single-threaded CPU backend;
- веса до/после/по эпохам сохранены;
- teacher активен только на обучении, на `cal/val/test` учитель и пластичность
  отключены;
- качество без учителя выше нулевого baseline на `cal`, `val`, `test`;
- KNP CPU, эталонный NumPy-расчёт и проверка сброса дают 0 расхождений;
- аппаратный аудит явно показывает, что float-веса KNP не готовы к выгрузке на
  AltAI-2 без отдельной квантизации/калибровки;
- после пост-тренировочной квантизации головы получен `altai_spec.npz`,
  прошедший аппаратный аудит (340 нейронов, 2952 синапса, 4 уникальных
  модуля веса на нейрон, fan-in <= 512, 2 ядра); KNP CPU exported graph ==
  NumPy spec == quantized readout, 0 расхождений;
- проверка на физическом AltAI **не выполнялась** (оборудования/бэкенда в
  рабочем окружении нет).

Версия KNP: **2.0.0**. Бэкенд:
`docker/runtime/bin/libknp-cpu-single-threaded-backend.so.2.0.0`
(`SingleThreadedCPUBackend`, `plasticity_supported() == true`).

## Что проверено в KNP и GitHub

- В KNP 2.0 нет отдельного supervised/label-aware API обучения.
- Подтверждён штатный механизм из `examples/mnist-learn/models/altai`:
  отдельный поток меток → обычные delta-проекции с `OutputType::DOPAMINE`
  и `OutputType::EXCITATORY` → пластичная population.
- Python-обёртка KNP 2.0 не выставляет параметры
  `SynapticResourceSTDPAltAILIFNeuron` и не читает обученные веса backend.
  Поэтому используется C++ helper, который работает **только через KNP API**
  (создание сети, шаги backend, `synchronization::get_network_copy`) и не
  меняет веса сам.
- Проверены GitHub-ветки `KasperskyLab/knp`: `master` (2.5.0), `release_fix`,
  `artiomn-patch-1`; теги `v2.0.0`, `v1.0.0`. Отдельной beta-ветки и готового
  supervised-API нет даже в `master`; учитель там по-прежнему реализован через
  DOPAMINE/EXCITATORY-проекции. Открытые issue #240/#244 касаются как раз
  ограничений Python bindings.
- В KNP 2.0 обнаружена и обойдена проблема `ModelLoader::init_channels`
  (issue #146): разные input/output channel UID могут попасть в один
  unordered-bucket, и один генератор/канал теряется. Helper использует один
  общий входной канал (входные линии + teacher-линии со смещением) и один
  общий выходной канал (голова + память, различаются по sender UID).

## Цель и разметка

- Цель: `delta_cpu_temp(t) = cpu_temp_c(t+1) - cpu_temp_c(t)`, где
  `cpu_temp_c` — среднее по 32 доступным датчикам ядер CPU
  (`p0_core*_temp`, `p1_core*_temp`).
- Границы классов: `0.5 / 1.5 / 3.0 / 6.0 °C`.
- Класс 4 (`>= 6 °C`) не объединялся с классом 3: на `fit` 74 окна, на `cal` 22.
- Разбиение train по времени: `fit` — первые 60%, `cal` — следующие 20%,
  `val` — последние 20%; `test` — внешний holdout.
- Encoder: Revised Carry, 1289 линий, обучен на `fit+cal` (первые 13370 строк
  train), `val/test` не использовались. Получен точный словарь сохранённого
  Revised Carry (`encoder.json`).

Распределение классов:

| Split | 0 | 1 | 2 | 3 | 4 | всего |
|---|---:|---:|---:|---:|---:|---:|
| fit | 9121 | 641 | 114 | 76 | 74 | 10026 |
| cal | 3024 | 242 | 33 | 21 | 22 | 3342 |
| val | 3146 | 170 | 20 | 3 | 2 | 3341 |
| test | 4231 | 226 | 32 | 21 | 21 | 4531 |

## Архитектура

```text
1289 входных линий TelemetryEncoder
        |
        v  fixed DeltaSynapse, 1608 синапсов
336 AltAILIF памяти (4 на метрику, только свои delta-линии, do_not_save=False)
        |
        v  SynapticResourceSTDPDeltaSynapse (пластичная проекция)
4 AltAILIF-головы (do_not_save=True, integer activation thresholds)
```

- Память фиксирована; её веса не обучаются.
- Голова обучается внутри KNP CPU. Учитель во время обучения:
  - DOPAMINE-проекция с задержкой 2 такта: положительный сигнал только для
    teacher-битов, равных 1;
  - EXCITATORY-проекция с задержкой 2 такта: реализована через
    `SynapticResourceSTDPDeltaSynapse` с узким фиксированным диапазоном
    `w_min/w_max`, чтобы KNP не помечал спайк как forcing и не подавлял
    Hebbian-часть локального правила.
- Локальное правило: для активных недавних `memory -> head` синапсов
  `teacher=1` даёт `DOPAMINE + d_h`, `teacher=0` даёт `d_h`. `d_h` выбран
  пропорционально частоте положительного бита на `fit`:
  `d_h[j] = -p_bits[j] * D`, что компенсирует дисбаланс классов.
- Во время `eval` teacher выключен (`teacher_enabled=false`), вызывается
  `stop_learning()`, веса заморожены.
- Целочисленные пороги головы выбираются только на `cal` по потенциалам
  `memory_spikes @ weights` и фиксируются перед финальным KNP-прогоном.

Параметры обучения: `D = 0.005`, `w_min=-1`, `w_max=1`, начальные веса `0`,
`dopamine_plasticity_period=10`, `dopamine_plasticity_time=10`, `d_u=0`,
`stability_change_parameter=0`, 5 эпох, seed `0`.

## Этап 0 — минимальная проверка KNP API

Скрипт: `packages/knp_forecast/src/run_native_stage0.py`
Артефакт: `runs/knp_native_stage0/stage0_report.json`

Проверено на минимальной сети 2 нейрона памяти + 2 пластичных нейрона головы:

| Проверка | Результат |
|---|---|
| backend загружен, plasticity supported | да |
| вес изменился внутри KNP | да (`0.5 → 0.664185`, max Δ `0.164185`) |
| teacher=1 усиливает, teacher=0 ослабляет | да |
| teacher-канал влияет на пластичность | да |
| `stop_learning()` замораживает веса | да |
| save/load весов | да |
| teacher-спайк и выход после reload | да (`[1, 1]` → после обучения `[1, 0]`) |

Все 9 проверок `ok=true`.

## Этап 1 — бинарный порог `delta_cpu_temp >= 3 °C`

Запуск:

```bash
.venv-knp/bin/python packages/knp_forecast/src/train_native_classifier.py \
  --stage 1 --output runs/knp_native_classifier_stage1 --epochs 5
```

Выбрана эпоха 2 по F1 на `cal`, порог головы `[3]`, изменено 336/336
пластичных синапсов.

| Split | F1 | Accuracy | Predict rate | Target rate | Zero baseline F1 |
|---|---:|---:|---:|---:|---:|
| cal | 0.3871 | 0.9716 | 0.0335 | 0.0129 | 0.0 |
| val | 0.0435 | 0.9868 | 0.0123 | 0.0015 | 0.0 |
| test | 0.3537 | 0.9790 | 0.0232 | 0.0093 | 0.0 |

На `val` всего 5 положительных окон, поэтому F1 низкий, но выше нулевого
baseline. На `test` F1 0.354.

## Этап 2 — четыре ordinal-бита

Запуск:

```bash
.venv-knp/bin/python packages/knp_forecast/src/train_native_classifier.py \
  --stage 2 --output runs/knp_native_classifier_stage2 --epochs 5
```

Выбрана эпоха 5 по macro-F1 на `cal`, пороги головы `[6, 10, 15, 7]`,
изменено 1344/1344 пластичных синапсов.

| Split | Macro-F1 | Class acc | Нулевой baseline macro-F1 | Invalid codes |
|---|---:|---:|---:|---:|
| cal | 0.3897 | 0.8360 | 0.1900 | 0.0000 |
| val | 0.3099 | 0.9249 | 0.1940 | 0.0000 |
| test | 0.2887 | 0.8506 | 0.1932 | 0.0000 |

Class F1 на test: `[0.925, 0.092, 0.167, 0.171, 0.089]`; на val:
`[0.964, 0.110, 0.075, 0.0, 0.400]`; на cal:
`[0.918, 0.250, 0.250, 0.318, 0.213]`.
Некорректных ordinal-кодов на `cal/val/test` не обнаружено.


## Дополнительный вариант памяти: готовый leaky-слой из Revised Carry export

Дополнительно проверен вариант, где вместо собственной детерминированной
памяти используется **готовый 336-нейронный leaky-слой из проверенного экспорта
`runs/pure_altai_84_v2_revised_carry/altai_spec.npz`**:

- 336 AltAILIF-нейронов, 1608 фиксированных синапсов `input -> leaky`;
- пороги/утечки из экспорта, `negative_activation_threshold=1415`,
  `leak_rev=true`, `do_not_save=false`;
- encoder проверен на точное совпадение с `encoder.json` экспорта;
- по-прежнему обучается только `memory -> class_head` внутри KNP CPU.

Запуск:

```bash
.venv-knp/bin/python packages/knp_forecast/src/train_native_classifier.py \
  --stage 2 --output runs/knp_native_classifier_stage2_revised_memory \
  --epochs 5 --memory-source revised_carry
```

| Вариант stage 2 | cal macro-F1 | val macro-F1 | test macro-F1 | test class acc | test invalid |
|---|---:|---:|---:|---:|---:|
| Детерминированная память v1 | 0.3897 | **0.3099** | 0.2887 | 0.8506 | 0.0000 |
| Память из Revised Carry export | 0.3769 | 0.2261 | **0.2924** | **0.8784** | 0.0007 |

Оба варианта дают качество выше нулевого baseline; готовый leaky-слой немного
лучше на `test`, но слабее на `cal/val`, поэтому основным оставлен
детерминированный вариант, а вариант с Revised Carry сохранён как
воспроизводимая альтернатива (`memory_source.json` в прогоне). Для stage 1
вариант с Revised Carry также проверен
(`runs/knp_native_classifier_stage1_revised_memory`) и оказался хуже
детерминированной памяти: test F1 0.2261 против 0.3537.


## Дополнительный вариант: прямая ветка `input -> class_head`

Проверен вариант из плана «вторая серия»: к основной памяти добавлена
пластичная проекция напрямую от выбранных входных линий к 4 выходам:

```text
1289 входов ──► 336 памяти ──► 4 выхода
       └──── direct skip (176 линий на выход) ────┘
```

- `--skip-fanin 176`: 336 memory-синапсов + 176 skip-синапсов = **512** на
  выходной нейрон (лимит AltAI-2);
- входные линии выбираются только по `fit` (top-176 по модулю корреляции
  Пирсона с каждым teacher-битом);
- skip-проекция — `SynapticResourceSTDPDeltaSynapse`, delay=2, обучается в KNP
  вместе с `memory -> class_head`;
- веса skip сохраняются в `*.skip.f32` и в `knp_*_weights.npz`, метаданные — в
  `direct_skip.json`.

Первый прогон без штрафа за invalid-коды дал на `test` macro-F1 `0.3027`, но
ценой `1.68%` некорректных ordinal-кодов и нулевого F1 бита `b2`.

После добавления штрафа за invalid-коды при выборе порогов
(`invalid_code_penalty=1.0`, objective
`cal macro-F1 - penalty * invalid_code_share`) результат стал таким
(`runs/knp_native_classifier_stage2_direct_skip`, эпоха 3):

| Метрика test | Без штрафа | Со штрафом |
|---|---:|---:|
| Macro-F1 | 0.3027 | **0.2740** |
| Class accuracy | 0.9157 | 0.8932 |
| Bit F1 | [0.333, 0.000, 0.143, 0.289] | [0.314, 0.427, 0.403, 0.306] |
| Invalid code share | 0.0168 | **0.0022** |
| KNP vs NumPy readout mismatches | 0 | 0 |
| Reset check | passed | passed |
| Hardware audit | failed (float weights; fan-in 512 проходит) | failed (float weights; fan-in 512 проходит) |

Штраф действительно починил ordinal-коды: invalid share упал с `1.68%` до
`0.22%`, все четыре бита получили ненулевый F1. Но после этого **преимущество
skip-ветки исчезло**: test macro-F1 `0.2740` ниже, чем у основного варианта
(`0.2887`) и у варианта с Revised Carry (`0.2924`); на `cal/val` тоже ниже.
Значит, первоначальный прирост во многом опирался на невалидные комбинации
битов, а не на устойчивое улучшение признаков.

Поэтому `--skip-fanin` и штраф за invalid-коды сохранены как
воспроизводимые опции/эксперимент, а основной вариант пока остаётся без
skip-ветки.


## Дополнительный вариант: фиксированный скрытый слой (`memory -> hidden -> head`)

Проверен reservoir-вариант из обсуждения: между памятью и головой добавлен
фиксированный слой из 64 AltAILIF-нейронов, который не обучается:

```text
336 памяти -> 64 fixed hidden (fanin 8/16, threshold 2) -> 4 plastic head
```

В KNP по-прежнему обучается только `hidden -> class_head`; teacher-DOPAMINE
приходит на голову, у hidden своей целевой метки нет. Веса `memory -> hidden`
фиксированы (`+1`), по 8 или 16 случайных нейронов памяти на скрытый нейрон,
порог 2.

| Вариант | cal macro-F1 | val macro-F1 | test macro-F1 | test invalid |
|---|---:|---:|---:|---:|
| Без hidden (основной) | **0.3897** | **0.3099** | **0.2887** | 0.0000 |
| hidden 64, fanin 8 | 0.3368 | 0.2280 | 0.2504 | 0.0000 |
| hidden 64, fanin 16 | 0.3590 | 0.2947 | 0.2706 | 0.0099 |

Оба фиксированных hidden-варианта хуже основного по macro-F1 на `test/cal`,
хотя остальные проверки (KNP vs NumPy, reset) прошли. Случайное
co-activation-смешивание теряет часть информации по сравнению с прямым
доступом головы ко всем 336 нейронам памяти. Поэтому фиксированный hidden
не включён в основную модель.

### Обучаемый hidden: staged-обучение в KNP

Дополнительно реализован и проверен обучаемый hidden-слой
(`--hidden-trainable`):

- `memory -> hidden` — пластичная `SynapticResourceSTDPDeltaSynapse`
  (2048/4096 синапсов в зависимости от fanin);
- 64 скрытых нейрона разбиты на 4 группы по 16, каждая группа получает
  teacher-DOPAMINE от соответствующего ordinal-бита;
- этап hidden: hidden forced-current, head заморожен; веса hidden меняются
  внутри KNP;
- этап head: hidden заморожен, teacher включён только на голове, hidden
  работает естественно;
- сохранены `hidden_weight_history.npz`, `hidden_training_log.jsonl`,
  `hidden_weights` в `knp_final_weights.npz`.

Результаты stage 2:

| Вариант | cal macro-F1 | val macro-F1 | test macro-F1 | test invalid |
|---|---:|---:|---:|---:|
| Без hidden (основной) | **0.3897** | **0.3099** | **0.2887** | **0.0000** |
| hidden trainable, fanin 32, D_hidden=0.005 | 0.3573 | 0.2338 | 0.2796 | 0.0132 |
| hidden trainable, fanin 64, D_hidden=0.05, init 0.1 | 0.2978 | 0.2116 | 0.2448 | 0.0033 |

Обучение hidden механически работает: изменились все 2048/4096 скрытых
синапсов, KNP vs NumPy readout — 0 расхождений. Но качество обоих вариантов
хуже основного: сжатие 336 признаков памяти в 64 скрытых нейрона теряет
информацию, а teacher-сигнал по группам битов не даёт достаточной
специализации. Поэтому основным остаётся двухслойный вариант
`memory -> class_head`; обучаемый hidden сохранён как воспроизводимый
эксперимент.

## Этап 3 — перенос обучения на память

Оценка сохранена в `stage3_memory_assessment.json` каждого запуска.
Фиксированная память дала качество выше нулевого baseline на `cal`, `val` и
`test`, поэтому пластичность `input -> memory` в первой версии не
активировалась. Рекомендуемый порядок, если качество потребует доработки:
заморозить голову → обучить память → чередовать память/голову → только затем
совместное обучение.

## Этап 4 — аппаратный аудит и квантизация под AltAI-2

### Нативные float-веса

Артефакт: `hardware_audit.json`.

Проверено: модель нейронов, число нейронов/синапсов, `|w| <= 255`, лимит 4
уникальных модулей веса на нейрон, fan-in <= 512, `potential_leak`,
`activation_threshold`, int16-потенциалы, отсутствие точных нулевых весов.

Результат для нативных весов после KNP CPU STDP:
**`passed=false`**, статус `cpu_prototype_not_altai_ready`.

Причины:

- KNP CPU resource-STDP выдаёт float-веса, а не целые;
- у головы до 321–322 уникальных модулей веса на нейрон при лимите 4.

### Пост-тренировочная квантизация и экспорт `altai_spec.npz`

После обучения выполнена отдельная калибровка этапа 4
(`export_native_altai.py`) без изменения весов во время KNP-тренировки:

- веса головы квантуются по каждому выходу в целые значения до 96;
- на выход выбираются не более 4 уникальных модулей веса;
- пороги головы пересчитываются на `cal` в целых единицах
  (`[908, 2427, 4540, 4216]`);
- память уже целочисленная (`±1/±2`, 1608 синапсов);
- собирается `AltAINetworkSpec` из 2 популяций и 2 проекций:
  340 нейронов, 2952 синапса;
- проверяется аппаратный аудит, KNP CPU и NumPy для экспортированного графа.

Результат квантизованного экспорта:

- `altai_spec_audit.json`: **`passed=true`**,
  `status=altai_hardware_ready`;
  - `max_abs_weight = 88` (<=255);
  - `max_unique_weights_per_neuron = 4`;
  - fan-in: memory 8, head 336 (<=512);
  - потенциалы int16, `potential_leak`/`activation_threshold` в допустимых
    диапазонах;
  - 2 упакованных ядра, помещается в 16 и 256 ядер;
- `altai_spec.npz` экспортирован;
- `quantized_verification.json`: KNP CPU exported spec == NumPy spec ==
  quantized readout на `fit/cal/val/test` — **0 расхождений**;
- `quantization_report.json`: float-веса `[-0.128, 0.625]` → целые
  `[-47, 88]`; на выход 4 модуля веса, ошибка квантизации 0.008–0.036.

Качество после квантизации (`quantized_metrics.json`):

| Split | Float native macro-F1 | Quantized export macro-F1 | Quantized class acc |
|---|---:|---:|---:|
| cal | 0.3897 | **0.3949** | 0.8414 |
| val | 0.3099 | **0.3098** | 0.9261 |
| test | 0.2887 | **0.3055** | 0.8519 |

Квантизация не ухудшила качество: на `test` macro-F1 вырос с 0.2887 до
0.3055, на `val` остался тем же. Для stage 1 квантизованный экспорт также
прошёл аудит: test F1 0.3586 против 0.3537 у float-модели.

`run.json`/`verification.json` обновлены полями `altai_export`,
`altai_spec_exported=true`, `hardware_audit_quantized_passed=true`.

## Этап 5 — проверка

Артефакты: `verification.json`, `reset_check.json`,
`quantized_verification.json`, `altai_spec_audit.json`.

- KNP CPU vs эталонный NumPy readout на спайках памяти KNP (float-модель):
  - `cal`: 0 расхождений бит из 3342;
  - `val`: 0 из 3341;
  - `test`: 0 из 4531.
- Спайки памяти KNP vs NumPy AltAILIF-референс:
  - `cal`: 0 расхождений;
  - `val`: 0;
  - `test`: 0.
- Проверка сброса: результат после явного reset (пересборка backend с теми же
  весами) совпадает с чистым стартом по выходным битам и спайкам памяти
  (0 расхождений); без сброса после другого окна наблюдается 1 отличие
  выходного бита на окне 192 отсчёта, что подтверждает наличие carry-состояния
  и необходимость reset на границах.
- Квантизованный экспорт:
  - KNP CPU exported graph vs NumPy exported graph: **0 расхождений** на
    `fit/cal/val/test`;
  - KNP CPU exported graph vs quantized readout на KNP memory spikes:
    **0 расхождений**;
  - задержка exported KNP CPU eval: ~168–180 мкс/отсчёт (процессный замер);
  - аппаратный аудит: **passed=true**.
- Задержка float native eval-процесса: примерно `240–375 мкс/отсчёт`; тактов
  на прогноз — 1, задержка графа — 2 такта.
- **Физический AltAI: проверка не выполнялась** (`status: not_performed`,
  причина: отсутствует физический AltAI-2/эмулятор в рабочем окружении).
  Экспортированный `altai_spec.npz` является проверенным кандидатом для
  дальнейшей загрузки на AltAI-2, но не заменяет физическую проверку.

## Критерии готовности из плана

| № | Критерий | Статус |
|---:|---|---|
| 1 | хотя бы один вес изменился внутри KNP | выполнено |
| 2 | веса сохранены до/после | выполнено (`knp_initial_weights.npz`, `knp_final_weights.npz`, `weight_history.npz`) |
| 3 | на validation учитель отключён | выполнено |
| 4 | качество без учителя выше нулевого baseline | выполнено (macro-F1 / F1 на cal/val/test) |
| 5 | результат повторяется после загрузки весов | выполнено (save/load + eval, reset check) |
| 6 | PyTorch/NumPy не меняют веса KNP | выполнено (веса меняет только KNP backend; Python только готовит входы/метрики/пороги) |
| 7 | KNP CPU и экспортированный граф дают одинаковые спайки | выполнено для квантизованного экспорта: KNP CPU == NumPy spec == quantized readout, 0 расхождений на fit/cal/val/test; для float-модели KNP CPU == NumPy reference, 0 расхождений |
| 8 | аппаратные ограничения явно проверены | выполнено: native float-аудит отрицательный, аудит квантизованного экспорта `altai_spec.npz` положительный |
| 9 | указано, проходила ли проверка на физическом AltAI | выполнено: не проводилась |
| 10 | перегрев по абсолютной температуре — отдельное правило | учтено в постановке; классификатор прогнозирует силу изменения, не заменяет пороговый детектор |

## Артефакты

Запуски лежат в `runs/` (каталог исключён из git, как и остальные прогоны
репозитория):

- `runs/knp_native_stage0/` — stage 0 отчёт;
- `runs/knp_native_classifier_stage1/` — бинарный этап 1 + квантизованный
  `altai_spec.npz`;
- `runs/knp_native_classifier_stage2/` — основной 4-битный этап 2–5 +
  квантизованный `altai_spec.npz`;
- `runs/knp_native_classifier_stage1_revised_memory/`,
  `runs/knp_native_classifier_stage2_revised_memory/` — вариант памяти из
  Revised Carry export;
- `runs/knp_native_classifier_stage2_direct_skip/` — skip-ветка 176 линий;
- `runs/knp_native_classifier_stage2_hidden64/`,
  `runs/knp_native_classifier_stage2_hidden64_f16/` — фиксированный hidden
  слой 64 нейрона (fanin 8 и 16);
- `runs/knp_native_classifier_stage2_hidden_trainable/`,
  `runs/knp_native_classifier_stage2_hidden_trainable_f64/` — обучаемый
  staged hidden-слой (fanin 32 и 64).

Ключевые файлы каждого прогона: `run.json`, `target_definition.json`,
`encoder.json`, `class_counts.json`, `teacher_config.json`,
`knp_initial_weights.npz`, `knp_final_weights.npz`, `weight_history.npz`,
`train_metrics.json`, `cal_metrics.json`, `val_metrics.json`,
`test_metrics.json`, `knp_training_log.jsonl`, `reset_check.json`,
`hardware_audit.json`, `verification.json`, `stage3_memory_assessment.json`,
`altai_spec.npz`, `altai_spec_audit.json`, `quantization_report.json`,
`quantized_metrics.json`, `quantized_verification.json`, `memory_source.json`,
`direct_skip.json`, `hidden_source.json`.

## Код и тесты

- `packages/knp_forecast/native/knp_native_runner.cpp` — C++ helper KNP;
- `packages/knp_forecast/native/build.sh` — сборка;
- `packages/knp_forecast/native/README.md` — описание режимов и workaround'ов;
- `packages/knp_forecast/src/native_classifier.py` — подготовка данных,
  fixed-memory, работа с helper, метрики, выбор порогов, stage 0;
- `packages/knp_forecast/src/run_native_stage0.py` — CLI stage 0;
- `packages/knp_forecast/src/train_native_classifier.py` — CLI этапов 1–5;
- `packages/knp_forecast/src/export_native_altai.py` — пост-тренировочная
  квантизация и экспорт `altai_spec.npz`;
- `packages/knp_forecast/src/verify_exported_graph.py` — проверка
  экспортированного графа на KNP CPU / NumPy;
- `packages/knp_forecast/tests/test_native_classifier.py` — тесты.

Запуск только необходимых тестов:

```bash
PYTHONPATH=packages/knp_forecast/src .venv-knp/bin/python -m unittest \
  packages/knp_forecast/tests/test_native_classifier.py -v
```
