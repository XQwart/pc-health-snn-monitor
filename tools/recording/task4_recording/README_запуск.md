# Запись данных на компьютере участника (v1.2.0)

Скрипт `run_experiment.py` (v1.2.0) проводит эксперимент по протоколу команды: по очереди даёт нагрузку на процессор и видеокарту, а режим записи (`linux_telemetry_inventory_v0.7.0`) раз в секунду сохраняет показатели компьютера в едином формате 1.0 с меткой этапа.

Поддерживаются все три варианта видеокарты на Linux (права администратора не нужны, **запускать без sudo**):
1. **NVIDIA** (NVML + Blender Cycles OptiX/CUDA) - полный прогон на 9 этапов (около 41 мин + 30 мин калибровка).
2. **AMD Radeon** (`amdgpu` sysfs/hwmon + Blender Cycles HIP) - полный прогон на 9 этапов с датчиками AMD GPU; если ROCm/HIP для Blender не установлен, можно запустить с `--skip-gpu-stress` (датчики AMD GPU запишутся на всех этапах без `gpu_stress`).
3. **Встроенная графика Intel / без дискретной GPU** (`--no-gpu` или автоопределение) - прогон на 7 этапов без `gpu_stress` и без Blender (около 27 мин + 30 мин калибровка). Столбцы `gpu_*` остаются пустыми и не попадают в `fields_available`, что полностью соответствует единому формату 1.0.

## План этапов

| № | этап | длительность | что происходит | режим |
|---|---|---|---|---|
| 1 | `idle` | 5 мин | простой, без нагрузки | все |
| 2 | `normal` | 5 мин | обычная нагрузка: все логические CPU по 25 % | все |
| 3 | `cooldown` | 4 мин | остывание | все |
| 4 | `cpu_stress` | 5 мин | все логические CPU на 100 % | все |
| 5 | `cooldown` | 4 мин | остывание | все |
| 6 | `gpu_stress` | 5 мин | Blender Cycles на видеокарте (NVIDIA OptiX/CUDA или AMD HIP) | только NVIDIA / AMD с Blender |
| 7 | `cooldown` | 4 мин + ожидание | остывание после `gpu_stress` | только если был `gpu_stress` |
| 8 | `poor_cooling` | до 5 мин | нагрузка 100 % CPU, ноутбук на мягкой поверхности (после Enter) | все (можно пропустить `--skip-poor-cooling`) |
| 9 | `cooldown` | 4 мин | остывание, ноутбук снова на столе | все |

Калибровочная запись (`--calibration`) пишется в отдельную папку: `idle` 10 мин, затем `normal` 20 мин. Blender и подтверждение для неё не нужны.

## 1. Что установить

1. **Python 3.10+** и пакеты в отдельном окружении:
   - Для **Intel iGPU / без GPU** и для **AMD GPU** нужен только `psutil`:
     ```bash
     python3 -m venv ~/t4venv
     ~/t4venv/bin/pip install "psutil>=5.9,<8"
     ```
   - Для **NVIDIA** дополнительно нужен `nvidia-ml-py`:
     ```bash
     python3 -m venv ~/t4venv
     ~/t4venv/bin/pip install "psutil>=5.9,<8" "nvidia-ml-py>=12"
     ```
2. **Blender** (нужен только если вы запускаете этап `gpu_stress` на NVIDIA или AMD):
   - Скачайте официальный архив Linux с blender.org, распакуйте в домашнюю папку и передайте путь через `--blender ~/blender-.../blender`.
   - Для **NVIDIA**: должен работать драйвер (`nvidia-smi` показывает карту).
   - Для **AMD**: для Blender Cycles HIP нужен ROCm/HIP runtime (`rocm-hip-runtime` / `hip-runtime-amd`) и доступ пользователя к группам `video`/`render`. Если ставить ROCm не хочется, запускайте с `--skip-gpu-stress` (датчики AMD GPU всё равно запишутся) или `--no-gpu`.
   - Для **встроенной Intel / без GPU**: Blender устанавливать не нужно.
3. **Распаковка архива**:
   ```bash
   cd ~ && unzip запись_данных_v1.2.0.zip
   ```
   Внутри `~/запись_данных_v1.2.0` лежат `task4_recording/` и `linux_telemetry_inventory_v0.7.0/`. Флаг `--recorder` теперь можно не указывать: скрипт сам найдёт соседний `linux_report.py`.

## 2. Подготовка перед запуском

- Подключите зарядку, режим питания поставьте «сбалансированный» и не меняйте его до конца записи.
- Закройте браузер, игры, торренты, обновления. Во время записи мышь и клавиатуру не трогайте.
- Ноутбук стоит на твёрдом столе, крышка открыта. Сон и реакция на закрытие крышки блокируются автоматически (`systemd-inhibit`).
- Узнайте температуру в комнате (`--room-temp`) и модель ноутбука (`cat /sys/class/dmi/id/product_name`).
- Укажите ваш `--device-id` вида `pc<N>` (например, `pc4` для ноутбука со встройкой Intel, `pc1`/`pc2`/`pc3` для NVIDIA, `pc5` для нового ПК).

## 3. Проверочный прогон (1-2 минуты)

Этапы по 10-15 секунд, подтверждение Enter не требуется.

### Вариант A: встроенная графика Intel / без дискретной GPU (`--no-gpu`)
```bash
cd ~/запись_данных_v1.2.0/task4_recording
~/t4venv/bin/python run_experiment.py --no-gpu --device-id pc4 --out-dir ~/проверка_pc4 --room-temp 23 --short
```
(На ПК без NVIDIA и AMD режим без GPU включится и автоматически, даже без флага `--no-gpu`.)

### Вариант B: видеокарта AMD Radeon
- Полный прогон с Blender HIP:
  ```bash
  cd ~/запись_данных_v1.2.0/task4_recording
  ~/t4venv/bin/python run_experiment.py --gpu amd --device-id pc5 --out-dir ~/проверка_pc5 --room-temp 23 --short
  ```
- Если ROCm/HIP или Blender не установлены, но нужно писать датчики AMD GPU (`gpu_temp_c`, `gpu_power_w`, `gpu_util_pct`, `gpu_clock_mhz`):
  ```bash
  cd ~/запись_данных_v1.2.0/task4_recording
  ~/t4venv/bin/python run_experiment.py --gpu amd --skip-gpu-stress --device-id pc5 --out-dir ~/проверка_pc5 --room-temp 23 --short
  ```

### Вариант C: видеокарта NVIDIA
```bash
cd ~/запись_данных_v1.2.0/task4_recording
~/t4venv/bin/python run_experiment.py --device-id pc1 --out-dir ~/проверка_pc1 --room-temp 23 --short
```

В конце должна появиться строка `DONE <csv> <meta>`.

## 4. Полный запуск (сначала калибровка, потом эксперимент)

Чтобы порог в три стандартных отклонения считался на холодной системе до стресс-тестов, запускайте **сначала калибровку**, а затем эксперимент (или отдельно).

### Для встроенной графики Intel / без GPU (`--no-gpu`)
```bash
cd ~/запись_данных_v1.2.0/task4_recording
~/t4venv/bin/python run_experiment.py --calibration --no-gpu --device-id pc4 --out-dir ~/калибровка_pc4 --room-temp 23 --surface стол --device-model "МОДЕЛЬ НОУТБУКА" && ~/t4venv/bin/python run_experiment.py --no-gpu --device-id pc4 --out-dir ~/запись_pc4 --room-temp 23 --surface стол --device-model "МОДЕЛЬ НОУТБУКА"
```

### Для AMD Radeon (полный с Blender HIP)
```bash
cd ~/запись_данных_v1.2.0/task4_recording
~/t4venv/bin/python run_experiment.py --calibration --gpu amd --device-id pc5 --out-dir ~/калибровка_pc5 --room-temp 23 --surface стол --device-model "МОДЕЛЬ НОУТБУКА" && ~/t4venv/bin/python run_experiment.py --gpu amd --device-id pc5 --out-dir ~/запись_pc5 --room-temp 23 --surface стол --device-model "МОДЕЛЬ НОУТБУКА"
```
Если Blender/ROCm на AMD не стоят, добавьте `--skip-gpu-stress` во вторую команду (в первую не нужно, калибровка не запускает Blender).

### Для NVIDIA
```bash
cd ~/запись_данных_v1.2.0/task4_recording
~/t4venv/bin/python run_experiment.py --calibration --device-id pc1 --out-dir ~/калибровка_pc1 --room-temp 23 --surface стол --device-model "МОДЕЛЬ НОУТБУКА" && ~/t4venv/bin/python run_experiment.py --device-id pc1 --out-dir ~/запись_pc1 --room-temp 23 --surface стол --device-model "МОДЕЛЬ НОУТБУКА"
```
Если Blender не в `PATH`, добавьте `--blender ПУТЬ/blender` в команду эксперимента.

## 5. Этап `poor_cooling`

Перед этапом `poor_cooling` в терминале появится `WAITING_FOR_GO poor_cooling`. Пока вы не нажали Enter, идёт обычное остывание, ноутбук стоит на столе.
1. Положите ноутбук на мягкую поверхность (одеяло, диван) так, чтобы перекрыть нижние отверстия (крышку не закрывайте, сверху не накрывайте).
2. Сразу нажмите Enter. Этап длится не дольше 5 минут (при температуре CPU выше 95 °C нагрузка снимается автоматически).
3. Когда появится `POOR_COOLING_DONE`, сразу верните ноутбук на твёрдый стол и нажмите Enter ещё раз (время возврата запишется в журнал).

Если этап `poor_cooling` не нужен, добавьте `--skip-poor-cooling`.

## 6. Новые флаги `run_experiment.py` (v1.2.0) и `linux_report.py` (v0.7.0)

- `--no-gpu` - принудительно отключить работу с видеокартой (для Intel iGPU или чистой CPU-записи). Пропускает `gpu_stress`, не требует Blender, передаёт `--gpu-backend none` в режим записи.
- `--gpu {auto,nvidia,amd,none}` - выбрать режим GPU вручную (по умолчанию `auto`: ищет NVIDIA, затем AMD `amdgpu`, иначе автоматически переключается на `none`).
- `--skip-gpu-stress` - пропустить этап `gpu_stress` и не требовать Blender, но продолжать записывать доступные датчики GPU (NVIDIA или AMD).
- `--recorder` - путь к `linux_report.py` (необязательный, если папка `linux_telemetry_inventory_v0.7.0` лежит рядом с `task4_recording`).
- В `linux_report.py --record`: добавлен флаг `--gpu-backend {auto,nvidia,amd,none}`.

## 7. Диагностика частых сообщений

| сообщение | что делать |
|---|---|
| `Blender не может нагрузить видеокарту AMD (HIP)` | поставьте ROCm/HIP runtime и официальный Blender с blender.org, либо запустите с `--skip-gpu-stress` или `--no-gpu` |
| `Blender не может нагрузить видеокарту NVIDIA` | проверьте `nvidia-smi`, поставьте Blender с blender.org и укажите `--blender`; если NVIDIA нет, запустите с `--no-gpu` |
| `режим записи не видит датчики видеокарты AMD` | проверьте, что загружен драйвер `amdgpu` (`/sys/class/drm/card*/device/hwmon`), либо запустите с `--no-gpu` |
| `режим записи не видит видеокарту NVIDIA` | установите `nvidia-ml-py` в `~/t4venv`, проверьте `nvidia-smi`, либо запустите с `--no-gpu` |
| `нет датчика температуры процессора` | без датчика `coretemp`/`k10temp` контроль 95 °C невозможен, напишите команде |
| `уже есть experiment_log.json` | укажите новую папку `--out-dir` |

## 8. Что прислать команде

Упакуйте обе папки целиком (калибровку и эксперимент) одним архивом:
```bash
cd ~ && zip -r запись_pc4.zip калибровка_pc4 запись_pc4
```
В каждой папке должны быть `pcN_*.csv`, `pcN_*.meta.json`, `experiment_log.json` и `conditions.json`.
