# Мини-отчёт 0.6.0 — формат и чтение

> Формат мини-отчёта введён в 0.5.0 и в 0.6.0 не изменился (mini_report_version=1); в 0.6.0 поменялся
> только номер версии в script_version и collector_version. Режим записи 0.6.0 описан в README.md.

По умолчанию linux_report.py сохраняет мини JSON. Это не прежний standard JSON,
а отдельный контракт mini_report_version=1. Full остаётся report_version=3.
Все ключи/статусы/пояснения английские, raw vendor labels не переводятся.
Null означает неизвестность/отсутствие данных, не нулевое значение.

## Корень
| Поле | Смысл |
|---|---|
| mini_report_version | 1: версия схемы мини-файла |
| script_version | 0.6.0: версия формирователя |
| collector_version | Версия источника full result, обычно 0.6.0 |
| full_report_version | 3: версия входного исследовательского контракта |
| run | Короткое описание наблюдения и методики времени |
| sources | Только состояния/зависимости/версии backend, без discovery dumps |
| devices | Характеристики и связи объектов, без повторных metrics |
| table | Плоская таблица по device + feature + channel |
| checks | Результаты проверок согласованности, без численных details |
| issues | Сгруппированные причины, ограничения и их counters |

Порядок массивов не идентификатор. IDs локальны в данном отчёте.
Словари статусов/признаков могут расширяться. Не используйте номер hwmonN как global ID.

## run
Discovery_started_at/observation_started_at/finished_at — UTC timestamps из сборщика;
finished_at до записи файлов, не время их окончательного появления.
Target_duration_seconds, actual_observation_duration_seconds, requested_interval_seconds;
completed_scheduled_cycles/missed_scheduled_cycles;
observation_status=completed/incomplete/interrupted;
effective_uid_is_root=true/false/null;
environment={kind,observation_scope}; timing_definition — краткая методика mean_read_ms.
Смотрите завершённость до интерпретации минутных статистик. Completed cycle не гарантирует
успех каждого датчика. Монотонные часы используются для durations/intervals.

## sources
Id/status, опционально required_dependency/error_type/errno/errno_name и версии
psutil_version/binding_version/driver_version. Это справочник исходных интерфейсов.
Недоступная зависимость не доказывает отсутствие физического датчика.
Полные monitors/skipped_monitors/topology находятся только в optional full.

## devices
Id/type/entity_kind/parent_id/properties.
Характеристики записываются ОДИН раз, строки таблицы ссылаются через device_id.
Types: node/cpu/gpu/memory/hardware_monitor/environment/memory_sensor/power_supply/
graphics_interface. Reported hardware означает представление ОС, не доказательство bare metal.
Memory_sensor — интерфейс DIMM temperature без угадывания physical slot. Hardware_monitor —
контейнер источника, не автоматически отдельная физическая плата. Environment — кандидаты.
Properties содержат whitelist ядра: модель, ОС/kernel/architecture, CPU topology IDs,
RAM/VRAM bytes, vendor/device/driver/локальный PCI адрес, role/source metadata.
No personal/global identifiers are newly collected by the formatter.

## table — правило строк
Одна строка на обнаруженный канал. Если у признака каналов нет — одна строка с null source
и причиной. Строки не удаляются из-за недоступности, констант или неизвестного назначения.
Количество строк не число независимых физических датчиков. Полный реестр thermal candidates
оставлен как в 0.4.1: может быть много unavailable, это не процент неисправностей устройства.

| Поле | Значение |
|---|---|
| device_id | Ссылка на devices[].id |
| feature_id | Canonical логический признак |
| channel_id | Локальный ID, null если канал не обнаружен |
| scope | Область/метка: core/package/domain/policy и т.п. |
| status | available / partial / unavailable по данному каналу |
| reason | Причина unavailable; иначе null |
| read_status | ok / partial / baseline_only / причина чтения, null без канала |
| backend | ID sources[].id, null если источник не установлен |
| interface | Читаемое название observed интерфейса: psutil, NVML, hwmon/sysfs и т.п. |
| source | Конкретный файл sysfs/API acquisition locator, null без канала |
| unit | Нормализованная единица |
| raw_unit | Единица исходного интерфейса, null без канала |
| measurement_kind | gauge / average_gauge / counter / flags / derived_energy_power |
| semantic_status | identified / unclassified; null без канала |
| value_types | Наблюдавшиеся типы успешных значений, включая baseline |
| fractional_values_observed | Были ли дробные нормализованные числовые значения; null без чисел |
| resolution | Документированное разрешение с basis либо null |
| changed | Менялись ли успешные ОСНОВНЫЕ значения; null если оценить нельзя |
| observation_status | observed / baseline_only / no_successful_samples |
| mean_read_ms | Среднее source acquisition duration успешных результатов |
| observed_interval_seconds | Средний фактический интервал успешных основных результатов |
| observed_frequency_hz | 1/observed_interval_seconds, null если определить нельзя |
| successful_reads | Успешные основные чтения, baseline исключён |
| successful_reads_total | Все успешные результаты с baseline |
| privilege_status | Наблюдение о доступе, не универсальное требование root |
| issue_ids | Ссылки на issues |
| check_ids | Ссылки на checks |

Если канал не существует, status/reason наследуются от признака; для доступного канала
не копируется aggregate partial всего признака: другая строка покажет проблемный канал.
Interface без канала обычно null: нельзя выдумывать фактически использованный источник.
Если исходный контракт явно указывает required_source, его имя сохраняется как кандидат.
Backend и source позволяют машине отличать actual source от такого кандидата.

### Время чтения
mean_read_ms пересчитывается из FULL samples, а не копируется из общей средней попыток:
учитываются только status=ok, attempted=true с корректной duration >=0. Успешный baseline
учитывается. Ошибки/cached failures/warming_up не включаются; если подходящих чтений нет — null.
0 ms допустим как измеренный ноль длительности, null не заменяется на 0.

Это длительность исходного acquisition, НЕ отдельного hardware read каждого поля:
- несколько NVML полей могут иметь один packet;
- энергия и derived power используют один источник;
- контроллерное вычисление мощности не входит в duration источника.
Поэтому нельзя суммировать mean_read_ms всех строк как время полного цикла.
У derived power baseline warming_up не готовый результат, поэтому он не участвует в его
средней. У energy тот же исходный baseline может быть успешным; усреднения могут немного
различаться из-за разных множеств успешных результатов, не из-за независимых запросов.
Mean_observed_interval/frequency относятся к успешному чтению, не внутреннему обновлению чипа.
График запросов один раз записан в run.requested_interval_seconds (1 секунда).

### Типы, целые значения, изменчивость
value_types описывает тип Python/API после нормализации: integer/float/boolean/string.
Float 42.0 не означает дробное разрешение. Fractional_values_observed=false означает,
что среди наблюдавшихся чисел не встретились дробные, не что датчик всегда целочисленный.
Исходный sysfs integer 42500 milliC может нормализоваться в 42.5 degC.
Resolution не угадывается по значениям; если известно из драйвера, сохраняется basis.
Boolean не считается integer. Для одних bool fractional_values_observed=null.
Types/fractional используют также baseline, потому что представление видно с первого чтения.
Changed и interval сохраняют методику ядра: только основные значения, без baseline.
Неизменность и zero RPM сами по себе не неисправность.

### Привилегии
- readable_without_elevation: хотя бы одно готовое значение в неповышенном запуске;
- access_denied: хотя бы один наблюдавшийся permission_denied (имеет приоритет при mixed results);
- observed_with_elevation_only: успех наблюдался в root-запуске, сравнения с обычным нет;
- not_determined: недостаточно данных или источник/сборщик недоступен.

Access_denied не доказывает, что обязательно нужен root: возможны иные права/группы.
Root success не превращается в root_required=true. Автоматического запуска двух режимов нет.
Контекст текущих прав хранится один раз в run.effective_uid_is_root.

## checks / issues
Issues сохраняют сгруппированные записи исходного результата: class/errno/stage, реальные
failure counts, recovery, ссылки, альтернативы RAPL, thermal increases, mismatch, interrupted.
Никаких per-sample повторов. Details checks удалены из мини, но status/reason/affected_features
и ссылки сохранены. Mismatch != unavailable. Not_checked != успешная проверка.
Неизвестный SEN5 не корректируется. Источник с unclassified не выдаётся за inlet/DIMM/VRM.

## Partial / baseline_only
При Ctrl+C до первого основного цикла возможен available + baseline_only:
источник удалось прочитать один раз, successful_reads=0, successful_reads_total=1,
changed/observed_interval/frequency=null. Mean_read_ms и типы могут быть известны по baseline.
Computed power от одного счётчика имеет warming_up, не successful value: время готового
power result null. Run.observation_status отдельно interrupted.

## Пример чтения таблицы

    import json
    with open("mini-report.json", encoding="utf-8") as f:
        report = json.load(f)
    models = {d["id"]: d["properties"].get("model", d["type"]) for d in report["devices"]}
    for row in report["table"]:
        print(models[row["device_id"]], row["feature_id"], row["scope"],
              row["status"], row["interface"], row["unit"], row["mean_read_ms"],
              row["observed_frequency_hz"], row["privilege_status"])

## Разработчику
build_mini_report(full_report) — чистая функция без файлов и датчиков, не мутирует вход.
Принимает full report_version=3, проверяет основные локальные ссылки/ID. Не является
универсальным валидатором произвольных недоверенных JSON и не имеет отдельного CLI --input.
Для replay в тестах collector_version сохраняет настоящую версию старого full, а
script_version отражает текущий формирователь. Replay не новый аппаратный прогон.
В обычном пользовательском пути оба значения будут 0.6.0.
