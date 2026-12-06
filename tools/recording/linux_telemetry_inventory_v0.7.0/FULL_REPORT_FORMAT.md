# Полный диагностический отчёт v3 — сборщик 0.6.0

> С 0.5.0 основной запуск — linux_report.py; в 0.6.0 формат полного отчёта не изменился (report_version=3).
> Режим записи 0.6.0 (--record) полный отчёт не создаёт и описан в README.md. Эта документация описывает только
> optional --full-output и сохранённый legacy диагностический CLI ядра.
> Новый мини-отчёт имеет mini_report_version=1: смотрите REPORT_FORMAT.md.
> Пользовательский front-end всегда собирает FULL результат в памяти; нижеописанный
> standard диагностический формат оставлен только для обратной совместимости ядра.


Ключи/статусы/пояснения JSON английские; исходные vendor labels не переводятся.
report_version=3, script_version=0.6.0. Новые поля добавочные, прежние не переименованы.
Парсер должен допускать новые feature/device IDs и metadata. Null — неизвестно/неприменимо,
не нулевое измерение. Порядок элементов не ключ. Все ID локальны внутри отчёта.

## Standard / full
Оба режима имеют report_version/script_version/report_mode, run/environment/sources/
devices/checks/issues. В full дополнительно:
- channels[].samples и derivation;
- checks[].details при выполненном сравнении;
- diagnostics с циклами и discovery metadata.
Сбор и сводки ошибок одинаковые. Standard не сохраняет исходные временные ряды.
Нет дублирующих capabilities или summary-копии метрик.

## Как читать
1. Версия, run.observation_status и completed_scheduled_cycles.
2. Issues и sources с ограничениями.
3. devices[].properties, metrics[].status/reason.
4. channels[].source/scope/label/semantic_status/statistics.
5. issue_ids/check_ids и related_channel_ids — ссылки на существующие записи.
Available — читаемость, не точность или здоровье. Read_error — сбой получения/обработки,
не доказательство неисправности компонента.

## run
Discovery_started_at/observation_started_at/finished_at — UTC ISO-8601, observation может
быть null. Finished — после cleanup, до сериализации/записи.
Discovery_duration_seconds — monotonic duration или null.
Target_duration_seconds=60; actual_observation_duration_seconds — реальное окно по monotonic.
Requested_interval_seconds=1; baseline_separate=true.
Completed_scheduled_cycles — завершённые tick=1..60, не число успешных измерений.
Missed_scheduled_cycles — слоты, пропущенные из-за опоздания; будущие после Ctrl+C не считаются.
Observation_status — completed/incomplete/interrupted.
Effective_uid_is_root — текущие права, не требование root.
Poll_timeout_seconds/discovery_timeout_seconds — пределы ожидания backend.
Окно может завершиться досрочно, если все workers отключились. Completed cycle не гарантирует
успех каждого источника. UTC-метки справочные, интервалам доверяется monotonic.

## environment
kind=wsl/virtual_machine/container/unknown. Unknown не означает bare metal.
observation_scope=guest_system/current_os_view/visible_os_view_not_cgroup_validated/unknown.
Container quotas/атрибуция не проверены.

## sources[]
Id: system/hwmon/powercap/nvml/thermal. Status: available/no_channels_detected/not_applicable
или причина недоступности/timeout/worker_exited/protocol_error.
Channel_count: зарегистрированные поля, включая derived и неуспешные, не число датчиков.
Опциональны required_dependency/error_type/errno/errno_name/error_stage, psutil_version,
binding_version/driver_version. Ошибка отдельного канала не делает backend неработающим.

## devices[]
Id, type, entity_kind, parent_id, properties, telemetry_status, metrics.
Types: node/cpu/memory/gpu/hardware_monitor/environment/graphics_interface/memory_sensor/power_supply.
Entity kinds: logical_group/sensor_interface/virtual_interface/reported_hardware_device.
Последнее означает представление ОС, не подтверждённое физическое обследование.
Parent_id=null у node. Properties: model, os/kernel/architecture, package/logical_cpu_ids,
RAM/VRAM total bytes, vendor_id/pci_device_id/driver/local_pci_address, role и прочее по типу.
Memory_sensor — интерфейс DIMM temperature, parent memory:0, slot unconfirmed.
Psu — БП с driver telemetry, не whole-node wattmeter. Environment — группа кандидатов.
Thermal zones по-прежнему hardware_monitor/role=thermal_zone с полным прежним реестром:
опциональное изменение применимости APPL-01 в 0.4.1 не включено.

## metrics[]
Feature_id, unit, status, reason, channels, issue_ids; опционально check_ids.
Units нормализованы у metric, исходные единицы — raw_unit у канала.
Available: читаемые каналы, все имеющиеся ok/baseline_only. Partial: есть успех и проблемы.
Unavailable: готовых успешных значений нет. Reason=null при available/partial, иначе первая
причина; остальные видны в каналах. Available после baseline доказывает только читаемость.
Словарь причин расширяемый: dependency_missing, driver_unavailable, permission_denied,
unsupported, collector_not_implemented, source_not_detected, not_collected_by_implemented_apis,
source_missing, read_error, timeout, worker_exited, protocol_error, not_sampled,
warming_up, counter_discontinuity.

Основные families сохранены: cpu load/clocks/temperatures/package+domain energy+power/
thermal counters; RAM used/available/utilization; GPU temperatures/utilization/VRAM/
clocks/power/energy/derived power/fan/limits; monitor temperatures/voltage/current/
clock/energy/power/fan; DIMM temperature; PSU temperature/voltage/current/power/energy/fan;
environment inlet/ambient/noise/vibration, node energy/power.
Units: degC,W,J,%,MHz,bytes,RPM,count,boolean,bitmask,V,A.
Не все кандидаты имеют реализацию/датчик. GPU memory utilization не процент занятости VRAM.

## channels[]
Id/source/raw_unit/kind/semantic_status/statistics, опциональные metadata.
Source={backend,locator}, locator — sysfs path или идентификатор acquisition.
Kind=gauge/average_gauge/counter/flags/derived_energy_power.
Semantic_status=identified/unclassified — установленность назначения, не точность.
Label/scope/driver/mapping_rule/note — источник и основание классификации.
Frequency_kind=hardware_reported/driver_reported; logical_cpu_ids для policy.
Physical_fan_association=unconfirmed для неподтверждённой связи RPM/PWM.
Parent_domain/alternative_group/interface — энергозоны и альтернативы, не складываются.
Scope_verification=source_label_only... для точных air labels, либо unclassified_thermal_zone.
Voltage_scaling=driver_reported_no_board_specific_libsensors_conversion: без конфигурационных
поправок платы. Source_average_interval_seconds — усреднение источника, не период скрипта.

### Связи источников в 0.4.1
Related_hwmon_locations: найденные связи sysfs-интерфейсов, даже если hwmon не собирается.
Related_channel_ids: только реально зарегистрированные hwmon-температурные каналы по этим
путям. Не гарантирует их успешность, физическую идентичность или независимость.
Possible_shared_thermal_source создаётся только когда thermal и хотя бы один связанный
зарегистрированный температурный канал дали готовое значение, включая baseline.
Отфильтрованный/нечитаемый counterpart не создаёт ложный warning о собранном дубле.
Числа/корреляции/сходные имена для установления связи не используются. Ничего не удаляется
и не объединяется. Internal readable_related_channel_ids не сериализуется.

## statistics
Read_status=ok/partial/baseline_only либо причина отсутствия готового значения.
Observation_status=observed/baseline_only/no_successful_samples.
Successful_reads_total: все готовые status=ok с baseline; successful_reads: только основные.
Observations: сохранённые основные результаты, включая cached failures.
Attempts_total: реальные попытки с baseline; attempts_during_observation — без него.
Failed_attempts_total/failed_attempts_during_observation (новые): попытки с логическим
результатом не ok/warming_up. Cached failure с attempted=false не прибавляется.
Эти channel counts могут относиться к одному пакету и НЕ суммируются как hardware calls.
При extraction/derivation failed result не означает неуспешный исходный hardware read.
Changed/unique_values, min/max/last_value, observed_value_types/observed_fractional_values —
успешные основные значения. Min/max для bool null. Наличие float не точность датчика.
Resolution — известное разрешение и basis либо null.
Mean_observed_interval_seconds — между успешными acquisition timestamps.
Mean/max_acquisition_duration_ms — реальные попытки включая baseline, пакетный acquisition,
не независимая стоимость каждого поля и не стоимость controller derivation.
Permission_denied_observed; privilege_requirement=not_determined_by_single_run.
У counter: counter_decrease_observed/first_to_last_delta (с baseline, null при уменьшении).

Один обычный baseline: total=1, successful_reads=0, read_status=baseline_only, значения
наблюдения/изменчивость/интервал null. После ошибок read_status может быть partial,
observation_status всё ещё baseline_only. Derived power baseline=warming_up, total=0.
Observed означает хотя бы один основной успех, не завершённую минуту.

## Структурированные ошибки 0.4.1
Full samples при ошибке включают:
- error_type: класс, без полного сообщения/traceback;
- errno: native OSError integer либо null;
- errno_name: символ из Python errno.errorcode либо null;
- error_stage: acquisition/extraction/derivation/backend_request;
- acquisition_status: исходный пакет ok/причина ошибки, либо unknown при request failure.

Acquisition — не получен пакет. Extraction — поле не извлечено/не преобразовано, другие
поля могут быть корректны. Derivation — контроллер не смог рассчитать значение, исходная
энергия могла читаться успешно. Backend_request — ответ worker не получен; неизвестно,
какие его файлы реально читались. Для него errno и точное внутреннее время не выдумываются.
Unsupported/permission cached failures сохраняют причину с attempted=false.
Warming_up не считается ошибкой аппаратного чтения. Native NVML return code не подставляется
в Linux errno. В старых replay-данных без errno оно остаётся null.

## issues[]
Всегда id/code/severity/message/device_id/backend/affected_features/channel_ids.
Device_id может быть null для нескольких устройств/общего backend. Точные связи — через
channel_ids и metric.issue_ids. IDs локальны, не сопоставляются между разными запусками.
Codes: backend_<status>, permission_denied, unsupported, channel_read_error,
alternative_domain_sources, thermal_counter_increase, gpu_power_energy_mismatch,
possible_shared_thermal_source, voltage_board_scaling_unverified, interrupted.
Существующие backend warnings могут дополнять причину конкретного request, это разные уровни.

### Сводка ошибок
Реальные failures группируются по backend+source_locator+stage+error_type+errno.
Для extraction/derivation дополнительно различается поле/канал.
Backend_request объединяет затронутые каналы backend, source_locator=null.
Одна acquisition failure не умножается на число зависимых полей, включая energy/power.
Несколько errno или классов одного источника создают разные группы и не затираются.

У error issue дополнительно:
- source_locator: исходный acquisition, null у backend_request;
- error_stage/error_type/errno/errno_name;
- failure_statuses: статусы, участвовавшие в группе;
- failed_attempts_total/failed_attempts_during_observation: уникальные события/ticks;
- first_failure_tick/last_failure_tick;
- first_failure_elapsed_seconds/last_failure_elapsed_seconds: реальные известные времена,
  null если отсутствуют; не заменяются плановыми tick timestamps;
- recovery_observed: после хотя бы одной ошибки этой группы наблюдался успешный результат;
- counting_scope: acquisition/channel_result/backend_request.

Recovery — не обещание окончательного восстановления: ошибка могла повториться позже.
Для acquisition успех исходного пакета считается восстановлением даже при отдельной ошибке
извлечения поля. Для extraction/derivation нужен успех соответствующего канала.
Failed counters authoritative для данного scope, но нельзя складывать разные scopes как
независимые hardware failures. Cached failures не новые события. Generic read_error продолжает
опрашиваться; grouping не является backoff/отключением. Severity unsupported=info, остальные
error groups=warning. Это не диагноз оборудования.

## checks[]
Id/type/device_id/status/reason/affected_features/note. GPU power/energy status:
mismatch/no_large_difference_observed/not_checked. Not_checked не успешная проверка.
Mismatch не отменяет available. Full details: start/end_elapsed_seconds, energy_derived_mean_watts,
time_weighted_reported_mean_watts, relative_difference, heuristic_threshold=0.2.
Общие временные границы и трапецеидальный power integral, не метрологическая калибровка.
Thermal counters core/package не суммируются и не означают активный текущий троттлинг.

## Только full
Samples: tick/baseline/status/attempted, acquisition_status, elapsed_seconds,
acquisition_duration_ms, acquisition_id, raw_value/value; на ошибке structured fields выше;
у derived power derivation_interval_seconds/wrap_assumed. Не все поля есть на ошибках.
Packet key=backend+acquisition_id+tick. Raw derived power — энергия, не W.
Raw NVML thermal/power flags уже bool, маска отдельным feature.
Derivation={maximum_raw,energy_divisor}, null где неприменимо.
Нормализация: milliC/mV/mA /1000; microW/microJ /1e6; mW/mJ /1000; CPUFreq kHz/1000->MHz;
hwmon Hz/1e6->MHz, но OCC MHz без деления. PWM/2.55->%. Максимум один wrap между чтениями.
Diagnostics.cycle_timings: tick/status/baseline/lateness_ms/duration_ms.
Diagnostics.source_details: topology/cpu_map/pci_graphics; hwmon monitors/families/skipped;
powercap zones; NVML metadata; thermal zones/types/related locations.

## Чтение

    import json
    with open("report.json", encoding="utf-8") as f:
        report = json.load(f)
    issues = {item["id"]: item for item in report["issues"]}
    for device in report["devices"]:
        for metric in device["metrics"]:
            print(device["id"], metric["feature_id"], metric["status"], metric["reason"])
            for issue_id in metric["issue_ids"]:
                print(issues[issue_id]["code"])

Никакие неизвестные значения не корректируются. SEN5 raw=50 остаётся 0.05 degC,
semantic_status=unclassified, успешный read не превращается в утверждение точности.
