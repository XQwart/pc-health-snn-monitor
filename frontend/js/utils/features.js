import { isFiniteNumber } from './format.js';

/**
 * 11 common telemetry features grouped by hardware subsystem.
 */
export const FEATURE_GROUPS = {
  cpu: [
    { field: 'cpuUtil', label: 'Загрузка CPU', unit: '%', signed: false },
    { field: 'cpuTemp', label: 'Температура CPU', unit: '°C', signed: false },
    { field: 'cpuTempDelta1', label: 'Изменение температуры за 1 мин', unit: '°C', signed: true },
    { field: 'cpuTempDelta5', label: 'Изменение температуры за 5 мин', unit: '°C', signed: true },
    { field: 'cpuUtilDelta5', label: 'Изменение загрузки за 5 мин', unit: 'п.п.', signed: true },
    { field: 'cpuPower', label: 'Мощность CPU', unit: 'Вт', signed: false },
  ],
  memory: [
    { field: 'memUsed', label: 'Загрузка памяти', unit: '%', signed: false },
  ],
  gpu: [
    { field: 'gpuUtil', label: 'Загрузка GPU', unit: '%', signed: false },
    { field: 'gpuTemp', label: 'Температура GPU', unit: '°C', signed: false },
    { field: 'gpuPower', label: 'Мощность GPU', unit: 'Вт', signed: false },
    { field: 'gpuClock', label: 'Частота GPU', unit: 'МГц', signed: false },
  ],
};

export const ALL_COMMON_FEATURES = [
  ...FEATURE_GROUPS.cpu,
  ...FEATURE_GROUPS.memory,
  ...FEATURE_GROUPS.gpu,
];

/**
 * Computes exact delta over `minutes` using strict timestamp matching.
 */
export function featureDelta(samples, field, minutes) {
  if (!Array.isArray(samples) || samples.length === 0) return null;
  const latest = samples[samples.length - 1];
  if (!latest || !isFiniteNumber(latest[field])) return null;
  const latestMs = Date.parse(latest.timestamp);
  if (!Number.isFinite(latestMs)) return null;

  const target = latestMs - minutes * 60_000;
  const previous = samples.find((sample) => Date.parse(sample.timestamp) === target);
  if (!previous || !isFiniteNumber(previous[field])) return null;
  return Math.round((latest[field] - previous[field]) * 1000) / 1000;
}

/**
 * Extracts the 11 common hardware features from the latest minute sample.
 * Prefers server-computed deltas when present, falling back to exact local deltas.
 */
export function commonReadings(samples) {
  const list = Array.isArray(samples) ? samples : [];
  const latest = list.length > 0 ? list[list.length - 1] : null;
  const value = (field) => (latest && isFiniteNumber(latest[field]) ? latest[field] : null);

  const cpuTempDelta1 =
    latest && isFiniteNumber(latest.cpuTempDelta1)
      ? latest.cpuTempDelta1
      : featureDelta(list, 'cpuTemp', 1);

  const cpuTempDelta5 =
    latest && isFiniteNumber(latest.cpuTempDelta5)
      ? latest.cpuTempDelta5
      : featureDelta(list, 'cpuTemp', 5);

  const cpuUtilDelta5 =
    latest && isFiniteNumber(latest.cpuUtilDelta5)
      ? latest.cpuUtilDelta5
      : featureDelta(list, 'cpuUtil', 5);

  return {
    cpuTemp: value('cpuTemp'),
    cpuTempDelta1,
    cpuTempDelta5,
    cpuUtil: value('cpuUtil'),
    cpuUtilDelta5,
    memUsed: value('memUsed'),
    gpuTemp: value('gpuTemp'),
    gpuPower: value('gpuPower'),
    gpuUtil: value('gpuUtil'),
    gpuClock: value('gpuClock'),
    cpuPower: value('cpuPower'),
  };
}

/**
 * Checks whether any GPU telemetry reading is present across the sample window.
 */
export function hasAnyGpuMetrics(samples) {
  if (!Array.isArray(samples)) return false;
  return samples.some(
    (s) =>
      isFiniteNumber(s.gpuTemp) ||
      isFiniteNumber(s.gpuUtil) ||
      isFiniteNumber(s.gpuPower) ||
      isFiniteNumber(s.gpuClock),
  );
}
