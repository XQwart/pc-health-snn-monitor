import { formatNumber, isFiniteNumber } from './format.js';

export const STATUS_LABELS = {
  normal: 'Норма',
  warning: 'Предупреждение',
  critical: 'Критическое',
  calibrating: 'Калибровка',
  unknown: 'Нет данных',
};

export const STATUS_TITLES = {
  normal: 'Всё в пределах нормы',
  warning: 'Обнаружен нетипичный рост температуры',
  critical: 'Критическое состояние оборудования',
  calibrating: 'Идёт калибровка базовой нормы',
  unknown: 'Нет актуальных измерений',
};

export const STATUS_BADGES = {
  normal: 'ОТКЛОНЕНИЙ НЕТ',
  warning: 'ТРЕБУЕТ ВНИМАНИЯ',
  critical: 'ОБНАРУЖЕН ПЕРЕГРЕВ',
  calibrating: 'КАЛИБРОВКА',
  unknown: 'НЕТ ДАННЫХ',
};

/**
 * Evaluates equipment health state from minute samples, +1 min CPU forecast, and thresholds.
 * Fully null-safe for workstations without discrete GPU sensors.
 */
export function evaluateState(samples, forecast, thresholds) {
  if (!Array.isArray(samples) || samples.length === 0) {
    return { state: 'unknown', reasons: ['no-measurements'] };
  }
  const latest = samples[samples.length - 1];
  if (!latest) {
    return { state: 'unknown', reasons: ['no-measurements'] };
  }

  const cpuPeak = isFiniteNumber(latest.cpuTempMax) ? latest.cpuTempMax : latest.cpuTemp;
  const critical = [];

  if (isFiniteNumber(cpuPeak) && isFiniteNumber(thresholds.cpuCritical) && cpuPeak >= thresholds.cpuCritical) {
    critical.push('cpu-temperature');
  }
  if (latest.cpuThrottle === true) {
    critical.push('cpu-throttle');
  }
  if (isFiniteNumber(latest.gpuTemp) && isFiniteNumber(thresholds.gpuCritical) && latest.gpuTemp >= thresholds.gpuCritical) {
    critical.push('gpu-temperature');
  }
  if (latest.gpuThermalThrottle === true) {
    critical.push('gpu-throttle');
  }

  if (critical.length > 0) {
    return { state: 'critical', reasons: critical };
  }

  const warning = [];
  const consecutive = Math.max(1, Number(thresholds.consecutiveMinutes) || 3);
  const tail = samples.slice(-consecutive);
  const isConsecutive =
    tail.length === consecutive &&
    tail.every(
      (sample, index) =>
        index === 0 ||
        Date.parse(sample.timestamp) - Date.parse(tail[index - 1].timestamp) === 60_000,
    );

  if (
    isConsecutive &&
    isFiniteNumber(thresholds.deviation) &&
    tail.every(
      (sample) =>
        isFiniteNumber(sample.cpuTemp) &&
        isFiniteNumber(sample.predictedTemp) &&
        sample.cpuTemp - sample.predictedTemp > thresholds.deviation,
    )
  ) {
    warning.push('cpu-deviation');
  }

  if (
    forecast &&
    isFiniteNumber(forecast.cpuTemp) &&
    isFiniteNumber(thresholds.cpuWarning) &&
    forecast.cpuTemp > thresholds.cpuWarning
  ) {
    warning.push('cpu-forecast');
  }

  if (!isFiniteNumber(latest.cpuTemp)) {
    return { state: 'unknown', reasons: ['missing-cpu-temp'] };
  }

  return {
    state: warning.length > 0 ? 'warning' : 'normal',
    reasons: warning,
  };
}

export function buildStateDescription(evaluation, latest, thresholds) {
  if (evaluation && evaluation.description) return evaluation.description;

  const reasons = Array.isArray(evaluation?.reasons) ? evaluation.reasons : [];
  const descriptions = [];
  const consecutive = Number(thresholds?.consecutiveMinutes) || 3;

  if (reasons.includes('cpu-deviation')) {
    descriptions.push(
      `Факт выше прогноза более чем на ${formatNumber(thresholds?.deviation)} °C ${consecutive} минуты подряд.`,
    );
  }
  if (reasons.includes('cpu-forecast')) {
    descriptions.push(`Прогноз CPU превышает порог ${formatNumber(thresholds?.cpuWarning)} °C.`);
  }
  if (reasons.includes('cpu-temperature') && latest) {
    const peak = latest.cpuTempMax ?? latest.cpuTemp;
    descriptions.push(
      `Максимум по ядрам ${formatNumber(peak)} °C при пороге ${formatNumber(thresholds?.cpuCritical)} °C.`,
    );
  }
  if (reasons.includes('cpu-throttle')) {
    descriptions.push('Зафиксирован тепловой троттлинг CPU.');
  }
  if (reasons.includes('gpu-temperature')) {
    descriptions.push(`Температура GPU достигла порога ${formatNumber(thresholds?.gpuCritical)} °C.`);
  }
  if (reasons.includes('gpu-throttle')) {
    descriptions.push('Зафиксирован тепловой троттлинг GPU.');
  }

  if (descriptions.length > 0) return descriptions.join(' ');
  if (evaluation?.state === 'calibrating') {
    return 'Накапливаются минутные пары для расчёта базовой температуры и допустимого отклонения.';
  }
  if (evaluation?.state === 'unknown') {
    return 'Проверьте доступность датчика температуры CPU или запустите сессию мониторинга.';
  }
  return 'Температура соответствует прогнозу. Признаков перегрева не обнаружено.';
}
