/**
 * Lightweight deterministic offline demo scenarios (Норма, Предупреждение, Критическое)
 * with an optional CPU-only mode where all GPU fields are null.
 */

const START_MS = Date.parse('2026-11-07T09:05:00Z');

function isoAtMinute(offsetMinutes) {
  return new Date(START_MS + offsetMinutes * 60_000).toISOString().replace('.000Z', 'Z');
}

function round1(value) {
  return Math.round(value * 10) / 10;
}

export const DEFAULT_THRESHOLDS = {
  cpuWarning: 82,
  cpuCritical: 92,
  gpuWarning: 81,
  gpuCritical: 91,
  gpuPowerLimit: null,
  deviationSigmaK: 3.0,
  deviation: 3.5,
  deviationGpu: 4.0,
  consecutiveMinutes: 3,
  gpuRule: 'refined',
  tBaseCpu: 50,
  tBaseGpu: 50,
};

const DEMO_DEVICE_WITH_GPU = {
  id: 'pc2',
  name: 'GIGABYTE G6 MF',
  hardware: 'Intel Core i5-13500H, NVIDIA GeForce RTX 4050 Laptop, 16 ГБ RAM',
  cpuModel: 'Intel Core i5-13500H',
  gpuModel: 'NVIDIA GeForce RTX 4050 Laptop',
  memoryConfiguration: '16 ГБ RAM',
  timeZone: 'Asia/Yekaterinburg',
  adminRights: false,
  gpuBackend: 'nvml',
};

const DEMO_DEVICE_CPU_ONLY = {
  id: 'pc-cpu-only',
  name: 'Рабочая станция (без GPU)',
  hardware: 'Intel Core i5-13500H, без дискретной GPU, 16 ГБ RAM',
  cpuModel: 'Intel Core i5-13500H',
  gpuModel: null,
  memoryConfiguration: '16 ГБ RAM',
  timeZone: 'Asia/Yekaterinburg',
  adminRights: false,
  gpuBackend: 'none',
};

function buildScenario(state, cpuOnly) {
  const samples = Array.from({ length: 31 }, (_, i) => {
    const temp = round1(48.5 + i * 0.12 + Math.sin(i * 0.83) * 0.3);
    return {
      timestamp: isoAtMinute(i),
      cpuTemp: temp,
      cpuTempMax: round1(temp + 5),
      predictedTemp: i > 0 ? round1(temp + Math.sin(i * 0.6) * 0.6 - 0.3) : null,
      cpuUtil: 18,
      memUsed: 32,
      gpuTemp: cpuOnly ? null : 50,
      gpuPower: cpuOnly ? null : 35,
      gpuUtil: cpuOnly ? null : 15,
      gpuClock: cpuOnly ? null : 975,
      cpuPower: null,
      cpuThrottle: false,
      gpuThermalThrottle: false,
    };
  });

  const forecast = {
    timestamp: isoAtMinute(31),
    cpuTemp: 53.1,
    lowerBound: 49.6,
    upperBound: 56.6,
    modelName: 'demo_snn',
    modelVersion: 'demo-v1',
    isFallback: false,
  };

  const events = [];
  const deviceId = cpuOnly ? DEMO_DEVICE_CPU_ONLY.id : DEMO_DEVICE_WITH_GPU.id;

  if (state === 'normal') {
    const last = samples[samples.length - 1];
    last.cpuTemp = 52;
    last.cpuTempMax = 57;
    last.predictedTemp = 51.8;
  } else {
    const tail =
      state === 'warning'
        ? [58, 64, 73, 81, 85, 88]
        : [60, 69, 79, 88, 92, 95];
    const predictions =
      state === 'warning'
        ? [56, 61, 68, 74, 78, 81]
        : [57, 63, 72, 81, 85, 88];

    tail.forEach((temp, index) => {
      const target = samples[25 + index];
      target.cpuTemp = temp;
      target.cpuTempMax =
        state === 'warning' || index < 4
          ? Math.min(91, temp + 3)
          : Math.min(98, temp + 5);
      target.predictedTemp = predictions[index];
      target.cpuUtil = state === 'warning' ? 40 : index < 3 ? 100 : 15;
      target.cpuThrottle = state === 'critical' && index >= 4;
    });

    const forecastTemp = state === 'warning' ? 89.5 : 96.2;
    forecast.cpuTemp = forecastTemp;
    forecast.lowerBound = round1(forecastTemp - DEFAULT_THRESHOLDS.deviation);
    forecast.upperBound = round1(forecastTemp + DEFAULT_THRESHOLDS.deviation);

    if (state === 'warning') {
      events.push({
        id: 'demo-warn-1',
        device_id: deviceId,
        severity: 'warning',
        status: 'active',
        code: 'cpu-deviation',
        title: 'Устойчивое отклонение температуры CPU',
        message: 'Фактическая температура CPU выше прогноза более чем на 3,5 °C 3 минуты подряд; прогноз 89,5 °C превышает порог 82,0 °C.',
        started_at: isoAtMinute(28),
        updated_at: isoAtMinute(30),
        ended_at: null,
        metrics_snapshot: { cpu_temp_c: 88, predicted_cpu_temp_c: 81 },
      });
    } else {
      events.push(
        {
          id: 'demo-crit-1',
          device_id: deviceId,
          severity: 'critical',
          status: 'active',
          code: 'cpu-temperature',
          title: 'Критический перегрев и троттлинг CPU',
          message: 'Максимум по ядрам достиг 98,0 °C (порог 92,0 °C), зафиксирован тепловой троттлинг процессора.',
          started_at: isoAtMinute(29),
          updated_at: isoAtMinute(30),
          ended_at: null,
          metrics_snapshot: { cpu_temp_c: 95, cpu_temp_max_c: 98, cpu_throttle: true },
        },
        {
          id: 'demo-crit-warn-0',
          device_id: deviceId,
          severity: 'warning',
          status: 'resolved',
          code: 'cpu-deviation',
          title: 'Рост температуры выше прогноза',
          message: 'Температура CPU превысила допустимый коридор ±3,5 °C 3 минуты подряд перед переходом в критическое состояние.',
          started_at: isoAtMinute(27),
          updated_at: isoAtMinute(29),
          ended_at: isoAtMinute(29),
          metrics_snapshot: { cpu_temp_c: 88, predicted_cpu_temp_c: 81 },
        },
      );
    }
  }

  // One warmup minute precedes the visible 30-minute window so the first visible point has a forecast.
  const first = samples[0];
  const warmup = {
    ...first,
    timestamp: isoAtMinute(-1),
    cpuTemp: first.cpuTemp !== null ? round1(first.cpuTemp - 0.3) : null,
    cpuTempMax: first.cpuTempMax !== null ? round1(first.cpuTempMax - 0.3) : null,
    predictedTemp: null,
  };
  first.predictedTemp = warmup.cpuTemp;
  samples.unshift(warmup);

  return { samples, forecast, events };
}

export function buildDemoDataset(cpuOnly = false) {
  return {
    schemaVersion: '1.0',
    device: cpuOnly ? { ...DEMO_DEVICE_CPU_ONLY } : { ...DEMO_DEVICE_WITH_GPU },
    thresholds: { ...DEFAULT_THRESHOLDS },
    scenarios: {
      normal: buildScenario('normal', cpuOnly),
      warning: buildScenario('warning', cpuOnly),
      critical: buildScenario('critical', cpuOnly),
    },
  };
}
