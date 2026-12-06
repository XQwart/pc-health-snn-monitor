import { DEFAULT_THRESHOLDS } from '../utils/demoData.js';

const GPU_HW_THERMAL_BIT = 0x40;
const GPU_SW_THERMAL_BIT = 0x20;

export function toFiniteOrNull(value) {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

/**
 * Evaluates NVML thermal throttling bitmask using refined or base GPU overheat rules.
 * Refined rule suppresses false SwThermalSlowdown triggers below GPU warning temperature.
 */
export function isGpuThermalThrottling(
  throttleReasons,
  gpuTemp,
  gpuWarnThreshold,
  gpuRule = 'refined',
) {
  if (typeof throttleReasons !== 'number' || !Number.isFinite(throttleReasons) || throttleReasons <= 0) {
    return false;
  }
  const hasHw = (throttleReasons & GPU_HW_THERMAL_BIT) !== 0;
  const hasSw = (throttleReasons & GPU_SW_THERMAL_BIT) !== 0;
  if (!hasHw && !hasSw) return false;
  if (gpuRule === 'base') return true;
  if (hasHw) return true;
  return (
    typeof gpuTemp === 'number' &&
    Number.isFinite(gpuTemp) &&
    typeof gpuWarnThreshold === 'number' &&
    Number.isFinite(gpuWarnThreshold) &&
    gpuTemp >= gpuWarnThreshold
  );
}

export function mapThresholdsFromDto(dto) {
  if (!dto) return { ...DEFAULT_THRESHOLDS };
  return {
    cpuWarning: toFiniteOrNull(dto.cpu_warn_c) ?? DEFAULT_THRESHOLDS.cpuWarning,
    cpuCritical: toFiniteOrNull(dto.cpu_crit_c) ?? DEFAULT_THRESHOLDS.cpuCritical,
    gpuWarning: toFiniteOrNull(dto.gpu_warn_c) ?? DEFAULT_THRESHOLDS.gpuWarning,
    gpuCritical: toFiniteOrNull(dto.gpu_crit_c) ?? DEFAULT_THRESHOLDS.gpuCritical,
    gpuPowerLimit: toFiniteOrNull(dto.gpu_power_limit_w),
    deviationSigmaK: toFiniteOrNull(dto.deviation_sigma_k) ?? DEFAULT_THRESHOLDS.deviationSigmaK,
    deviation: toFiniteOrNull(dto.deviation_cpu_c) ?? DEFAULT_THRESHOLDS.deviation,
    deviationGpu: toFiniteOrNull(dto.deviation_gpu_c) ?? DEFAULT_THRESHOLDS.deviationGpu,
    consecutiveMinutes:
      typeof dto.consecutive_minutes === 'number' && dto.consecutive_minutes >= 1
        ? dto.consecutive_minutes
        : DEFAULT_THRESHOLDS.consecutiveMinutes,
    gpuRule: dto.gpu_rule === 'base' ? 'base' : 'refined',
    tBaseCpu: toFiniteOrNull(dto.t_base_cpu_c),
    tBaseGpu: toFiniteOrNull(dto.t_base_gpu_c),
  };
}

export function mapThresholdsToPatch(config) {
  const patch = {
    cpu_warn_c: config.cpuWarning,
    cpu_crit_c: config.cpuCritical,
    gpu_warn_c: config.gpuWarning,
    gpu_crit_c: config.gpuCritical,
    deviation_cpu_c: config.deviation,
    consecutive_minutes: config.consecutiveMinutes ?? 3,
    gpu_rule: config.gpuRule === 'base' ? 'base' : 'refined',
  };
  if (toFiniteOrNull(config.deviationSigmaK) !== null) {
    patch.deviation_sigma_k = config.deviationSigmaK;
  }
  return patch;
}

export function mapDeviceFromDto(dto) {
  if (!dto) {
    return {
      id: 'pc1',
      name: 'Локальный ПК',
      hardware: '',
      cpuModel: null,
      gpuModel: null,
      memoryConfiguration: null,
      timeZone: 'Asia/Yekaterinburg',
      adminRights: false,
      gpuBackend: 'none',
    };
  }

  const ramLabel =
    typeof dto.ram_gb === 'number' && Number.isFinite(dto.ram_gb) ? `${dto.ram_gb} ГБ RAM` : null;
  const gpuModel = dto.gpu_backend === 'none' ? null : (dto.gpu ?? null);
  const parts = [dto.cpu, gpuModel, ramLabel].filter((part) => typeof part === 'string' && part.trim());

  return {
    id: dto.device_id || 'pc1',
    name: dto.model || dto.device_id || 'Локальный ПК',
    hardware: parts.join(', '),
    cpuModel: dto.cpu ?? null,
    gpuModel,
    memoryConfiguration: ramLabel,
    timeZone: dto.timezone || 'Asia/Yekaterinburg',
    adminRights: Boolean(dto.admin_rights),
    gpuBackend: dto.gpu_backend ?? 'none',
  };
}

export function mapMinutePointFromDto(dto, thresholds = null) {
  const gpuTemp = toFiniteOrNull(dto.gpu_temp_c);
  return {
    timestamp: dto.timestamp,
    cpuTemp: toFiniteOrNull(dto.cpu_temp_c),
    cpuTempMax: toFiniteOrNull(dto.cpu_temp_max_c),
    predictedTemp: toFiniteOrNull(dto.predicted_cpu_temp_c),
    cpuUtil: toFiniteOrNull(dto.cpu_util_pct),
    memUsed: toFiniteOrNull(dto.mem_used_pct),
    gpuTemp,
    gpuPower: toFiniteOrNull(dto.gpu_power_w),
    gpuUtil: toFiniteOrNull(dto.gpu_util_pct),
    gpuClock: toFiniteOrNull(dto.gpu_clock_mhz),
    cpuPower: toFiniteOrNull(dto.cpu_power_w),
    cpuThrottle: typeof dto.cpu_throttle_cnt === 'number' && dto.cpu_throttle_cnt > 0,
    gpuThermalThrottle: isGpuThermalThrottling(
      dto.gpu_throttle_reasons,
      gpuTemp,
      thresholds?.gpu_warn_c ?? DEFAULT_THRESHOLDS.gpuWarning,
      thresholds?.gpu_rule ?? 'refined',
    ),
    cpuTempDelta1: toFiniteOrNull(dto.cpu_temp_delta_1m),
    cpuTempDelta5: toFiniteOrNull(dto.cpu_temp_delta_5m),
    cpuUtilDelta5: toFiniteOrNull(dto.cpu_util_delta_5m),
  };
}

export function mapTickFromDto(dto, thresholds = null) {
  const gpuTemp = toFiniteOrNull(dto.gpu_temp_c);
  return {
    timestamp: dto.timestamp,
    cpuTemp: toFiniteOrNull(dto.cpu_temp_c),
    cpuTempMax: toFiniteOrNull(dto.cpu_temp_max_c),
    predictedTemp: null,
    cpuUtil: toFiniteOrNull(dto.cpu_util_pct),
    memUsed: toFiniteOrNull(dto.mem_used_pct),
    gpuTemp,
    gpuPower: toFiniteOrNull(dto.gpu_power_w),
    gpuUtil: toFiniteOrNull(dto.gpu_util_pct),
    gpuClock: toFiniteOrNull(dto.gpu_clock_mhz),
    cpuPower: toFiniteOrNull(dto.cpu_power_w),
    cpuThrottle: typeof dto.cpu_throttle_cnt === 'number' && dto.cpu_throttle_cnt > 0,
    gpuThermalThrottle: isGpuThermalThrottling(
      dto.gpu_throttle_reasons,
      gpuTemp,
      thresholds?.gpu_warn_c ?? DEFAULT_THRESHOLDS.gpuWarning,
      thresholds?.gpu_rule ?? 'refined',
    ),
  };
}

export function mapForecastFromDto(dto) {
  if (!dto) return null;
  return {
    timestamp: dto.target_timestamp || dto.timestamp,
    cpuTemp: toFiniteOrNull(dto.pred_cpu_temp_c),
    gpuTemp: toFiniteOrNull(dto.pred_gpu_temp_c),
    lowerBound: toFiniteOrNull(dto.lower_bound_c),
    upperBound: toFiniteOrNull(dto.upper_bound_c),
    modelName: dto.model_name || 'knp_snn',
    modelVersion: dto.model_version ?? null,
    isFallback: Boolean(dto.is_fallback),
  };
}

export function mapHealthFromDto(dto) {
  if (!dto) return null;
  return {
    state: dto.status || 'unknown',
    reasons: Array.isArray(dto.reasons) ? dto.reasons : [],
    title: dto.title || undefined,
    description: dto.description || undefined,
    updatedAt: dto.updated_at || undefined,
  };
}

/**
 * Upserts an AlertEvent by `id`, keeping newest events first and preventing duplicates.
 */
export function upsertAlertEvent(current, incoming, maxItems = 100) {
  const list = Array.isArray(current) ? current : [];
  if (!incoming || !incoming.id) return list;
  const index = list.findIndex((item) => item.id === incoming.id);
  if (index >= 0) {
    const next = list.slice();
    next[index] = incoming;
    return next;
  }
  return [incoming, ...list].slice(0, maxItems);
}

/**
 * Appends or updates a minute telemetry point by timestamp while capping buffer size.
 */
export function appendMinuteSample(current, incoming, maxPoints = 60) {
  const list = Array.isArray(current) ? current : [];
  if (!incoming || !incoming.timestamp) return list;
  const existingIndex = list.findIndex((item) => item.timestamp === incoming.timestamp);
  if (existingIndex >= 0) {
    const next = list.slice();
    next[existingIndex] = incoming;
    return next;
  }
  const next = [...list, incoming];
  return next.length > maxPoints ? next.slice(-maxPoints) : next;
}
