import { buildApiUrl } from '../config.js';

/**
 * Structured API error matching the FastAPI backend contract:
 * 4xx -> { detail }, 5xx -> { detail, traceId }.
 */
export class ApiError extends Error {
  constructor(status, message, traceId = undefined) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.traceId = traceId;
  }
}

async function parseErrorResponse(response) {
  try {
    const payload = await response.json();
    const detail =
      payload && typeof payload.detail === 'string' && payload.detail.trim().length > 0
        ? payload.detail
        : `Ошибка сервера: HTTP ${response.status}`;
    return new ApiError(response.status, detail, payload?.traceId);
  } catch {
    return new ApiError(response.status, `Ошибка сервера: HTTP ${response.status}`);
  }
}

async function requestJson(path, options = {}) {
  const { method = 'GET', query, body, formData, signal, timeoutMs = 15_000 } = options;
  const controller = new AbortController();
  const timeoutId = globalThis.setTimeout(() => controller.abort(), timeoutMs);

  const onExternalAbort = () => controller.abort();
  if (signal) {
    signal.addEventListener('abort', onExternalAbort, { once: true });
  }

  try {
    const headers = {};
    let payload;

    if (formData) {
      payload = formData;
    } else if (body !== undefined) {
      headers['Content-Type'] = 'application/json';
      payload = JSON.stringify(body);
    }

    const response = await fetch(buildApiUrl(path, query), {
      method,
      headers,
      body: payload,
      signal: controller.signal,
    });

    if (!response.ok) {
      throw await parseErrorResponse(response);
    }
    return await response.json();
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err && err.name === 'AbortError') {
      throw new ApiError(0, 'Превышено время ожидания ответа сервера.');
    }
    throw new ApiError(0, 'Локальный сервер мониторинга недоступен.');
  } finally {
    globalThis.clearTimeout(timeoutId);
    if (signal) {
      signal.removeEventListener('abort', onExternalAbort);
    }
  }
}

function extractFilename(contentDisposition, fallback) {
  if (!contentDisposition) return fallback;
  const utf8Match = /filename\*=UTF-8''([^;]+)/i.exec(contentDisposition);
  if (utf8Match && utf8Match[1]) {
    try {
      return decodeURIComponent(utf8Match[1]);
    } catch {
      return utf8Match[1];
    }
  }
  const plainMatch = /filename="?([^";]+)"?/i.exec(contentDisposition);
  return (plainMatch && plainMatch[1]) || fallback;
}

/**
 * HTTP client covering all FastAPI /api/v1/* endpoints.
 */
export const apiClient = {
  /* 1. Health & System */
  getHealth(signal) {
    return requestJson('/health', { signal, timeoutMs: 3_500 });
  },

  getSystemInfo(signal) {
    return requestJson('/system/info', { signal });
  },

  getModels(signal) {
    return requestJson('/models', { signal });
  },

  /* 2. Session Lifecycle */
  startLive(body = {}, signal) {
    return requestJson('/session/start-live', { method: 'POST', body, signal });
  },

  startReplay(body, signal) {
    return requestJson('/session/start-replay', { method: 'POST', body, signal });
  },

  uploadLog(options, signal) {
    const formData = new FormData();
    formData.append('file', options.file);
    if (options.meta_file) formData.append('meta_file', options.meta_file);
    if (options.enrich_gpu_file) formData.append('enrich_gpu_file', options.enrich_gpu_file);
    formData.append('source', options.source ?? 'auto');
    formData.append('device_id', options.device_id ?? 'pc1');
    formData.append('timezone', options.timezone ?? 'Asia/Yekaterinburg');
    formData.append('allow_partial', String(options.allow_partial ?? false));
    formData.append('auto_start', String(options.auto_start ?? false));
    formData.append('speed', String(options.speed ?? 10.0));

    return requestJson('/session/upload', {
      method: 'POST',
      formData,
      signal,
      timeoutMs: 60_000,
    });
  },

  pauseSession(signal) {
    return requestJson('/session/pause', { method: 'POST', signal });
  },

  resumeSession(signal) {
    return requestJson('/session/resume', { method: 'POST', signal });
  },

  stopSession(signal) {
    return requestJson('/session/stop', { method: 'POST', signal });
  },

  resetSession(signal) {
    return requestJson('/session/reset', { method: 'POST', signal });
  },

  updateSpeed(speed, signal) {
    return requestJson('/session/speed', {
      method: 'PATCH',
      body: { speed },
      signal,
    });
  },

  getSessionState(signal) {
    return requestJson('/session/state', { signal });
  },

  /* 3. Telemetry, Events, Thresholds & Reports */
  getTelemetryHistory(params = {}, signal) {
    return requestJson('/telemetry/history', {
      query: {
        resolution: params.resolution ?? 'minute',
        limit: params.limit ?? 60,
        since: params.since,
      },
      signal,
    });
  },

  getEvents(params = {}, signal) {
    return requestJson('/events', {
      query: {
        severity: params.severity,
        active_only: params.active_only ?? false,
        limit: params.limit ?? 100,
        offset: params.offset ?? 0,
      },
      signal,
    });
  },

  getThresholds(signal) {
    return requestJson('/thresholds', { signal });
  },

  patchThresholds(patch, signal) {
    return requestJson('/thresholds', {
      method: 'PATCH',
      body: patch,
      signal,
    });
  },

  async exportReport(format = 'json', includeTelemetry = true, signal) {
    const response = await fetch(
      buildApiUrl('/reports/export', { format, include_telemetry: includeTelemetry }),
      { method: 'GET', signal },
    );
    if (!response.ok) {
      throw await parseErrorResponse(response);
    }
    const blob = await response.blob();
    const filename = extractFilename(
      response.headers.get('Content-Disposition'),
      `pc-health-report.${format}`,
    );
    return { blob, filename };
  },

  getSseStreamUrl() {
    return buildApiUrl('/stream/telemetry');
  },
};
