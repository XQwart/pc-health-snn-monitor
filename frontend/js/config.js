/**
 * Runtime API and WebSocket URL configuration.
 * Defaults to same-origin relative URLs ('') so FastAPI StaticFiles serves the UI
 * directly from '/' with zero CORS and zero external configuration.
 * Optional override via `?api=http://127.0.0.1:8000` or `window.__PC_MONITOR_API__`.
 */

const API_PREFIX = '/api/v1';

function normalizeBase(raw) {
  if (typeof raw !== 'string') return '';
  return raw.trim().replace(/\/+$/, '');
}

export function getApiBase() {
  if (typeof window !== 'undefined') {
    try {
      const fromQuery = new URLSearchParams(window.location.search).get('api');
      if (fromQuery) return normalizeBase(fromQuery);
    } catch {
      /* Ignore malformed query strings */
    }
    if (typeof window.__PC_MONITOR_API__ === 'string' && window.__PC_MONITOR_API__.trim()) {
      return normalizeBase(window.__PC_MONITOR_API__);
    }
  }
  return '';
}

function appendQuery(url, query) {
  if (!query) return url;
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value === undefined || value === null || value === '') continue;
    params.set(key, String(value));
  }
  const qs = params.toString();
  return qs ? `${url}?${qs}` : url;
}

export function buildApiUrl(path, query) {
  const normalizedPath = path.startsWith('/') ? path : `/${path}`;
  const base = getApiBase();
  return appendQuery(`${base}${API_PREFIX}${normalizedPath}`, query);
}

export function buildWsUrl(path, query) {
  const origin = globalThis.location?.origin || 'http://127.0.0.1:8000';
  const url = new URL(buildApiUrl(path, query), origin);
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
  return url.href;
}
