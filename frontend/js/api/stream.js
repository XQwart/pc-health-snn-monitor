import { buildApiUrl, buildWsUrl } from '../config.js';

const SSE_EVENT_TYPES = ['snapshot', 'tick', 'minute', 'event', 'status', 'error'];

export function parseStreamMessage(raw) {
  try {
    const parsed = JSON.parse(raw);
    if (!parsed || typeof parsed.type !== 'string') return null;
    return parsed;
  } catch {
    return null;
  }
}

/**
 * Resilient telemetry stream client.
 * Primary transport: WebSocket (/api/v1/ws/telemetry) with ping heartbeat and exponential backoff.
 * Fallback transport: Server-Sent Events (GET /api/v1/stream/telemetry).
 */
export class TelemetryStreamClient {
  constructor(callbacks, options = {}) {
    this.callbacks = callbacks;
    this.includeHistory = options.includeHistory ?? true;
    this.historyLimit = options.historyLimit ?? 30;
    this.maxBackoffMs = options.maxBackoffMs ?? 15_000;
    this.pingIntervalMs = options.pingIntervalMs ?? 20_000;

    this.ws = null;
    this.sse = null;
    this.reconnectTimer = null;
    this.pingTimer = null;
    this.attempt = 0;
    this.wsFailures = 0;
    this.closed = false;
  }

  connect() {
    this.closed = false;
    this.clearTimers();
    this.openWebSocket();
  }

  close() {
    this.closed = true;
    this.clearTimers();
    this.teardownConnections();
    this.callbacks.onStatusChange('disconnected', 'none');
  }

  clearTimers() {
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.pingTimer !== null) {
      clearInterval(this.pingTimer);
      this.pingTimer = null;
    }
  }

  teardownConnections() {
    if (this.ws) {
      this.ws.onopen = null;
      this.ws.onmessage = null;
      this.ws.onerror = null;
      this.ws.onclose = null;
      if (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING) {
        this.ws.close();
      }
      this.ws = null;
    }
    if (this.sse) {
      this.sse.close();
      this.sse = null;
    }
  }

  openWebSocket() {
    if (this.closed) return;
    this.teardownConnections();

    if (typeof WebSocket === 'undefined') {
      this.openSse();
      return;
    }

    this.callbacks.onStatusChange(this.attempt === 0 ? 'connecting' : 'reconnecting', 'ws');

    let opened = false;
    let ws;
    try {
      const url = buildWsUrl('/ws/telemetry', {
        include_history: this.includeHistory,
        history_limit: this.historyLimit,
      });
      ws = new WebSocket(url);
    } catch {
      this.openSse();
      return;
    }
    this.ws = ws;

    ws.onopen = () => {
      if (this.closed) return;
      opened = true;
      this.attempt = 0;
      this.wsFailures = 0;
      this.callbacks.onStatusChange('connected', 'ws');
      this.startPingHeartbeat();
    };

    ws.onmessage = (event) => {
      if (this.closed || typeof event.data !== 'string') return;
      const msg = parseStreamMessage(event.data);
      if (msg) this.callbacks.onMessage(msg);
    };

    ws.onerror = () => {
      /* Handled cleanly in onclose */
    };

    ws.onclose = () => {
      if (this.closed) return;
      this.clearTimers();
      this.ws = null;

      if (!opened) {
        this.wsFailures += 1;
        if (this.wsFailures >= 2 && typeof EventSource !== 'undefined') {
          this.openSse();
          return;
        }
      }
      this.scheduleReconnect('ws');
    };
  }

  openSse() {
    if (this.closed || typeof EventSource === 'undefined') return;
    this.teardownConnections();

    const url = buildApiUrl('/stream/telemetry', {
      include_history: this.includeHistory,
      history_limit: this.historyLimit,
    });
    this.callbacks.onStatusChange(this.attempt === 0 ? 'connecting' : 'reconnecting', 'sse');

    const sse = new EventSource(url);
    this.sse = sse;

    sse.onopen = () => {
      if (this.closed) return;
      this.attempt = 0;
      this.callbacks.onStatusChange('connected', 'sse');
    };

    for (const eventType of SSE_EVENT_TYPES) {
      sse.addEventListener(eventType, (event) => {
        if (this.closed) return;
        const parsed = parseStreamMessage(event.data);
        if (parsed) {
          this.callbacks.onMessage(parsed);
          return;
        }
        try {
          const payload = JSON.parse(event.data);
          this.callbacks.onMessage({
            type: eventType,
            timestamp: new Date().toISOString(),
            payload,
          });
        } catch {
          /* Ignore malformed SSE frames */
        }
      });
    }

    sse.onerror = (event) => {
      // The backend can also send a named SSE "error" carrying a session error.
      if (this.closed || typeof event.data === 'string') return;
      this.teardownConnections();
      this.scheduleReconnect('sse');
    };
  }

  startPingHeartbeat() {
    this.clearTimers();
    this.pingTimer = setInterval(() => {
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        this.ws.send(JSON.stringify({ type: 'ping' }));
      }
    }, this.pingIntervalMs);
  }

  scheduleReconnect(transport) {
    if (this.closed) return;
    const delayMs = Math.min(1000 * 2 ** this.attempt, this.maxBackoffMs);
    this.attempt += 1;
    this.callbacks.onStatusChange('reconnecting', transport);
    this.reconnectTimer = setTimeout(() => {
      if (this.closed) return;
      if (transport === 'sse') {
        this.openSse();
      } else {
        this.openWebSocket();
      }
    }, delayMs);
  }
}
