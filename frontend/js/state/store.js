import { ApiError, apiClient } from '../api/client.js';
import {
  appendMinuteSample,
  mapDeviceFromDto,
  mapForecastFromDto,
  mapHealthFromDto,
  mapMinutePointFromDto,
  mapThresholdsFromDto,
  mapThresholdsToPatch,
  mapTickFromDto,
  upsertAlertEvent,
} from '../api/mappers.js';
import { TelemetryStreamClient } from '../api/stream.js';
import { DEFAULT_THRESHOLDS, buildDemoDataset } from '../utils/demoData.js';
import { downloadDemoCsv, downloadDemoJson, triggerBlobDownload } from '../utils/export.js';
import { evaluateState } from '../utils/state.js';

const THEME_STORAGE_KEY = 'monitor-theme';
const HISTORY_LIMIT = 60;

export function isSessionActive(state) {
  return state.sessionState === 'running' || state.sessionState === 'paused';
}

export function isReplaySession(state) {
  return state.sessionMode === 'replay' || state.sessionMode === 'uploaded';
}

function readInitialTheme() {
  const fromDom = document.documentElement.dataset.theme;
  if (fromDom === 'light' || fromDom === 'dark') return fromDom;
  try {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === 'light' || saved === 'dark') return saved;
  } catch {
    /* Optional storage */
  }
  return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches
    ? 'dark'
    : 'light';
}

function applyThemeToDom(theme) {
  document.documentElement.dataset.theme = theme;
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) {
    meta.setAttribute('content', theme === 'dark' ? '#0f141d' : '#f8fafc');
  }
}

function readInitialDemoScenario() {
  try {
    const requested = new URLSearchParams(window.location.search).get('state');
    if (requested === 'normal' || requested === 'warning' || requested === 'critical') {
      return requested;
    }
  } catch {
    /* Ignore invalid URL */
  }
  return 'normal';
}

export function createStore() {
  const initialScenario = readInitialDemoScenario();
  const initialDemo = buildDemoDataset(false);
  const initialBundle = initialDemo.scenarios[initialScenario];

  let state = {
    appMode: 'demo',
    backendAvailable: false,
    health: null,
    streamStatus: 'disconnected',
    streamTransport: 'none',

    sessionId: null,
    sessionState: 'idle',
    sessionMode: null,
    sessionFilename: null,
    speed: 10,
    progress: null,
    activeModel: 'demo_snn',
    knpConnected: false,
    selectedModel: 'auto',
    models: [],
    recordings: [],
    selectedRecordingId: '',
    calibration: null,

    device: initialDemo.device,
    thresholds: { ...DEFAULT_THRESHOLDS },
    rawThresholds: null,
    samples: initialBundle.samples,
    latestTick: null,
    forecast: initialBundle.forecast,
    evaluation: evaluateState(initialBundle.samples, initialBundle.forecast, DEFAULT_THRESHOLDS),
    events: initialBundle.events,
    eventSeverityFilter: 'all',

    demoScenario: initialScenario,
    demoCpuOnly: false,
    demoThresholds: { ...DEFAULT_THRESHOLDS },

    selectedGroup: 'cpu',
    cpuView: 'temperature',
    windowMinutes: 30,
    layers: { forecast: true, band: true, warning: true, critical: true },
    metricsScope: 'group',

    theme: readInitialTheme(),
    thresholdsModalOpen: false,
    busy: false,
    initializing: true,
    error: null,
  };

  const listeners = new Set();
  let streamClient = null;
  let streamSessionRevision = 0;
  let liveSnapshot = {
    device: null,
    thresholds: { ...DEFAULT_THRESHOLDS },
    rawThresholds: null,
    samples: [],
    latestTick: null,
    forecast: null,
    evaluation: { state: 'unknown', reasons: ['no-measurements'] },
    events: [],
  };

  function notify() {
    for (const listener of listeners) {
      listener(state);
    }
  }

  function setState(patch) {
    state = { ...state, ...patch };
    notify();
  }

  function formatError(err) {
    if (err instanceof ApiError) {
      return err.traceId ? `${err.message} (traceId: ${err.traceId})` : err.message;
    }
    if (err instanceof Error && err.message) return err.message;
    return 'Произошла непредвиденная ошибка.';
  }

  function applyDemoView(scenario, cpuOnly, thresholdsOverride) {
    const dataset = buildDemoDataset(cpuOnly);
    const thresholds = thresholdsOverride ? { ...thresholdsOverride } : { ...state.demoThresholds };
    const bundle = dataset.scenarios[scenario] || dataset.scenarios.normal;
    const evaluation = evaluateState(bundle.samples, bundle.forecast, thresholds);

    setState({
      appMode: 'demo',
      demoScenario: scenario,
      demoCpuOnly: cpuOnly,
      demoThresholds: thresholds,
      device: dataset.device,
      thresholds,
      samples: bundle.samples,
      latestTick: null,
      forecast: bundle.forecast,
      evaluation,
      events: bundle.events,
      activeModel: 'demo_snn',
      error: null,
    });
  }

  function applySessionDto(dto, hasSnapshotHistory = false) {
    if (!dto) return;
    const sessionId = dto.session_id ?? null;
    const sessionChanged = sessionId !== state.sessionId;
    const rawThresholds = dto.thresholds || liveSnapshot.rawThresholds;
    const mappedThresholds = dto.thresholds
      ? mapThresholdsFromDto(dto.thresholds)
      : liveSnapshot.thresholds;
    const mappedDevice = dto.device ? mapDeviceFromDto(dto.device) : liveSnapshot.device;
    const mappedForecast =
      dto.forecast !== undefined || sessionChanged
        ? mapForecastFromDto(dto.forecast)
        : liveSnapshot.forecast;
    const mappedTick = dto.latest_tick
      ? mapTickFromDto(dto.latest_tick, rawThresholds)
      : sessionChanged ? null : liveSnapshot.latestTick;

    const clearHistory = sessionChanged && !hasSnapshotHistory;
    let samples = clearHistory ? [] : liveSnapshot.samples;
    const events = clearHistory ? [] : liveSnapshot.events;
    if (dto.latest_minute) {
      samples = appendMinuteSample(
        samples,
        mapMinutePointFromDto(dto.latest_minute, rawThresholds),
        HISTORY_LIMIT,
      );
    }

    const mappedHealth =
      mapHealthFromDto(dto.health) || evaluateState(samples, mappedForecast, mappedThresholds);

    liveSnapshot = {
      ...liveSnapshot,
      device: mappedDevice,
      thresholds: mappedThresholds,
      rawThresholds,
      samples,
      latestTick: mappedTick,
      forecast: mappedForecast,
      evaluation: mappedHealth,
      events,
    };

    const patch = {
      sessionId,
      sessionState: dto.state || 'idle',
      sessionMode: dto.mode ?? null,
      sessionFilename: dto.filename ?? null,
      speed: ['running', 'paused'].includes(dto.state) &&
        ['replay', 'uploaded'].includes(dto.mode) && Number.isFinite(dto.speed)
        ? dto.speed
        : state.speed,
      progress: dto.progress ?? null,
      activeModel: dto.active_model || state.activeModel,
      knpConnected: dto.knp_connected ?? state.knpConnected,
      calibration: dto.calibration ?? null,
      error: dto.error_message || null,
    };

    if (state.appMode === 'live') {
      Object.assign(patch, {
        device: mappedDevice || state.device,
        thresholds: mappedThresholds,
        rawThresholds,
        samples,
        latestTick: mappedTick,
        forecast: mappedForecast,
        evaluation: mappedHealth,
        events,
      });
    }

    setState(patch);
  }

  function handleStreamMessage(message) {
    if (!message || typeof message.type !== 'string') return;
    const payload = message.payload;

    if (message.type === 'snapshot' && payload) {
      const rawThresholds = payload.session?.thresholds || liveSnapshot.rawThresholds;
      const mappedThresholds = payload.session?.thresholds
        ? mapThresholdsFromDto(payload.session.thresholds)
        : liveSnapshot.thresholds;
      const historyItems = Array.isArray(payload.history)
        ? payload.history.map((item) => mapMinutePointFromDto(item, rawThresholds))
        : [];
      const events = Array.isArray(payload.events) ? payload.events : [];

      liveSnapshot = {
        ...liveSnapshot,
        rawThresholds,
        thresholds: mappedThresholds,
        samples: historyItems,
        events,
      };

      if (payload.session) {
        streamSessionRevision += 1;
        applySessionDto(payload.session, true);
      } else if (state.appMode === 'live') {
        setState({ samples: liveSnapshot.samples, events: liveSnapshot.events });
      }
      return;
    }

    if (message.type === 'tick' && payload && payload.tick) {
      const mappedTick = mapTickFromDto(payload.tick, liveSnapshot.rawThresholds);
      liveSnapshot = { ...liveSnapshot, latestTick: mappedTick };
      if (state.appMode === 'live') {
        setState({
          latestTick: mappedTick,
          progress: payload.progress ?? state.progress,
        });
      }
      return;
    }

    if (message.type === 'minute' && payload && payload.point) {
      const point = mapMinutePointFromDto(payload.point, liveSnapshot.rawThresholds);
      const nextSamples = appendMinuteSample(liveSnapshot.samples, point, HISTORY_LIMIT);
      const nextForecast =
        payload.forecast !== undefined
          ? mapForecastFromDto(payload.forecast)
          : liveSnapshot.forecast;
      const nextEvaluation =
        mapHealthFromDto(payload.health) ||
        evaluateState(nextSamples, nextForecast, liveSnapshot.thresholds);

      liveSnapshot = {
        ...liveSnapshot,
        samples: nextSamples,
        forecast: nextForecast,
        evaluation: nextEvaluation,
      };

      if (state.appMode === 'live') {
        setState({
          samples: nextSamples,
          forecast: nextForecast,
          evaluation: nextEvaluation,
          calibration: payload.calibration ?? state.calibration,
        });
      }
      return;
    }

    if (message.type === 'event' && payload) {
      const nextEvents = upsertAlertEvent(liveSnapshot.events, payload, 100);
      liveSnapshot = { ...liveSnapshot, events: nextEvents };
      if (state.appMode === 'live') {
        setState({ events: nextEvents });
      }
      return;
    }

    if (message.type === 'status' && payload) {
      streamSessionRevision += 1;
      applySessionDto(payload);
      return;
    }

    if (message.type === 'error' && payload) {
      setState({ error: payload.detail || 'Ошибка потока телеметрии.' });
    }
  }

  function connectStream() {
    if (streamClient) {
      streamClient.close();
      streamClient = null;
    }
    streamClient = new TelemetryStreamClient(
      {
        onMessage: handleStreamMessage,
        onStatusChange: (streamStatus, streamTransport) => {
          setState({ streamStatus, streamTransport });
        },
      },
      { includeHistory: true, historyLimit: HISTORY_LIMIT },
    );
    streamClient.connect();
  }

  function disconnectStream() {
    if (streamClient) {
      streamClient.close();
      streamClient = null;
    }
    setState({ streamStatus: 'disconnected', streamTransport: 'none' });
  }

  async function hydrateLiveFromBackend() {
    const [sysRes, modelsRes, stateRes, historyRes, eventsRes, thresholdsRes] =
      await Promise.allSettled([
        apiClient.getSystemInfo(),
        apiClient.getModels(),
        apiClient.getSessionState(),
        apiClient.getTelemetryHistory({ resolution: 'minute', limit: HISTORY_LIMIT }),
        apiClient.getEvents({ limit: 100, offset: 0 }),
        apiClient.getThresholds(),
      ]);

    const sysInfo = sysRes.status === 'fulfilled' ? sysRes.value : null;
    const modelsData = modelsRes.status === 'fulfilled' ? modelsRes.value : null;
    const sessionData = stateRes.status === 'fulfilled' ? stateRes.value : null;
    const historyData = historyRes.status === 'fulfilled' ? historyRes.value : null;
    const eventsData = eventsRes.status === 'fulfilled' ? eventsRes.value : null;
    const thresholdsDto =
      thresholdsRes.status === 'fulfilled'
        ? thresholdsRes.value
        : sessionData?.thresholds || sysInfo?.hardware_thresholds || null;

    const mappedThresholds = mapThresholdsFromDto(thresholdsDto);
    const mappedDevice = mapDeviceFromDto(sessionData?.device || sysInfo?.device);
    const mappedSamples = Array.isArray(historyData?.items)
      ? historyData.items.map((item) => mapMinutePointFromDto(item, thresholdsDto))
      : [];
    const mappedForecast = mapForecastFromDto(sessionData?.forecast || historyData?.forecast);
    const mappedEvents = Array.isArray(eventsData?.items) ? eventsData.items : [];
    const mappedEvaluation =
      mapHealthFromDto(sessionData?.health) ||
      evaluateState(mappedSamples, mappedForecast, mappedThresholds);

    const recordings = Array.isArray(sysInfo?.available_recordings)
      ? sysInfo.available_recordings
      : [];
    const models = Array.isArray(modelsData?.items) ? modelsData.items : [];
    const selectedRecordingId =
      state.selectedRecordingId && recordings.some((r) => r.file_id === state.selectedRecordingId)
        ? state.selectedRecordingId
        : recordings[0]?.file_id || '';

    liveSnapshot = {
      device: mappedDevice,
      thresholds: mappedThresholds,
      rawThresholds: thresholdsDto,
      samples: mappedSamples,
      latestTick: sessionData?.latest_tick
        ? mapTickFromDto(sessionData.latest_tick, thresholdsDto)
        : null,
      forecast: mappedForecast,
      evaluation: mappedEvaluation,
      events: mappedEvents,
    };

    setState({
      appMode: 'live',
      backendAvailable: true,
      recordings,
      selectedRecordingId,
      models,
      activeModel: sessionData?.active_model || modelsData?.active_model || state.health?.active_model || 'knp_snn',
      knpConnected: sessionData?.knp_connected ?? state.health?.knp_connected ?? false,
      sessionId: sessionData?.session_id ?? null,
      sessionState: sessionData?.state || 'idle',
      sessionMode: sessionData?.mode ?? null,
      sessionFilename: sessionData?.filename ?? null,
      speed: ['replay', 'uploaded'].includes(sessionData?.mode)
        ? sessionData.speed ?? state.speed
        : state.speed,
      progress: sessionData?.progress ?? null,
      calibration: sessionData?.calibration || historyData?.calibration || null,
      device: mappedDevice,
      thresholds: mappedThresholds,
      rawThresholds: thresholdsDto,
      samples: mappedSamples,
      latestTick: liveSnapshot.latestTick,
      forecast: mappedForecast,
      evaluation: mappedEvaluation,
      events: mappedEvents,
      error: sessionData?.error_message || null,
    });

    connectStream();
  }

  async function init() {
    applyThemeToDom(state.theme);
    setState({ initializing: true });

    try {
      const health = await apiClient.getHealth();
      setState({ backendAvailable: true, health });
      await hydrateLiveFromBackend();
    } catch {
      disconnectStream();
      setState({ backendAvailable: false, health: null });
      applyDemoView(state.demoScenario, state.demoCpuOnly, state.demoThresholds);
    } finally {
      setState({ initializing: false });
    }
  }

  async function runBusyAction(fn) {
    setState({ busy: true, error: null });
    try {
      await fn();
    } catch (err) {
      setState({ error: formatError(err) });
    } finally {
      setState({ busy: false });
    }
  }

  async function applySessionResponse(request) {
    const revision = streamSessionRevision;
    const dto = await request();
    // The stream may have already delivered a newer state (e.g. a short replay completed).
    if (revision === streamSessionRevision) applySessionDto(dto);
  }

  /* Sync system theme & cross-tab theme updates */
  if (typeof window !== 'undefined') {
    const media = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)');
    if (media && typeof media.addEventListener === 'function') {
      media.addEventListener('change', (event) => {
        let saved = null;
        try {
          saved = localStorage.getItem(THEME_STORAGE_KEY);
        } catch {
          /* ignore */
        }
        if (saved === 'light' || saved === 'dark') return;
        const next = event.matches ? 'dark' : 'light';
        applyThemeToDom(next);
        setState({ theme: next });
      });
    }
    window.addEventListener('storage', (event) => {
      if (event.key !== THEME_STORAGE_KEY) return;
      if (event.newValue !== 'light' && event.newValue !== 'dark') return;
      applyThemeToDom(event.newValue);
      setState({ theme: event.newValue });
    });
  }

  return {
    getState: () => state,

    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },

    init,

    async retryBackend() {
      await runBusyAction(async () => {
        const health = await apiClient.getHealth();
        setState({ backendAvailable: true, health });
        await hydrateLiveFromBackend();
      });
    },

    async setAppMode(mode) {
      if (mode === state.appMode) return;
      if (mode === 'demo') {
        disconnectStream();
        applyDemoView(state.demoScenario, state.demoCpuOnly, state.demoThresholds);
        return;
      }
      if (!state.backendAvailable) {
        await this.retryBackend();
        return;
      }
      await runBusyAction(async () => {
        await hydrateLiveFromBackend();
      });
    },

    setDemoScenario(scenario) {
      if (!['normal', 'warning', 'critical'].includes(scenario)) return;
      try {
        const url = new URL(window.location.href);
        url.searchParams.set('state', scenario);
        window.history.replaceState(null, '', url);
      } catch {
        /* ignore */
      }
      applyDemoView(scenario, state.demoCpuOnly, state.demoThresholds);
    },

    toggleDemoCpuOnly() {
      applyDemoView(state.demoScenario, !state.demoCpuOnly, state.demoThresholds);
    },

    setSelectedGroup(group) {
      if (!['cpu', 'memory', 'gpu'].includes(group)) return;
      setState({ selectedGroup: group });
    },

    setCpuView(view) {
      if (!['temperature', 'load'].includes(view)) return;
      setState({ cpuView: view });
    },

    setWindowMinutes(minutes) {
      if (minutes !== 15 && minutes !== 30) return;
      setState({ windowMinutes: minutes });
    },

    toggleLayer(layer) {
      if (!Object.prototype.hasOwnProperty.call(state.layers, layer)) return;
      setState({
        layers: {
          ...state.layers,
          [layer]: !state.layers[layer],
        },
      });
    },

    setMetricsScope(scope) {
      if (scope !== 'group' && scope !== 'all') return;
      setState({ metricsScope: scope });
    },

    async setEventSeverityFilter(severity) {
      if (!['all', 'info', 'warning', 'critical'].includes(severity)) return;
      setState({ eventSeverityFilter: severity });
      if (state.appMode === 'live' && state.backendAvailable) {
        try {
          const res = await apiClient.getEvents({
            severity: severity === 'all' ? undefined : severity,
            limit: 100,
            offset: 0,
          });
          if (Array.isArray(res?.items) && severity === 'all') {
            liveSnapshot = { ...liveSnapshot, events: res.items };
            setState({ events: res.items });
          }
        } catch {
          /* Client-side filter continues working on buffered events */
        }
      }
    },

    toggleTheme() {
      const next = state.theme === 'dark' ? 'light' : 'dark';
      try {
        localStorage.setItem(THEME_STORAGE_KEY, next);
      } catch {
        /* Storage optional */
      }
      applyThemeToDom(next);
      setState({ theme: next });
    },

    async openThresholdsModal() {
      setState({ thresholdsModalOpen: true });
      if (state.appMode === 'live' && state.backendAvailable) {
        try {
          const dto = await apiClient.getThresholds();
          const mapped = mapThresholdsFromDto(dto);
          liveSnapshot = { ...liveSnapshot, rawThresholds: dto, thresholds: mapped };
          setState({ rawThresholds: dto, thresholds: mapped });
        } catch {
          /* Keep existing thresholds in modal */
        }
      }
    },

    closeThresholdsModal() {
      setState({ thresholdsModalOpen: false });
    },

    async saveThresholds(nextConfig) {
      if (state.appMode === 'demo') {
        const merged = { ...state.demoThresholds, ...nextConfig };
        applyDemoView(state.demoScenario, state.demoCpuOnly, merged);
        setState({ thresholdsModalOpen: false });
        return;
      }

      await runBusyAction(async () => {
        const updatedDto = await apiClient.patchThresholds(mapThresholdsToPatch(nextConfig));
        const mapped = mapThresholdsFromDto(updatedDto);
        liveSnapshot = { ...liveSnapshot, rawThresholds: updatedDto, thresholds: mapped };
        setState({
          rawThresholds: updatedDto,
          thresholds: mapped,
          thresholdsModalOpen: false,
        });
      });
    },

    setSelectedModel(model) {
      setState({ selectedModel: model });
    },

    setSelectedRecordingId(fileId) {
      setState({ selectedRecordingId: fileId });
    },

    async startLive() {
      await runBusyAction(() =>
        applySessionResponse(() => apiClient.startLive({
          gpu_backend: 'auto',
          model: state.selectedModel,
        })),
      );
    },

    async startReplay(fileId) {
      const targetId = fileId || state.selectedRecordingId;
      if (!targetId) {
        setState({ error: 'Выберите CSV-запись для воспроизведения.' });
        return;
      }
      await runBusyAction(() =>
        applySessionResponse(() => apiClient.startReplay({
          file_id: targetId,
          speed: state.speed,
          model: state.selectedModel,
          loop: false,
        })),
      );
    },

    async uploadLog(file, source = 'auto') {
      if (!file) return;
      const deviceId = /^pc\d+$/.test(state.device?.id || '') ? state.device.id : 'pc1';
      const { speed, selectedModel } = state;
      await runBusyAction(async () => {
        const res = await apiClient.uploadLog({
          file,
          source,
          device_id: deviceId,
          timezone: state.device?.timeZone || 'Asia/Yekaterinburg',
          allow_partial: false,
          auto_start: false,
        });

        try {
          const sysInfo = await apiClient.getSystemInfo();
          if (Array.isArray(sysInfo?.available_recordings)) {
            setState({ recordings: sysInfo.available_recordings });
          }
        } catch {
          /* The upload response still contains enough data to select the file. */
        }
        if (!state.recordings.some((rec) => rec.file_id === res.file_id)) {
          setState({ recordings: [...state.recordings, { ...res, rows: res.rows_written }] });
        }
        setState({ selectedRecordingId: res.file_id });
        // Upload auto_start always uses auto. Start separately with the UI selection.
        await applySessionResponse(() => apiClient.startReplay({
          file_id: res.file_id,
          speed,
          model: selectedModel,
        }));
      });
    },

    async pause() {
      await runBusyAction(() => applySessionResponse(() => apiClient.pauseSession()));
    },

    async resume() {
      await runBusyAction(() => applySessionResponse(() => apiClient.resumeSession()));
    },

    async stop() {
      await runBusyAction(() => applySessionResponse(() => apiClient.stopSession()));
    },

    async reset() {
      await runBusyAction(() => applySessionResponse(() => apiClient.resetSession()));
    },

    async setSpeed(speed) {
      const numeric = Number(speed);
      if (!Number.isFinite(numeric) || numeric < 0.5 || numeric > 120) return;
      if (state.appMode === 'live' && isSessionActive(state)) {
        if (!isReplaySession(state)) return;
        await runBusyAction(() => applySessionResponse(() => apiClient.updateSpeed(numeric)));
      } else {
        setState({ speed: numeric });
      }
    },

    async exportReport(format = 'json') {
      if (state.appMode === 'demo') {
        if (format === 'csv') {
          downloadDemoCsv(state.samples, state.demoScenario);
        } else {
          downloadDemoJson({
            schemaVersion: '1.0',
            mode: 'demo',
            scenario: state.demoScenario,
            device: state.device,
            thresholds: state.thresholds,
            samples: state.samples,
            forecast: state.forecast,
            events: state.events,
          });
        }
        return;
      }

      await runBusyAction(async () => {
        const { blob, filename } = await apiClient.exportReport(format, true);
        triggerBlobDownload(blob, filename);
      });
    },

    clearError() {
      setState({ error: null });
    },
  };
}
