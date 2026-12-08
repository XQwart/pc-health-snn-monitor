import { isReplaySession, isSessionActive } from '../state/store.js';

const SVG_NS = 'http://www.w3.org/2000/svg';

function iconSvg(symbolId) {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('class', 'icon');
  svg.setAttribute('aria-hidden', 'true');
  const use = document.createElementNS(SVG_NS, 'use');
  use.setAttribute('href', `#${symbolId}`);
  svg.append(use);
  return svg;
}

const SCENARIOS = [
  { id: 'normal', label: 'Норма' },
  { id: 'warning', label: 'Предупреждение' },
  { id: 'critical', label: 'Критическое' },
];

const SPEEDS = [0.5, 1, 5, 10, 30, 60, 120];
const SESSION_LABELS = {
  idle: 'Остановлено',
  running: 'Запущено',
  paused: 'На паузе',
  completed: 'Завершено',
  error: 'Ошибка сессии',
};
const CALIBRATION_LABELS = {
  not_started: 'ожидание данных',
  calibrating: 'сбор данных',
  calibrated: 'завершена',
};
const RENDER_KEYS = [
  'appMode', 'backendAvailable', 'initializing', 'busy', 'demoScenario', 'demoCpuOnly',
  'sessionMode', 'sessionFilename', 'sessionState', 'recordings', 'selectedRecordingId',
  'models', 'selectedModel', 'speed', 'knpConnected', 'health',
];

const IMPORT_SOURCES = [
  { id: 'auto', label: 'Авто-формат' },
  { id: 'unified', label: 'Unified CSV' },
  { id: 'hwinfo', label: 'HWiNFO' },
  { id: 'aida64', label: 'AIDA64' },
  { id: 'glances', label: 'Glances' },
  { id: 'nvidia_smi', label: 'nvidia-smi' },
];

export function mountControls(container, store) {
  let uploadSource = 'auto';
  let previousState;
  let previousCalibrationText;
  let progressLabel;

  function updateProgress(progress) {
    if (!progressLabel) return;
    progressLabel.hidden = typeof progress?.current_row !== 'number';
    const total = typeof progress?.total_rows === 'number' ? ` / ${progress.total_rows}` : '';
    const percent = Number.isFinite(progress?.percent) ? ` (${progress.percent.toFixed(0)}%)` : '';
    progressLabel.textContent = progressLabel.hidden ? '' : `Строка ${progress.current_row}${total}${percent}`;
  }

  function render(state) {
    const { status, pairs_collected, min_pairs_required } = state.calibration ?? {};
    const calibrationText = status
      ? ` · Калибровка: ${CALIBRATION_LABELS[status] ?? status} (${pairs_collected}/${min_pairs_required} пар)`
      : '';
    // At high replay speeds, ticks arrive faster than a user can operate a replaced control.
    if (previousState && RENDER_KEYS.every((key) => previousState[key] === state[key]) &&
        calibrationText === previousCalibrationText) {
      if (previousState.progress !== state.progress) {
        updateProgress(state.progress);
        previousState = state;
      }
      return;
    }
    previousState = state;
    previousCalibrationText = calibrationText;
    progressLabel = null;
    container.replaceChildren();

    /* Top row: mode info + Demo/Server switcher */
    const topRow = document.createElement('div');
    topRow.className = 'control-row';

    const desc = document.createElement('div');
    desc.className = 'control-description';
    const iconBox = document.createElement('span');
    iconBox.className = 'control-icon';
    iconBox.append(iconSvg(state.appMode === 'demo' ? 'i-flask' : 'i-pulse'));

    const textWrap = document.createElement('div');
    const heading = document.createElement('strong');
    const sub = document.createElement('span');

    if (state.appMode === 'demo') {
      heading.textContent = 'Автономный демонстрационный режим';
      sub.textContent = state.backendAvailable
        ? 'Выберите сценарий интерфейса или переключитесь на локальный сервер'
        : 'Локальный сервер не обнаружен; интерфейс работает автономно на тестовых сценариях';
    } else {
      const modeName =
        state.sessionMode === 'live'
          ? 'живые датчики ПК'
          : state.sessionMode === 'replay' || state.sessionMode === 'uploaded'
            ? `воспроизведение ${state.sessionFilename || 'CSV'}`
            : 'ожидание запуска';
      heading.textContent = `Локальный сервер мониторинга (${modeName})`;
      sub.textContent = state.sessionMode
        ? `${SESSION_LABELS[state.sessionState] ?? ''}${calibrationText}`
        : 'Выберите источник телеметрии';
    }

    textWrap.append(heading, sub);
    desc.append(iconBox, textWrap);

    const actions = document.createElement('div');
    actions.className = 'control-actions';

    /* Mode switcher */
    const modeSwitch = document.createElement('div');
    modeSwitch.className = 'segmented';
    modeSwitch.setAttribute('role', 'group');
    modeSwitch.setAttribute('aria-label', 'Источник данных');

    const demoModeBtn = document.createElement('button');
    demoModeBtn.type = 'button';
    demoModeBtn.textContent = 'Демо';
    demoModeBtn.setAttribute('aria-pressed', String(state.appMode === 'demo'));
    demoModeBtn.disabled = state.busy || state.initializing;
    demoModeBtn.addEventListener('click', () => store.setAppMode('demo'));

    const liveModeBtn = document.createElement('button');
    liveModeBtn.type = 'button';
    liveModeBtn.textContent = 'Сервер';
    liveModeBtn.setAttribute('aria-pressed', String(state.appMode === 'live'));
    liveModeBtn.disabled = state.busy || state.initializing;
    liveModeBtn.addEventListener('click', () => store.setAppMode('live'));

    modeSwitch.append(demoModeBtn, liveModeBtn);
    actions.append(modeSwitch);

    if (state.appMode === 'demo') {
      /* Demo scenario selector */
      const scenarioGroup = document.createElement('div');
      scenarioGroup.className = 'segmented scenario-switch';
      scenarioGroup.setAttribute('role', 'group');
      scenarioGroup.setAttribute('aria-label', 'Сценарий состояния');

      for (const item of SCENARIOS) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.dataset.scenario = item.id;
        btn.setAttribute('aria-pressed', String(state.demoScenario === item.id));
        const dot = document.createElement('span');
        dot.className = `scenario-dot ${item.id}`;
        btn.append(dot, document.createTextNode(item.label));
        btn.addEventListener('click', () => store.setDemoScenario(item.id));
        scenarioGroup.append(btn);
      }

      /* CPU-only toggle chip */
      const cpuOnlyBtn = document.createElement('button');
      cpuOnlyBtn.type = 'button';
      cpuOnlyBtn.className = 'toggle-chip';
      cpuOnlyBtn.setAttribute('aria-pressed', String(state.demoCpuOnly));
      cpuOnlyBtn.title = 'Проверить отображение интерфейса на ПК без дискретной GPU';
      cpuOnlyBtn.textContent = 'Без GPU';
      cpuOnlyBtn.addEventListener('click', () => store.toggleDemoCpuOnly());

      actions.append(scenarioGroup, cpuOnlyBtn);

      if (!state.backendAvailable) {
        const retryBtn = document.createElement('button');
        retryBtn.type = 'button';
        retryBtn.className = 'button button-secondary button-compact';
        retryBtn.disabled = state.busy || state.initializing;
        retryBtn.textContent = 'Проверить сервер';
        retryBtn.addEventListener('click', () => store.retryBackend());
        actions.append(retryBtn);
      }
    }

    topRow.append(desc, actions);
    container.append(topRow);

    /* Second row: Live/Replay/Upload/Playback controls when connected to FastAPI server */
    if (state.appMode === 'live' && state.backendAvailable) {
      const active = isSessionActive(state);
      const cannotStart = active || state.busy || state.initializing;
      const subRow = document.createElement('div');
      subRow.className = 'control-subrow';

      /* Left: start live / replay / upload */
      const startGroup = document.createElement('div');
      startGroup.className = 'control-group';

      const liveBtn = document.createElement('button');
      liveBtn.type = 'button';
      liveBtn.className = 'button button-primary button-compact';
      liveBtn.disabled = cannotStart || state.health?.live_sensors_available === false;
      if (state.health?.live_sensors_available === false) {
        liveBtn.title = 'На сервере недоступен датчик температуры CPU';
      }
      liveBtn.append(iconSvg('i-play'), document.createTextNode('Живые датчики'));
      liveBtn.addEventListener('click', () => store.startLive());
      startGroup.append(liveBtn);

      /* Recording dropdown + Replay button */
      const recSelect = document.createElement('select');
      recSelect.className = 'field-select';
      recSelect.disabled = cannotStart;
      recSelect.setAttribute('aria-label', 'Запись CSV для воспроизведения');
      if (state.recordings.length === 0) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = 'Нет загруженных CSV';
        recSelect.append(opt);
      } else {
        for (const rec of state.recordings) {
          const opt = document.createElement('option');
          opt.value = rec.file_id;
          const gpuTag = rec.has_gpu ? 'CPU+GPU' : 'CPU';
          opt.textContent = `${rec.filename} (${rec.rows} строк, ${gpuTag})`;
          opt.selected = rec.file_id === state.selectedRecordingId;
          recSelect.append(opt);
        }
      }
      recSelect.addEventListener('change', (e) => store.setSelectedRecordingId(e.target.value));

      const replayBtn = document.createElement('button');
      replayBtn.type = 'button';
      replayBtn.className = 'button button-secondary button-compact';
      replayBtn.disabled = cannotStart || !state.selectedRecordingId;
      replayBtn.append(iconSvg('i-play'), document.createTextNode('Replay'));
      replayBtn.addEventListener('click', () => store.startReplay(state.selectedRecordingId));

      /* Upload log controls */
      const sourceSelect = document.createElement('select');
      sourceSelect.className = 'field-select';
      sourceSelect.disabled = cannotStart;
      sourceSelect.setAttribute('aria-label', 'Формат стороннего лога');
      for (const src of IMPORT_SOURCES) {
        const opt = document.createElement('option');
        opt.value = src.id;
        opt.textContent = src.label;
        opt.selected = src.id === uploadSource;
        sourceSelect.append(opt);
      }
      sourceSelect.addEventListener('change', (e) => {
        uploadSource = e.target.value;
      });

      const fileInput = document.createElement('input');
      fileInput.type = 'file';
      fileInput.accept = '.csv,.txt,.log';
      fileInput.hidden = true;
      fileInput.addEventListener('change', (e) => {
        const file = e.target.files && e.target.files[0];
        if (file) {
          store.uploadLog(file, uploadSource);
        }
        fileInput.value = '';
      });

      const uploadBtn = document.createElement('button');
      uploadBtn.type = 'button';
      uploadBtn.className = 'button button-secondary button-compact';
      uploadBtn.disabled = cannotStart;
      uploadBtn.append(iconSvg('i-upload'), document.createTextNode('Загрузить CSV'));
      uploadBtn.addEventListener('click', () => fileInput.click());

      startGroup.append(recSelect, replayBtn, sourceSelect, uploadBtn, fileInput);

      /* Right: model, speed, pause/resume/stop/reset */
      const playbackGroup = document.createElement('div');
      playbackGroup.className = 'control-group';

      const modelSelect = document.createElement('select');
      modelSelect.className = 'field-select';
      modelSelect.disabled = cannotStart;
      modelSelect.setAttribute('aria-label', 'Модель прогнозирования');
      const models = state.models.length ? state.models : [
        { id: 'knp_snn', name: 'KNP SNN' },
        { id: 'persistence', name: 'Persistence' },
      ];
      const modelOptions = [{ id: 'auto', name: 'Модель: авто' }, ...models];
      for (const m of modelOptions) {
        const opt = document.createElement('option');
        opt.value = m.id;
        opt.textContent = m.id === 'knp_snn' && !state.knpConnected
          ? `${m.name} (нет связи)`
          : m.name;
        opt.selected = m.id === state.selectedModel;
        modelSelect.append(opt);
      }
      modelSelect.addEventListener('change', (e) => store.setSelectedModel(e.target.value));

      const speedSelect = document.createElement('select');
      speedSelect.className = 'field-select';
      speedSelect.disabled = state.busy || state.initializing || (active && !isReplaySession(state));
      speedSelect.setAttribute('aria-label', 'Скорость воспроизведения');
      const speeds = SPEEDS.includes(state.speed) ? SPEEDS : [...SPEEDS, state.speed].sort((a, b) => a - b);
      for (const sp of speeds) {
        const opt = document.createElement('option');
        opt.value = String(sp);
        opt.textContent = `${sp}x`;
        opt.selected = Number(state.speed) === sp;
        speedSelect.append(opt);
      }
      speedSelect.addEventListener('change', (e) => store.setSpeed(Number(e.target.value)));

      const pauseResumeBtn = document.createElement('button');
      pauseResumeBtn.type = 'button';
      pauseResumeBtn.className = 'button button-secondary button-compact';
      const isPaused = state.sessionState === 'paused';
      pauseResumeBtn.disabled = state.busy || !active;
      pauseResumeBtn.append(
        iconSvg(isPaused ? 'i-play' : 'i-pause'),
        document.createTextNode(isPaused ? 'Продолжить' : 'Пауза'),
      );
      pauseResumeBtn.addEventListener('click', () => (isPaused ? store.resume() : store.pause()));

      const stopBtn = document.createElement('button');
      stopBtn.type = 'button';
      stopBtn.className = 'button button-secondary button-compact';
      stopBtn.disabled = state.busy || !active;
      stopBtn.append(iconSvg('i-stop'), document.createTextNode('Стоп'));
      stopBtn.addEventListener('click', () => store.stop());

      const resetBtn = document.createElement('button');
      resetBtn.type = 'button';
      resetBtn.className = 'button button-secondary button-compact';
      resetBtn.disabled = state.busy;
      resetBtn.append(iconSvg('i-reset'), document.createTextNode('Сброс'));
      resetBtn.addEventListener('click', () => store.reset());

      playbackGroup.append(modelSelect, speedSelect, pauseResumeBtn, stopBtn, resetBtn);

      progressLabel = document.createElement('span');
      progressLabel.className = 'progress-inline';
      updateProgress(state.progress);
      playbackGroup.append(progressLabel);

      subRow.append(startGroup, playbackGroup);
      container.append(subRow);
    }
  }

  render(store.getState());
  return store.subscribe(render);
}
