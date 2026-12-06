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

const SPEEDS = [1, 5, 10, 30, 60, 120];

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

  function render(state) {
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
      sub.textContent = state.calibration
        ? `Калибровка: ${state.calibration.status} (${state.calibration.pairs_collected}/${state.calibration.min_pairs_required} пар)`
        : 'Управление живым мониторингом, воспроизведением записей и загрузкой сторонних логов';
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
    demoModeBtn.addEventListener('click', () => store.setAppMode('demo'));

    const liveModeBtn = document.createElement('button');
    liveModeBtn.type = 'button';
    liveModeBtn.textContent = 'Сервер';
    liveModeBtn.setAttribute('aria-pressed', String(state.appMode === 'live'));
    liveModeBtn.disabled = state.busy;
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
        retryBtn.disabled = state.busy;
        retryBtn.textContent = 'Проверить сервер';
        retryBtn.addEventListener('click', () => store.retryBackend());
        actions.append(retryBtn);
      }
    }

    topRow.append(desc, actions);
    container.append(topRow);

    /* Second row: Live/Replay/Upload/Playback controls when connected to FastAPI server */
    if (state.appMode === 'live' && state.backendAvailable) {
      const subRow = document.createElement('div');
      subRow.className = 'control-subrow';

      /* Left: start live / replay / upload */
      const startGroup = document.createElement('div');
      startGroup.className = 'control-group';

      const liveBtn = document.createElement('button');
      liveBtn.type = 'button';
      liveBtn.className = 'button button-primary button-compact';
      liveBtn.disabled = state.busy || state.health?.live_sensors_available === false;
      liveBtn.append(iconSvg('i-play'), document.createTextNode('Живые датчики'));
      liveBtn.addEventListener('click', () => store.startLive());
      startGroup.append(liveBtn);

      /* Recording dropdown + Replay button */
      const recSelect = document.createElement('select');
      recSelect.className = 'field-select';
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
      replayBtn.disabled = state.busy || !state.selectedRecordingId;
      replayBtn.append(iconSvg('i-play'), document.createTextNode('Replay'));
      replayBtn.addEventListener('click', () => store.startReplay(state.selectedRecordingId));

      /* Upload log controls */
      const sourceSelect = document.createElement('select');
      sourceSelect.className = 'field-select';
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
          store.uploadLog(file, uploadSource, true);
        }
        fileInput.value = '';
      });

      const uploadBtn = document.createElement('button');
      uploadBtn.type = 'button';
      uploadBtn.className = 'button button-secondary button-compact';
      uploadBtn.disabled = state.busy;
      uploadBtn.append(iconSvg('i-upload'), document.createTextNode('Загрузить CSV'));
      uploadBtn.addEventListener('click', () => fileInput.click());

      startGroup.append(recSelect, replayBtn, sourceSelect, uploadBtn, fileInput);

      /* Right: model, speed, pause/resume/stop/reset */
      const playbackGroup = document.createElement('div');
      playbackGroup.className = 'control-group';

      const modelSelect = document.createElement('select');
      modelSelect.className = 'field-select';
      modelSelect.setAttribute('aria-label', 'Модель прогнозирования');
      const modelOptions = [
        { id: 'auto', label: 'Модель: авто' },
        { id: 'knp_snn', label: 'KNP SNN' },
        { id: 'persistence', label: 'Persistence' },
      ];
      for (const m of modelOptions) {
        const opt = document.createElement('option');
        opt.value = m.id;
        opt.textContent = m.label;
        opt.selected = m.id === state.selectedModel;
        modelSelect.append(opt);
      }
      modelSelect.addEventListener('change', (e) => store.setSelectedModel(e.target.value));

      const speedSelect = document.createElement('select');
      speedSelect.className = 'field-select';
      speedSelect.setAttribute('aria-label', 'Скорость воспроизведения');
      for (const sp of SPEEDS) {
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
      const isRunning = state.sessionState === 'running';
      const isPaused = state.sessionState === 'paused';
      pauseResumeBtn.disabled = state.busy || (!isRunning && !isPaused);
      pauseResumeBtn.append(
        iconSvg(isPaused ? 'i-play' : 'i-pause'),
        document.createTextNode(isPaused ? 'Продолжить' : 'Пауза'),
      );
      pauseResumeBtn.addEventListener('click', () => (isPaused ? store.resume() : store.pause()));

      const stopBtn = document.createElement('button');
      stopBtn.type = 'button';
      stopBtn.className = 'button button-secondary button-compact';
      stopBtn.disabled = state.busy || state.sessionState === 'idle';
      stopBtn.append(iconSvg('i-stop'), document.createTextNode('Стоп'));
      stopBtn.addEventListener('click', () => store.stop());

      const resetBtn = document.createElement('button');
      resetBtn.type = 'button';
      resetBtn.className = 'button button-secondary button-compact';
      resetBtn.disabled = state.busy;
      resetBtn.append(iconSvg('i-reset'), document.createTextNode('Сброс'));
      resetBtn.addEventListener('click', () => store.reset());

      playbackGroup.append(modelSelect, speedSelect, pauseResumeBtn, stopBtn, resetBtn);

      if (state.progress && typeof state.progress.current_row === 'number') {
        const prog = document.createElement('span');
        prog.className = 'progress-inline';
        const pct =
          typeof state.progress.percent === 'number' && Number.isFinite(state.progress.percent)
            ? ` (${state.progress.percent.toFixed(0)}%)`
            : '';
        const totalPart =
          typeof state.progress.total_rows === 'number' ? ` / ${state.progress.total_rows}` : '';
        prog.textContent = `Строка ${state.progress.current_row}${totalPart}${pct}`;
        playbackGroup.append(prog);
      }

      subRow.append(startGroup, playbackGroup);
      container.append(subRow);
    }
  }

  render(store.getState());
  return store.subscribe(render);
}
