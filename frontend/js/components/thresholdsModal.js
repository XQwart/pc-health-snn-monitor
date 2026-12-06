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

export function mountThresholdsModal(container, store) {
  let currentlyOpen = false;

  function handleKeyDown(event) {
    if (event.key === 'Escape' && currentlyOpen) {
      store.closeThresholdsModal();
    }
  }
  document.addEventListener('keydown', handleKeyDown);

  function buildField(id, labelText, value, attrs = {}, fullWidth = false) {
    const wrap = document.createElement('div');
    wrap.className = `form-field${fullWidth ? ' full' : ''}`;
    const label = document.createElement('label');
    label.htmlFor = id;
    label.textContent = labelText;
    const input = document.createElement('input');
    input.id = id;
    input.name = id;
    input.type = 'number';
    input.value = value !== null && value !== undefined ? String(value) : '';
    for (const [k, v] of Object.entries(attrs)) {
      input.setAttribute(k, String(v));
    }
    wrap.append(label, input);
    return { wrap, input };
  }

  function render(state) {
    if (!state.thresholdsModalOpen) {
      if (currentlyOpen) {
        container.replaceChildren();
        currentlyOpen = false;
      }
      return;
    }

    /* Do not clobber user edits if modal is already mounted while live telemetry streams */
    if (currentlyOpen) return;
    currentlyOpen = true;

    const t = state.thresholds;
    const backdrop = document.createElement('div');
    backdrop.className = 'modal-backdrop';
    backdrop.setAttribute('role', 'dialog');
    backdrop.setAttribute('aria-modal', 'true');
    backdrop.setAttribute('aria-labelledby', 'thresholds-modal-title');
    backdrop.addEventListener('click', (event) => {
      if (event.target === backdrop) store.closeThresholdsModal();
    });

    const card = document.createElement('div');
    card.className = 'modal-card';

    const header = document.createElement('div');
    header.className = 'modal-header';
    const title = document.createElement('h2');
    title.id = 'thresholds-modal-title';
    title.textContent = 'Пороги перегрева и калибровка';

    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'button button-secondary button-compact';
    closeBtn.setAttribute('aria-label', 'Закрыть окно');
    closeBtn.append(iconSvg('i-close'));
    closeBtn.addEventListener('click', () => store.closeThresholdsModal());
    header.append(title, closeBtn);

    const note = document.createElement('p');
    note.className = 'modal-note';
    note.textContent =
      state.appMode === 'live'
        ? 'Изменения отправляются на локальный сервер (PATCH /api/v1/thresholds) и применяются сразу.'
        : 'Изменения применяются локально к текущему демо-сценарию.';

    const form = document.createElement('form');
    form.className = 'modal-form';

    const fCpuWarn = buildField('cpu-warn', 'Предупреждение CPU (°C)', t.cpuWarning, {
      min: 40,
      max: 115,
      step: 0.5,
      required: 'true',
    });
    const fCpuCrit = buildField('cpu-crit', 'Критический порог CPU (°C)', t.cpuCritical, {
      min: 45,
      max: 120,
      step: 0.5,
      required: 'true',
    });
    const fGpuWarn = buildField('gpu-warn', 'Предупреждение GPU (°C)', t.gpuWarning, {
      min: 40,
      max: 115,
      step: 0.5,
      required: 'true',
    });
    const fGpuCrit = buildField('gpu-crit', 'Критический порог GPU (°C)', t.gpuCritical, {
      min: 45,
      max: 120,
      step: 0.5,
      required: 'true',
    });
    const fDev = buildField('cpu-dev', 'Коридор отклонения CPU (±°C)', t.deviation, {
      min: 0.5,
      max: 25,
      step: 0.1,
      required: 'true',
    });
    const fCons = buildField('cons-min', 'Минут подряд для алерта', t.consecutiveMinutes, {
      min: 1,
      max: 15,
      step: 1,
      required: 'true',
    });

    /* GPU thermal rule selector */
    const ruleField = document.createElement('div');
    ruleField.className = 'form-field full';
    const ruleLabel = document.createElement('label');
    ruleLabel.htmlFor = 'gpu-rule';
    ruleLabel.textContent = 'Правило теплового троттлинга GPU';
    const ruleSelect = document.createElement('select');
    ruleSelect.id = 'gpu-rule';
    const optRefined = document.createElement('option');
    optRefined.value = 'refined';
    optRefined.textContent = 'Уточнённое (учитывать троттлинг GPU только выше порога предупреждения)';
    optRefined.selected = t.gpuRule !== 'base';
    const optBase = document.createElement('option');
    optBase.value = 'base';
    optBase.textContent = 'Базовое (реагировать на любой флаг теплового троттлинга GPU)';
    optBase.selected = t.gpuRule === 'base';
    ruleSelect.append(optRefined, optBase);
    ruleField.append(ruleLabel, ruleSelect);

    const errorEl = document.createElement('div');
    errorEl.className = 'modal-error';
    errorEl.hidden = true;

    const actions = document.createElement('div');
    actions.className = 'modal-actions';

    const cancelBtn = document.createElement('button');
    cancelBtn.type = 'button';
    cancelBtn.className = 'button button-secondary';
    cancelBtn.textContent = 'Отмена';
    cancelBtn.addEventListener('click', () => store.closeThresholdsModal());

    const submitBtn = document.createElement('button');
    submitBtn.type = 'submit';
    submitBtn.className = 'button button-primary';
    submitBtn.textContent = 'Сохранить';

    actions.append(cancelBtn, submitBtn);

    form.append(
      fCpuWarn.wrap,
      fCpuCrit.wrap,
      fGpuWarn.wrap,
      fGpuCrit.wrap,
      fDev.wrap,
      fCons.wrap,
      ruleField,
      errorEl,
      actions,
    );

    form.addEventListener('submit', (event) => {
      event.preventDefault();
      const cpuWarning = Number(fCpuWarn.input.value);
      const cpuCritical = Number(fCpuCrit.input.value);
      const gpuWarning = Number(fGpuWarn.input.value);
      const gpuCritical = Number(fGpuCrit.input.value);
      const deviation = Number(fDev.input.value);
      const consecutiveMinutes = Math.round(Number(fCons.input.value));
      const gpuRule = ruleSelect.value === 'base' ? 'base' : 'refined';

      if (
        !Number.isFinite(cpuWarning) ||
        !Number.isFinite(cpuCritical) ||
        cpuWarning >= cpuCritical
      ) {
        errorEl.textContent = 'Порог предупреждения CPU должен быть ниже критического порога CPU.';
        errorEl.hidden = false;
        return;
      }
      if (
        !Number.isFinite(gpuWarning) ||
        !Number.isFinite(gpuCritical) ||
        gpuWarning >= gpuCritical
      ) {
        errorEl.textContent = 'Порог предупреждения GPU должен быть ниже критического порога GPU.';
        errorEl.hidden = false;
        return;
      }
      if (!Number.isFinite(deviation) || deviation <= 0) {
        errorEl.textContent = 'Допустимое отклонение должно быть больше 0 °C.';
        errorEl.hidden = false;
        return;
      }
      if (!Number.isFinite(consecutiveMinutes) || consecutiveMinutes < 1) {
        errorEl.textContent = 'Количество минут подряд должно быть не меньше 1.';
        errorEl.hidden = false;
        return;
      }

      errorEl.hidden = true;
      store.saveThresholds({
        cpuWarning,
        cpuCritical,
        gpuWarning,
        gpuCritical,
        deviation,
        consecutiveMinutes,
        gpuRule,
      });
    });

    card.append(header, note, form);
    backdrop.append(card);
    container.replaceChildren(backdrop);
    fCpuWarn.input.focus();
  }

  render(store.getState());
  const unsubscribe = store.subscribe(render);

  return () => {
    unsubscribe();
    document.removeEventListener('keydown', handleKeyDown);
  };
}
