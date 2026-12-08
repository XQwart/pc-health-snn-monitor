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

function makePill(text, variant) {
  const span = document.createElement('span');
  span.className = `status-pill ${variant}`;
  const dot = document.createElement('span');
  dot.className = 'pill-dot';
  span.append(dot, document.createTextNode(text));
  return span;
}

export function mountTopbar(container, store) {
  function render(state) {
    container.replaceChildren();

    const left = document.createElement('div');
    left.className = 'header-left';

    const brand = document.createElement('a');
    brand.className = 'header-brand';
    brand.href = './';
    brand.setAttribute('aria-label', 'Мониторинг оборудования, главный экран');

    const logo = document.createElementNS(SVG_NS, 'svg');
    logo.setAttribute('class', 'product-logo');
    logo.setAttribute('viewBox', '0 0 32 32');
    logo.setAttribute('aria-hidden', 'true');
    const logoUse = document.createElementNS(SVG_NS, 'use');
    logoUse.setAttribute('href', './assets/logo.svg#mark');
    logo.append(logoUse);

    const title = document.createElement('h1');
    title.className = 'app-name';
    title.textContent = 'Мониторинг';
    brand.append(logo, title);

    const badges = document.createElement('div');
    badges.className = 'service-badges';

    if (state.appMode === 'live' && state.backendAvailable) {
      badges.append(makePill('Сервер онлайн', 'online'));

      const streamText =
        state.streamStatus === 'connected'
          ? `${state.streamTransport.toUpperCase()} подключён`
          : state.streamStatus === 'reconnecting'
            ? 'Переподключение...'
            : state.streamStatus === 'connecting'
              ? 'Подключение...'
              : 'Поток отключён';
      const streamVariant =
        state.streamStatus === 'connected'
          ? 'online'
          : state.streamStatus === 'reconnecting'
            ? 'warn'
            : '';
      badges.append(makePill(streamText, streamVariant));

      const lastForecast = state.forecast;
      const model = lastForecast?.modelName ?? state.activeModel;
      const modelText =
        model === 'knp_snn'
          ? 'Модель: KNP SNN'
          : model === 'persistence'
            ? `Модель: Persistence${lastForecast?.isFallback ? ' (резерв)' : ''}`
            : `Модель: ${model}`;
      badges.append(
        makePill(modelText, lastForecast?.isFallback ? 'warn' : 'online'),
        makePill(state.knpConnected ? 'KNP доступен' : 'KNP недоступен', state.knpConnected ? 'online' : 'warn'),
      );
    } else {
      badges.append(makePill('Демо-режим (офлайн)', 'demo'));
      if (state.demoCpuOnly) {
        badges.append(makePill('Конфигурация без GPU', 'warn'));
      }
    }

    left.append(brand, badges);

    const actions = document.createElement('div');
    actions.className = 'header-actions';

    const thresholdsBtn = document.createElement('button');
    thresholdsBtn.type = 'button';
    thresholdsBtn.className = 'button button-secondary';
    thresholdsBtn.title = 'Настройка порогов перегрева';
    thresholdsBtn.append(iconSvg('i-sliders'));
    const thresholdsLabel = document.createElement('span');
    thresholdsLabel.className = 'button-label';
    thresholdsLabel.textContent = 'Пороги';
    thresholdsBtn.append(thresholdsLabel);
    thresholdsBtn.addEventListener('click', () => store.openThresholdsModal());

    const jsonBtn = document.createElement('button');
    jsonBtn.type = 'button';
    jsonBtn.className = 'button button-secondary';
    jsonBtn.disabled = state.busy;
    jsonBtn.title = 'Скачать отчёт JSON';
    jsonBtn.append(iconSvg('i-download'));
    const jsonLabel = document.createElement('span');
    jsonLabel.className = 'button-label';
    jsonLabel.textContent = 'JSON';
    jsonBtn.append(jsonLabel);
    jsonBtn.addEventListener('click', () => store.exportReport('json'));

    const csvBtn = document.createElement('button');
    csvBtn.type = 'button';
    csvBtn.className = 'button button-secondary';
    csvBtn.disabled = state.busy;
    csvBtn.title = 'Скачать отчёт CSV';
    csvBtn.append(iconSvg('i-download'));
    const csvLabel = document.createElement('span');
    csvLabel.className = 'button-label';
    csvLabel.textContent = 'CSV';
    csvBtn.append(csvLabel);
    csvBtn.addEventListener('click', () => store.exportReport('csv'));

    const dark = state.theme === 'dark';
    const themeBtn = document.createElement('button');
    themeBtn.type = 'button';
    themeBtn.id = 'theme-toggle';
    themeBtn.className = 'button button-secondary theme-toggle';
    const themeAction = dark ? 'Включить светлую тему' : 'Включить тёмную тему';
    themeBtn.setAttribute('aria-label', themeAction);
    themeBtn.title = themeAction;
    themeBtn.append(iconSvg(dark ? 'i-sun' : 'i-moon'));
    const themeLabel = document.createElement('span');
    themeLabel.className = 'button-label';
    themeLabel.textContent = dark ? 'Светлая тема' : 'Тёмная тема';
    themeBtn.append(themeLabel);
    themeBtn.addEventListener('click', () => store.toggleTheme());

    actions.append(thresholdsBtn, jsonBtn, csvBtn, themeBtn);
    container.append(left, actions);
  }

  render(store.getState());
  return store.subscribe(render);
}
