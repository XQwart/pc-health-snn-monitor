import { mountBanner } from './components/banner.js';
import { mountChart } from './components/chart.js';
import { mountControls } from './components/controls.js';
import { mountEvents } from './components/events.js';
import { mountMetrics } from './components/metrics.js';
import { mountRail } from './components/rail.js';
import { mountThresholdsModal } from './components/thresholdsModal.js';
import { mountTopbar } from './components/topbar.js';
import { createStore } from './state/store.js';
import { formatDate, formatNumber } from './utils/format.js';
import { STATUS_LABELS } from './utils/state.js';

function bootstrap() {
  const store = createStore();

  const topbarRoot = document.getElementById('topbar-root');
  const controlsRoot = document.getElementById('controls-root');
  const bannerRoot = document.getElementById('banner-root');
  const railRoot = document.getElementById('rail-root');
  const chartRoot = document.getElementById('chart-root');
  const metricsRoot = document.getElementById('metrics-root');
  const eventsRoot = document.getElementById('events-root');
  const modalRoot = document.getElementById('thresholds-modal-root');

  const dashboardEl = document.getElementById('dashboard');
  const errorBanner = document.getElementById('error-banner');
  const errorBannerText = document.getElementById('error-banner-text');
  const errorDismissBtn = document.getElementById('error-banner-dismiss');
  const periodSwitch = document.getElementById('period-switch');
  const recordingLabel = document.getElementById('recording-label');
  const announcement = document.getElementById('announcement');

  if (topbarRoot) mountTopbar(topbarRoot, store);
  if (controlsRoot) mountControls(controlsRoot, store);
  if (bannerRoot) mountBanner(bannerRoot, store);
  if (railRoot) mountRail(railRoot, store);
  if (chartRoot) mountChart(chartRoot, store);
  if (metricsRoot) mountMetrics(metricsRoot, store);
  if (eventsRoot) mountEvents(eventsRoot, store);
  if (modalRoot) mountThresholdsModal(modalRoot, store);

  if (errorDismissBtn) {
    errorDismissBtn.addEventListener('click', () => store.clearError());
  }

  if (periodSwitch) {
    periodSwitch.querySelectorAll('button[data-window]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const minutes = Number(btn.dataset.window);
        store.setWindowMinutes(minutes);
      });
    });
  }

  function syncChrome(state) {
    if (dashboardEl) {
      dashboardEl.setAttribute('aria-busy', String(state.initializing));
    }

    if (errorBanner && errorBannerText) {
      if (state.error) {
        errorBannerText.textContent = state.error;
        errorBanner.hidden = false;
      } else {
        errorBanner.hidden = true;
      }
    }

    if (periodSwitch) {
      periodSwitch.querySelectorAll('button[data-window]').forEach((btn) => {
        btn.setAttribute('aria-pressed', String(Number(btn.dataset.window) === state.windowMinutes));
      });
    }

    const latest = state.samples.length > 0 ? state.samples[state.samples.length - 1] : null;
    const tz = state.device?.timeZone || 'Asia/Yekaterinburg';

    if (recordingLabel) {
      if (state.appMode === 'demo') {
        recordingLabel.textContent = `Автономный демо-режим (${formatDate(latest?.timestamp, tz)}). Подключение к серверу не требуется.`;
      } else if (state.sessionFilename) {
        recordingLabel.textContent = `Источник: ${state.sessionFilename} (локальный FastAPI-сервер)`;
      } else {
        recordingLabel.textContent = 'Источник: локальный FastAPI-сервер мониторинга';
      }
    }

    if (announcement && latest) {
      const label = STATUS_LABELS[state.evaluation?.state] || 'Нет данных';
      announcement.textContent = `${label}. Температура CPU ${formatNumber(latest.cpuTemp, '°C')}. Прогноз ${formatNumber(state.forecast?.cpuTemp ?? null, '°C')}.`;
    }
  }

  store.subscribe(syncChrome);
  syncChrome(store.getState());
  store.init();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootstrap, { once: true });
} else {
  bootstrap();
}
