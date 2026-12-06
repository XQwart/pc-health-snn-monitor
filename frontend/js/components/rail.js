import { commonReadings, hasAnyGpuMetrics } from '../utils/features.js';
import { formatNumber, isFiniteNumber } from '../utils/format.js';

const SVG_NS = 'http://www.w3.org/2000/svg';

const GROUPS = [
  { id: 'cpu', label: 'CPU', utilField: 'cpuUtil', tempField: 'cpuTemp' },
  { id: 'memory', label: 'Память', utilField: 'memUsed', tempField: null },
  { id: 'gpu', label: 'GPU', utilField: 'gpuUtil', tempField: 'gpuTemp' },
];

function buildSparklinePath(points, field) {
  let active = false;
  const maxIndex = Math.max(1, points.length - 1);
  return points
    .map((point, index) => {
      const value = point ? point[field] : null;
      if (!isFiniteNumber(value)) {
        active = false;
        return '';
      }
      const clamped = Math.max(0, Math.min(100, value));
      const x = 2 + (index / maxIndex) * 80;
      const y = 51 - (clamped / 100) * 48;
      const segment = `${active ? 'L' : 'M'}${x.toFixed(2)},${y.toFixed(2)}`;
      active = true;
      return segment;
    })
    .filter(Boolean)
    .join(' ');
}

export function mountRail(container, store) {
  const tabsWrap = document.createElement('div');
  tabsWrap.className = 'performance-tabs';
  tabsWrap.id = 'performance-tabs';
  tabsWrap.setAttribute('role', 'tablist');
  tabsWrap.setAttribute('aria-label', 'Группа показателей');
  container.replaceChildren(tabsWrap);

  tabsWrap.addEventListener('keydown', (event) => {
    const state = store.getState();
    let idx = GROUPS.findIndex((g) => g.id === state.selectedGroup);
    if (event.key === 'ArrowDown' || event.key === 'ArrowRight') {
      idx = (idx + 1) % GROUPS.length;
    } else if (event.key === 'ArrowUp' || event.key === 'ArrowLeft') {
      idx = (idx + GROUPS.length - 1) % GROUPS.length;
    } else if (event.key === 'Home') {
      idx = 0;
    } else if (event.key === 'End') {
      idx = GROUPS.length - 1;
    } else {
      return;
    }
    event.preventDefault();
    store.setSelectedGroup(GROUPS[idx].id);
    const nextBtn = tabsWrap.querySelector(`#performance-tab-${GROUPS[idx].id}`);
    if (nextBtn) nextBtn.focus();
  });

  function render(state) {
    const hadFocus = tabsWrap.contains(document.activeElement);
    const visiblePoints = state.samples.slice(-(state.windowMinutes + 1));
    const readings = commonReadings(state.samples);
    const gpuAvailable =
      state.device?.gpuBackend !== 'none' &&
      (hasAnyGpuMetrics(state.samples) || Boolean(state.device?.gpuModel));

    tabsWrap.replaceChildren();

    for (const group of GROUPS) {
      const selected = state.selectedGroup === group.id;
      const unavailable = group.id === 'gpu' && !gpuAvailable;

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.id = `performance-tab-${group.id}`;
      btn.className = `performance-tile${unavailable ? ' unavailable' : ''}`;
      btn.dataset.performance = group.id;
      btn.setAttribute('role', 'tab');
      btn.setAttribute('aria-controls', 'performance-details');
      btn.setAttribute('aria-selected', String(selected));
      btn.tabIndex = selected ? 0 : -1;

      const svg = document.createElementNS(SVG_NS, 'svg');
      svg.setAttribute('viewBox', '0 0 84 54');
      svg.setAttribute('aria-hidden', 'true');
      svg.setAttribute('class', 'performance-sparkline');

      const d = buildSparklinePath(visiblePoints, group.utilField);
      if (d) {
        const path = document.createElementNS(SVG_NS, 'path');
        path.setAttribute('d', d);
        path.setAttribute('fill', 'none');
        path.setAttribute('stroke', 'var(--color-accent)');
        path.setAttribute('stroke-width', '1.6');
        path.setAttribute('stroke-linecap', 'round');
        path.setAttribute('stroke-linejoin', 'round');
        svg.append(path);
      }

      const copy = document.createElement('span');
      copy.className = 'performance-tile-copy';

      const title = document.createElement('strong');
      title.textContent = group.label;

      const utilEl = document.createElement('span');
      utilEl.textContent = unavailable ? 'Нет GPU' : formatNumber(readings[group.utilField], '%');

      copy.append(title, utilEl);

      if (group.tempField) {
        const tempEl = document.createElement('small');
        tempEl.textContent = unavailable ? '-' : formatNumber(readings[group.tempField], '°C');
        copy.append(tempEl);
      }

      btn.append(svg, copy);
      btn.addEventListener('click', () => store.setSelectedGroup(group.id));
      tabsWrap.append(btn);
    }

    const detailsPanel = document.getElementById('performance-details');
    if (detailsPanel) {
      detailsPanel.setAttribute('aria-labelledby', `performance-tab-${state.selectedGroup}`);
    }

    if (hadFocus) {
      const activeBtn = tabsWrap.querySelector(`#performance-tab-${state.selectedGroup}`);
      if (activeBtn) activeBtn.focus();
    }
  }

  render(store.getState());
  return store.subscribe(render);
}
