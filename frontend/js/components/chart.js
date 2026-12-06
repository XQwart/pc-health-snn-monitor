import { commonReadings } from '../utils/features.js';
import {
  formatClock,
  formatDateTime,
  formatNumber,
  formatTimezoneLabel,
  isFiniteNumber,
} from '../utils/format.js';

const SVG_NS = 'http://www.w3.org/2000/svg';

const GROUP_FIELD = {
  cpu: 'cpuUtil',
  memory: 'memUsed',
  gpu: 'gpuUtil',
};

const GROUP_LABEL = {
  cpu: 'CPU',
  memory: 'памяти',
  gpu: 'GPU',
};

function svgEl(tag, attrs, parent, text) {
  const el = document.createElementNS(SVG_NS, tag);
  if (attrs) {
    for (const [key, value] of Object.entries(attrs)) {
      el.setAttribute(key, String(value));
    }
  }
  if (text !== undefined) el.textContent = String(text);
  if (parent) parent.append(el);
  return el;
}

function iconSvg(symbolId) {
  const svg = svgEl('svg', { class: 'icon', 'aria-hidden': 'true' });
  svgEl('use', { href: `#${symbolId}` }, svg);
  return svg;
}

function pathFor(points, field, x, y) {
  let active = false;
  return points
    .map((point, index) => {
      if (!isFiniteNumber(point[field])) {
        active = false;
        return '';
      }
      const segment = `${active ? 'L' : 'M'}${x(index).toFixed(2)},${y(point[field]).toFixed(2)}`;
      active = true;
      return segment;
    })
    .filter(Boolean)
    .join(' ');
}

function resolveHardwareLabel(state) {
  const device = state.device || {};
  if (state.selectedGroup === 'cpu') {
    return device.cpuModel || 'Конфигурация CPU не указана';
  }
  if (state.selectedGroup === 'gpu') {
    return device.gpuModel || 'Дискретная GPU не обнаружена';
  }
  return device.memoryConfiguration || 'Конфигурация памяти не указана';
}

export function mountChart(container, store) {
  /* Build stable container structure once so scroll & ResizeObserver persist smoothly */
  container.replaceChildren();

  /* Header row */
  const headingRow = document.createElement('div');
  headingRow.className = 'performance-chart-heading';

  const titleWrap = document.createElement('div');
  titleWrap.className = 'performance-title';
  const h3 = document.createElement('h3');
  h3.id = 'performance-heading';
  const periodP = document.createElement('p');
  periodP.id = 'performance-period';
  titleWrap.append(h3, periodP);

  const configWrap = document.createElement('div');
  configWrap.className = 'performance-configuration';
  const utilLabel = document.createElement('span');
  utilLabel.className = 'performance-util-label';
  const currentUtil = document.createElement('strong');
  currentUtil.className = 'performance-current';
  const hwLabel = document.createElement('span');
  hwLabel.className = 'performance-hw';
  configWrap.append(utilLabel, currentUtil, hwLabel);

  headingRow.append(titleWrap, configWrap);

  /* CPU temperature / load switch */
  const cpuSwitch = document.createElement('div');
  cpuSwitch.className = 'segmented cpu-metric-switch';
  cpuSwitch.setAttribute('role', 'group');
  cpuSwitch.setAttribute('aria-label', 'Показатель CPU');

  const btnTemp = document.createElement('button');
  btnTemp.type = 'button';
  btnTemp.textContent = 'Температура';
  btnTemp.addEventListener('click', () => store.setCpuView('temperature'));

  const btnLoad = document.createElement('button');
  btnLoad.type = 'button';
  btnLoad.textContent = 'Загрузка';
  btnLoad.addEventListener('click', () => store.setCpuView('load'));
  cpuSwitch.append(btnTemp, btnLoad);

  /* Snapshot row (Current / Forecast / Timestamp) */
  const snapshotRow = document.createElement('div');
  snapshotRow.className = 'graph-snapshot';

  const cpuSummary = document.createElement('div');
  cpuSummary.className = 'cpu-summary';

  const currentReading = document.createElement('div');
  currentReading.className = 'current-reading';
  const curLbl = document.createElement('span');
  curLbl.className = 'summary-label';
  curLbl.textContent = 'Сейчас';
  const tempValWrap = document.createElement('div');
  tempValWrap.className = 'temperature-value';
  const curTempSpan = document.createElement('span');
  const curUnitSpan = document.createElement('span');
  curUnitSpan.textContent = '°C';
  tempValWrap.append(curTempSpan, curUnitSpan);
  currentReading.append(curLbl, tempValWrap);

  const forecastReading = document.createElement('div');
  forecastReading.className = 'forecast-reading';
  const fcLbl = document.createElement('span');
  fcLbl.className = 'summary-label';
  fcLbl.textContent = 'Прогноз через 1 минуту';
  const fcStrong = document.createElement('strong');
  const fcTempSpan = document.createElement('span');
  const fcUnitSpan = document.createElement('span');
  fcUnitSpan.textContent = ' °C';
  fcStrong.append(fcTempSpan, fcUnitSpan);
  forecastReading.append(fcLbl, fcStrong);

  cpuSummary.append(currentReading, forecastReading);

  const graphTime = document.createElement('div');
  graphTime.className = 'graph-time';
  const dateRow = document.createElement('span');
  const dateText = document.createElement('span');
  dateRow.append(iconSvg('i-calendar'), dateText);
  const tzRow = document.createElement('span');
  const tzText = document.createElement('span');
  tzRow.append(iconSvg('i-clock'), tzText);
  graphTime.append(dateRow, tzRow);

  snapshotRow.append(cpuSummary, graphTime);

  /* Plot viewport & SVG */
  const viewport = document.createElement('div');
  viewport.className = 'performance-plot-scroll';
  viewport.id = 'performance-plot-scroll';

  const plot = document.createElement('div');
  plot.className = 'performance-plot';
  plot.id = 'performance-plot';
  plot.tabIndex = 0;
  plot.setAttribute('role', 'group');
  plot.setAttribute(
    'aria-label',
    'График выбранного показателя. Стрелки влево и вправо выбирают точки.',
  );

  const svg = svgEl('svg', {
    id: 'performance-chart',
    class: 'performance-chart-svg',
    role: 'img',
    'aria-labelledby': 'performance-chart-title',
  });

  const tooltip = document.createElement('div');
  tooltip.className = 'performance-tooltip';
  tooltip.id = 'performance-tooltip';
  tooltip.hidden = true;

  plot.append(svg, tooltip);
  viewport.append(plot);

  const gridNote = document.createElement('p');
  gridNote.className = 'minute-grid-note';
  gridNote.textContent = 'Шаг сетки: 1 минута';

  /* Interactive legend */
  const legend = document.createElement('div');
  legend.className = 'performance-legend';
  legend.setAttribute('role', 'group');
  legend.setAttribute('aria-label', 'Отображение рядов графика');

  const staticLegend = document.createElement('span');
  staticLegend.className = 'legend-static';
  staticLegend.title = 'Факт отображается постоянно';
  const actualSwatch = document.createElement('span');
  actualSwatch.className = 'legend-line actual';
  staticLegend.append(actualSwatch, document.createTextNode('Факт'));

  function makeLayerButton(layerKey, swatchClass) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.dataset.layer = layerKey;
    const swatch = document.createElement('span');
    swatch.className = swatchClass;
    const text = document.createElement('span');
    btn.append(swatch, text);
    btn.addEventListener('click', () => store.toggleLayer(layerKey));
    return { btn, text };
  }

  const forecastChip = makeLayerButton('forecast', 'legend-line forecast');
  forecastChip.text.textContent = 'Прогноз +1 мин';

  const bandChip = makeLayerButton('band', 'legend-band');
  const critChip = makeLayerButton('critical', 'legend-line critical');
  const warnChip = makeLayerButton('warning', 'legend-line warning');

  legend.append(staticLegend, forecastChip.btn, bandChip.btn, critChip.btn, warnChip.btn);

  container.append(headingRow, cpuSwitch, snapshotRow, viewport, gridNote, legend);

  /* Internal chart interaction state */
  let chartModel = null;
  let activeIndex = null;
  let lastViewportKey = '';

  function hidePoint() {
    tooltip.hidden = true;
    const hoverEl = svg.querySelector('#performance-hover');
    if (hoverEl) hoverEl.setAttribute('display', 'none');
    activeIndex = null;
  }

  function updatePinnedElements() {
    if (!chartModel) return;
    const yAxis = svg.querySelector('#performance-y-axis');
    if (yAxis) {
      yAxis.setAttribute('transform', `translate(${viewport.scrollLeft} 0)`);
    }
    svg.querySelectorAll('[data-minute-label]').forEach((label) => {
      const xPos = Number(label.getAttribute('x')) - viewport.scrollLeft;
      const left = xPos - 16;
      label.setAttribute(
        'visibility',
        left >= chartModel.pad.left - 8 && xPos < viewport.clientWidth - 10 ? 'visible' : 'hidden',
      );
    });
    svg.querySelectorAll('[data-threshold-label]').forEach((rect) => {
      const left = viewport.scrollLeft + chartModel.pad.left + 8;
      rect.setAttribute('x', String(left));
      if (rect.nextElementSibling) {
        rect.nextElementSibling.setAttribute('x', String(left + 8));
      }
    });
  }

  function positionTooltip(reveal = false) {
    if (!chartModel || activeIndex === null || tooltip.hidden) return;
    const point = chartModel.points[activeIndex];
    const xPos = chartModel.x(activeIndex);

    if (reveal) {
      if (xPos < viewport.scrollLeft + chartModel.pad.left + 5) {
        viewport.scrollLeft = Math.max(0, xPos - chartModel.pad.left - 8);
      }
      if (xPos > viewport.scrollLeft + viewport.clientWidth - chartModel.pad.right - 5) {
        viewport.scrollLeft = xPos - viewport.clientWidth + chartModel.pad.right + 8;
      }
      updatePinnedElements();
    }

    const visibleLeft = viewport.scrollLeft;
    const visibleRight = visibleLeft + viewport.clientWidth;
    if (xPos < visibleLeft + chartModel.pad.left - 2 || xPos > visibleRight + 2) {
      hidePoint();
      return;
    }

    tooltip.style.maxWidth = `${Math.max(160, viewport.clientWidth - 12)}px`;
    const anchor = isFiniteNumber(point.actual)
      ? point.actual
      : isFiniteNumber(point.predicted)
        ? point.predicted
        : null;
    const anchorY = anchor === null ? chartModel.height / 2 : chartModel.y(anchor);
    const gap = 12;
    const w = tooltip.offsetWidth;
    const h = tooltip.offsetHeight;

    let left = xPos + gap;
    if (left + w > visibleRight - 6) left = xPos - w - gap;
    left = Math.max(visibleLeft + 6, Math.min(left, visibleRight - w - 6));

    let top = anchorY - h - gap;
    if (top < chartModel.pad.top + 3) top = anchorY + gap;
    top = Math.max(
      chartModel.pad.top + 3,
      Math.min(top, chartModel.height - chartModel.pad.bottom - h - 4),
    );

    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${top}px`;
  }

  function showPoint(index) {
    if (!chartModel || chartModel.points.length === 0) return;
    const state = store.getState();
    const clamped = Math.max(0, Math.min(chartModel.points.length - 1, index));
    activeIndex = clamped;

    const point = chartModel.points[clamped];
    const xPos = chartModel.x(clamped);

    const hoverGroup = svg.querySelector('#performance-hover');
    const crosshair = svg.querySelector('#performance-crosshair');
    const actualDot = svg.querySelector('#performance-dot');
    const forecastDot = svg.querySelector('#performance-forecast-dot');

    if (hoverGroup) hoverGroup.setAttribute('display', '');
    if (crosshair) {
      crosshair.setAttribute('x1', String(xPos));
      crosshair.setAttribute('x2', String(xPos));
    }

    if (actualDot) {
      actualDot.setAttribute('cx', String(xPos));
      actualDot.setAttribute('cy', String(isFiniteNumber(point.actual) ? chartModel.y(point.actual) : 0));
      actualDot.setAttribute('display', isFiniteNumber(point.actual) ? '' : 'none');
    }

    if (forecastDot) {
      const showFc = chartModel.cpu && state.layers.forecast && isFiniteNumber(point.predicted);
      forecastDot.setAttribute('cx', String(xPos));
      forecastDot.setAttribute('cy', String(showFc ? chartModel.y(point.predicted) : 0));
      forecastDot.setAttribute('display', showFc ? '' : 'none');
    }

    const tz = state.device?.timeZone || 'Asia/Yekaterinburg';
    tooltip.replaceChildren();

    const heading = document.createElement('strong');
    heading.textContent = `${formatClock(point.timestamp, tz)}${point.future ? ' - через минуту' : ''}`;
    tooltip.append(heading);

    const rows = [];
    if (!point.future) {
      rows.push(['Факт', formatNumber(point.actual, chartModel.unit)]);
    }
    if (chartModel.cpu && state.layers.forecast) {
      rows.push(['Прогноз CPU', formatNumber(point.predicted, '°C')]);
    }
    if (
      chartModel.cpu &&
      state.layers.forecast &&
      isFiniteNumber(point.actual) &&
      isFiniteNumber(point.predicted)
    ) {
      rows.push(['Отклонение', formatNumber(point.actual - point.predicted, '°C', true)]);
    }
    if (chartModel.cpu && state.layers.band && isFiniteNumber(point.predicted)) {
      const low = isFiniteNumber(point.lowerBound)
        ? point.lowerBound
        : point.predicted - state.thresholds.deviation;
      const high = isFiniteNumber(point.upperBound)
        ? point.upperBound
        : point.predicted + state.thresholds.deviation;
      rows.push(['Допустимый коридор', `${formatNumber(low)} / ${formatNumber(high, '°C')}`]);
    }

    for (const [label, value] of rows) {
      const row = document.createElement('div');
      row.className = 'tooltip-row';
      const term = document.createElement('span');
      term.textContent = label;
      const result = document.createElement('b');
      result.textContent = value;
      row.append(term, result);
      tooltip.append(row);
    }

    tooltip.hidden = false;
    positionTooltip(true);
  }

  function renderSvg(state) {
    const available = viewport.clientWidth;
    const height = plot.clientHeight;
    if (!available || !height) return;

    hidePoint();

    const cpuTempMode = state.selectedGroup === 'cpu' && state.cpuView === 'temperature';
    const measured = state.samples.slice(-(state.windowMinutes + 1));
    const field = cpuTempMode ? 'cpuTemp' : GROUP_FIELD[state.selectedGroup];
    const tz = state.device?.timeZone || 'Asia/Yekaterinburg';
    const deviation = isFiniteNumber(state.thresholds?.deviation) ? state.thresholds.deviation : 3.5;

    const chartPoints = measured.map((sample) => ({
      timestamp: sample.timestamp,
      actual: sample[field],
      predicted: cpuTempMode ? sample.predictedTemp : null,
      lowerBound: null,
      upperBound: null,
      future: false,
    }));

    const hasFuturePoint =
      cpuTempMode &&
      measured.length > 0 &&
      state.forecast &&
      isFiniteNumber(state.forecast.cpuTemp);

    if (hasFuturePoint) {
      chartPoints.push({
        timestamp: state.forecast.timestamp,
        actual: null,
        predicted: state.forecast.cpuTemp,
        lowerBound: state.forecast.lowerBound ?? null,
        upperBound: state.forecast.upperBound ?? null,
        future: true,
      });
    }

    const mobile = available < 520;
    const pad = { left: 40, right: mobile ? 24 : 34, top: 28, bottom: 30 };
    const previousScroll = viewport.scrollLeft;
    const wasAtEnd = viewport.scrollWidth - viewport.clientWidth - previousScroll < 6;
    const viewportKey = `${state.selectedGroup}|${state.cpuView}|${state.windowMinutes}`;
    const changedView = lastViewportKey !== viewportKey;

    const pointSpacing = mobile ? 26 : 30;
    const minPlotWidth =
      chartPoints.length > 1
        ? (chartPoints.length - 1) * pointSpacing + pad.left + pad.right
        : available;
    const width = Math.max(available, minPlotWidth);

    plot.style.width = `${width}px`;
    gridNote.textContent =
      width > available + 1
        ? 'Шаг сетки: 1 минута. График можно прокручивать по горизонтали.'
        : 'Шаг сетки: 1 минута';

    svg.replaceChildren();
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);

    svgEl(
      'title',
      { id: 'performance-chart-title' },
      svg,
      cpuTempMode ? 'Температура CPU: факт и прогноз на одну минуту' : h3.textContent,
    );
    svgEl(
      'desc',
      {},
      svg,
      cpuTempMode
        ? 'Пунктир - прогноз температуры CPU, коридор - допустимое отклонение. Стрелки выбирают точки.'
        : 'Фактические измерения выбранного показателя. Стрелки выбирают точки.',
    );

    if (chartPoints.length === 0) {
      svgEl(
        'text',
        {
          x: width / 2,
          y: height / 2,
          'text-anchor': 'middle',
          fill: 'var(--color-muted)',
          'font-size': 14,
        },
        svg,
        'Ожидание минутных данных телеметрии...',
      );
      chartModel = null;
      return;
    }

    const values = chartPoints
      .flatMap((pt) => [
        pt.actual,
        cpuTempMode && isFiniteNumber(pt.predicted) ? pt.predicted - deviation : null,
        cpuTempMode && isFiniteNumber(pt.predicted) ? pt.predicted + deviation : null,
      ])
      .filter(isFiniteNumber);

    const minVal = cpuTempMode
      ? Math.min(40, Math.floor(((values.length ? Math.min(...values) : 40) - 2) / 10) * 10)
      : 0;
    const maxVal = cpuTempMode
      ? Math.max(
          100,
          Math.ceil(Math.max(...values, state.thresholds.cpuCritical || 92) / 10) * 10,
        )
      : 100;

    const x = (i) =>
      pad.left + (i / Math.max(1, chartPoints.length - 1)) * (width - pad.left - pad.right);
    const y = (v) => pad.top + ((maxVal - v) / Math.max(1, maxVal - minVal)) * (height - pad.top - pad.bottom);

    const defs = svgEl('defs', {}, svg);
    const gradient = svgEl('linearGradient', { id: 'performance-fill', x1: 0, y1: 0, x2: 0, y2: 1 }, defs);
    svgEl('stop', { offset: '0%', 'stop-color': 'var(--color-accent)', 'stop-opacity': '.14' }, gradient);
    svgEl('stop', { offset: '100%', 'stop-color': 'var(--color-accent)', 'stop-opacity': '0' }, gradient);

    const clip = svgEl('clipPath', { id: 'performance-clip' }, defs);
    svgEl(
      'rect',
      {
        x: pad.left,
        y: pad.top - 2,
        width: width - pad.left - pad.right + 6,
        height: height - pad.top - pad.bottom + 4,
      },
      clip,
    );

    const grid = svgEl(
      'g',
      { fill: 'var(--color-chart-label)', 'font-size': 11 },
      svg,
    );
    const axis = svgEl('g', {
      id: 'performance-y-axis',
      fill: 'var(--color-chart-label)',
      'font-size': 11,
    });

    svgEl(
      'rect',
      { x: 0, y: 0, width: pad.left - 2, height: height - pad.bottom + 4, fill: 'var(--color-surface)' },
      axis,
    );

    const tickStep = cpuTempMode ? Math.max(10, Math.ceil((maxVal - minVal) / 80) * 10) : 20;
    for (let value = minVal; value <= maxVal; value += tickStep) {
      svgEl(
        'line',
        { x1: pad.left, x2: width - pad.right, y1: y(value), y2: y(value), stroke: 'var(--color-chart-grid)' },
        grid,
      );
      svgEl('text', { x: pad.left - 9, y: y(value) + 4, 'text-anchor': 'end' }, axis, value);
    }
    svgEl('text', { x: 10, y: 16 }, axis, cpuTempMode ? '°C' : '%');

    measured.forEach((sample, index) => {
      svgEl(
        'line',
        {
          'data-minute-grid': '',
          x1: x(index),
          x2: x(index),
          y1: pad.top,
          y2: y(minVal),
          stroke: 'var(--color-chart-grid-minor)',
        },
        grid,
      );
      svgEl(
        'text',
        {
          'data-minute-label': '',
          x: x(index),
          y: height - 9,
          'text-anchor': 'middle',
        },
        grid,
        formatClock(sample.timestamp, tz),
      );
    });

    const content = svgEl('g', { 'clip-path': 'url(#performance-clip)' }, svg);

    if (cpuTempMode) {
      if (hasFuturePoint) {
        const futureStartX = x(measured.length - 1);
        const futureEndX = x(measured.length);
        svgEl(
          'rect',
          {
            'data-future-region': '',
            x: futureStartX,
            y: pad.top,
            width: Math.max(4, futureEndX - futureStartX + 4),
            height: y(minVal) - pad.top,
            fill: 'var(--color-chart-future)',
          },
          content,
        );
        svgEl(
          'line',
          {
            x1: futureStartX,
            x2: futureStartX,
            y1: pad.top,
            y2: y(minVal),
            stroke: 'var(--color-chart-divider)',
            'stroke-dasharray': '4 5',
          },
          content,
        );
        svgEl(
          'text',
          {
            x: futureEndX,
            y: 16,
            'text-anchor': 'end',
            fill: 'var(--color-chart-label)',
            'font-size': 11,
          },
          svg,
          'Прогноз',
        );
      }

      /* Acceptable deviation corridor */
      const bandGroup = svgEl(
        'g',
        { 'data-chart-layer': 'band', display: state.layers.band ? '' : 'none' },
        content,
      );
      let segment = [];
      const flushSegment = () => {
        if (segment.length > 1) {
          const upper = segment
            .map(({ pt, i }) => {
              const high = isFiniteNumber(pt.upperBound) ? pt.upperBound : pt.predicted + deviation;
              return `${x(i).toFixed(2)},${y(high).toFixed(2)}`;
            })
            .join(' ');
          const lower = [...segment]
            .reverse()
            .map(({ pt, i }) => {
              const low = isFiniteNumber(pt.lowerBound) ? pt.lowerBound : pt.predicted - deviation;
              return `${x(i).toFixed(2)},${y(low).toFixed(2)}`;
            })
            .join(' ');
          svgEl(
            'polygon',
            { points: `${upper} ${lower}`, fill: 'var(--color-chart-band)', opacity: '.3' },
            bandGroup,
          );
        }
        segment = [];
      };
      chartPoints.forEach((pt, i) => {
        if (isFiniteNumber(pt.predicted)) segment.push({ pt, i });
        else flushSegment();
      });
      flushSegment();

      /* Threshold lines & pinned pills */
      const thresholdSpecs = [
        [
          'critical',
          state.thresholds.cpuCritical,
          'Критическая',
          'var(--color-critical)',
          'var(--color-critical-soft)',
          144,
        ],
        [
          'warning',
          state.thresholds.cpuWarning,
          'Предупреждение',
          'var(--color-warning)',
          'var(--color-warning-soft)',
          176,
        ],
      ];

      for (const [key, thresholdVal, label, color, fill, labelWidth] of thresholdSpecs) {
        if (!isFiniteNumber(thresholdVal)) continue;
        const group = svgEl(
          'g',
          { 'data-chart-layer': key, display: state.layers[key] ? '' : 'none' },
          svg,
        );
        svgEl(
          'line',
          {
            x1: pad.left,
            x2: width - pad.right,
            y1: y(thresholdVal),
            y2: y(thresholdVal),
            stroke: color,
            'stroke-width': 1.3,
            'stroke-dasharray': '6 5',
          },
          group,
        );
        const labelX = pad.left + 8;
        svgEl(
          'rect',
          {
            'data-threshold-label': key,
            x: labelX,
            y: y(thresholdVal) - 25,
            width: labelWidth,
            height: 22,
            rx: 7,
            fill,
          },
          group,
        );
        svgEl(
          'text',
          {
            x: labelX + 8,
            y: y(thresholdVal) - 10,
            'text-anchor': 'start',
            fill: color,
            'font-size': 12,
          },
          group,
          `${label} ${thresholdVal} °C`,
        );
      }

      /* Prediction dashed line + future point */
      const predictionGroup = svgEl(
        'g',
        { 'data-chart-layer': 'forecast', display: state.layers.forecast ? '' : 'none' },
        content,
      );
      const predPath = pathFor(chartPoints, 'predicted', x, y);
      if (predPath) {
        svgEl(
          'path',
          {
            'data-prediction-history': '',
            d: predPath,
            fill: 'none',
            stroke: 'var(--color-chart-forecast)',
            'stroke-width': 2.2,
            'stroke-dasharray': '6 5',
            'stroke-linecap': 'round',
            'stroke-linejoin': 'round',
          },
          predictionGroup,
        );
      }
      if (hasFuturePoint) {
        svgEl(
          'circle',
          {
            cx: x(measured.length),
            cy: y(state.forecast.cpuTemp),
            r: 4.5,
            fill: 'var(--color-surface)',
            stroke: 'var(--color-chart-forecast)',
            'stroke-width': 2,
          },
          predictionGroup,
        );
      }
    }

    /* Actual solid series + area fill */
    const actualGroup = svgEl('g', { 'data-chart-layer': 'actual' }, content);
    const actualPath = pathFor(chartPoints, 'actual', x, y);
    if (actualPath) {
      if (measured.length > 1 && measured.every((sample) => isFiniteNumber(sample[field]))) {
        svgEl(
          'path',
          {
            d: `${actualPath} L${x(measured.length - 1).toFixed(2)},${y(minVal).toFixed(2)} L${x(0).toFixed(2)},${y(minVal).toFixed(2)} Z`,
            fill: 'url(#performance-fill)',
          },
          actualGroup,
        );
      }
      svgEl(
        'path',
        {
          d: actualPath,
          fill: 'none',
          stroke: 'var(--color-accent)',
          'stroke-width': cpuTempMode ? 2.8 : 2.4,
          'stroke-linecap': 'round',
          'stroke-linejoin': 'round',
        },
        actualGroup,
      );
    } else {
      svgEl(
        'text',
        {
          x: width / 2,
          y: height / 2,
          'text-anchor': 'middle',
          fill: 'var(--color-muted)',
          'font-size': 14,
        },
        svg,
        'Показания недоступны',
      );
    }

    /* Hover overlay */
    const hover = svgEl(
      'g',
      { id: 'performance-hover', display: 'none', 'pointer-events': 'none' },
      svg,
    );
    svgEl(
      'line',
      {
        id: 'performance-crosshair',
        y1: pad.top,
        y2: y(minVal),
        stroke: 'var(--color-chart-hover)',
        'stroke-dasharray': '3 4',
      },
      hover,
    );
    svgEl(
      'circle',
      {
        id: 'performance-dot',
        r: 4,
        fill: 'var(--color-accent)',
        stroke: 'var(--color-surface)',
        'stroke-width': 2,
      },
      hover,
    );
    svgEl(
      'circle',
      {
        id: 'performance-forecast-dot',
        r: 3.5,
        fill: 'var(--color-chart-forecast)',
        stroke: 'var(--color-surface)',
        'stroke-width': 2,
      },
      hover,
    );

    svg.append(axis);

    chartModel = {
      points: chartPoints,
      x,
      y,
      width,
      height,
      pad,
      cpu: cpuTempMode,
      unit: cpuTempMode ? '°C' : '%',
    };

    lastViewportKey = viewportKey;
    viewport.scrollLeft =
      changedView || wasAtEnd ? viewport.scrollWidth - viewport.clientWidth : previousScroll;
    updatePinnedElements();
  }

  function render(state) {
    const cpuTempMode = state.selectedGroup === 'cpu' && state.cpuView === 'temperature';
    const readings = commonReadings(state.samples);
    const latest = state.samples.length > 0 ? state.samples[state.samples.length - 1] : null;
    const tz = state.device?.timeZone || 'Asia/Yekaterinburg';

    h3.textContent = cpuTempMode
      ? 'Температура процессора'
      : `Загрузка ${GROUP_LABEL[state.selectedGroup]}`;
    periodP.textContent = `Минутные значения за последние ${state.windowMinutes} минут${cpuTempMode ? ' и прогноз на +1 минуту' : ''}`;

    utilLabel.textContent = `Загрузка ${GROUP_LABEL[state.selectedGroup]}`;
    currentUtil.textContent = formatNumber(readings[GROUP_FIELD[state.selectedGroup]], '%');
    hwLabel.textContent = resolveHardwareLabel(state);

    cpuSwitch.hidden = state.selectedGroup !== 'cpu';
    btnTemp.setAttribute('aria-pressed', String(state.cpuView === 'temperature'));
    btnLoad.setAttribute('aria-pressed', String(state.cpuView === 'load'));

    cpuSummary.hidden = !cpuTempMode;
    curTempSpan.textContent = formatNumber(readings.cpuTemp);
    fcTempSpan.textContent = formatNumber(state.forecast?.cpuTemp ?? null);

    dateText.textContent = formatDateTime(latest?.timestamp ?? null, tz);
    tzText.textContent = formatTimezoneLabel(tz);

    /* Legend visibility & states */
    forecastChip.btn.hidden = !cpuTempMode;
    bandChip.btn.hidden = !cpuTempMode;
    critChip.btn.hidden = !cpuTempMode;
    warnChip.btn.hidden = !cpuTempMode;

    bandChip.text.textContent = `Отклонение ±${formatNumber(state.thresholds.deviation, '°C')}`;
    critChip.text.textContent = `Порог ${state.thresholds.cpuCritical} °C`;
    warnChip.text.textContent = `Порог ${state.thresholds.cpuWarning} °C`;

    const chipEntries = [
      ['forecast', forecastChip.btn],
      ['band', bandChip.btn],
      ['critical', critChip.btn],
      ['warning', warnChip.btn],
    ];
    for (const [key, btn] of chipEntries) {
      const enabled = Boolean(state.layers[key]);
      btn.setAttribute('aria-pressed', String(enabled));
      btn.title = `${enabled ? 'Скрыть' : 'Показать'}: ${btn.textContent.trim()}`;
    }

    renderSvg(state);
  }

  /* Pointer, keyboard, scroll, and resize handlers */
  plot.addEventListener('pointermove', (event) => {
    if (!chartModel || chartModel.points.length === 0) return;
    const xPos = event.clientX - plot.getBoundingClientRect().left;
    if (
      xPos < viewport.scrollLeft + chartModel.pad.left ||
      xPos > Math.min(chartModel.width - chartModel.pad.right + 6, viewport.scrollLeft + viewport.clientWidth)
    ) {
      hidePoint();
      return;
    }
    const span = Math.max(1, chartModel.width - chartModel.pad.left - chartModel.pad.right);
    const idx = Math.round(((xPos - chartModel.pad.left) / span) * (chartModel.points.length - 1));
    showPoint(idx);
  });

  plot.addEventListener('pointerleave', hidePoint);
  plot.addEventListener('blur', hidePoint);

  plot.addEventListener('keydown', (event) => {
    if (!chartModel || !['ArrowLeft', 'ArrowRight', 'Home', 'End', 'Escape'].includes(event.key)) {
      return;
    }
    event.preventDefault();
    if (event.key === 'Escape') {
      hidePoint();
      return;
    }
    const last = chartModel.points.length - 1;
    let nextIdx;
    if (event.key === 'Home') nextIdx = 0;
    else if (event.key === 'End') nextIdx = last;
    else {
      const base = activeIndex ?? (event.key === 'ArrowLeft' ? last + 1 : -1);
      nextIdx = base + (event.key === 'ArrowLeft' ? -1 : 1);
    }
    showPoint(nextIdx);
    const announcement = document.getElementById('announcement');
    if (announcement) announcement.textContent = tooltip.textContent || '';
  });

  viewport.addEventListener(
    'scroll',
    () => {
      updatePinnedElements();
      positionTooltip(false);
    },
    { passive: true },
  );

  let resizeObserver = null;
  if (typeof ResizeObserver !== 'undefined') {
    resizeObserver = new ResizeObserver(() => renderSvg(store.getState()));
    resizeObserver.observe(viewport);
  }

  render(store.getState());
  const unsubscribe = store.subscribe(render);

  return () => {
    unsubscribe();
    if (resizeObserver) resizeObserver.disconnect();
  };
}
