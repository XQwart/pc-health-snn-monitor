import { ALL_COMMON_FEATURES, FEATURE_GROUPS, commonReadings } from '../utils/features.js';
import { formatNumber, isFiniteNumber } from '../utils/format.js';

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

const GROUP_TITLES = {
  cpu: 'Показатели CPU',
  memory: 'Показатели памяти',
  gpu: 'Показатели GPU',
};

export function mountMetrics(container, store) {
  function render(state) {
    container.replaceChildren();

    const readings = commonReadings(state.samples);
    const latest = state.samples.length > 0 ? state.samples[state.samples.length - 1] : null;
    const cpuTempMode = state.selectedGroup === 'cpu' && state.cpuView === 'temperature';

    /* Section header with scope switcher (active group vs all 11 common features) */
    const header = document.createElement('div');
    header.className = 'metrics-section-header';

    const title = document.createElement('h4');
    title.textContent =
      state.metricsScope === 'all'
        ? 'Все 11 общих показателей телеметрии'
        : GROUP_TITLES[state.selectedGroup] || 'Показатели раздела';

    const scopeSwitch = document.createElement('div');
    scopeSwitch.className = 'segmented metrics-scope-toggle';
    scopeSwitch.setAttribute('role', 'group');
    scopeSwitch.setAttribute('aria-label', 'Охват показателей');

    const btnGroup = document.createElement('button');
    btnGroup.type = 'button';
    btnGroup.textContent = 'Раздел';
    btnGroup.setAttribute('aria-pressed', String(state.metricsScope === 'group'));
    btnGroup.addEventListener('click', () => store.setMetricsScope('group'));

    const btnAll = document.createElement('button');
    btnAll.type = 'button';
    btnAll.textContent = 'Все 11 признаков';
    btnAll.setAttribute('aria-pressed', String(state.metricsScope === 'all'));
    btnAll.addEventListener('click', () => store.setMetricsScope('all'));

    scopeSwitch.append(btnGroup, btnAll);
    header.append(title, scopeSwitch);

    /* Definition list grid */
    const dl = document.createElement('dl');
    dl.className = 'performance-readings';
    dl.id = 'performance-readings';

    const featureList =
      state.metricsScope === 'all'
        ? ALL_COMMON_FEATURES
        : FEATURE_GROUPS[state.selectedGroup] || FEATURE_GROUPS.cpu;

    for (const spec of featureList) {
      const value = readings[spec.field];
      const item = document.createElement('div');
      item.className = 'performance-reading';
      item.dataset.feature = spec.field;

      const dt = document.createElement('dt');
      dt.textContent = spec.label;

      const dd = document.createElement('dd');
      dd.textContent = formatNumber(value, spec.unit, spec.signed);
      item.append(dt, dd);

      if (!isFiniteNumber(value)) {
        const note = document.createElement('p');
        if (spec.field === 'cpuPower') {
          note.textContent = 'Нужны права администратора';
        } else if (spec.signed) {
          note.textContent = 'Недостаточно истории';
        } else if (spec.field.startsWith('gpu')) {
          note.textContent =
            state.device?.gpuBackend === 'none'
              ? 'Дискретная GPU отсутствует'
              : 'Датчик GPU недоступен';
        } else {
          note.textContent = 'Датчик недоступен';
        }
        item.append(note);
      } else if (spec.field === 'cpuTemp' && latest && isFiniteNumber(latest.cpuTempMax)) {
        const note = document.createElement('p');
        note.textContent = `Максимум по ядрам: ${formatNumber(latest.cpuTempMax, '°C')}`;
        item.append(note);
      }

      dl.append(item);
    }

    /* Footnote */
    const footnote = document.createElement('div');
    footnote.className = 'performance-footnote';
    const noteText = document.createElement('span');
    noteText.textContent = cpuTempMode
      ? 'Полоса показывает допустимое отклонение от пунктирной линии прогноза CPU. Факт может выходить за её пределы. Наведите на график или используйте стрелки для сравнения точек.'
      : 'На графике показаны фактические минутные измерения выбранного компонента. Наведите на график для просмотра значений.';
    footnote.append(iconSvg('i-info'), noteText);

    container.append(header, dl, footnote);
  }

  render(store.getState());
  return store.subscribe(render);
}
