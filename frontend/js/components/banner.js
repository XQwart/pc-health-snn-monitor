import { formatClock } from '../utils/format.js';
import { STATUS_BADGES, STATUS_TITLES, buildStateDescription } from '../utils/state.js';

const SVG_NS = 'http://www.w3.org/2000/svg';

const ICON_BY_STATE = {
  normal: 'i-check',
  warning: 'i-warning',
  critical: 'i-critical',
  calibrating: 'i-info',
  unknown: 'i-info',
};

function iconSvg(symbolId) {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('class', 'icon');
  svg.setAttribute('aria-hidden', 'true');
  const use = document.createElementNS(SVG_NS, 'use');
  use.setAttribute('href', `#${symbolId}`);
  svg.append(use);
  return svg;
}

export function mountBanner(container, store) {
  function render(state) {
    const evalState = state.evaluation || { state: 'unknown', reasons: [] };
    const statusKey = ICON_BY_STATE[evalState.state] ? evalState.state : 'unknown';
    document.body.dataset.state = statusKey;

    const latest = state.samples.length > 0 ? state.samples[state.samples.length - 1] : undefined;
    const tz = state.device?.timeZone || 'Asia/Yekaterinburg';

    const titleText = evalState.title || STATUS_TITLES[statusKey] || STATUS_TITLES.unknown;
    const descText = buildStateDescription(evalState, latest, state.thresholds);
    const badgeText = STATUS_BADGES[statusKey] || STATUS_BADGES.unknown;
    const lastTimestamp = state.latestTick?.timestamp || latest?.timestamp || null;

    container.replaceChildren();

    const iconWrap = document.createElement('span');
    iconWrap.className = 'banner-icon';
    iconWrap.append(iconSvg(ICON_BY_STATE[statusKey]));

    const msgWrap = document.createElement('div');
    msgWrap.className = 'state-message';
    const h2 = document.createElement('h2');
    h2.textContent = titleText;
    const p = document.createElement('p');
    p.textContent = descText;
    msgWrap.append(h2, p);

    const meta = document.createElement('div');
    meta.className = 'state-meta';
    const badge = document.createElement('span');
    badge.className = 'banner-label';
    badge.textContent = badgeText;

    const lastUpdate = document.createElement('span');
    lastUpdate.className = 'last-update';
    lastUpdate.append(iconSvg('i-clock'), document.createTextNode('Последняя точка '));
    const timeEl = document.createElement('time');
    timeEl.textContent = formatClock(lastTimestamp, tz);
    if (lastTimestamp) timeEl.dateTime = lastTimestamp;
    lastUpdate.append(timeEl);

    meta.append(badge, lastUpdate);
    container.append(iconWrap, msgWrap, meta);
  }

  render(store.getState());
  return store.subscribe(render);
}
