import { formatDateTime } from '../utils/format.js';

const FILTERS = [
  { id: 'all', label: 'Все' },
  { id: 'critical', label: 'Критические' },
  { id: 'warning', label: 'Предупреждения' },
  { id: 'info', label: 'Инфо' },
];

const SEVERITY_LABEL = {
  critical: 'Критическое',
  warning: 'Предупреждение',
  info: 'Информация',
};

export function mountEvents(container, store) {
  function render(state) {
    container.replaceChildren();

    const tz = state.device?.timeZone || 'Asia/Yekaterinburg';
    const allEvents = Array.isArray(state.events) ? state.events : [];
    const activeCount = allEvents.filter((ev) => ev.status === 'active').length;
    const filtered =
      state.eventSeverityFilter === 'all'
        ? allEvents
        : allEvents.filter((ev) => ev.severity === state.eventSeverityFilter);

    /* Header */
    const header = document.createElement('div');
    header.className = 'journal-header';

    const titleGroup = document.createElement('div');
    titleGroup.className = 'journal-title';

    const h2 = document.createElement('h2');
    h2.id = 'journal-heading';
    h2.textContent = 'Журнал событий';

    const countBadge = document.createElement('span');
    countBadge.className = 'count-badge';
    countBadge.textContent =
      activeCount > 0 ? `Активных: ${activeCount} / Всего: ${allEvents.length}` : `Всего: ${allEvents.length}`;

    titleGroup.append(h2, countBadge);

    const filterGroup = document.createElement('div');
    filterGroup.className = 'segmented';
    filterGroup.setAttribute('role', 'group');
    filterGroup.setAttribute('aria-label', 'Фильтр важности событий');

    for (const f of FILTERS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = f.label;
      btn.setAttribute('aria-pressed', String(state.eventSeverityFilter === f.id));
      btn.addEventListener('click', () => store.setEventSeverityFilter(f.id));
      filterGroup.append(btn);
    }

    header.append(titleGroup, filterGroup);
    container.append(header);

    /* List or empty state */
    if (filtered.length === 0) {
      const empty = document.createElement('p');
      empty.className = 'journal-empty';
      empty.textContent =
        allEvents.length === 0
          ? 'Инцидентов и предупреждений перегрева не зафиксировано.'
          : 'Нет событий, соответствующих выбранному фильтру.';
      container.append(empty);
      return;
    }

    const ul = document.createElement('ul');
    ul.className = 'journal-list';

    for (const ev of filtered) {
      const sev =
        ev.severity === 'critical' || ev.severity === 'warning' ? ev.severity : 'info';

      const li = document.createElement('li');
      li.className = `journal-item ${sev}`;

      const sevBadge = document.createElement('span');
      sevBadge.className = `journal-severity ${sev}`;
      sevBadge.textContent = `${SEVERITY_LABEL[sev]}${ev.status === 'resolved' ? ' (закрыто)' : ''}`;

      const body = document.createElement('div');
      body.className = 'journal-body';
      const titleEl = document.createElement('strong');
      titleEl.textContent = ev.title || ev.code || 'Событие мониторинга';
      const msgEl = document.createElement('p');
      msgEl.textContent = ev.message || '';
      body.append(titleEl, msgEl);

      const timeEl = document.createElement('div');
      timeEl.className = 'journal-time';
      timeEl.textContent = formatDateTime(ev.updated_at || ev.started_at, tz);

      li.append(sevBadge, body, timeEl);
      ul.append(li);
    }

    container.append(ul);
  }

  render(store.getState());
  return store.subscribe(render);
}
