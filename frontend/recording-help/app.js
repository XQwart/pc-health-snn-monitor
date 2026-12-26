(() => {
  'use strict';

  const MAX_REPORT_BYTES = 1_000_000;
  const FORMAT_ERROR_MESSAGE =
    'Неверный формат отчёта. Выберите JSON из readiness.py с полями file, status, usable_minutes, pairs и issues. Исходный CSV и quality.json валидатора сюда не подходят.';
  const SIZE_ERROR_MESSAGE =
    'Файл слишком большой. Выберите JSON-отчёт readiness.py размером до 1 МБ.';
  const READY_NEXT_STEP =
    'Передайте соответствующий minutes.csv и паспорт quality.json в скрипт разметки классов нагрева (rise_classes.py). Используйте только подходящие пары. Для каждой пары вычтите среднюю температуру первой минуты из средней температуры второй.';
  const EMPTY_REASON_FALLBACK =
    'В отчёте нет причины отказа. Повторите проверку готовности записи (readiness.py) и посмотрите журнал обработки.';

  const ISSUE_TIPS = new Map([
    [
      'missing_temperature',
      'Нет температуры CPU. Включите запись температур отдельных ядер в °C. Проверьте столбцы Core #0, Core #1 или «Ядро» в исходном CSV.',
    ],
    [
      'missing_usage',
      'Нет загрузки CPU. Включите Total CPU Usage или «Общая загрузка ЦП» в процентах. Запишите её вместе с температурой.',
    ],
    [
      'too_short',
      'Запись слишком короткая. Установите интервал 1 секунду и запишите хотя бы 3 минуты без остановки. Повторите проверку готовности записи (readiness.py).',
    ],
    [
      'gap',
      'Есть пропуск. Проверьте метки времени и отключите переход в сон на время записи. Используйте непрерывные участки отдельно. Не переносите значения через разрыв.',
    ],
    [
      'unconfirmed_sensor',
      'Проверьте источник температуры в настройках экспорта. Нужна средняя температура ядер. Если включён только CPU Package, добавьте температуры ядер и повторите запись.',
    ],
  ]);

  const EXAMPLES = [
    {
      file: 'hwinfo64_pc2_win.csv',
      status: 'not_ready',
      usable_minutes: 1,
      pairs: 0,
      issues: ['too_short'],
    },
    {
      file: 'demo_13min.csv',
      status: 'ready',
      usable_minutes: 13,
      pairs: 12,
      issues: [],
    },
    {
      file: 'sensors.csv',
      status: 'not_ready',
      usable_minutes: 0,
      pairs: 0,
      issues: ['missing_temperature', 'missing_usage', 'unconfirmed_sensor'],
    },
    {
      file: 'gap.csv',
      status: 'not_ready',
      usable_minutes: 2,
      pairs: 0,
      issues: ['gap'],
    },
  ];

  const byId = (id) => document.getElementById(id);
  const exampleButtons = [...document.querySelectorAll('[data-index]')];
  const fileInput = byId('input');
  const openButton = byId('open');
  const originEl = byId('origin');
  const errorEl = byId('error');
  const resultEl = byId('result');
  const statusEl = byId('status');
  const minutesEl = byId('minutes');
  const pairsEl = byId('pairs');
  const stepsEl = byId('steps');

  function setActiveExample(activeIndex) {
    exampleButtons.forEach((button, index) => {
      button.setAttribute('aria-pressed', String(index === activeIndex));
    });
  }

  function isValidReport(report) {
    if (!report || typeof report !== 'object' || Array.isArray(report)) {
      return false;
    }
    const { file, status, usable_minutes: minutes, pairs, issues } = report;
    const ready = status === 'ready';
    if (typeof file !== 'string' || file.trim().length === 0) {
      return false;
    }
    if (!ready && status !== 'not_ready') {
      return false;
    }
    if (!Number.isSafeInteger(minutes) || minutes < 0 || !Number.isSafeInteger(pairs) || pairs < 0) {
      return false;
    }
    if (pairs > Math.max(0, minutes - 1)) {
      return false;
    }
    if (!Array.isArray(issues) || !issues.every((code) => typeof code === 'string' && ISSUE_TIPS.has(code))) {
      return false;
    }
    if (ready && (pairs <= 0 || issues.includes('unconfirmed_sensor') || issues.includes('too_short'))) {
      return false;
    }
    return true;
  }

  function showError(message) {
    setActiveExample(-1);
    resultEl.hidden = true;
    errorEl.hidden = false;
    originEl.textContent = 'Ошибка чтения';
    errorEl.textContent = message;
  }

  function showReport(report, exampleIndex = -1) {
    if (!isValidReport(report)) {
      showError(FORMAT_ERROR_MESSAGE);
      return;
    }
    setActiveExample(exampleIndex);
    resultEl.hidden = false;
    errorEl.hidden = true;

    const { file, status, usable_minutes: minutes, pairs, issues } = report;
    const ready = status === 'ready';
    const label = exampleIndex >= 0 ? 'Пример' : 'Отчёт готовности';

    originEl.textContent = `${label} · ${file.trim()}`;
    statusEl.textContent = ready ? 'Запись готова к разметке' : 'Запись пока не готова к разметке';
    statusEl.className = ready ? 'ready' : '';
    minutesEl.textContent = String(minutes);
    pairsEl.textContent = String(pairs);

    const actions = [...new Set(issues)].map((code) => ISSUE_TIPS.get(code));
    if (ready) {
      actions.push(READY_NEXT_STEP);
    }
    if (actions.length === 0) {
      actions.push(EMPTY_REASON_FALLBACK);
    }

    stepsEl.replaceChildren(
      ...actions.map((text) => {
        const item = document.createElement('li');
        item.textContent = text;
        return item;
      })
    );
  }

  let revision = 0;

  exampleButtons.forEach((button, index) => {
    button.addEventListener('click', () => {
      revision += 1;
      showReport(EXAMPLES[index], index);
    });
  });

  openButton.addEventListener('click', () => fileInput.click());

  fileInput.addEventListener('change', async (event) => {
    const file = event.target.files[0];
    if (!file) {
      return;
    }
    event.target.value = '';
    const token = ++revision;

    if (file.size > MAX_REPORT_BYTES) {
      showError(SIZE_ERROR_MESSAGE);
      return;
    }

    let report = null;
    try {
      report = JSON.parse(await file.text());
    } catch {
      report = null;
    }
    if (token === revision) {
      showReport(report);
    }
  });

  showReport(EXAMPLES[0], 0);
})();
