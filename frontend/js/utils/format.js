/**
 * Safe Russian locale formatters. Never output NaN or Invalid Date.
 */

const oneDecimalFormatter = new Intl.NumberFormat('ru-RU', {
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});

const integerFormatter = new Intl.NumberFormat('ru-RU', {
  maximumFractionDigits: 0,
});

const timeFormatters = new Map();
const dateFormatters = new Map();

function getClockFormatter(timeZone) {
  const tz = timeZone || 'Asia/Yekaterinburg';
  const cached = timeFormatters.get(tz);
  if (cached) return cached;
  try {
    const formatter = new Intl.DateTimeFormat('ru-RU', {
      timeZone: tz,
      hour: '2-digit',
      minute: '2-digit',
    });
    timeFormatters.set(tz, formatter);
    return formatter;
  } catch {
    if (tz !== 'Asia/Yekaterinburg') return getClockFormatter('Asia/Yekaterinburg');
    return new Intl.DateTimeFormat('ru-RU', { hour: '2-digit', minute: '2-digit' });
  }
}

function getDateFormatter(timeZone) {
  const tz = timeZone || 'Asia/Yekaterinburg';
  const cached = dateFormatters.get(tz);
  if (cached) return cached;
  try {
    const formatter = new Intl.DateTimeFormat('ru-RU', {
      timeZone: tz,
      day: '2-digit',
      month: '2-digit',
      year: 'numeric',
    });
    dateFormatters.set(tz, formatter);
    return formatter;
  } catch {
    if (tz !== 'Asia/Yekaterinburg') return getDateFormatter('Asia/Yekaterinburg');
    return new Intl.DateTimeFormat('ru-RU', { day: '2-digit', month: '2-digit', year: 'numeric' });
  }
}

export function isFiniteNumber(value) {
  return typeof value === 'number' && Number.isFinite(value);
}

export function formatNumber(value, unit = '', signed = false) {
  if (!isFiniteNumber(value)) return '-';
  const sign = signed && value > 0 ? '+' : '';
  const body = unit === 'МГц' ? integerFormatter.format(value) : oneDecimalFormatter.format(value);
  return unit ? `${sign}${body} ${unit}` : `${sign}${body}`;
}

export function formatClock(timestamp, timeZone = 'Asia/Yekaterinburg') {
  if (!timestamp) return '-';
  const ms = Date.parse(timestamp);
  if (!Number.isFinite(ms)) return '-';
  return getClockFormatter(timeZone).format(new Date(ms));
}

export function formatDate(timestamp, timeZone = 'Asia/Yekaterinburg') {
  if (!timestamp) return '-';
  const ms = Date.parse(timestamp);
  if (!Number.isFinite(ms)) return '-';
  return getDateFormatter(timeZone).format(new Date(ms));
}

export function formatDateTime(timestamp, timeZone = 'Asia/Yekaterinburg') {
  if (!timestamp) return '-';
  const ms = Date.parse(timestamp);
  if (!Number.isFinite(ms)) return '-';
  const dt = new Date(ms);
  return `${getDateFormatter(timeZone).format(dt)}, ${getClockFormatter(timeZone).format(dt)}`;
}

export function formatTimezoneLabel(timeZone) {
  if (timeZone === 'Asia/Yekaterinburg') return 'Время устройства (UTC+5)';
  if (timeZone === 'Europe/Moscow') return 'Время устройства (UTC+3)';
  if (timeZone === 'UTC') return 'Время устройства (UTC)';
  return `Время устройства (${timeZone || 'локальное'})`;
}
