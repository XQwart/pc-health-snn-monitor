/**
 * Client-side JSON/CSV report download helpers for offline Demo Mode
 * and blob download trigger for backend /api/v1/reports/export responses.
 */

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function downloadDemoJson(payload) {
  const blob = new Blob([`${JSON.stringify(payload, null, 2)}\n`], {
    type: 'application/json;charset=utf-8',
  });
  triggerBlobDownload(blob, `monitor-demo-${payload.scenario}.json`);
}

export function downloadDemoCsv(samples, scenario) {
  const headers = [
    'timestamp',
    'cpu_temp_c',
    'cpu_temp_max_c',
    'predicted_cpu_temp_c',
    'cpu_util_pct',
    'mem_used_pct',
    'gpu_temp_c',
    'gpu_power_w',
    'gpu_util_pct',
    'gpu_clock_mhz',
    'cpu_power_w',
  ];

  const cell = (value) => (typeof value === 'number' && Number.isFinite(value) ? String(value) : '');

  const rows = (Array.isArray(samples) ? samples : []).map((s) =>
    [
      s.timestamp,
      cell(s.cpuTemp),
      cell(s.cpuTempMax),
      cell(s.predictedTemp),
      cell(s.cpuUtil),
      cell(s.memUsed),
      cell(s.gpuTemp),
      cell(s.gpuPower),
      cell(s.gpuUtil),
      cell(s.gpuClock),
      cell(s.cpuPower),
    ].join(','),
  );

  const csv = `${headers.join(',')}\n${rows.join('\n')}\n`;
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
  triggerBlobDownload(blob, `monitor-demo-${scenario}.csv`);
}
