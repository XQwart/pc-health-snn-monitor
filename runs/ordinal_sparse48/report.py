from pathlib import Path
import json
import numpy as np

root = Path(__file__).resolve().parent
rows = json.loads((root/'comparison.json').read_text())
groups = {'4×1': [rows['base']]}
for fan in (336,168,84,42):
    groups[f'4×8 · {fan}'] = [v for k,v in rows.items() if k!='base' and v['fanin']==fan]

lines = ['# Sparse Population Ordinal 4×8 · KNP CPU', '',
'Все новые запуски используют KNP Resource STDP и 336 фиксированных нейронов памяти. Учитель активен только при обучении. Каждому из 32 выходных нейронов назначена собственная случайная выборка без повторов. У каждого нейрона при фиксированном seed выборки из 42, 84 и 168 входов вложены друг в друга. Начальные веса оставшихся связей те же, что в плотной голове соответствующего seed. Нейронов в графе 368, в базовом варианте 340. Голосование 5 из 8 и декодирование по старшему активному порогу выполняет хост.',
'', '## Средний Macro-F1 по пяти классам', '',
'Для 4×8 усреднены seed 0, 1, 2. Базовая 4×1 использует детерминированную инициализацию. Обе плотные модели взяты из runs/ordinal_4x8. Последняя колонка показывает диапазон после квантизации.', '',
'| Голова · входов на нейрон | Синапсов всего | Val float | Test float | Val int | Test int | Test int min–max |',
'|---|---:|---:|---:|---:|---:|---:|']
for name,g in groups.items():
    metrics = [[r[sp][mode]['macro_f1'] for r in g] for mode in ('float','quantized') for sp in ('val','test')]
    lines.append('| '+' | '.join([name,str(g[0]['total'])]+[f'{np.mean(a):.4f}' for a in metrics]+[f'{min(metrics[-1]):.4f}–{max(metrics[-1]):.4f}'])+' |')
lines += ['', '## Отдельные запуски', '',
'TP и FP рассчитаны по итоговым классам квантизованной модели на test. Из 4531 окна рост ≥3 °C встречается 42 раза, ≥6 °C — 21 раз. Изменения относительно базовой головы посчитаны до квантизации. Доля разногласий — процент групп, где за порог проголосовало от 1 до 7 нейронов из 8, среди 4 × 4531 голосований.', '',
'| Голова | Seed | Эпоха | Cal float | Test float | Test int | ≥3 °C TP / FP | ≥6 °C TP / FP | Изменено окон | Разногласия |',
'|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for name,g in groups.items():
    for r in g:
        t=r['test']
        q=t['quantized']
        vals=[name, str(r['seed']), str(r['epoch']), f"{r['cal']['float']['macro_f1']:.4f}",f"{t['float']['macro_f1']:.4f}",f"{q['macro_f1']:.4f}"]
        vals += [f"{q[c]['tp']} / {q[c]['fp']}" for c in ('3','4')]
        vals += [str(t['different_classes']), f"{sum(t['divided_votes'])/(4*4531):.2%}" if name!='4×1' else '—']
        lines.append('| '+' | '.join(vals)+' |')
lines += ['', '## Условия сравнения','',
'Пять эпох, выбор по Macro-F1 на cal, целочисленные пороги подбираются на cal с учётом штрафа за нарушения порядка. После обучения веса квантуются отдельно по нейронам, пороги калибруются заново. Использованы те же fit/cal/val (60/20/20) и внешний test. Энкодер настроен на fit+cal. На val всего пять случаев ≥3 °C, включая два ≥6 °C. Три seed проверяют чувствительность к инициализации и выбору связей на одном разбиении. Test уже использовался в предыдущих сравнениях.',
'', 'Проверены совпадение целевых значений и спайков памяти с базой, сохранение масок на пяти эпохах и при экспорте, сброс, аппаратный аудит экспортированных графов и совпадение выходов KNP CPU и NumPy. Физический AltAI-2 не проверялся.',
'', '## Повтор из корня проекта в новом каталоге', '', '~~~bash',
'bash packages/knp_forecast/native/build.sh',
'P=.venv-knp/bin/python', 'S=packages/knp_forecast/src', 'OUT=runs/repeat_sparse48',
'for fan in 168 84 42; do',
'  for seed in 0 1 2; do',
'    run="$OUT/f${fan}_s${seed}"',
'    "$P" "$S/train_native_classifier.py" --stage 2 --epochs 5 --population-size 8 --head-fanin "$fan" --seed "$seed" --output "$run" || exit 1',
'    "$P" "$S/export_native_altai.py" --run "$run" || exit 1',
'  done', 'done',
'cp runs/ordinal_sparse48/{compare_sparse,report}.py "$OUT/"',
'PYTHONPATH="$S" "$P" "$OUT/compare_sparse.py" && "$P" "$OUT/report.py"', '~~~']
(root/'report.md').write_text('\n'.join(lines)+'\n')
