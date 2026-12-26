"""Summarize the three KNP controls. Run with the KNP virtual environment."""
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
ticks = [1,5,10,15]
names = {'frozen':'Исходные веса и пороги', 'cal':'Только подбор порогов', 't':'Ещё одна эпоха STDP и подбор порогов'}

def read(mode,n,seed):
    path=root/((mode if mode=='frozen' else f'{mode}{n}')+f'_s{seed}')
    r=json.loads((path/'metrics.json').read_text())
    assert r['mismatched_spikes']==0 and r['head_only']
    if mode=='t':
        train=json.loads((path/'training.json').read_text())
        assert train['changed'] and train['matched_relays'] and train['final_teacher_reset']
    data={sp:r[sp][str(n)] for sp in ('cal','val','test')}
    for split,metrics in data.items():
        with np.load(path/f'{split}.npz') as recorded:
            spikes=recorded['spikes'][:,:n]
            true=recorded['labels']
        votes=spikes.reshape(len(true),n,5,10).sum(axis=(1,3))
        pred=votes.argmax(1)
        confusion=np.bincount(5*true+pred,minlength=25).reshape(5,5)
        np.testing.assert_array_equal(confusion,metrics['confusion_matrix'])
        metrics['active_ties']=float(((votes.max(1)>0)&((votes==votes.max(1)[:,None]).sum(1)>1)).mean())
        metrics['positive_class_rate']=float((pred>0).mean())
    return data

rows = {m:{str(n):[read(m,n,i) for i in range(3)] for n in ticks} for m in names}
(root/'comparison.json').write_text(json.dumps(rows,indent=2)+'\n')
lines = ['# Накопление спайков в голове 5×10 на KNP CPU', '',
'Лучший средний результат на test дали 10 тактов после дополнительной эпохи STDP и калибровки (Macro-F1 0,3779). На val у этой версии 0,2153, ниже прежней Ordinal 4×1 (0,3098). На val только пять случаев роста ≥3 °C и два ≥6 °C. Test уже использовался при разработке, поэтому вывод нужно перепроверить на других временных отрезках.', '',
'## Как голова выбирает класс', '',
'Для каждого измерения используются сохранённые спайки 336 нейронов памяти KNP. Каждый из 50 выходных нейронов получает свою выборку из 84 входов. Внутри окна вход повторяется 1, 5, 10 или 15 раз. Утечка равна нулю. Потенциал ограничен снизу нулём и сбрасывается при достижении порога. Если сумма входов равна 4, а порог 10, нейрон даёт спайки на тактах 3, 6 и 9. Итоговый голос колонки — суммарное число спайков её десяти нейронов за окно. Хост выбирает наибольшую сумму. При ничьей выигрывает меньший индекс, при полном молчании получается класс 0.',
'',
'Время памяти остаётся прежним. При оценке голова с накоплением получает дополнительный такт торможения между окнами. Его спайки не учитываются, отсутствие спайков проверено. Один такт без накопления не требует дополнительного сброса. Сохранённые графы head_spec.npz описывают только голову. Для подачи входа используется present из evaluate_multitick.py. Время всей системы и физический AltAI-2 не измерялись.',
'',
'## Сравнение', '',
'Три исходных запуска WTA-10 из runs/column_wta_5x10, одни и те же 4531 тестовых окна. Все значения усреднены по seed 0, 1, 2. Для ≥3 °C доступно 42 положительных окна, для ≥6 °C — 21. В таблице указаны средние числа обнаружений и ложных тревог. На val всего 5 и 2 таких окна соответственно. Используется ранее просмотренный test, выводы исследовательские.',
'',
'В первом опыте сравниваются префиксы одного 15-тактового запуска с неизменными весами и порогами. Один такт воспроизводит исходные матрицы ошибок. Во втором пороги каждой колонки подбираются по Macro-F1 на cal для каждой длительности. В третьем из одного и того же исходного состояния для данного seed выполняется отдельная дополнительная эпоха KNP Resource STDP на fit, затем квантизация и калибровка. В этом режиме учитель возбуждает голову и награждает правильную колонку только на последнем такте окна. На оценке учитель отключён. На каждом активном такте сверены выходные спайки KNP CPU с независимым расчётом.',
'']
for mode,title in names.items():
    lines += ['### '+title,'','| Такты | Cal F1 | Val F1 | Test F1 | Диапазон test | Тишина | ≥3 °C TP / FP | ≥6 °C TP / FP |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for n in ticks:
        group=rows[mode][str(n)]
        values=[[g[s]['macro_f1'] for g in group] for s in ['cal','val','test']]
        test=values[-1]
        row=[str(n)]+[f'{np.mean(v):.4f}' for v in values]
        row+=[f'{min(test):.4f}–{max(test):.4f}',f"{np.mean([g['test']['silence'] for g in group]):.1%}"]
        row+=[' / '.join(f"{np.mean([g['test'][k][m] for g in group]):.1f}" for m in ['tp','fp']) for k in ('3','4')]
        lines.append('| '+' | '.join(row)+' |')
    lines.append('')
lines += ['## Разбивка по классам после дообучения','',
          'Средний F1 отдельных классов на test. Тишина всегда даёт класс 0, поэтому высокий F1 этого класса может сочетаться с пропусками других классов.', '',
          '| Такты | Класс 0 | Класс 1 | Класс 2 | Класс 3 | Класс 4 |','|---|---:|---:|---:|---:|---:|']
for n in ticks:
    f1=np.mean([g['test']['class_f1'] for g in rows['t'][str(n)]],axis=0)
    lines.append('| '+str(n)+' | '+' | '.join(f'{v:.4f}' for v in f1)+' |')
lines+=['', '## Два примера голосования', '', '![Голоса колонок на двух реальных окнах](spikes.png)', '',
          'Test, seed 0, 10 тактов, калибровка без дообучения. Индекс окна начинается с нуля. В скобках показаны суммарные голоса колонок C0–C4.','']
with np.load(root/'cal10_s0/test.npz') as test:
    for idx in [457,372]:
        counts=test['spikes'][idx].reshape(10,5,10).sum(2)
        votes=counts.sum(0)
        lines += [f"Окно {idx}. Истинный класс {test['labels'][idx]}, прогноз {votes.argmax()}, голоса {votes.tolist()}.",
                  '', '| Такт | C0 | C1 | C2 | C3 | C4 |','|---|---:|---:|---:|---:|---:|']
        for i,step in enumerate(counts,1):
            lines.append('| '+str(i)+' | '+' | '.join(map(str,step))+' |')
        lines.append('')
lines += ['Для 10 тактов с подбором порогов граф головы включает 4200 связей от памяти плюс тормозящие связи для сброса, итого от 9258 до 10005 синапсов. Внутренний аудит KNP описывает один такт симулятора. На реальное окно приходится 10 активных тактов и 1 такт сброса. Для режима с исходными порогами длительности 1, 5 и 10 извлечены из префиксов окна длиной 15.','']
lines += ['## Повторение из корня проекта','', '~~~bash','bash packages/knp_forecast/native/build.sh',
'P=.venv-knp/bin/python','S=packages/knp_forecast/src','OUT=runs/repeat_multitick',
'for seed in 0 1 2; do',
'  "$P" "$S/evaluate_multitick.py" --seed "$seed" --ticks 15 --output "$OUT" --frozen || exit 1',
'  for k in 1 5 10 15; do',
'    "$P" "$S/evaluate_multitick.py" --seed "$seed" --ticks "$k" --output "$OUT" --recalibrate || exit 1',
'    "$P" "$S/multitick_head.py" --seed "$seed" --ticks "$k" --output "$OUT" || exit 1',
'    "$P" "$S/evaluate_multitick.py" --seed "$seed" --ticks "$k" --output "$OUT" || exit 1',
'  done','done','cp runs/multitick_5x10/compare.py "$OUT/"','"$P" "$OUT/compare.py"','~~~']
(root/'report.md').write_text('\n'.join(lines)+'\n')
