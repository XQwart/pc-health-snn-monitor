# Прогноз нагрева CPU на минуту вперёд

[Сравнение с CNN-энкодером гибрида v2 на 84 признаках](temporal_cnn84.md)

**Лидер временной кросс-валидации — joint_gain с Macro-F1 0,3896 ± 0,0081.** Вариант использует Balanced + Selective Heating, исходное обучение Strong и совместный подбор коэффициентов Heating и Strong в Soft WTA. По сравнению с подбором одного коэффициента изменились только восемь ответов за девять запусков. Прирост +0,0033, парный 95%-й интервал от −0,0055 до +0,0127. Устойчивое преимущество на новых данных пока не подтверждено.

[Рейтинг 19 моделей и все seed](../runs/temporal_cv19/report.md) · [Протокол лидера](temporal_cv19.md) · [JSON с метриками](../runs/temporal_cv19/comparison.json) · [Каталог отчётов](#каталог-отчётов)

| Модель | Macro-F1 ± σ | f40 | f50 | f60 | Найдено ≥6 °C из 24 | Ложные тревоги ≥6 °C |
|---|---:|---:|---:|---:|---:|---:|
| Совместная настройка Heating и Strong | 0,3896 ± 0,0081 | 0,3778 | 0,4370 | 0,2383 | 9,0 | 38,7 |
| Настройка только Strong | 0,3863 ± 0,0085 | 0,3684 | 0,4370 | 0,2384 | 9,0 | 39,7 |
| Balanced + Selective Heating | 0,3811 ± 0,0063 | 0,3684 | 0,4211 | 0,2384 | 8,0 | 35,3 |

Число обнаружений и ложных тревог усреднено по трём seed. Для порога +3 °C joint_gain обнаруживает 23,7 события из 48 при 48,7 ложной тревоги. У предыдущего лидера original_gain эти показатели составляют 24,3 и 50,0. Прирост Macro-F1 сосредоточен на f40. На f50 прогнозы совпали, на f60 изменился один ответ.

## Данные и разделение по времени

Использовали **M100, узел 979, март 2020 года**, минутную телеметрию из train набора train_test_20-03. Вход — 84 метрики на минуте t. Цель — изменение средней температуры 32 ядер CPU между t и t+1. Границы пяти классов составляют +0,5, +1,5, +3 и +6 °C. При равенстве выбирается старший класс. Охлаждение входит в класс 0.

Всего 16 712 последовательных минут. В таблице приведены даты марта 2020 года в UTC, границы включены. В каждой части последняя минута служит целью последнего прогноза. Пары не пересекают границ.

| Фолд | Обучение fit | Подбор cal | Проверка val | Окон val |
|---|---|---|---|---:|
| f40 | 17.03 23:05 – 22.03 14:29 | 22.03 14:30 – 24.03 22:11 | 24.03 22:12 – 26.03 02:02 | 1 670 |
| f50 | 17.03 23:05 – 23.03 18:20 | 23.03 18:21 – 26.03 02:02 | 26.03 02:03 – 27.03 05:54 | 1 671 |
| f60 | 17.03 23:05 – 24.03 22:11 | 24.03 22:12 – 27.03 05:54 | 27.03 05:55 – 29.03 13:36 | 3 341 |

- **fit** используется для обучения весов KNP Resource STDP. Кодировщик настроен без меток на fit и cal каждого фолда.
- **cal** используется для выбора эпох, порогов и коэффициентов. Для joint_gain на каждом фолде и seed проверяли 289 пар от 0 до 16 с шагом 1. Требовали улучшения на всём cal и в среднем по четырём последовательным блокам, сохранения или улучшения результата минимум на трёх блоках и отсутствия роста ложных тревог на всём cal для обоих порогов. Из допустимых пар выбирали лучшую по худшему блоку. Если ни одна не проходила, сохраняли original_gain. [Пары по каждому запуску](../runs/temporal_cv19/report.md#выбор-на-cal-относительно-original_gain).
- **val** используется для сравнения моделей. Для каждого seed 0, 1, 2 сначала объединяли 6 682 непересекающихся прогнозных окна трёх фолдов и вычисляли Macro-F1 пяти классов. В рейтинге показаны среднее и стандартное отклонение трёх значений. Всего 19 × 3 × 3 = 171 набор прогнозов. Одинаковые минуты у разных seed не увеличивают число независимых событий.

**Статус теста.** Мартовский test за 11–14 марта предшествует train и многократно использовался при разработке. Метрики test и результаты с одним seed из ранних отчётов нельзя напрямую сравнивать с текущим рейтингом. Архитектуры последовательно выбирали по уже изученным периодам val, поэтому результат ретроспективный. Для апреля 2020 года ранее проверяли только покрытие. Метки и прогнозы для независимой оценки не вычислялись. [Манифест покрытия](../runs/temporal_cv/coverage.json).

## Как воспроизвести результат

1. Начать с [протокола временной оценки](temporal_cv.md) и [описания архитектур](temporal_cv13.md). Для пересчёта требуются отдельные исходные данные train и настроенное окружение KNP CPU. Сырые Parquet и архив независимого теста в Git не входят.
2. Последовательность опытов описана в [Balanced + Selective Heating](temporal_cv14.md), [Balanced Strong](temporal_cv15.md), [Selective Strong](temporal_cv16.md), [подборе Strong](temporal_cv18.md) и [совместном подборе](temporal_cv19.md). В каждой инструкции есть команды запуска.
3. [Код подбора](../packages/knp_forecast/src/temporal_joint_gain.py) и [код сравнения](../packages/knp_forecast/src/temporal_compare19.py) используют сохранённые результаты прошлых шагов. В [каталоге лидера](../runs/temporal_cv19) для каждого фолда и seed сохранены сетка, решения на cal, параметры и прогнозы на val. Лидер обозначает правило выбора параметров для каждого запуска. Единственная финальная модель для независимого теста ещё не выбрана.

Вывод сверяли в KNP CPU и NumPy. Проверки на физической AltAI не было. Для f50/seed1 нужно распределить группу по ядрам.

## Каталог отчётов

В начале идут сравнения по единому временному протоколу. Далее собраны исторические эксперименты с исходными метриками и условиями оценки.

### Временная кросс-валидация

- [19 моделей · Совместный подбор коэффициентов Heating и Strong](../runs/temporal_cv19/report.md) · [JSON](../runs/temporal_cv19/comparison.json)
- [18 моделей · Коэффициент Strong в Soft WTA](../runs/temporal_cv18/report.md) · [JSON](../runs/temporal_cv18/comparison.json)
- [16 моделей · Выборочная калибровка Balanced Strong](../runs/temporal_cv16/report.md) · [JSON](../runs/temporal_cv16/comparison.json)
- [15 моделей · Сбалансированное обучение Strong](../runs/temporal_cv15/report.md) · [JSON](../runs/temporal_cv15/comparison.json)
- [14 моделей · Balanced Heating с выборочной калибровкой](../runs/temporal_cv14/report.md) · [JSON](../runs/temporal_cv14/comparison.json)
- [13 моделей · Временная проверка 13 моделей](../runs/temporal_cv13/report.md) · [JSON](../runs/temporal_cv13/comparison.json)
- [6 моделей · Временная проверка Global WTA](../runs/temporal_cv/report.md) · [JSON](../runs/temporal_cv/comparison.json)

### Прямые связи кодировщика и квантование

- [Смешанные прямые связи Encoder → Global WTA](../runs/encoder_mix16/report.md) · [JSON](../runs/encoder_mix16/comparison.json)
- [Масштаб прямых связей в модели 16 + 16](../runs/encoder_mix_alpha/report.md) · [JSON](../runs/encoder_mix_alpha/comparison.json)
- [Фиксированные центры для прямых связей 16 + 16](../runs/encoder_mix_fixed/report.md) · [JSON](../runs/encoder_mix_fixed/comparison.json)
- [Раздельный масштаб прямых связей Global WTA](../runs/encoder_mix_pair/report.md) · [JSON](../runs/encoder_mix_pair/comparison.json)
- [Подбор α по худшему временному блоку cal](../runs/encoder_mix_stable/report.md) · [JSON](../runs/encoder_mix_stable/comparison.json)
- [Ограничение прямых весов во время Resource STDP](../runs/encoder_mix_train75/report.md) · [JSON](../runs/encoder_mix_train75/comparison.json)
- [Отбор 32 прямых связей на нейрон по взаимной информации](../runs/encoder_selected32/report.md) · [JSON](../runs/encoder_selected32/comparison.json)
- [Разреженные связи Encoder → Global WTA](../runs/encoder_skip32/report.md) · [JSON](../runs/encoder_skip32/comparison.json)
- [Homeostatic + Global WTA с квантованием между эпохами](../runs/epoch_quantized_full/report.md) · [JSON](../runs/epoch_quantized_full/comparison.json)
- [Homeostatic + Global WTA с квантованием между эпохами только в Hidden](../runs/hidden_quantized_full/report.md) · [JSON](../runs/hidden_quantized_full/comparison.json)

### Память, Hidden и специалисты

- [Alternating Memory Training + Soft Hierarchical WTA](../runs/alternating_memory_full/report.md) · [JSON](../runs/alternating_memory_full/comparison.json)
- [Class-Balanced STDP для группы Heating](../runs/balanced_heating_full/report.md) · [JSON](../runs/balanced_heating_full/comparison.json)
- [Competitive Hidden + Global WTA](../runs/competitive256_full/report.md) · [JSON](../runs/competitive256_full/comparison.json)
- [Dual-Timescale Memory + Soft Hierarchical WTA](../runs/dual_memory_full/report.md) · [JSON](../runs/dual_memory_full/comparison.json)
- [Spiking Feature Expansion + Hierarchical WTA](../runs/expansion256_full/report.md) · [JSON](../runs/expansion256_full/comparison.json)
- [Homeostatic Competitive Hidden + Soft Hierarchical WTA](../runs/homeosoft256_full/report.md) · [JSON](../runs/homeosoft256_full/comparison.json)
- [Homeostatic Competitive Hidden + Global WTA](../runs/homeostatic256_full/report.md) · [JSON](../runs/homeostatic256_full/comparison.json)
- [Повторное обучение Homeostatic + Global WTA](../runs/homeostatic_repeat_full/report.md) · [JSON](../runs/homeostatic_repeat_full/comparison.json)
- [Selective Heating Calibration](../runs/selective_heating_full/report.md) · [JSON](../runs/selective_heating_full/comparison.json)
- [Selective Readout Calibration для группы Low](../runs/selective_low_full/report.md) · [JSON](../runs/selective_low_full/comparison.json)
- [Homeostatic + Single Specialist WTA](../runs/single_specialist_full/report.md) · [JSON](../runs/single_specialist_full/comparison.json)
- [Мягкое голосование WTA и четырёх специалистов](../runs/soft10_full/report.md) · [JSON](../runs/soft10_full/comparison.json)
- [Joint Soft Hierarchical WTA](../runs/soft_joint_full/report.md) · [JSON](../runs/soft_joint_full/comparison.json)
- [Устойчивость A20 и A64 к начальной инициализации](../runs/specialist_seeds_full/report.md) · [JSON](../runs/specialist_seeds_full/comparison.json)
- [Homeostatic + Specialist WTA](../runs/specialist_wta_full/report.md) · [JSON](../runs/specialist_wta_full/comparison.json)
- [Temporal Delay Network на базе Dual + Soft](../runs/temporal_delay_full/report.md) · [JSON](../runs/temporal_delay_full/comparison.json)

### Базовые архитектуры и диагностика

- [Однотактовая классификация силы нагрева в KNP CPU](../runs/column_wta_5x10/report.md) · [JSON](../runs/column_wta_5x10/comparison.json)
- [Прогноз нагрева CPU на минуту вперёд](../runs/hybrid10_full/report.md) · [JSON](../runs/hybrid10_full/comparison.json)
- [Накопление спайков в голове 5×10 на KNP CPU](../runs/multitick_5x10/report.md) · [JSON](../runs/multitick_5x10/comparison.json)
- [Population Ordinal ON/OFF — нагрев CPU за следующую минуту](../runs/onoff8_full/report.md) · [JSON](../runs/onoff8_full/comparison.json)
- [Нативный KNP. Сравнение порядковых голов 4×1 и 4×8](../runs/ordinal_4x8/report.md) · [JSON](../runs/ordinal_4x8/comparison.json)
- [Sparse Population Ordinal 4×8 · KNP CPU](../runs/ordinal_sparse48/report.md) · [JSON](../runs/ordinal_sparse48/comparison.json)
- [Различимость скачков температуры от 6 °C за минуту](../runs/signal_probe_v1/report.md) · [JSON](../runs/signal_probe_v1/comparison.json)
- [Silence Recovery](../runs/silence_recovery_b20/report.md) · [JSON](../runs/silence_recovery_b20/comparison.json)
- [Иерархический классификатор нагрева CPU за следующую минуту](../runs/tree10_full/report.md) · [JSON](../runs/tree10_full/comparison.json)
