# Классификация нагрева CPU на минуту вперёд

[Сравнение пяти запусков](../runs/homeostatic256_full/report.md) · [Метрики и диагностика в JSON](../runs/homeostatic256_full/comparison.json) · [Алгоритм выбора победителей](../packages/knp_forecast/src/homeostatic256.py)

В каждой группе скрытого слоя учитель поощряет два нейрона. При равном входном токе преимущество получает тот, кто реже побеждал в предыдущих подходящих окнах текущей эпохи. Так проверяем, помогает ли более равномерное распределение наград различать пять классов нагрева. Хост рассчитывает маски наград, KNP CPU обновляет веса через Resource STDP. На прогнозе счётчики побед не нужны.

Память общая с предыдущими экспериментами и зафиксирована. Скрытый слой и выходную голову обучаем последовательно с нуля. Для прямого сравнения с Competitive Hidden совпадают выборки, начальные веса, маски связей и число эпох. Эпоху головы и пороги выбираем на калибровочном отрезке. Сравнения на уже изученных данных носят исследовательский характер.

## Как воспроизвести

Команды запускаются из корня репозитория. В окружении Python нужны зависимости knp_forecast, включая NumPy и PyArrow. Для пересчёта отчёта по сохранённым прогнозам и проверки масок наград достаточно файлов ветки. Команда перезаписывает report.md и comparison.json.

    export OPENBLAS_NUM_THREADS=1
    .venv-knp/bin/python packages/knp_forecast/src/compare_homeostatic256.py --output runs/homeostatic256_full

Для обучения требуются KNP 2.0.0 с Python-привязками и однопоточным CPU-бэкендом, C++-компилятор, заголовки Boost и spdlog. Укажите в KNP_SOURCE_ROOT каталог с подкаталогом knp, в BOOST_INCLUDE и SPDLOG_INCLUDE каталоги заголовков, в KNP_RUNTIME_LIB_DIR каталог библиотек KNP. При необходимости задайте KNP_EXTRA_LIB_DIR для дополнительных библиотек и KNP_CPU_BACKEND для полного пути к бэкенду.

    bash packages/knp_forecast/native/build.sh
    .venv-knp/bin/python packages/knp_forecast/src/run_homeostatic256.py --output runs/homeostatic256_repeat --skip-raw

Выберите новый выходной каталог. Флаг --skip-raw пропускает только дополнительную проверку от исходной телеметрии. Обучение использует сохранённые спайки памяти из runs/hybrid10_full. Для полного протокола уберите флаг и положите исходную выборку в data/train_test_20-03. В опубликованных результатах проверка выполнена с исходной выборкой.

Для прогноза передайте NPZ с массивом values размера T × 84 и строковым массивом metrics в порядке [кодировщика](../runs/homeostatic256_full/f60/ordinal/encoder.json). Передавайте непрерывный отрезок целиком, поскольку память сбрасывается в начале вызова.

    .venv-knp/bin/python packages/knp_forecast/src/predict_hybrid10.py --model runs/homeostatic256_full/f60/seed0 --input telemetry.npz --output predicted.npz

В архиве экспериментов есть веса, спайки памяти, временные метки, классы и прогнозы. Исходная телеметрия, входные массивы input_spikes в файлах *_events.npz, системные журналы и локальная сборка KNP в архив не входят. Для повторного построения памяти понадобится исходная выборка.

## Предыдущие эксперименты

- [Population Ordinal 4×8](../runs/ordinal_4x8/report.md) и [Sparse 4×8](../runs/ordinal_sparse48/report.md)
- [Однотактная WTA](../runs/column_wta_5x10/report.md) и [многотактная WTA](../runs/multitick_5x10/report.md)
- [Гибрид](../runs/hybrid10_full/report.md), [Hierarchical WTA](../runs/tree10_full/report.md) и [Soft Hierarchical](../runs/soft10_full/report.md)
- [Population Ordinal ON/OFF](../runs/onoff8_full/report.md)
- [Spiking Feature Expansion + Hierarchical WTA](../runs/expansion256_full/report.md)
- [Competitive Hidden + Global WTA](../runs/competitive256_full/report.md)
