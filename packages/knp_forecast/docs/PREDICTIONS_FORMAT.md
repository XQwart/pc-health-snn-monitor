# Единый формат файлов прогнозов (Parquet)

Все файлы в `predictions/<модель>/{val,test_time,test_nodes,pc}.parquet` имеют одинаковую 18-колоночную схему:

| Столбец | Тип | Описание |
|---|---|---|
| `timestamp` | `large_string` | Время входа `t` в UTC (`ГГГГ-ММ-ДДTчч:мм:00Z`) |
| `target_timestamp` | `large_string` | Время прогноза `t + 1 мин` в UTC |
| `device_id` | `large_string` | Идентификатор устройства (`m100-<узел>` или `pc1`–`pc4`) |
| `source` | `large_string` | `m100` или `pc` |
| `stage` | `large_string` | Этап эксперимента на ПК (пусто для M100) |
| `session_id` | `large_string` | Идентификатор непрерывного фрагмента/сессии |
| `cpu_temp_c` | `float64` | Температура CPU в момент `t` (`null` при пропуске) |
| `target_cpu_temp_c` | `float64` | Фактическая температура CPU в `t + 1 мин` (`null` на границе/при пропуске) |
| `pred_cpu_temp_c` | `float64` | Прогноз температуры CPU: `cpu_temp_c(t) + pred_delta_cpu_temp_c` (`null`, если `cpu_temp_c` отсутствует) |
| `true_delta_cpu_temp_c` | `float64` | Фактическое изменение `target_cpu_temp_c - cpu_temp_c` |
| `pred_delta_cpu_temp_c` | `float64` | Предсказанное изменение CPU за 1 мин (°C) |
| `gpu_temp_c` | `float64` | Температура GPU в момент `t` (`null`, если GPU отсутствует — например, `m100-796`, `pc4`) |
| `target_gpu_temp_c` | `float64` | Фактическая температура GPU в `t + 1 мин` (`null`, если GPU отсутствует/на границе) |
| `pred_gpu_temp_c` | `float64` | Прогноз температуры GPU (`null` в согласованном CPU-протоколе) |
| `true_delta_gpu_temp_c` | `float64` | Фактическое изменение GPU за 1 мин (`null`, если нет пары) |
| `pred_delta_gpu_temp_c` | `float64` | Предсказанное изменение GPU за 1 мин (`null` в согласованном CPU-протоколе) |
| `model` | `large_string` | Имя модели (`persistence`, `ridge`, `histgbdt_mse`, `histgbdt_mae`, `gru_mse`, `gru_mae`, `lstm_mse`, `lstm_mae`, `transformer_mse`, `transformer_mae`, `m100_cpu_altai`, `m100_cpu_hybrid_v2`) |
| `model_version` | `large_string` | Зафиксированный тег версии пакета/модели |
