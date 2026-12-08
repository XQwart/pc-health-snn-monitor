"""Спайковая сеть прогноза в KNP: вход → Delta-синапсы → нейроны BLIFAT.

Одна минута телеметрии — один шаг KNP. Спайки энкодера минуты t и спайк
нейрона смещения подаются во входной канал на шаге t; синапсы с задержкой 1
доставляют их к выходным нейронам, и те спайкуют на шаге t + 1.
При potential_decay = 0 потенциал не переносится между минутами, поэтому
сеть повторяет perceptron.forward и не требует прогрева.

KNP импортируется при создании сети: модули обучения работают без него.
Путь к бэкенду — аргумент или переменная окружения KNP_CPU_BACKEND
(задана в Docker-образе проекта).
"""

from __future__ import annotations

import os

import numpy as np

from legacy.perceptron import THRESHOLD


class KnpForecaster:
    def __init__(self, weights: np.ndarray, backend_path: str | None = None) -> None:
        weights = np.asarray(weights, dtype=np.float32)
        if weights.ndim != 2 or weights.shape[0] < 2:
            raise ValueError("ожидались веса формы (n_inputs + 1, n_outputs)")
        self.weights = weights
        self.n_inputs = weights.shape[0] - 1  # последний вход — смещение
        self.n_outputs = weights.shape[1]
        self.backend_path = backend_path or os.environ.get("KNP_CPU_BACKEND")
        if not self.backend_path:
            raise ValueError("укажите бэкенд KNP: аргумент или KNP_CPU_BACKEND")
        pre, post = np.nonzero(weights)
        self.synapses = (pre.astype(np.int64), post.astype(np.int64), weights[pre, post])

    def run(self, spikes: np.ndarray) -> np.ndarray:
        """Выходные спайки KNP (n, n_outputs) для спайков энкодера (n, n_inputs)."""
        from knp.base_framework import BackendLoader, Model, ModelExecutor, Network
        from knp.core import UID, BLIFATNeuronPopulation, DeltaSynapseProjection
        from knp.neuron_traits import BLIFATNeuronParameters
        from knp.synapse_traits import DeltaSynapseParameters, OutputType

        spikes = np.asarray(spikes)
        if spikes.ndim != 2 or spikes.shape[1] != self.n_inputs:
            raise ValueError(f"ожидались спайки формы (n, {self.n_inputs})")
        n = spikes.shape[0]
        bias = self.n_inputs
        inputs = [np.flatnonzero(row).tolist() + [bias] for row in spikes]

        def neuron(_):
            p = BLIFATNeuronParameters()
            p.activation_threshold = THRESHOLD
            p.potential_decay = 0.0
            p.potential_reset_value = 0.0
            p.absolute_refractory_period = 0
            p.threshold_increment = 0.0
            p.dynamic_threshold = 0.0
            p.bursting_period = 0
            return p

        pre, post, w = self.synapses
        pre_l, post_l, w_l = pre.tolist(), post.tolist(), w.tolist()

        def synapse(i):
            return DeltaSynapseParameters(w_l[i], 1, OutputType.EXCITATORY), pre_l[i], post_l[i]

        population = BLIFATNeuronPopulation(neuron, self.n_outputs)
        projection = DeltaSynapseProjection(UID(False), population.uid, synapse, len(w_l))
        network = Network(UID())
        network.add_population(population)
        network.add_projection(projection)

        input_uid, output_uid = UID(), UID()
        model = Model(network)
        model.add_input_channel(input_uid, projection.uid)
        model.add_output_channel(output_uid, population.uid)

        def generator(step):
            return inputs[step] if step < n else []

        result = np.zeros((n, self.n_outputs), dtype=np.bool_)
        with BackendLoader() as loader:
            backend = loader.load(self.backend_path)
            executor = ModelExecutor(model, backend, {input_uid: generator})
            output = executor.get_output_channel(output_uid)
            executor.start(lambda step: step <= n)
            output.update()
            for message in output.read_some_from_buffer(0, n + 2):
                minute = message.header.send_time - 1
                if not 0 <= minute < n:
                    raise RuntimeError(f"спайк вне диапазона минут: шаг {message.header.send_time}")
                result[minute, list(message.neuron_indexes)] = True
        return result
