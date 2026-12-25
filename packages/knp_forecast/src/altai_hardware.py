"""Аппаратная модель нейроморфного процессора «Алтай-2» для KNP 2.0.

Обеспечивает:
1. Квантование весов до 8-битных беззнаковых величин [1..255] со знаком (+/-)
   и ограничением не более 4 уникальных значений |w| на один постсинаптический нейрон
   (9 синаптических операций Алтай-2: пустая, +w1..w4, -w1..w4).
2. Точную потактовую NumPy-эмуляцию нейронов AltAILIF (включая 16-битный
   мембранный потенциал [-32768, 32767], утечку и сброс).
3. Построение и запуск сетей в KNP на базе AltAILIFPopulation и DeltaSynapseProjection
   (через OutputType.EXCITATORY / OutputType.INHIBITORY_CURRENT).
4. Аудит аппаратного бюджета «Алтай-2» (число нейронов, оценка числа ядер по
   лимитам 512 нейронов / 512 входных линий / 88 КБ на ядро и по формуле KNP,
   тики на прогноз, проверка ограничений весов и потенциала).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Аппаратные константы «Алтай-2» (документация KNP 2.0, стр. 20, 95-96)
ALTAI_MAX_CORES_PROTOTYPE = 16
ALTAI_MAX_CORES_FULL = 256
ALTAI_NEURONS_PER_CORE = 512
ALTAI_INPUTS_PER_CORE = 512
ALTAI_MAX_WEIGHT_MAG = 255
ALTAI_MAX_UNIQUE_WEIGHTS_PER_NEURON = 4
ALTAI_POTENTIAL_MIN = -32768
ALTAI_POTENTIAL_MAX = 32767
ALTAI_BIAS_MIN = -16384
ALTAI_BIAS_MAX = 16383
ALTAI_CORE_MEMORY_BYTES = 88 * 1024
ALTAI_CORE_NEURON_PARAM_BYTES = 16 * 1024
ALTAI_CORE_SYNAPSE_MEMORY_BYTES = ALTAI_CORE_MEMORY_BYTES - ALTAI_CORE_NEURON_PARAM_BYTES
ALTAI_CORE_OPS_PER_TICK = 262_144
ALTAI_MAX_TICK_HZ = 2000


@dataclass(frozen=True)
class AltAIPopulationSpec:
    """Параметры популяции нейронов AltAILIF."""

    name: str
    n_neurons: int
    activation_threshold: np.ndarray  # (n_neurons,) uint16 >= 1
    potential_leak: np.ndarray  # (n_neurons,) int16
    potential_reset_value: int = 0
    negative_activation_threshold: int = 32767
    is_diff: bool = False
    is_reset: bool = True
    leak_rev: bool = False
    saturate: bool = True
    do_not_save: bool = True

    def __post_init__(self) -> None:
        thr = np.asarray(self.activation_threshold, dtype=np.int32)
        leak = np.asarray(self.potential_leak, dtype=np.int32)
        if thr.ndim == 0:
            thr = np.full(self.n_neurons, int(thr), dtype=np.int32)
        if leak.ndim == 0:
            leak = np.full(self.n_neurons, int(leak), dtype=np.int32)
        if thr.shape != (self.n_neurons,) or leak.shape != (self.n_neurons,):
            raise ValueError(f"{self.name}: неверная форма activation_threshold или potential_leak")
        if np.any(thr < 1) or np.any(thr > 65535):
            raise ValueError(f"{self.name}: activation_threshold должен быть в [1, 65535]")
        if np.any(leak < -32768) or np.any(leak > 32767):
            raise ValueError(f"{self.name}: potential_leak должен быть в [-32768, 32767]")
        object.__setattr__(self, "activation_threshold", thr)
        object.__setattr__(self, "potential_leak", leak)


@dataclass(frozen=True)
class AltAIProjectionSpec:
    """Разреженная проекция целочисленных синапсов AltAI-2."""

    name: str
    src_pop: str  # "input" или имя популяции AltAIPopulationSpec
    dst_pop: str
    pre: np.ndarray  # (nnz,) int32
    post: np.ndarray  # (nnz,) int32
    weight: np.ndarray  # (nnz,) int32, ненулевые в [-255, 255]
    delay: int = 1

    def __post_init__(self) -> None:
        pre = np.asarray(self.pre, dtype=np.int32)
        post = np.asarray(self.post, dtype=np.int32)
        weight = np.asarray(self.weight, dtype=np.int32)
        if not (pre.shape == post.shape == weight.shape):
            raise ValueError(f"{self.name}: pre, post, weight должны иметь одинаковую форму")
        if weight.size and (np.any(weight == 0) or np.any(np.abs(weight) > ALTAI_MAX_WEIGHT_MAG)):
            raise ValueError(f"{self.name}: веса должны быть ненулевыми в [-255, 255]")
        if self.delay < 1:
            raise ValueError(f"{self.name}: задержка синапса должна быть >= 1")
        object.__setattr__(self, "pre", pre)
        object.__setattr__(self, "post", post)
        object.__setattr__(self, "weight", weight)


@dataclass
class AltAINetworkSpec:
    """Полное описание сети для «Алтай-2»."""

    n_inputs: int
    populations: list[AltAIPopulationSpec]
    projections: list[AltAIProjectionSpec]
    output_pop: str
    output_delay_ticks: int = 1
    ticks_per_sample: int = 1
    group_size_per_core_hint: dict[str, int] = field(default_factory=dict)

    def population(self, name: str) -> AltAIPopulationSpec:
        for pop in self.populations:
            if pop.name == name:
                return pop
        raise KeyError(f"Популяция {name!r} не найдена")


def quantize_neuron_weights_4w(
    W_float: np.ndarray,
    b_float: np.ndarray,
    max_unique: int = ALTAI_MAX_UNIQUE_WEIGHTS_PER_NEURON,
    weight_cap: float = 36.0,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Квантует матрицу весов (n_in, n_out) и смещения (n_out,) под AltAILIF.

    Для каждого нейрона j выбирается до `max_unique` (<= 4) положительных
    целых магнитуд w1..w4 in [1..255] с помощью 1D k-means на |w|.
    Смещение переводится в целый potential_leak (при activation_threshold=1,
    leak_rev=False, do_not_save=True) так, чтобы x @ W_q + leak >= 1
    аппроксимировало x @ W + b >= 0.
    """
    W_float = np.asarray(W_float, dtype=np.float64)
    b_float = np.asarray(b_float, dtype=np.float64)
    if mask is not None:
        W_float = np.where(mask, W_float, 0.0)
    n_in, n_out = W_float.shape
    W_q = np.zeros((n_in, n_out), dtype=np.int32)
    leak_q = np.zeros(n_out, dtype=np.int32)
    thr_q = np.ones(n_out, dtype=np.int32)
    scales = np.ones(n_out, dtype=np.float64)

    for j in range(n_out):
        w = W_float[:, j]
        mx = float(np.abs(w).max())
        if mx < 1e-8:
            b_val = float(b_float[j])
            leak_q[j] = 1 if b_val >= 0.0 else ALTAI_BIAS_MIN
            continue

        scale = float(weight_cap) / mx
        # Сохраняем запас, чтобы сумма входов и смещение уложились в 16-бит потенциал и bias_range
        b_abs = abs(float(b_float[j]))
        if b_abs * scale > 12000.0:
            scale = 12000.0 / b_abs
        scales[j] = scale

        ws = w * scale
        ab = np.abs(ws)
        pos = ab[ab >= 0.5]
        if pos.size == 0:
            b_int = int(round(float(b_float[j]) * scale)) + 1
            leak_q[j] = int(np.clip(b_int, ALTAI_BIAS_MIN, ALTAI_BIAS_MAX))
            continue

        rounded_unique = np.unique(np.clip(np.round(pos), 1, ALTAI_MAX_WEIGHT_MAG)).astype(np.int32)
        if rounded_unique.size <= max_unique:
            centers = rounded_unique
        else:
            qs = np.linspace(0.15, 0.95, max_unique)
            centers = np.unique(np.clip(np.round(np.quantile(pos, qs)), 1, ALTAI_MAX_WEIGHT_MAG)).astype(np.int32)
            for _ in range(12):
                cand = np.concatenate([[0.0], centers.astype(np.float64)])
                idx = np.argmin(np.abs(ab[:, None] - cand[None, :]), axis=1)
                new_c = [
                    int(np.clip(round(float(ab[idx == k].mean())), 1, ALTAI_MAX_WEIGHT_MAG))
                    for k in range(1, len(cand))
                    if np.any(idx == k)
                ]
                if not new_c:
                    break
                new_centers = np.unique(new_c).astype(np.int32)
                if np.array_equal(new_centers, centers):
                    break
                centers = new_centers

        cand = np.concatenate([[0.0], centers.astype(np.float64)])
        idx = np.argmin(np.abs(ab[:, None] - cand[None, :]), axis=1)
        mag_q = cand[idx].astype(np.int32)
        W_q[:, j] = np.sign(ws).astype(np.int32) * mag_q
        b_int = int(round(float(b_float[j]) * scale)) + 1
        leak_q[j] = int(np.clip(b_int, ALTAI_BIAS_MIN, ALTAI_BIAS_MAX))

    return W_q, leak_q, thr_q, scales


def check_weight_constraints(W_q: np.ndarray) -> dict[str, Any]:
    """Проверяет ограничения Алтай-2 на веса матрицы (n_in, n_out)."""
    W_q = np.asarray(W_q)
    if not np.issubdtype(W_q.dtype, np.integer):
        if not np.all(W_q == np.round(W_q)):
            raise ValueError("Веса AltAI-2 должны быть целыми числами")
    W_int = W_q.astype(np.int32)
    max_abs = int(np.abs(W_int).max()) if W_int.size else 0
    unique_counts = []
    nonzero_counts = []
    for j in range(W_int.shape[1]):
        col = W_int[:, j]
        nz = np.abs(col[col != 0])
        nonzero_counts.append(int(nz.size))
        unique_counts.append(int(np.unique(nz).size))
    return {
        "max_abs_weight": max_abs,
        "within_8bit": max_abs <= ALTAI_MAX_WEIGHT_MAG,
        "min_unique_magnitudes_per_neuron": min(unique_counts) if unique_counts else 0,
        "median_unique_magnitudes_per_neuron": float(np.median(unique_counts)) if unique_counts else 0.0,
        "max_unique_magnitudes_per_neuron": max(unique_counts) if unique_counts else 0,
        "within_4_unique_weights": (max(unique_counts) if unique_counts else 0) <= ALTAI_MAX_UNIQUE_WEIGHTS_PER_NEURON,
        "min_nonzero_per_neuron": min(nonzero_counts) if nonzero_counts else 0,
        "max_nonzero_per_neuron": max(nonzero_counts) if nonzero_counts else 0,
        "total_nonzero_synapses": int(sum(nonzero_counts)),
    }


def validate_output_adaptation(spec: AltAINetworkSpec) -> None:
    """Check the timing and silent startup assumed by the aligned two-layer replay."""
    if len(spec.populations) != 2 or spec.output_delay_ticks != 2 or spec.ticks_per_sample != 1:
        raise ValueError("Expected a two-layer Pure AltAI export with latency 2 and one tick per sample")
    out = spec.population(spec.output_pop)
    hidden = next(pop for pop in spec.populations if pop.name != out.name)
    if (not out.do_not_save or out.leak_rev or np.any(hidden.potential_leak > 0)
            or np.any(out.potential_reset_value + out.potential_leak >= out.activation_threshold)):
        raise ValueError("Output adaptation requires silent startup and a memoryless output with additive leak")
    for proj in spec.projections:
        expected = 2 if proj.src_pop == "input" and proj.dst_pop == out.name else 1
        if proj.delay != expected:
            raise ValueError(f"{proj.name}: expected delay {expected} for output adaptation")


def simulate_altai_network(
    spec: AltAINetworkSpec,
    input_spikes: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Точная целочисленная NumPy-эмуляция AltAILIF (идентична altai_impl.h в KNP).

    input_spikes: (n_samples, spec.n_inputs) uint8/bool; каждая строка подаётся
    на шаге t * ticks_per_sample (в текущей архитектуре ticks_per_sample = 1),
    а выходные спайки считываются со сдвигом `output_delay_ticks`.
    Возвращает:
      output_spikes: (n_samples, n_outputs) bool
      stats: статистика 16-битных потенциалов и спайковой активности.
    """
    input_spikes = np.asarray(input_spikes, dtype=np.uint8)
    n_samples = input_spikes.shape[0]
    if input_spikes.shape[1] != spec.n_inputs:
        raise ValueError(f"Ожидались спайки формы (n, {spec.n_inputs}), получено {input_spikes.shape}")

    total_steps = n_samples * spec.ticks_per_sample + spec.output_delay_ticks + 1
    pots = {pop.name: np.zeros(pop.n_neurons, dtype=np.int64) for pop in spec.populations}
    spike_queues: dict[tuple[str, int], list[np.ndarray]] = {}
    for proj in spec.projections:
        key = (proj.dst_pop, proj.delay)
        if key not in spike_queues:
            spike_queues[key] = []

    # Буфер задержанных воздействий: impacts[(dst_pop)][step] -> накопленные delta-потенциалы
    delayed_impacts: dict[str, dict[int, np.ndarray]] = {pop.name: {} for pop in spec.populations}

    out_pop_spec = spec.population(spec.output_pop)
    output_spikes = np.zeros((n_samples, out_pop_spec.n_neurons), dtype=np.bool_)

    min_pot_seen = 0
    max_pot_seen = 0
    total_syn_ops = 0

    for step in range(total_steps):
        # 1. Начало шага: pre-impact reset/round (altai_impl.h:36-38)
        for pop in spec.populations:
            if pop.do_not_save:
                pots[pop.name].fill(pop.potential_reset_value)

        # 2. Доставка синаптических воздействий, пришедших на этом шаге
        for pop in spec.populations:
            imp = delayed_impacts[pop.name].pop(step, None)
            if imp is not None:
                pots[pop.name] += imp

        # Отслеживание 16-битного потенциала ДО сброса после спайка
        for pop in spec.populations:
            if pop.n_neurons:
                min_pot_seen = min(min_pot_seen, int(pots[pop.name].min()))
                max_pot_seen = max(max_pot_seen, int(pots[pop.name].max()))

        # 3. Утечка, порог и сброс (altai_impl.h:99-151)
        step_spikes: dict[str, np.ndarray] = {}
        if step % spec.ticks_per_sample == 0:
            sample_idx = step // spec.ticks_per_sample
            if sample_idx < n_samples:
                step_spikes["input"] = input_spikes[sample_idx].astype(np.bool_)

        for pop in spec.populations:
            p = pots[pop.name]
            if pop.leak_rev:
                sign = np.where(p < 0, -1, 1)
                p += pop.potential_leak * sign
            else:
                p += pop.potential_leak

            if pop.n_neurons:
                min_pot_seen = min(min_pot_seen, int(p.min()))
                max_pot_seen = max(max_pot_seen, int(p.max()))

            spiked = p >= pop.activation_threshold
            if np.any(spiked):
                if pop.is_diff:
                    p[spiked] -= pop.activation_threshold[spiked]
                if pop.is_reset:
                    p[spiked] = pop.potential_reset_value

            neg_mask = (p <= -pop.negative_activation_threshold) & (~(spiked & pop.is_reset))
            if np.any(neg_mask):
                if pop.saturate:
                    p[neg_mask] = -pop.negative_activation_threshold
                elif pop.is_reset:
                    p[neg_mask] = -pop.potential_reset_value
                elif pop.is_diff:
                    p[neg_mask] += pop.negative_activation_threshold

            step_spikes[pop.name] = spiked

        # Запись выходных спайков нужного сдвига
        if step >= spec.output_delay_ticks:
            src_step = step - spec.output_delay_ticks
            if src_step % spec.ticks_per_sample == 0:
                idx = src_step // spec.ticks_per_sample
                if 0 <= idx < n_samples:
                    output_spikes[idx] = step_spikes[spec.output_pop]

        # 4. Планирование синаптических воздействий с задержкой proj.delay
        for proj in spec.projections:
            src_sp = step_spikes.get(proj.src_pop)
            if src_sp is None or not np.any(src_sp):
                continue
            active = src_sp[proj.pre]
            if not np.any(active):
                continue
            total_syn_ops += int(np.count_nonzero(active))
            target_step = step + proj.delay
            dst_n = spec.population(proj.dst_pop).n_neurons
            buf = delayed_impacts[proj.dst_pop].get(target_step)
            if buf is None:
                buf = np.zeros(dst_n, dtype=np.int64)
                delayed_impacts[proj.dst_pop][target_step] = buf
            np.add.at(buf, proj.post[active], proj.weight[active])

    return output_spikes, {
        "min_potential": min_pot_seen,
        "max_potential": max_pot_seen,
        "within_16bit_potential": (min_pot_seen >= ALTAI_POTENTIAL_MIN) and (max_pot_seen <= ALTAI_POTENTIAL_MAX),
        "total_synaptic_ops": total_syn_ops,
        "avg_synaptic_ops_per_sample": total_syn_ops / max(n_samples, 1),
    }


def run_knp_altai_network(
    spec: AltAINetworkSpec,
    input_spikes: np.ndarray,
    backend_path: str | None = None,
) -> np.ndarray:
    """Строит и запускает сеть AltAINetworkSpec в реальном бэкенде KNP 2.0 (AltAILIFPopulation)."""
    from knp.base_framework import BackendLoader, Model, ModelExecutor, Network
    from knp.core._knp_python_framework_core import (
        UID,
        AltAILIFPopulation,
        DeltaSynapseProjection,
    )
    from knp.neuron_traits import AltAILIFNeuronParameters
    from knp.synapse_traits import DeltaSynapseParameters, OutputType

    input_spikes = np.asarray(input_spikes, dtype=np.uint8)
    n_samples = input_spikes.shape[0]
    if input_spikes.shape[1] != spec.n_inputs:
        raise ValueError(f"Ожидались спайки формы (n, {spec.n_inputs})")
    backend_path = backend_path or os.environ.get("KNP_CPU_BACKEND")
    if not backend_path:
        raise ValueError("Укажите путь к бэкенду KNP или переменную KNP_CPU_BACKEND")

    network = Network(UID())
    pop_objs: dict[str, Any] = {}

    for pop_spec in spec.populations:
        thr_l = pop_spec.activation_threshold.tolist()
        leak_l = pop_spec.potential_leak.tolist()

        def make_neuron_gen(ps: AltAIPopulationSpec, tl: list[int], ll: list[int]):
            def gen(idx: int) -> AltAILIFNeuronParameters:
                p = AltAILIFNeuronParameters()
                p.activation_threshold = int(tl[idx])
                p.potential_leak = int(ll[idx])
                p.potential_reset_value = int(ps.potential_reset_value)
                p.negative_activation_threshold = int(ps.negative_activation_threshold)
                p.is_diff = bool(ps.is_diff)
                p.is_reset = bool(ps.is_reset)
                p.leak_rev = bool(ps.leak_rev)
                p.saturate = bool(ps.saturate)
                p.do_not_save = bool(ps.do_not_save)
                p.potential = 0.0
                return p

            return gen

        pop = AltAILIFPopulation(make_neuron_gen(pop_spec, thr_l, leak_l), pop_spec.n_neurons)
        network.add_population(pop)
        pop_objs[pop_spec.name] = pop

    input_proj_uids: list[Any] = []
    for proj_spec in spec.projections:
        pre_l = proj_spec.pre.tolist()
        post_l = proj_spec.post.tolist()
        w_l = proj_spec.weight.tolist()
        delay = int(proj_spec.delay)

        def make_syn_gen(pr: list[int], po: list[int], wl: list[int], dl: int):
            def gen(i: int):
                w_val = wl[i]
                if w_val >= 0:
                    return DeltaSynapseParameters(float(w_val), dl, OutputType.EXCITATORY), pr[i], po[i]
                return DeltaSynapseParameters(float(-w_val), dl, OutputType.INHIBITORY_CURRENT), pr[i], po[i]

            return gen

        src_uid = UID(False) if proj_spec.src_pop == "input" else pop_objs[proj_spec.src_pop].uid
        dst_uid = pop_objs[proj_spec.dst_pop].uid
        proj = DeltaSynapseProjection(src_uid, dst_uid, make_syn_gen(pre_l, post_l, w_l, delay), len(w_l))
        network.add_projection(proj)
        if proj_spec.src_pop == "input":
            input_proj_uids.append(proj.uid)

    model = Model(network)
    input_channels: dict[Any, Any] = {}
    inputs_list = [np.flatnonzero(row).tolist() for row in input_spikes]
    total_steps = n_samples * spec.ticks_per_sample + spec.output_delay_ticks + 1

    def make_input_gen(t_step: int, inp_list: list[list[int]]):
        def generator(step: int) -> list[int]:
            if step % t_step != 0:
                return []
            idx = step // t_step
            return inp_list[idx] if idx < len(inp_list) else []

        return generator

    gen_fn = make_input_gen(spec.ticks_per_sample, inputs_list)
    for p_uid in input_proj_uids:
        in_uid = UID()
        model.add_input_channel(in_uid, p_uid)
        input_channels[in_uid] = gen_fn

    out_uid = UID()
    model.add_output_channel(out_uid, pop_objs[spec.output_pop].uid)

    out_n = spec.population(spec.output_pop).n_neurons
    result = np.zeros((n_samples, out_n), dtype=np.bool_)

    with BackendLoader() as loader:
        backend = loader.load(backend_path)
        executor = ModelExecutor(model, backend, input_channels)
        output = executor.get_output_channel(out_uid)
        executor.start(lambda step: step < total_steps)
        output.update()
        for message in output.read_some_from_buffer(0, total_steps + 4):
            src_step = message.header.send_time - spec.output_delay_ticks
            if src_step < 0 or src_step % spec.ticks_per_sample != 0:
                continue
            idx = src_step // spec.ticks_per_sample
            if 0 <= idx < n_samples:
                result[idx, list(message.neuron_indexes)] = True

    return result


def audit_altai_network(spec: AltAINetworkSpec) -> dict[str, Any]:
    """Считает аппаратный бюджет «Алтай-2» и проверяет все ограничения кристаллов."""
    total_neurons = sum(p.n_neurons for p in spec.populations)
    total_synapses = sum(int(pr.weight.size) for pr in spec.projections)

    # Проверяем ограничения весов и фан-ин по каждой целевой популяции
    per_pop_stats: dict[str, dict[str, Any]] = {}
    all_unique_mags: list[int] = []
    max_abs_w = 0
    bias_out_of_range = 0
    total_cores_partitioned = 0
    total_cores_knp_formula = 0

    for pop in spec.populations:
        incoming = [pr for pr in spec.projections if pr.dst_pop == pop.name]
        # Собираем веса по постсинаптическому нейрону
        per_neuron_mags: list[set[int]] = [set() for _ in range(pop.n_neurons)]
        per_neuron_fanin = np.zeros(pop.n_neurons, dtype=np.int32)
        unique_src_lines: set[tuple[str, int]] = set()
        syn_count_pop = 0
        for pr in incoming:
            syn_count_pop += int(pr.weight.size)
            if pr.weight.size:
                max_abs_w = max(max_abs_w, int(np.abs(pr.weight).max()))
            for pre_i, post_i, w_i in zip(pr.pre.tolist(), pr.post.tolist(), pr.weight.tolist()):
                per_neuron_mags[post_i].add(abs(w_i))
                per_neuron_fanin[post_i] += 1
                unique_src_lines.add((pr.src_pop, pre_i))

        u_counts = [len(s) for s in per_neuron_mags]
        all_unique_mags.extend(u_counts)
        bias_bad = int(
            np.sum((pop.potential_leak < ALTAI_BIAS_MIN) | (pop.potential_leak > ALTAI_BIAS_MAX))
        )
        bias_out_of_range += bias_bad

        n_in_eff = len(unique_src_lines)
        max_fanin = int(per_neuron_fanin.max()) if pop.n_neurons else 0
        # 1) Формула из документации KNP 2.0 (стр. 96) для плотного размещения слоя
        if n_in_eff <= ALTAI_INPUTS_PER_CORE:
            cores_formula = math.ceil(pop.n_neurons / ALTAI_NEURONS_PER_CORE)
        else:
            cores_formula = math.ceil((pop.n_neurons / ALTAI_NEURONS_PER_CORE) * (n_in_eff / ALTAI_INPUTS_PER_CORE + 1.0))

        # 2) Оценка числа ядер с учётом лимитов ядра (512 нейронов, 512 линий, 88 КБ SRAM)
        # Вариант А: сплит по входам (если n_in_eff > 512) + проверка памяти 72 КБ под синапсы
        # (9 операций кодируются 4 битами = 0.5 Б на связь в матрице ядра, параметры нейронов <= 16 КБ)
        n_input_chunks = max(1, math.ceil(n_in_eff / ALTAI_INPUTS_PER_CORE))
        n_neuron_chunks = max(1, math.ceil(pop.n_neurons / ALTAI_NEURONS_PER_CORE))
        # Проверка памяти для сплита: каждая пара (input_chunk, neuron_chunk) содержит до
        # (n_in_eff / n_input_chunks) * (pop.n_neurons / n_neuron_chunks) * 0.5 Б синапсов
        chunk_in = math.ceil(n_in_eff / n_input_chunks)
        chunk_out = math.ceil(pop.n_neurons / n_neuron_chunks)
        bytes_per_chunk_dense = 0.5 * chunk_in * chunk_out
        bytes_per_chunk_sparse = 2.0 * (syn_count_pop / (n_input_chunks * n_neuron_chunks))
        # Используем компактное хранение (min из плотной 4-битной таблицы и 2-байтного разреженного списка,
        # но не выше емкости 72 КБ на ядро)
        chunk_mem = min(bytes_per_chunk_dense, bytes_per_chunk_sparse) if syn_count_pop < 0.25 * chunk_in * chunk_out * n_input_chunks * n_neuron_chunks else bytes_per_chunk_dense
        mem_split_factor = max(1, math.ceil(chunk_mem / ALTAI_CORE_SYNAPSE_MEMORY_BYTES))
        cores_split = n_input_chunks * n_neuron_chunks * mem_split_factor + (n_neuron_chunks if n_input_chunks > 1 else 0)

        # Вариант Б: блочно-разреженная упаковка (эффективна для метрико-локальных слоёв Ветки B)
        neuron_inputs: list[set[tuple[str, int]]] = [set() for _ in range(pop.n_neurons)]
        for pr in incoming:
            for pre_i, post_i in zip(pr.pre.tolist(), pr.post.tolist()):
                neuron_inputs[post_i].add((pr.src_pop, pre_i))

        cores_packed = cores_split
        if max_fanin <= ALTAI_INPUTS_PER_CORE:
            cores_greedy = 0
            cur_n = 0
            cur_in: set[tuple[str, int]] = set()
            cur_syn = 0
            for j in range(pop.n_neurons):
                u_j = neuron_inputs[j]
                syn_j = int(per_neuron_fanin[j])
                merged_in = cur_in | u_j
                mem_dense = 0.5 * len(merged_in) * (cur_n + 1)
                mem_sparse = 2.0 * (cur_syn + syn_j)
                mem_syn = min(mem_dense, mem_sparse) if (cur_syn + syn_j) < 0.25 * max(len(merged_in) * (cur_n + 1), 1) else mem_dense
                mem_ok = (mem_syn <= ALTAI_CORE_SYNAPSE_MEMORY_BYTES) and (32 * (cur_n + 1) <= ALTAI_CORE_NEURON_PARAM_BYTES)
                if cur_n > 0 and (cur_n + 1 > ALTAI_NEURONS_PER_CORE or len(merged_in) > ALTAI_INPUTS_PER_CORE or not mem_ok):
                    cores_greedy += 1
                    cur_n = 1
                    cur_in = set(u_j)
                    cur_syn = syn_j
                else:
                    cur_n += 1
                    cur_in = merged_in
                    cur_syn += syn_j
            if cur_n > 0:
                cores_greedy += 1
            cores_packed = min(cores_split, cores_greedy)

        total_cores_partitioned += cores_packed
        total_cores_knp_formula += cores_formula
        per_pop_stats[pop.name] = {
            "neurons": pop.n_neurons,
            "synapses": syn_count_pop,
            "unique_input_lines": n_in_eff,
            "max_fanin_per_neuron": max_fanin,
            "max_unique_weights_per_neuron": max(u_counts) if u_counts else 0,
            "cores_knp_formula": cores_formula,
            "cores_packed": cores_packed,
            "do_not_save": pop.do_not_save,
        }

    # Проверка памяти на 1 ядро по умолчанию (средняя/пиковая оценка)
    max_unique_all = max(all_unique_mags) if all_unique_mags else 0
    return {
        "neuron_model": "AltAILIF",
        "total_neurons": total_neurons,
        "total_synapses": total_synapses,
        "max_abs_weight": max_abs_w,
        "within_8bit_weights": max_abs_w <= ALTAI_MAX_WEIGHT_MAG,
        "min_unique_weights_per_neuron": min(all_unique_mags) if all_unique_mags else 0,
        "median_unique_weights_per_neuron": float(np.median(all_unique_mags)) if all_unique_mags else 0.0,
        "max_unique_weights_per_neuron": max_unique_all,
        "within_4_unique_weights": max_unique_all <= ALTAI_MAX_UNIQUE_WEIGHTS_PER_NEURON,
        "bias_out_of_range_neurons": bias_out_of_range,
        "ticks_per_forecast": spec.ticks_per_sample,
        "output_latency_ticks": spec.output_delay_ticks,
        "latency_ms_at_2000hz": round(1000.0 * spec.output_delay_ticks / ALTAI_MAX_TICK_HZ, 3),
        "cores_knp_formula": total_cores_knp_formula,
        "cores_packed": total_cores_partitioned,
        "fits_prototype_16_cores": total_cores_partitioned <= ALTAI_MAX_CORES_PROTOTYPE and total_neurons <= 8192,
        "fits_full_256_cores": total_cores_partitioned <= ALTAI_MAX_CORES_FULL and total_neurons <= 131072,
        "estimated_power_mw_upper_bound": total_cores_partitioned * 4,
        "populations": per_pop_stats,
    }


def save_altai_spec(spec: AltAINetworkSpec, path: str | Path) -> None:
    """Сохраняет AltAINetworkSpec в сжатый .npz."""
    import json
    from pathlib import Path

    meta = {
        "n_inputs": int(spec.n_inputs),
        "output_pop": spec.output_pop,
        "output_delay_ticks": int(spec.output_delay_ticks),
        "ticks_per_sample": int(spec.ticks_per_sample),
        "group_size_per_core_hint": spec.group_size_per_core_hint,
        "populations": [
            {
                "name": p.name,
                "n_neurons": int(p.n_neurons),
                "potential_reset_value": int(p.potential_reset_value),
                "negative_activation_threshold": int(p.negative_activation_threshold),
                "is_diff": bool(p.is_diff),
                "is_reset": bool(p.is_reset),
                "leak_rev": bool(p.leak_rev),
                "saturate": bool(p.saturate),
                "do_not_save": bool(p.do_not_save),
            }
            for p in spec.populations
        ],
        "projections": [
            {
                "name": pr.name,
                "src_pop": pr.src_pop,
                "dst_pop": pr.dst_pop,
                "delay": int(pr.delay),
            }
            for pr in spec.projections
        ],
    }
    arrays: dict[str, Any] = {"meta_json": np.array(json.dumps(meta, ensure_ascii=False))}
    for i, p in enumerate(spec.populations):
        arrays[f"pop_{i}_thr"] = p.activation_threshold.astype(np.int32)
        arrays[f"pop_{i}_leak"] = p.potential_leak.astype(np.int32)
    for i, pr in enumerate(spec.projections):
        arrays[f"proj_{i}_pre"] = pr.pre.astype(np.int32)
        arrays[f"proj_{i}_post"] = pr.post.astype(np.int32)
        arrays[f"proj_{i}_weight"] = pr.weight.astype(np.int32)
    np.savez_compressed(Path(path), **arrays)


def load_altai_spec(path: str | Path) -> AltAINetworkSpec:
    """Загружает AltAINetworkSpec из .npz."""
    import json
    from pathlib import Path

    with np.load(Path(path), allow_pickle=False) as f:
        meta = json.loads(str(f["meta_json"]))
        populations = []
        for i, pm in enumerate(meta["populations"]):
            populations.append(
                AltAIPopulationSpec(
                    name=pm["name"],
                    n_neurons=pm["n_neurons"],
                    activation_threshold=f[f"pop_{i}_thr"],
                    potential_leak=f[f"pop_{i}_leak"],
                    potential_reset_value=pm["potential_reset_value"],
                    negative_activation_threshold=pm["negative_activation_threshold"],
                    is_diff=pm["is_diff"],
                    is_reset=pm["is_reset"],
                    leak_rev=pm["leak_rev"],
                    saturate=pm["saturate"],
                    do_not_save=pm["do_not_save"],
                )
            )
        projections = []
        for i, prm in enumerate(meta["projections"]):
            projections.append(
                AltAIProjectionSpec(
                    name=prm["name"],
                    src_pop=prm["src_pop"],
                    dst_pop=prm["dst_pop"],
                    pre=f[f"proj_{i}_pre"],
                    post=f[f"proj_{i}_post"],
                    weight=f[f"proj_{i}_weight"],
                    delay=prm["delay"],
                )
            )
    return AltAINetworkSpec(
        n_inputs=meta["n_inputs"],
        populations=populations,
        projections=projections,
        output_pop=meta["output_pop"],
        output_delay_ticks=meta["output_delay_ticks"],
        ticks_per_sample=meta["ticks_per_sample"],
        group_size_per_core_hint=meta.get("group_size_per_core_hint", {}),
    )

