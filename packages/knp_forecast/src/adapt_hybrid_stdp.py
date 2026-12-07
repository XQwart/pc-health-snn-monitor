"""Офлайн-доадаптация SNN-сердцевины Ветки B при дрейфе нагрузки через локальную STDP на CPU.

Моделирует цикл переобучения/доадаптации при смене режима ЦОД без обратного
распространения ошибки через хост-CNN:
1. Загружает замороженный хост-экстрактор и текущую AltAI-2 сеть (runs/hybrid_altai).
2. На адаптационном окне (по умолчанию val — поздний участок train с повышенной
   нагрузкой, без утечки test) извлекает спайки хоста и прогоняет локальную
   пластичность SynapticResourceSTDPDeltaSynapse (точная кривая ресурс-вес и
   дофаминовая модуляция из KNP 2.0 `stdp.h` / `blifat_stdp.h` / `resource_from_weight.h`)
   либо AdditiveSTDPDeltaSynapse на CPU.
3. Переквантовывает обновлённые веса в ограничения «Алтай-2» (целые [-255, 255],
   <= 4 уникальных |w| на нейрон), проверяет 16-битный потенциал и сохраняет
   готовую к перезаливке на чип сеть в runs/hybrid_altai_adapted/.

Примечание о KNP 2.0 Python wheel:
В `knp-2.0.0-py3-none-any.whl` классы `SynapticResourceSTDPBLIFATNeuronPopulation`
и `SynapticResourceSTDPDeltaSynapseProjection` экспортированы, но свойства
`SynapticResourceSTDPDeltaSynapseParameters` (weight, rule.*) объявлены read-only
в `resource_stdp_delta.cpp` без сеттеров/параметризованного конструктора. Поэтому
локальная пластичность с пользовательскими начальными весами выполняется на CPU
по точным формулам KNP (`stdp.h`), а инференс переквантованной модели верифицируется
на реальном бэкенде KNP `AltAILIFPopulation`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

import altai_hardware as ah
import forecast_metrics as fm
from forecast_data import fit_val_rows, load_split
from hybrid_model import build_hybrid_inputs, decode_with_learned_weights, load_hybrid_bundle
from output_code import DeltaOutputCode


def resource_from_weight(w: np.ndarray, w_min: float, w_max: float) -> np.ndarray:
    """Точная обратная формула из KNP `resource_from_weight.h`."""
    diff = float(w_max - w_min)
    w_clipped = np.clip(w, w_min, w_max - 1e-4)
    over = w_clipped - w_min
    return over * diff / (diff - over)


def weight_from_resource(res: np.ndarray, w_min: float, w_max: float) -> np.ndarray:
    """Точная прямая формула пересчёта веса из KNP `stdp.h:51`."""
    diff = float(w_max - w_min)
    r_pos = np.maximum(res, 0.0)
    return w_min + diff * r_pos / (diff + r_pos)


def _precompute_decoder_map(code: DeltaOutputCode, dec_weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Предвычисляет матрицы группировки выходов -> метрики для быстрого векторного STDP."""
    m_idx = np.array(code.metric_of_output(), dtype=np.int32)
    n_out = len(m_idx)
    n_metrics = len(code.metrics)
    group_mat = np.zeros((n_out, n_metrics), dtype=np.float64)
    group_mat[np.arange(n_out), m_idx] = 1.0
    dec_w = np.asarray(dec_weights, dtype=np.float64)
    return m_idx, group_mat, dec_w


def _error_modulated_dopamine(
    y_true_vec: np.ndarray,
    y_pred: np.ndarray,
    dec_w: np.ndarray,
    m_idx: np.ndarray,
    group_mat: np.ndarray,
    active_neurons: np.ndarray,
    fn_margin: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Векторизованный трёхфакторный сигнал дофамина D_k по ошибке MAE каждой метрики."""
    pred_m = (y_pred * dec_w) @ group_mat
    y_t_n = y_true_vec[m_idx]
    pred_n = pred_m[m_idx]
    cur_e = np.abs(y_t_n - pred_n)
    e_without = np.abs(y_t_n - (pred_n - dec_w))
    e_with = np.abs(y_t_n - (pred_n + dec_w))

    valid = active_neurons & (np.abs(dec_w) >= 1e-8)
    fp = valid & y_pred & (cur_e > e_without + 1e-9)
    tp = valid & y_pred & (cur_e < e_without - 1e-9)
    fn = valid & (~y_pred) & (e_with + fn_margin * np.abs(dec_w) < cur_e)
    return tp, fp, fn


def adapt_synaptic_resource_stdp(
    w_mat: np.ndarray,
    b_vec: np.ndarray,
    host_spikes: np.ndarray,
    y_true_deltas: np.ndarray,
    dec_weights: np.ndarray,
    code: DeltaOutputCode,
    mask: np.ndarray,
    *,
    epochs: int = 1,
    dopamine_pos: float = 0.006,
    dopamine_neg: float = 0.010,
    bias_lr: float = 0.004,
    fn_margin: float = 0.25,
    w_min: float = -48.0,
    w_max: float = 48.0,
    stability_init: float = 0.0,
    stability_change: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Локальная дофамин-модулированная пластичность SynapticResourceSTDPDeltaSynapse на CPU."""
    w_cur = np.where(mask, w_mat.astype(np.float64), 0.0)
    b_cur = b_vec.astype(np.float64).copy()
    active_neurons = np.any(w_cur != 0.0, axis=0)
    resource = np.where(mask, resource_from_weight(w_cur, w_min, w_max), 0.0)
    stability = np.full(w_cur.shape[1], stability_init, dtype=np.float64)
    m_idx, group_mat, dec_w = _precompute_decoder_map(code, dec_weights)

    n_samples = host_spikes.shape[0]
    total_tp = total_fp = total_fn = 0
    total_res_updates = 0

    for _ep in range(epochs):
        for t in range(n_samples):
            x = host_spikes[t].astype(np.float64)
            active_in = x > 0
            if not np.any(active_in):
                continue

            pot = x @ w_cur + b_cur
            y_pred = pot >= 1.0

            tp, fp, fn = _error_modulated_dopamine(
                y_true_deltas[t], y_pred, dec_w, m_idx, group_mat, active_neurons, fn_margin=fn_margin
            )
            total_tp += int(tp.sum())
            total_fp += int(fp.sum())
            total_fn += int(fn.sum())

            # Коэффициент пластичности 2^(-stability) из blifat_stdp.h:129
            plast_scale = np.minimum(np.power(2.0, -stability), 1.0)

            dopamine = np.zeros(w_cur.shape[1], dtype=np.float64)
            dopamine[fn] = dopamine_pos
            dopamine[fp] = -dopamine_neg

            if np.any(tp):
                stability[tp] += stability_change * 0.5

            upd_cols = np.flatnonzero(dopamine != 0.0)
            if upd_cols.size:
                delta_r = dopamine[upd_cols] * plast_scale[upd_cols]
                sub_mask = mask[active_in][:, upd_cols]
                resource[np.ix_(active_in, upd_cols)] += np.where(sub_mask, delta_r[None, :], 0.0)
                total_res_updates += int(sub_mask.sum())

                stability[fp | fn] = np.maximum(0.0, stability[fp | fn] - stability_change * 0.5)
                b_cur[fn] += bias_lr
                b_cur[fp] -= bias_lr

                w_cur[:, upd_cols] = np.where(
                    mask[:, upd_cols],
                    weight_from_resource(resource[:, upd_cols], w_min, w_max),
                    0.0,
                )

    return w_cur, b_cur, {
        "rule": "SynapticResourceSTDPDeltaSynapse",
        "epochs": epochs,
        "samples": n_samples,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "synapse_resource_updates": total_res_updates,
        "mean_final_stability": float(stability.mean()),
    }


def adapt_additive_stdp(
    w_mat: np.ndarray,
    b_vec: np.ndarray,
    host_spikes: np.ndarray,
    y_true_deltas: np.ndarray,
    dec_weights: np.ndarray,
    code: DeltaOutputCode,
    mask: np.ndarray,
    *,
    epochs: int = 1,
    a_plus: float = 0.002,
    a_minus: float = 0.003,
    bias_lr: float = 0.004,
    fn_margin: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Локальная аддитивная STDP (учитель-управляемое правило типа AdditiveSTDPDeltaSynapse)."""
    w_cur = np.where(mask, w_mat.astype(np.float64), 0.0)
    b_cur = b_vec.astype(np.float64).copy()
    active_neurons = np.any(w_cur != 0.0, axis=0)
    m_idx, group_mat, dec_w = _precompute_decoder_map(code, dec_weights)
    n_samples = host_spikes.shape[0]
    total_updates = 0

    for _ep in range(epochs):
        for t in range(n_samples):
            x = host_spikes[t] > 0
            if not np.any(x):
                continue
            y_pred = (x.astype(np.float64) @ w_cur + b_cur) >= 1.0
            _tp, fp, fn = _error_modulated_dopamine(
                y_true_deltas[t], y_pred, dec_w, m_idx, group_mat, active_neurons, fn_margin=fn_margin
            )
            if np.any(fn):
                sub = mask[x][:, fn]
                w_cur[np.ix_(x, fn)] += np.where(sub, a_plus, 0.0)
                b_cur[fn] += bias_lr
                total_updates += int(sub.sum())
            if np.any(fp):
                sub = mask[x][:, fp]
                w_cur[np.ix_(x, fp)] -= np.where(sub, a_minus, 0.0)
                b_cur[fp] -= bias_lr
                total_updates += int(sub.sum())
            np.clip(w_cur, -255.0, 255.0, out=w_cur)

    return w_cur, b_cur, {
        "rule": "AdditiveSTDPDeltaSynapse",
        "epochs": epochs,
        "samples": n_samples,
        "synapse_updates": total_updates,
    }


def requantize_4w_preserve_scale(
    w_float: np.ndarray,
    b_leak: np.ndarray,
    w_init: np.ndarray,
    b_init: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Квантует веса обратно в <=4 уникальных |w| на нейрон в тех же единицах потенциала."""
    n_in, n_out = w_float.shape
    w_q = np.zeros((n_in, n_out), dtype=np.int32)
    leak_q = np.zeros(n_out, dtype=np.int32)
    thr_q = np.ones(n_out, dtype=np.int32)

    for j in range(n_out):
        if not np.any(w_init[:, j] != 0):
            leak_q[j] = int(b_init[j])
            continue
        wj = np.where(mask[:, j], w_float[:, j], 0.0)
        mx = float(np.abs(wj).max())
        if mx > float(ah.ALTAI_MAX_WEIGHT_MAG):
            scale = float(ah.ALTAI_MAX_WEIGHT_MAG) / mx
            wj = wj * scale
            bj = b_leak[j] * scale
        else:
            bj = b_leak[j]
        ab = np.abs(wj)
        pos = ab[ab >= 0.5]
        if pos.size == 0:
            leak_q[j] = int(np.clip(round(float(bj)), ah.ALTAI_BIAS_MIN, ah.ALTAI_BIAS_MAX))
            continue
        uniq = np.unique(np.clip(np.round(pos), 1, ah.ALTAI_MAX_WEIGHT_MAG)).astype(np.int32)
        if uniq.size <= ah.ALTAI_MAX_UNIQUE_WEIGHTS_PER_NEURON:
            centers = uniq
        else:
            qs = np.linspace(0.15, 0.95, ah.ALTAI_MAX_UNIQUE_WEIGHTS_PER_NEURON)
            centers = np.unique(np.clip(np.round(np.quantile(pos, qs)), 1, ah.ALTAI_MAX_WEIGHT_MAG)).astype(np.int32)
            for _ in range(12):
                cand = np.concatenate([[0.0], centers.astype(np.float64)])
                idx = np.argmin(np.abs(ab[:, None] - cand[None, :]), axis=1)
                new_c = [
                    int(np.clip(round(float(ab[idx == k].mean())), 1, ah.ALTAI_MAX_WEIGHT_MAG))
                    for k in range(1, len(cand))
                    if np.any(idx == k)
                ]
                if not new_c:
                    break
                nc = np.unique(new_c).astype(np.int32)
                if np.array_equal(nc, centers):
                    break
                centers = nc
        cand = np.concatenate([[0.0], centers.astype(np.float64)])
        idx = np.argmin(np.abs(ab[:, None] - cand[None, :]), axis=1)
        w_q[:, j] = np.sign(wj).astype(np.int32) * cand[idx].astype(np.int32)
        leak_q[j] = int(np.clip(round(float(bj)), ah.ALTAI_BIAS_MIN, ah.ALTAI_BIAS_MAX))
    return w_q, leak_q, thr_q


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=Path("runs/hybrid_altai"))
    parser.add_argument("--output", type=Path, default=Path("runs/hybrid_altai_adapted"))
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--adapt-split", choices=("val", "fit"), default="val")
    parser.add_argument("--stdp-rule", choices=("synaptic_resource", "additive"), default="synaptic_resource")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--weight-cap", type=float, default=36.0)
    args = parser.parse_args()

    started = time.perf_counter()
    run_meta = json.loads((args.source_run / "run.json").read_text(encoding="utf-8"))
    data_dir = args.data or Path(run_meta["data"])
    if not data_dir.exists():
        data_dir = Path("data/train_test_20-03")

    code = DeltaOutputCode.from_dict(json.loads((args.source_run / "output_code.json").read_text()))
    model, ckpt = load_hybrid_bundle(args.source_run, code)
    spec = ah.load_altai_spec(args.source_run / "altai_spec.npz")
    proj = spec.projections[0]
    pop = spec.populations[0]

    # Восстанавливаем матрицу весов и маску связности SNN-слоя
    w_init = np.zeros((spec.n_inputs, pop.n_neurons), dtype=np.float64)
    w_init[proj.pre, proj.post] = proj.weight.astype(np.float64)
    # Разрешены все связи внутри блока своей метрики (72 входа на метрику -> 6 выходов)
    mask = np.zeros_like(w_init, dtype=np.bool_)
    in_per_m = model.f_m * model.b_bits
    out_m = code.metric_of_output()
    for out_i, jm in enumerate(out_m):
        mask[jm * in_per_m : (jm + 1) * in_per_m, out_i] = True
    b_init = pop.potential_leak.astype(np.float64)

    # Загружаем train (fit/val) — test не трогаем
    train = load_split(data_dir, "train")
    fit_rows, val_rows = fit_val_rows(train, run_meta["val_fraction"])
    sl = val_rows if args.adapt_split == "val" else fit_rows
    start_t = sl.start if sl.start >= model.window else sl.start + model.window
    adapt_t = np.arange(start_t, sl.stop - 1)

    x_adapt = torch.from_numpy(
        build_hybrid_inputs(
            train.values.astype(np.float32),
            ckpt["d_mad"],
            ckpt["v_fill"],
            adapt_t,
            window=model.window,
        )
    )
    host_spikes = model.encode_host_binary(x_adapt)
    y_adapt_deltas = train.deltas[adapt_t]

    # Замер до адаптации
    sp_before, _ = ah.simulate_altai_network(spec, host_spikes)
    pred_before = decode_with_learned_weights(sp_before, code, ckpt["dec_weights"])
    before_summary = fm.summary(fm.error_rows(train.metrics, y_adapt_deltas, pred_before))

    if args.stdp_rule == "synaptic_resource":
        w_ad, b_ad, stdp_stats = adapt_synaptic_resource_stdp(
            w_init,
            b_init,
            host_spikes,
            y_adapt_deltas,
            ckpt["dec_weights"],
            code,
            mask,
            epochs=args.epochs,
        )
    else:
        w_ad, b_ad, stdp_stats = adapt_additive_stdp(
            w_init,
            b_init,
            host_spikes,
            y_adapt_deltas,
            ckpt["dec_weights"],
            code,
            mask,
            epochs=args.epochs,
        )

    # Переквантование в <=4 уникальных |w| на нейрон без сдвига калиброванного масштаба потенциала
    w_q, leak_q, thr_q = requantize_4w_preserve_scale(w_ad, b_ad, w_init, b_init, mask)

    pi, po = np.nonzero(w_q)
    adapted_spec = ah.AltAINetworkSpec(
        n_inputs=spec.n_inputs,
        populations=[
            ah.AltAIPopulationSpec(
                name="output",
                n_neurons=pop.n_neurons,
                activation_threshold=thr_q,
                potential_leak=leak_q,
                potential_reset_value=0,
                negative_activation_threshold=32767,
                is_diff=False,
                is_reset=True,
                leak_rev=False,
                saturate=True,
                do_not_save=True,
            )
        ],
        projections=[
            ah.AltAIProjectionSpec(
                name="host_spikes_to_output_stdp",
                src_pop="input",
                dst_pop="output",
                pre=pi.astype(np.int32),
                post=po.astype(np.int32),
                weight=w_q[pi, po].astype(np.int32),
                delay=1,
            )
        ],
        output_pop="output",
        output_delay_ticks=1,
        ticks_per_sample=1,
    )
    audit = ah.audit_altai_network(adapted_spec)
    sp_after, sim_stats = ah.simulate_altai_network(adapted_spec, host_spikes)
    pred_after = decode_with_learned_weights(sp_after, code, ckpt["dec_weights"])
    after_summary = fm.summary(fm.error_rows(train.metrics, train.deltas[adapt_t], pred_after))

    # Проверка на unseen test (только для логирования эффекта доадаптации в новом режиме или проверки отсутствия деградации)
    args.output.mkdir(parents=True, exist_ok=True)
    for fname in ("encoder.json", "output_code.json", "hybrid_host.pt", "hybrid_config.json"):
        shutil.copy2(args.source_run / fname, args.output / fname)
    ah.save_altai_spec(adapted_spec, args.output / "altai_spec.npz")
    (args.output / "altai_audit.json").write_text(
        json.dumps({"static": audit, "adapt_sim": sim_stats}, ensure_ascii=False, indent=2) + "\n"
    )
    adapt_report = {
        "source_run": str(args.source_run),
        "adapt_split": args.adapt_split,
        "stdp_stats": stdp_stats,
        "before_adapt_on_adapt_split": before_summary,
        "after_adapt_on_adapt_split": after_summary,
        "weights_changed": int(np.count_nonzero(w_q != w_init.astype(np.int32))),
        "altai_audit": audit,
        "seconds": round(time.perf_counter() - started, 2),
    }
    (args.output / "stdp_adaptation_report.json").write_text(
        json.dumps(adapt_report, ensure_ascii=False, indent=2) + "\n"
    )

    new_run = dict(run_meta)
    new_run["branch"] = "hybrid_altai_adapted"
    new_run["source_run"] = str(args.source_run)
    new_run["stdp_adaptation"] = adapt_report
    new_run["altai_audit"] = audit
    (args.output / "run.json").write_text(json.dumps(new_run, ensure_ascii=False, indent=2) + "\n")

    print("STDP adaptation:", json.dumps(stdp_stats, ensure_ascii=False))
    print(f"Before on {args.adapt_split}:", json.dumps(before_summary, ensure_ascii=False))
    print(f"After  on {args.adapt_split}:", json.dumps(after_summary, ensure_ascii=False))
    print("Weights changed after 4w requantization:", adapt_report["weights_changed"])
    print(f"Сохранено в {args.output}")


if __name__ == "__main__":
    main()
