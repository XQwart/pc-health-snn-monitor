"""Обучение Ветки A («Чистый Алтай» / Pure AltAI-2) на базе нейронов AltAILIF.

Роль хоста: только детерминированное кодирование минуты через TelemetryEncoder
и декодирование спайков через DeltaOutputCode (никаких нейросетей на CPU).
Роль чипа «Алтай-2»:
  1. Популяция временной памяти `leaky` (336 нейронов AltAILIF, do_not_save=False,
     leak_rev=True) — на-чипе интегрирует недавние дельта-спайки по двум шкалам времени.
  2. Выходная популяция `output` (384 нейрона AltAILIF, do_not_save=True) — получает
     спайки энкодера (delay=2) и скрытого слоя `leaky` (delay=1) со структурированной
     связностью `own+deltas+own_leaky` и квантованием весов до 4 уникальных |w|
     в [-255, 255] на нейрон.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import altai_hardware as ah
import forecast_metrics as fm
from forecast_data import encode_split, fit_val_rows, load_split, make_pairs, rows_as_segment
from output_code import DeltaOutputCode
from telemetry_encoder import TelemetryEncoder
from legacy.train_forecaster import connectivity_mask


def build_leaky_spec(
    encoder: TelemetryEncoder,
    thresholds: tuple[int, ...] = (18, 36),
    leaks: tuple[int, ...] = (-4, -2),
    w_delta: int = 12,
) -> tuple[ah.AltAINetworkSpec, np.ndarray]:
    """Создаёт популяцию AltAILIF временной памяти (2 шкалы x 2 знака x M метрик)."""
    m_count = len(encoder.codes)
    in_metric: list[int] = []
    in_is_up: list[int] = []
    for j, c in enumerate(encoder.codes):
        n_lvl = len(c.centers)
        n_dlt = len(c.delta_thresholds)
        in_metric += [j] * c.size
        in_is_up += [0] * n_lvl + [1] * n_dlt + [-1] * n_dlt
    in_metric_arr = np.array(in_metric, dtype=np.int32)
    in_up_arr = np.array(in_is_up, dtype=np.int32)

    n_leaky = m_count * 2 * len(thresholds)
    pre_l: list[int] = []
    post_l: list[int] = []
    w_l: list[int] = []
    thr_arr = np.zeros(n_leaky, dtype=np.int32)
    leak_arr = np.zeros(n_leaky, dtype=np.int32)
    leaky_metric = np.zeros(n_leaky, dtype=np.int32)

    for k_i, (thr, lk) in enumerate(zip(thresholds, leaks)):
        for s_i, sign_val in enumerate((1, -1)):
            for m in range(m_count):
                n_idx = (2 * k_i + s_i) * m_count + m
                thr_arr[n_idx] = thr
                leak_arr[n_idx] = lk
                leaky_metric[n_idx] = m
                for inp_i in np.flatnonzero((in_metric_arr == m) & (in_up_arr == sign_val)):
                    pre_l.append(int(inp_i))
                    post_l.append(n_idx)
                    w_l.append(int(w_delta))

    pop = ah.AltAIPopulationSpec(
        name="leaky",
        n_neurons=n_leaky,
        activation_threshold=thr_arr,
        potential_leak=leak_arr,
        potential_reset_value=0,
        negative_activation_threshold=32767,
        is_diff=False,
        is_reset=True,
        leak_rev=True,
        saturate=True,
        do_not_save=False,
    )
    proj = ah.AltAIProjectionSpec(
        name="input_to_leaky",
        src_pop="input",
        dst_pop="leaky",
        pre=np.array(pre_l, dtype=np.int32),
        post=np.array(post_l, dtype=np.int32),
        weight=np.array(w_l, dtype=np.int32),
        delay=1,
    )
    spec = ah.AltAINetworkSpec(
        n_inputs=encoder.n_inputs,
        populations=[pop],
        projections=[proj],
        output_pop="leaky",
        output_delay_ticks=1,
        ticks_per_sample=1,
    )
    return spec, leaky_metric


def assemble_pure_altai_spec(
    encoder: TelemetryEncoder,
    leaky_spec: ah.AltAINetworkSpec,
    W_in_q: np.ndarray,
    W_lk_q: np.ndarray,
    leak_out: np.ndarray,
    thr_out: np.ndarray,
) -> ah.AltAINetworkSpec:
    """Собирает полную 2-слойную сеть AltAILIF: Input -> Leaky -> Output + skip(Input -> Output)."""
    leaky_pop = leaky_spec.populations[0]
    in_to_leaky = leaky_spec.projections[0]

    out_pop = ah.AltAIPopulationSpec(
        name="output",
        n_neurons=W_in_q.shape[1],
        activation_threshold=thr_out,
        potential_leak=leak_out,
        potential_reset_value=0,
        negative_activation_threshold=32767,
        is_diff=False,
        is_reset=True,
        leak_rev=False,
        saturate=True,
        do_not_save=True,
    )
    pi, oi = np.nonzero(W_in_q)
    pl, ol = np.nonzero(W_lk_q)

    # Потоковая конвейеризация 1 тик/минута:
    # Input(t) -> Leaky(t+1) [delay=1] -> Output(t+2) [delay=1]
    # Input(t) -> Output(t+2) [delay=2]
    proj_in_out = ah.AltAIProjectionSpec(
        name="input_to_output",
        src_pop="input",
        dst_pop="output",
        pre=pi.astype(np.int32),
        post=oi.astype(np.int32),
        weight=W_in_q[pi, oi].astype(np.int32),
        delay=2,
    )
    proj_lk_out = ah.AltAIProjectionSpec(
        name="leaky_to_output",
        src_pop="leaky",
        dst_pop="output",
        pre=pl.astype(np.int32),
        post=ol.astype(np.int32),
        weight=W_lk_q[pl, ol].astype(np.int32),
        delay=1,
    )
    return ah.AltAINetworkSpec(
        n_inputs=encoder.n_inputs,
        populations=[leaky_pop, out_pop],
        projections=[in_to_leaky, proj_in_out, proj_lk_out],
        output_pop="output",
        output_delay_ticks=2,
        ticks_per_sample=1,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/train_test_20-03"))
    parser.add_argument("--output", type=Path, default=Path("runs/pure_altai"))
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--n-level-neurons", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--weight-cap", type=float, default=36.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    train = load_split(args.data, "train")
    fit_rows, val_rows = fit_val_rows(train, args.val_fraction)
    encoder = TelemetryEncoder.fit(
        [rows_as_segment(train, fit_rows)], train.metrics, n_level_neurons=args.n_level_neurons
    )
    spikes = encode_split(encoder, train)
    fit = make_pairs(train, spikes, fit_rows)
    val = make_pairs(train, spikes, val_rows)
    code = DeltaOutputCode.from_encoder(encoder).fit_values(fit.deltas)

    leaky_spec, leaky_metric = build_leaky_spec(encoder)
    leaky_all, leaky_stats = ah.simulate_altai_network(leaky_spec, spikes)
    leaky_fit = leaky_all[fit_rows.start : fit_rows.stop - 1]
    leaky_val = leaky_all[val_rows.start : val_rows.stop - 1]

    mask_base = connectivity_mask(encoder, code, "own+deltas")[:-1, :]
    own_leaky = leaky_metric[:, None] == code.metric_of_output()[None, :]
    mask_ext = np.vstack([mask_base, own_leaky])
    mask_t = torch.from_numpy(mask_ext.astype(np.float32))

    x_fit = torch.from_numpy(np.hstack([fit.spikes, leaky_fit]).astype(np.float32))
    y_fit = torch.from_numpy(code.targets(fit.deltas).astype(np.float32))
    x_val_np = np.hstack([val.spikes, leaky_val]).astype(np.int32)

    lin = nn.Linear(x_fit.shape[1], code.n_outputs)
    nn.init.zeros_(lin.weight)
    nn.init.constant_(lin.bias, -2.0)
    opt = torch.optim.AdamW(lin.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_fit, y_fit), batch_size=args.batch_size, shuffle=True
    )

    best_score = float("inf")
    best_epoch = 0
    best_bundle: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    history: list[dict] = []

    avg_w = np.zeros((x_fit.shape[1], code.n_outputs), dtype=np.float64)
    avg_b = np.zeros(code.n_outputs, dtype=np.float64)

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        lin.train()
        total_loss = 0.0
        n_batches = 0
        for xb, yb in dl:
            opt.zero_grad()
            lg = F.linear(xb, lin.weight * mask_t.T, lin.bias)
            loss = F.binary_cross_entropy_with_logits(lg, yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            n_batches += 1

        with torch.no_grad():
            w_eff = (lin.weight * mask_t.T).T.numpy()
            b_eff = lin.bias.numpy()
            avg_w += w_eff
            avg_b += b_eff

            # Оценка текущего шага после 4-уровневого квантования AltAI-2
            Wq, lq, tq, _ = ah.quantize_neuron_weights_4w(
                w_eff, b_eff, weight_cap=args.weight_cap, mask=mask_ext
            )
            sp_q = (x_val_np @ Wq + lq) >= tq
            r_raw = fm.mean_mae_ratio(val.deltas, code.decode(sp_q))

            # Оценка усреднённых по эпохам весов (SWA)
            Wq_a, lq_a, tq_a, _ = ah.quantize_neuron_weights_4w(
                avg_w / ep, avg_b / ep, weight_cap=args.weight_cap, mask=mask_ext
            )
            sp_qa = (x_val_np @ Wq_a + lq_a) >= tq_a
            r_avg = fm.mean_mae_ratio(val.deltas, code.decode(sp_qa))

        chosen_r, chosen_tag, chosen_tuple = (
            (r_raw, "raw", (Wq, lq, tq)) if r_raw <= r_avg else (r_avg, "avg", (Wq_a, lq_a, tq_a))
        )
        improved = chosen_r < best_score
        if improved:
            best_score = chosen_r
            best_epoch = ep
            best_bundle = chosen_tuple

        secs = round(time.perf_counter() - t0, 3)
        history.append(
            {
                "epoch": ep,
                "train_bce": round(total_loss / max(n_batches, 1), 6),
                "val_mae_ratio_raw": r_raw,
                "val_mae_ratio_avg": r_avg,
                "val_score": chosen_r,
                "variant": chosen_tag,
                "seconds": secs,
            }
        )
        print(
            f"epoch {ep:2d}: bce={total_loss/n_batches:.4f} "
            f"val_4w_raw={r_raw:.4f} val_4w_avg={r_avg:.4f} "
            f"{'*' if improved else ''} ({secs:.2f}s)"
        )

    assert best_bundle is not None
    W_best, leak_best, thr_best = best_bundle
    W_in_q = W_best[: encoder.n_inputs]
    W_lk_q = W_best[encoder.n_inputs :]

    spec = assemble_pure_altai_spec(encoder, leaky_spec, W_in_q, W_lk_q, leak_best, thr_best)
    audit = ah.audit_altai_network(spec)

    # Полная сверка 16-битного потенциала на всём train
    all_out_train, train_sim_stats = ah.simulate_altai_network(spec, spikes)
    val_pred_sp = all_out_train[val_rows.start : val_rows.stop - 1]
    val_pred = code.decode(val_pred_sp)
    rows = fm.error_rows(train.metrics, val.deltas, val_pred)
    spikes_rows = fm.spike_rows(code.labels(), code.targets(val.deltas), val_pred_sp)

    (args.output / "encoder.json").write_text(json.dumps(encoder.to_dict(), indent=1) + "\n")
    (args.output / "output_code.json").write_text(json.dumps(code.to_dict(), indent=1) + "\n")
    ah.save_altai_spec(spec, args.output / "altai_spec.npz")
    (args.output / "altai_audit.json").write_text(
        json.dumps({"static": audit, "train_sim": train_sim_stats}, ensure_ascii=False, indent=2) + "\n"
    )
    fm.write_csv(args.output / "history.csv", history)
    fm.write_csv(args.output / "val_metrics_numpy.csv", rows)
    fm.write_csv(args.output / "val_spikes_numpy.csv", spikes_rows)

    run = {
        "branch": "pure_altai",
        "data": str(args.data.resolve()),
        "metrics": list(train.metrics),
        "rows": {"fit": [fit_rows.start, fit_rows.stop], "val": [val_rows.start, val_rows.stop]},
        "pairs": {"fit": len(fit), "val": len(val)},
        "val_fraction": args.val_fraction,
        "n_level_neurons": args.n_level_neurons,
        "n_inputs": encoder.n_inputs,
        "n_leaky_hidden": leaky_spec.populations[0].n_neurons,
        "n_outputs": code.n_outputs,
        "connectivity": "own+deltas+own_leaky",
        "best_epoch": best_epoch,
        "altai_audit": audit,
        "train_sim_stats": train_sim_stats,
        "val_numpy": fm.summary(rows),
        "seconds": round(time.perf_counter() - started, 1),
    }
    (args.output / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n")
    print("AltAI-2 Audit:", json.dumps(audit, ensure_ascii=False))
    print("Val summary:", json.dumps(run["val_numpy"], ensure_ascii=False))
    print(f"Сохранено в {args.output}")


if __name__ == "__main__":
    main()
