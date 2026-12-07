"""Обучение Ветки B («Гибрид»: Host 1D-CNN + AltAI-2 AltAILIF SNN + обучаемый декодер).

Пайплайн:
1. На fit-части train вычисляются робастные масштабы d_mad и v_fill, энкодер и DeltaOutputCode.
2. Компактная каузальная 1D-CNN (с аугментацией пропусков датчиков) обучается вместе
   с квантованной SNN-головой (2 этапа: без квантования -> STE 4w + 3-битный термометр).
3. Лучший чекпойнт выбирается по val после точного 4-уровневого квантования под AltAILIF.
4. Обучаемый покомпонентный декодер спайков (ANN2SNN) подбирается строго на fit под L1/MAE.
5. Артефакты сохраняются в runs/hybrid_altai/ (включая altai_spec.npz и аудит чипа).
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

import altai_hardware as ah
import forecast_metrics as fm
from forecast_data import fit_val_rows, load_split, rows_as_segment
from hybrid_model import (
    HybridAltAINet,
    build_hybrid_altai_spec,
    build_hybrid_inputs,
    decode_with_learned_weights,
    save_hybrid_bundle,
)
from output_code import DeltaOutputCode
from telemetry_encoder import TelemetryEncoder


def fit_learnable_decoder(
    fit_spikes: np.ndarray,
    fit_deltas: np.ndarray,
    code: DeltaOutputCode,
    l2_reg: float = 1e-4,
) -> np.ndarray:
    """Подбирает покомпонентные L1-веса декодера на fit (0.0 при тишине)."""
    dec_weights = np.zeros(code.n_outputs, dtype=np.float64)
    assert code.values is not None
    for j, ts in enumerate(code.thresholds):
        off = code._offsets[j]
        k_n = len(ts)
        s_j = fit_spikes[:, off : off + 2 * k_n].astype(np.float64)
        y_j = fit_deltas[:, j].astype(np.float64)
        vals = code.values[j]
        w0 = np.zeros(2 * k_n, dtype=np.float64)
        for k in range(k_n):
            w0[k] = vals[k_n + k + 1] - (vals[k_n + k] if k > 0 else 0.0)
            w0[k_n + k] = vals[k_n - k - 1] - (vals[k_n - k] if k > 0 else 0.0)
        res = minimize(
            lambda w: float(np.abs(s_j @ w - y_j).mean() + l2_reg * np.sum((w - w0) ** 2)),
            w0,
            method="BFGS",
        )
        dec_weights[off : off + 2 * k_n] = res.x
    return dec_weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/train_test_20-03"))
    parser.add_argument("--output", type=Path, default=Path("runs/hybrid_altai"))
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--n-level-neurons", type=int, default=16)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--f-m", type=int, default=24)
    parser.add_argument("--b-bits", type=int, default=3)
    parser.add_argument("--alpha1", type=float, default=1.2)
    parser.add_argument("--stage1-epochs", type=int, default=10)
    parser.add_argument("--stage2-epochs", type=int, default=8)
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
    code = DeltaOutputCode.from_encoder(encoder).fit_values(
        train.deltas[fit_rows.start : fit_rows.stop - 1]
    )

    v_all = train.values.astype(np.float32)
    d_all = train.deltas.astype(np.float32)
    d_fit_raw = d_all[fit_rows.start : fit_rows.stop - 1]
    d_mad = np.maximum(np.quantile(np.abs(d_fit_raw), 0.90, axis=0), 1e-3).astype(np.float32)
    v_fill = np.median(v_all[fit_rows], axis=0).astype(np.float32)

    fit_t = np.arange(fit_rows.start + args.window, fit_rows.stop - 1)
    val_t = np.arange(val_rows.start, val_rows.stop - 1)

    x_fit_np = build_hybrid_inputs(v_all, d_mad, v_fill, fit_t, window=args.window)
    x_val_np = build_hybrid_inputs(v_all, d_mad, v_fill, val_t, window=args.window)
    y_fit_t = torch.from_numpy(code.targets(d_all[fit_t]).astype(np.float32))
    x_fit_t = torch.from_numpy(x_fit_np)
    x_val_t = torch.from_numpy(x_val_np)
    y_val_d = train.deltas[val_t]
    y_fit_d = train.deltas[fit_t]

    model = HybridAltAINet(
        code=code,
        window=args.window,
        f_m=args.f_m,
        b_bits=args.b_bits,
        alpha1=args.alpha1,
    )
    dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_fit_t, y_fit_t), batch_size=args.batch_size, shuffle=True
    )

    total_epochs = args.stage1_epochs + args.stage2_epochs
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)

    best_score = float("inf")
    best_epoch = 0
    best_state: dict | None = None
    history: list[dict] = []

    for ep in range(1, total_epochs + 1):
        t0 = time.perf_counter()
        q_mode = ep > args.stage1_epochs
        if ep == args.stage1_epochs + 1:
            opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-2)

        model.train()
        total_loss = 0.0
        n_batches = 0
        for xb, yb in dl:
            opt.zero_grad()
            # Аугментация пропусков датчиков на 25% батчей для устойчивости к низкому покрытию
            if np.random.rand() < 0.25:
                xb = xb.clone()
                drop_m = (torch.rand(xb.shape[0], len(train.metrics), 1, 1) > 0.15).float()
                xb[:, :, :3, :] *= drop_m
                xb[:, :, 3, :] *= drop_m[:, :, 0, :]
            lg = model(xb, quant=q_mode)
            loss = F.binary_cross_entropy_with_logits(lg, yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            n_batches += 1

        model.eval()
        with torch.no_grad():
            spec_ep = build_hybrid_altai_spec(model, code, weight_cap=args.weight_cap)
            val_host_sp = model.encode_host_binary(x_val_t)
            val_snn_sp, _ = ah.simulate_altai_network(spec_ep, val_host_sp)
            r_code = fm.mean_mae_ratio(y_val_d, code.decode(val_snn_sp))

        improved = r_code < best_score
        if improved:
            best_score = r_code
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())

        secs = round(time.perf_counter() - t0, 3)
        history.append(
            {
                "epoch": ep,
                "stage": 2 if q_mode else 1,
                "train_bce": round(total_loss / max(n_batches, 1), 6),
                "val_score_code": r_code,
                "spike_rate": float(val_snn_sp.mean()),
                "seconds": secs,
            }
        )
        print(
            f"epoch {ep:2d} (s{2 if q_mode else 1}): bce={total_loss/n_batches:.4f} "
            f"val_4w_code={r_code:.4f} rate={val_snn_sp.mean():.4f} "
            f"{'*' if improved else ''} ({secs:.2f}s)"
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    spec = build_hybrid_altai_spec(model, code, weight_cap=args.weight_cap)
    audit = ah.audit_altai_network(spec)

    # Спайки на fit и val через точную AltAILIF-эмуляцию + обучение покомпонентного декодера на fit
    fit_host_sp = model.encode_host_binary(x_fit_t)
    fit_snn_sp, fit_sim_stats = ah.simulate_altai_network(spec, fit_host_sp)
    val_host_sp = model.encode_host_binary(x_val_t)
    val_snn_sp, val_sim_stats = ah.simulate_altai_network(spec, val_host_sp)

    dec_weights = fit_learnable_decoder(fit_snn_sp, y_fit_d, code)
    val_pred_dec = decode_with_learned_weights(val_snn_sp, code, dec_weights)
    val_pred_code = code.decode(val_snn_sp)

    rows_dec = fm.error_rows(train.metrics, y_val_d, val_pred_dec)
    rows_code = fm.error_rows(train.metrics, y_val_d, val_pred_code)
    spikes_rows = fm.spike_rows(code.labels(), code.targets(y_val_d), val_snn_sp)

    (args.output / "encoder.json").write_text(json.dumps(encoder.to_dict(), indent=1) + "\n")
    (args.output / "output_code.json").write_text(json.dumps(code.to_dict(), indent=1) + "\n")
    ah.save_altai_spec(spec, args.output / "altai_spec.npz")
    save_hybrid_bundle(args.output, model, d_mad, v_fill, dec_weights, code)
    (args.output / "altai_audit.json").write_text(
        json.dumps(
            {"static": audit, "fit_sim": fit_sim_stats, "val_sim": val_sim_stats},
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    fm.write_csv(args.output / "history.csv", history)
    fm.write_csv(args.output / "val_metrics_numpy.csv", rows_dec)
    fm.write_csv(args.output / "val_spikes_numpy.csv", spikes_rows)

    run = {
        "branch": "hybrid_altai",
        "data": str(args.data.resolve()),
        "metrics": list(train.metrics),
        "rows": {"fit": [fit_rows.start, fit_rows.stop], "val": [val_rows.start, val_rows.stop]},
        "pairs": {"fit": len(fit_t), "val": len(val_t)},
        "val_fraction": args.val_fraction,
        "window": args.window,
        "f_m": args.f_m,
        "b_bits": args.b_bits,
        "alpha1": args.alpha1,
        "n_inputs_snn": spec.n_inputs,
        "n_outputs": code.n_outputs,
        "best_epoch": best_epoch,
        "altai_audit": audit,
        "val_sim_stats": val_sim_stats,
        "val_numpy_code": fm.summary(rows_code),
        "val_numpy": fm.summary(rows_dec),
        "seconds": round(time.perf_counter() - started, 1),
    }
    (args.output / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n")
    print("AltAI-2 Audit:", json.dumps(audit, ensure_ascii=False))
    print("Val (DeltaOutputCode):", json.dumps(run["val_numpy_code"], ensure_ascii=False))
    print("Val (LearnableSpikeDecoder):", json.dumps(run["val_numpy"], ensure_ascii=False))
    print(f"Сохранено в {args.output}")


if __name__ == "__main__":
    main()
