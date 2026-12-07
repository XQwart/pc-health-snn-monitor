"""Обучение абляционных бейзлайнов: Linear-16 (AR-16) и Host 1D-CNN + float32 ANN (v1/v2).

Режимы:
- `--mode linear`: пометричная линейная регрессия AR(16) по 16 прошлым минутным дельтам (`ols` или `l1`).
- `--mode ann_v1`: идентичный хост `HybridAltAINet` (v1) + непрерывная float32-голова (`mlp` или `bce`).
- `--mode ann_v2`: идентичный хост `HybridAltAINetV2` (v2) + непрерывная float32-голова `PerMetricAnnHead`
  с прямым обучением под `NormalizedMAELoss` и профильной аугментацией пропусков.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize

import forecast_metrics as fm
from forecast_data import fit_val_rows, load_split, rows_as_segment
from hybrid_model import (
    HybridAnnNet,
    build_hybrid_inputs,
    decode_with_learned_weights,
    save_ann_bundle,
)
from output_code import DeltaOutputCode
from seq_baselines import (
    build_seq_model_for_dataset,
    polyak_update,
    save_seq_bundle,
)
from telemetry_encoder import TelemetryEncoder
from torch_losses import NormalizedMAELoss
from train_hybrid_altai import fit_learnable_decoder
from train_torch_altai import (
    _augment_bursty_windows_torch,
    _extract_raw_windows,
    _load_rel_vulnerability,
    resolve_device,
)


def build_causal_delta_windows(
    values: np.ndarray,
    v_fill: np.ndarray,
    indices: np.ndarray,
    window: int = 16,
    obs_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Строит каузальные окна (N, M, window) минутных дельт с forward-fill при пропусках."""
    values = np.asarray(values, dtype=np.float64)
    t_len, n_metrics = values.shape
    if obs_mask is None:
        obs_b = np.isfinite(values)
    else:
        obs_b = np.asarray(obs_mask, dtype=np.bool_) & np.isfinite(values)

    v_clean = np.empty_like(values, dtype=np.float64)
    last_valid = np.asarray(v_fill, dtype=np.float64).copy()
    for t in range(t_len):
        m = obs_b[t]
        row = last_valid.copy()
        row[m] = values[t, m]
        v_clean[t] = row
        last_valid = row

    indices = np.asarray(indices, dtype=np.int64)
    out = np.zeros((len(indices), n_metrics, window), dtype=np.float64)
    for i, t in enumerate(indices):
        s0 = max(0, int(t) - window + 1)
        win = v_clean[s0 : int(t) + 1]
        if len(win) < window:
            win = np.vstack([np.repeat(win[:1], window - len(win), axis=0), win])
        prev = v_clean[int(t) - window : int(t) - window + 1] if s0 > 0 else win[:1]
        out[i] = np.diff(np.vstack([prev, win]), axis=0).T
    return out


def predict_linear_ar(
    values: np.ndarray,
    v_fill: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    indices: np.ndarray,
    obs_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Прогноз линейной AR(W)-модели (N, M) по матрице весов (M, W)."""
    window = weights.shape[1]
    x_win = build_causal_delta_windows(values, v_fill, indices, window=window, obs_mask=obs_mask)
    return np.einsum("nmw,mw->nm", x_win, weights) + bias[None, :]


def train_linear_baseline(args: argparse.Namespace) -> None:
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    train = load_split(args.data, "train")
    fit_rows, val_rows = fit_val_rows(train, args.val_fraction)

    encoder = TelemetryEncoder.fit(
        [rows_as_segment(train, fit_rows)], train.metrics, n_level_neurons=args.n_level_neurons
    )
    fit_deltas_all = train.deltas[fit_rows.start : fit_rows.stop - 1]
    code = DeltaOutputCode.from_encoder(encoder).fit_values(fit_deltas_all)

    v_all = train.values.astype(np.float64)
    v_fill = np.median(v_all[fit_rows], axis=0).astype(np.float64)
    fit_t = np.arange(fit_rows.start + args.window, fit_rows.stop - 1)
    val_t = np.arange(val_rows.start, val_rows.stop - 1)

    x_fit = build_causal_delta_windows(v_all, v_fill, fit_t, window=args.window)
    x_val = build_causal_delta_windows(v_all, v_fill, val_t, window=args.window)
    y_fit = train.deltas[fit_t]
    y_val = train.deltas[val_t]

    n_m = len(train.metrics)
    weights = np.zeros((n_m, args.window), dtype=np.float64)
    bias = np.zeros(n_m, dtype=np.float64)

    for j in range(n_m):
        xf = x_fit[:, j, :]
        yf = y_fit[:, j]
        if args.linear_loss == "ols":
            if args.linear_bias:
                design = np.column_stack([xf, np.ones(len(xf))])
                sol = np.linalg.lstsq(design, yf, rcond=None)[0]
                weights[j], bias[j] = sol[:-1], float(sol[-1])
            else:
                weights[j] = np.linalg.lstsq(xf, yf, rcond=None)[0]
        else:
            def _obj(w_vec: np.ndarray) -> float:
                pred_j = xf @ w_vec[: args.window] + (w_vec[-1] if args.linear_bias else 0.0)
                return float(np.abs(pred_j - yf).mean() + 1e-4 * np.sum(w_vec**2))

            dim = args.window + (1 if args.linear_bias else 0)
            res = minimize(_obj, np.zeros(dim, dtype=np.float64), method="BFGS")
            weights[j] = res.x[: args.window]
            if args.linear_bias:
                bias[j] = float(res.x[-1])

    val_pred = np.einsum("nmw,mw->nm", x_val, weights) + bias[None, :]
    rows_val = fm.error_rows(train.metrics, y_val, val_pred)

    (args.output / "encoder.json").write_text(json.dumps(encoder.to_dict(), indent=1) + "\n")
    (args.output / "output_code.json").write_text(json.dumps(code.to_dict(), indent=1) + "\n")
    np.savez_compressed(
        args.output / "linear_model.npz",
        weights=weights,
        bias=bias,
        v_fill=v_fill,
        window=np.int32(args.window),
        loss_type=np.array(args.linear_loss),
        fit_bias=np.bool_(args.linear_bias),
    )
    fm.write_csv(args.output / "val_metrics_numpy.csv", rows_val)

    run = {
        "branch": f"linear_{args.window}_{args.linear_loss}",
        "kind": "linear_baseline",
        "loss_type": args.linear_loss,
        "fit_bias": bool(args.linear_bias),
        "window": args.window,
        "data": str(args.data.resolve()),
        "metrics": list(train.metrics),
        "rows": {"fit": [fit_rows.start, fit_rows.stop], "val": [val_rows.start, val_rows.stop]},
        "pairs": {"fit": len(fit_t), "val": len(val_t)},
        "val_fraction": args.val_fraction,
        "param_count": int(weights.size + (bias.size if args.linear_bias else 0)),
        "val_numpy": fm.summary(rows_val),
        "seconds": round(time.perf_counter() - started, 2),
    }
    (args.output / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n")
    print(f"[linear] ({args.linear_loss}, bias={args.linear_bias}) val:", json.dumps(run["val_numpy"], ensure_ascii=False))
    print(f"Сохранено в {args.output}")


def train_ann_v1(args: argparse.Namespace, device: torch.device) -> None:
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    train = load_split(args.data, "train")
    fit_rows, val_rows = fit_val_rows(train, args.val_fraction)

    encoder = TelemetryEncoder.fit(
        [rows_as_segment(train, fit_rows)], train.metrics, n_level_neurons=args.n_level_neurons
    )
    fit_deltas_all = train.deltas[fit_rows.start : fit_rows.stop - 1]
    code = DeltaOutputCode.from_encoder(encoder).fit_values(fit_deltas_all)

    v_all = train.values.astype(np.float32)
    d_all = train.deltas.astype(np.float32)
    d_mad = np.maximum(np.quantile(np.abs(fit_deltas_all), 0.90, axis=0), 1e-3).astype(np.float32)
    v_fill = np.median(v_all[fit_rows], axis=0).astype(np.float32)

    fit_t = np.arange(fit_rows.start + args.window, fit_rows.stop - 1)
    val_t = np.arange(val_rows.start, val_rows.stop - 1)
    x_fit_t = torch.from_numpy(build_hybrid_inputs(v_all, d_mad, v_fill, fit_t, window=args.window))
    x_val_t = torch.from_numpy(build_hybrid_inputs(v_all, d_mad, v_fill, val_t, window=args.window))
    y_fit_d = train.deltas[fit_t]
    y_val_d = train.deltas[val_t]

    model = HybridAnnNet(
        code=code,
        host_arch="v1",
        head_mode=args.head_mode,
        window=args.window,
        f_m=args.f_m,
        b_bits=args.b_bits,
        alpha1=args.alpha1,
        out_scale=d_mad,
    ).to(device)

    y_target = (
        torch.from_numpy(code.targets(d_all[fit_t]).astype(np.float32))
        if args.head_mode == "bce"
        else torch.from_numpy(d_all[fit_t])
    )
    baseline_mae = np.abs(fit_deltas_all).mean(axis=0).astype(np.float32)
    mae_criterion = NormalizedMAELoss(torch.from_numpy(baseline_mae)).to(device)
    dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_fit_t, y_target), batch_size=args.batch_size, shuffle=True
    )

    total_epochs = args.stage1_epochs + args.stage2_epochs
    active_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(active_params, lr=2e-3, weight_decay=1e-2)

    best_score = float("inf")
    best_epoch = 0
    best_state: dict | None = None
    history: list[dict[str, Any]] = []

    for ep in range(1, total_epochs + 1):
        t0 = time.perf_counter()
        stage = 2 if ep > args.stage1_epochs else 1
        if ep == args.stage1_epochs + 1:
            opt = torch.optim.AdamW(active_params, lr=4e-4, weight_decay=1e-2)

        model.train()
        total_loss = 0.0
        n_batches = 0
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            # Точная аугментация пропусков Ветки B v1 (25% батчей, 15% метрик)
            if np.random.rand() < 0.25:
                xb = xb.clone()
                drop_m = (torch.rand(xb.shape[0], len(train.metrics), 1, 1, device=device) > 0.15).float()
                xb[:, :, :3, :] *= drop_m
                xb[:, :, 3, :] *= drop_m[:, :, 0, :]
            out = model(xb)
            loss = F.binary_cross_entropy_with_logits(out, yb) if args.head_mode == "bce" else mae_criterion(out, yb)
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            n_batches += 1

        model.eval()
        with torch.no_grad():
            if args.head_mode == "bce":
                val_probs = torch.sigmoid(model(x_val_t.to(device))).cpu().numpy()
                val_score = fm.mean_mae_ratio(y_val_d, code.decode((val_probs >= 0.5).astype(np.float64)))
            else:
                val_pred_ep = model.predict_deltas(x_val_t)
                val_score = fm.mean_mae_ratio(y_val_d, val_pred_ep)

        improved = val_score < best_score
        if improved:
            best_score = val_score
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())

        secs = round(time.perf_counter() - t0, 3)
        history.append(
            {
                "epoch": ep,
                "stage": stage,
                "train_loss": round(total_loss / max(n_batches, 1), 6),
                "val_mae_ratio": val_score,
                "seconds": secs,
            }
        )
        print(
            f"[ann_v1:{args.head_mode}] epoch {ep:2d} (s{stage}): loss={total_loss/max(n_batches,1):.4f} "
            f"val_mae_ratio={val_score:.4f} {'*' if improved else ''} ({secs:.2f}s)"
        )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    model.cpu()

    dec_weights: np.ndarray | None = None
    if args.head_mode == "bce":
        with torch.no_grad():
            fit_act = (model(x_fit_t) >= 0.0).numpy().astype(np.float64)
        dec_weights = fit_learnable_decoder(fit_act, y_fit_d, code)

    val_pred = model.predict_deltas(x_val_t, code=code, dec_weights=dec_weights)
    rows_val = fm.error_rows(train.metrics, y_val_d, val_pred)

    (args.output / "encoder.json").write_text(json.dumps(encoder.to_dict(), indent=1) + "\n")
    (args.output / "output_code.json").write_text(json.dumps(code.to_dict(), indent=1) + "\n")
    save_ann_bundle(args.output, model, d_mad, v_fill, dec_weights=dec_weights)
    fm.write_csv(args.output / "history.csv", history)
    fm.write_csv(args.output / "val_metrics_numpy.csv", rows_val)

    run = {
        "branch": f"hybrid_ann_v1_{args.head_mode}",
        "kind": "ann_hybrid",
        "host_arch": "ann_v1",
        "head_mode": args.head_mode,
        "data": str(args.data.resolve()),
        "metrics": list(train.metrics),
        "rows": {"fit": [fit_rows.start, fit_rows.stop], "val": [val_rows.start, val_rows.stop]},
        "pairs": {"fit": len(fit_t), "val": len(val_t)},
        "val_fraction": args.val_fraction,
        "window": args.window,
        "f_m": args.f_m,
        "b_bits": args.b_bits,
        "alpha1": args.alpha1,
        "param_count": model.active_parameter_count(),
        "best_epoch": best_epoch,
        "val_numpy": fm.summary(rows_val),
        "seconds": round(time.perf_counter() - started, 1),
    }
    (args.output / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n")
    print(f"[ann_v1:{args.head_mode}] Val:", json.dumps(run["val_numpy"], ensure_ascii=False))
    print(f"Сохранено в {args.output}")


def _run_v2_window_training(
    args: argparse.Namespace,
    device: torch.device,
    *,
    tag: str,
    branch: str,
    host_arch: str,
    head_mode: str,
    build_model_fn,
    save_fn,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    """Общий цикл обучения v2-моделей на 4-канальных каузальных окнах с NormalizedMAELoss и SWA."""
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    train = load_split(args.data, "train")
    fit_rows, val_rows = fit_val_rows(train, args.val_fraction)

    encoder = TelemetryEncoder.fit(
        [rows_as_segment(train, fit_rows)], train.metrics, n_level_neurons=args.n_level_neurons
    )
    fit_deltas_all = train.deltas[fit_rows.start : fit_rows.stop - 1]
    code = DeltaOutputCode.from_encoder(encoder).fit_values(fit_deltas_all)

    v_all = train.values.astype(np.float32)
    d_all = train.deltas.astype(np.float32)
    d_mad = np.maximum(np.quantile(np.abs(fit_deltas_all), 0.90, axis=0), 1e-3).astype(np.float32)
    v_fill = np.median(v_all[fit_rows], axis=0).astype(np.float32)
    rel_vuln = _load_rel_vulnerability(args.coverage_csv, train.metrics)

    fit_t = np.arange(fit_rows.start + args.window, fit_rows.stop - 1)
    val_t = np.arange(val_rows.start, val_rows.stop - 1)
    y_fit_d = d_all[fit_t]
    y_val_d = train.deltas[val_t]

    x_val_t = torch.from_numpy(build_hybrid_inputs(v_all, d_mad, v_fill, val_t, window=args.window))
    v_raw_fit = torch.from_numpy(_extract_raw_windows(v_all, v_fill, fit_t, args.window))
    y_fit_t = torch.from_numpy(y_fit_d)

    model = build_model_fn(code, d_mad, np.abs(fit_deltas_all).mean(axis=0).astype(np.float32)).to(device)
    baseline_mae = np.abs(fit_deltas_all).mean(axis=0).astype(np.float32)
    mae_criterion = NormalizedMAELoss(torch.from_numpy(baseline_mae)).to(device)
    d_mad_t = torch.from_numpy(d_mad).to(device)
    v_fill_t = torch.from_numpy(v_fill).to(device)
    rel_vuln_t = torch.from_numpy(rel_vuln).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, args.stage1_epochs), eta_min=args.lr * 0.15
    )

    best_val = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, Any]] = []
    swa_state: dict[str, torch.Tensor] | None = None
    swa_count = 0

    total_epochs = args.stage1_epochs + args.stage2_epochs
    n_fit = len(fit_t)

    for ep in range(1, total_epochs + 1):
        t0 = time.perf_counter()
        stage = 2 if ep > args.stage1_epochs else 1
        if ep == args.stage1_epochs + 1:
            model.load_state_dict(best_state)
            swa_state, swa_count = None, 0
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, args.stage2_epochs), eta_min=1e-4
            )

        model.train()
        total_loss = 0.0
        n_batches = 0
        perm = torch.randperm(n_fit)
        for i0 in range(0, n_fit, args.batch_size):
            bi = perm[i0 : i0 + args.batch_size]
            vw = v_raw_fit[bi].to(device)
            yb = y_fit_t[bi].to(device)
            xb = _augment_bursty_windows_torch(vw, d_mad_t, v_fill_t, rel_vuln_t)

            opt.zero_grad()
            pred = model(xb)
            loss = mae_criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            if (stage == 1 and ep >= 2) or stage == 2:
                swa_state, swa_count = polyak_update(swa_state, model, swa_count)
            total_loss += float(loss.item())
            n_batches += 1

        sched.step()
        val_pred = model.predict_deltas(x_val_t)
        val_r = fm.mean_mae_ratio(y_val_d, val_pred)
        improved = val_r < best_val
        if improved:
            best_val = val_r
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())

        if swa_state is not None and swa_count >= 10:
            cur_copy = copy.deepcopy(model.state_dict())
            model.load_state_dict(swa_state)
            val_swa = fm.mean_mae_ratio(y_val_d, model.predict_deltas(x_val_t))
            if val_swa < best_val:
                best_val = val_swa
                best_epoch = ep
                best_state = copy.deepcopy(swa_state)
                improved = True
            model.load_state_dict(cur_copy)

        secs = round(time.perf_counter() - t0, 3)
        history.append(
            {
                "epoch": ep,
                "stage": stage,
                "train_nmae": round(total_loss / max(n_batches, 1), 6),
                "val_mae_ratio": val_r,
                "seconds": secs,
            }
        )
        print(
            f"[{tag}] epoch {ep:2d} (s{stage}): nmae={total_loss/max(n_batches,1):.4f} "
            f"val_mae_ratio={val_r:.4f} {'*' if improved else ''} ({secs:.2f}s)"
        )

    model.load_state_dict(best_state)
    model.eval()
    model.cpu()
    val_pred = model.predict_deltas(x_val_t)
    rows_val = fm.error_rows(train.metrics, y_val_d, val_pred)

    (args.output / "encoder.json").write_text(json.dumps(encoder.to_dict(), indent=1) + "\n")
    (args.output / "output_code.json").write_text(json.dumps(code.to_dict(), indent=1) + "\n")
    save_fn(args.output, model, d_mad, v_fill)
    fm.write_csv(args.output / "history.csv", history)
    fm.write_csv(args.output / "val_metrics_numpy.csv", rows_val)

    run: dict[str, Any] = {
        "branch": branch,
        "kind": "ann_hybrid",
        "host_arch": host_arch,
        "head_mode": head_mode,
        "data": str(args.data.resolve()),
        "metrics": list(train.metrics),
        "rows": {"fit": [fit_rows.start, fit_rows.stop], "val": [val_rows.start, val_rows.stop]},
        "pairs": {"fit": len(fit_t), "val": len(val_t)},
        "val_fraction": args.val_fraction,
        "window": args.window,
        "param_count": model.active_parameter_count(),
        "best_epoch": best_epoch,
        "val_numpy": fm.summary(rows_val),
        "seconds": round(time.perf_counter() - started, 1),
    }
    if extra_meta:
        run.update(extra_meta)
    (args.output / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n")
    print(f"[{tag}] Val:", json.dumps(run["val_numpy"], ensure_ascii=False))
    print(f"Сохранено в {args.output}")


def train_ann_v2(args: argparse.Namespace, device: torch.device) -> None:
    _run_v2_window_training(
        args,
        device,
        tag="ann_v2",
        branch="hybrid_ann_v2",
        host_arch="ann_v2",
        head_mode="mlp",
        build_model_fn=lambda code, d_mad, _base_mae: HybridAnnNet(
            code=code,
            host_arch="v2",
            head_mode="mlp",
            window=args.window,
            f_m=args.f_m,
            b_bits=args.b_bits,
            alpha1=args.alpha1,
            out_scale=d_mad,
        ),
        save_fn=lambda out, m, d_mad, v_fill: save_ann_bundle(out, m, d_mad, v_fill, dec_weights=None),
        extra_meta={"f_m": args.f_m, "b_bits": args.b_bits, "alpha1": args.alpha1},
    )


def train_seq_baseline(args: argparse.Namespace, device: torch.device) -> None:
    arch = args.seq_arch
    _run_v2_window_training(
        args,
        device,
        tag=f"seq_{arch}",
        branch=f"seq_{arch}",
        host_arch=f"seq_{arch}",
        head_mode="continuous",
        build_model_fn=lambda code, _d_mad, baseline_mae: build_seq_model_for_dataset(
            arch=arch,
            n_metrics=len(code.metrics),
            out_scale=baseline_mae,
            window=args.window,
            d_model=args.d_model,
            num_layers=args.seq_layers,
            nhead=args.seq_heads,
            d_ctx=args.d_ctx,
            emb_dim=args.emb_dim,
            dropout=args.seq_dropout,
        ),
        save_fn=save_seq_bundle,
        extra_meta={
            "seq_arch": arch,
            "d_model": args.d_model,
            "seq_layers": args.seq_layers,
            "seq_heads": args.seq_heads,
            "d_ctx": args.d_ctx,
            "emb_dim": args.emb_dim,
            "seq_dropout": args.seq_dropout,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("linear", "ann_v1", "ann_v2", "seq"), required=True)
    parser.add_argument("--data", type=Path, default=Path("data/train_test_20-03"))
    parser.add_argument("--coverage-csv", type=Path, default=Path("data/minute_20-03/node_metric_coverage.csv"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--n-level-neurons", type=int, default=16)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--f-m", type=int, default=24)
    parser.add_argument("--b-bits", type=int, default=3)
    parser.add_argument("--alpha1", type=float, default=1.2)
    parser.add_argument("--head-mode", choices=("mlp", "bce"), default="mlp")
    parser.add_argument("--seq-arch", choices=("gru", "lstm", "transformer"), default="gru")
    parser.add_argument("--d-model", type=int, default=48)
    parser.add_argument("--seq-layers", type=int, default=2)
    parser.add_argument("--seq-heads", type=int, default=4)
    parser.add_argument("--d-ctx", type=int, default=8)
    parser.add_argument("--emb-dim", type=int, default=16)
    parser.add_argument("--seq-dropout", type=float, default=0.10)
    parser.add_argument("--linear-loss", choices=("ols", "l1"), default="ols")
    parser.add_argument("--linear-bias", action="store_true")
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.mode == "linear":
        if args.output is None:
            args.output = Path("runs/linear_16" if args.linear_loss == "ols" else "runs/linear_16_l1")
        train_linear_baseline(args)
        return

    device = resolve_device(args.device)
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    if args.mode == "ann_v1":
        if args.stage1_epochs is None:
            args.stage1_epochs = 10
        if args.stage2_epochs is None:
            args.stage2_epochs = 8
        if args.output is None:
            args.output = Path(f"runs/hybrid_ann_v1_{args.head_mode}")
        train_ann_v1(args, device)
    elif args.mode == "ann_v2":
        if args.stage1_epochs is None:
            args.stage1_epochs = 16
        if args.stage2_epochs is None:
            args.stage2_epochs = 12
        if args.output is None:
            args.output = Path("runs/hybrid_ann_v2")
        train_ann_v2(args, device)
    else:
        if args.stage1_epochs is None:
            args.stage1_epochs = 16
        if args.stage2_epochs is None:
            args.stage2_epochs = 12
        if args.output is None:
            args.output = Path(f"runs/seq_{args.seq_arch}")
        train_seq_baseline(args, device)


if __name__ == "__main__":
    main()
