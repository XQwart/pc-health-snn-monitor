"""Единый пайплайн оценки обученных сетей в KNP: поддерживает legacy BLIFAT (weights.npz),
Ветку A («Чистый Алтай», altai_spec.npz) и Ветку B («Гибрид», hybrid_host.pt + altai_spec.npz).

Для каждого набора (fit, val, test):
1. Формирует входные спайки (TelemetryEncoder для Ветки A / legacy; Host 1D-CNN +
   термометр-бинаризатор для Ветки B). Перед test состояние энкодера/окна сбрасывается.
2. Запускает реальную спайковую сеть в KNP (SingleThreadedCPUBackend).
3. Сверяет спайки KNP с точной целочисленной/float эталонной моделью в NumPy;
   при любом расхождении завершается с ошибкой.
4. Декодирует выходные спайки в дельты (DeltaOutputCode или LearnableSpikeDecoder),
   считает MAE/RMSE относительно базового прогноза Δ̂ = 0 и проверяет 16-битный
   потенциал AltAILIF.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import altai_hardware as ah
import forecast_metrics as fm
from legacy import perceptron
from forecast_data import Pairs, encode_split, load_split, make_pairs
from knp_forecaster import KnpForecaster
from output_code import DeltaOutputCode
from telemetry_encoder import TelemetryEncoder


def _decode_learned_numpy(spikes: np.ndarray, code: DeltaOutputCode, dec_weights: np.ndarray) -> np.ndarray:
    spikes = np.asarray(spikes, dtype=np.float64)
    out = np.zeros((spikes.shape[0], len(code.metrics)), dtype=np.float64)
    for j, ts in enumerate(code.thresholds):
        off = code._offsets[j]
        span = 2 * len(ts)
        out[:, j] = spikes[:, off : off + span] @ dec_weights[off : off + span]
    return out


def _build_hybrid_inputs_np(
    values: np.ndarray,
    d_mad: np.ndarray,
    v_fill: np.ndarray,
    indices: np.ndarray,
    window: int = 16,
) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    t_len, n_metrics = values.shape
    obs_mask_b = np.isfinite(values)
    v_clean = np.empty_like(values, dtype=np.float32)
    last_valid = np.asarray(v_fill, dtype=np.float32).copy()
    for t in range(t_len):
        m = obs_mask_b[t]
        row = last_valid.copy()
        row[m] = values[t, m]
        v_clean[t] = row
        last_valid = row
    out = np.zeros((len(indices), n_metrics, 4, window), dtype=np.float32)
    dm = np.asarray(d_mad, dtype=np.float32)[None, :]
    for i, t in enumerate(indices):
        s0 = max(0, int(t) - window + 1)
        win = v_clean[s0 : int(t) + 1]
        mwin = obs_mask_b[s0 : int(t) + 1].astype(np.float32)
        if len(win) < window:
            pad_n = window - len(win)
            win = np.vstack([np.repeat(win[:1], pad_n, axis=0), win])
            mwin = np.vstack([np.zeros((pad_n, n_metrics), dtype=np.float32), mwin])
        prev = v_clean[max(0, int(t) - window) : max(0, int(t) - window) + 1] if s0 > 0 else win[:1]
        d_win = np.diff(np.vstack([prev, win]), axis=0) / dm
        rel_t = (win - win[-1:]) / dm
        rel_m = (win - win.mean(axis=0, keepdims=True)) / dm
        out[i, :, 0, :] = np.clip(d_win.T, -8.0, 8.0)
        out[i, :, 1, :] = np.clip(rel_t.T, -8.0, 8.0)
        out[i, :, 2, :] = np.clip(rel_m.T, -8.0, 8.0)
        out[i, :, 3, :] = mwin.T
    return out


class _OnnxHostRunner:
    """Лёгкий раннер хост-экстрактора в ONNX Runtime без зависимости torch."""

    def __init__(self, run_dir: Path) -> None:
        import onnxruntime as ort

        cfg = json.loads((run_dir / "hybrid_config.json").read_text(encoding="utf-8"))
        self.window = int(cfg["window"])
        self.n_metrics = int(cfg["n_metrics"])
        self.f_m = int(cfg["f_m"])
        self.b_bits = int(cfg["b_bits"])
        self.alpha1 = float(cfg["alpha1"])
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(run_dir / "hybrid_host.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.ths = np.linspace(0.5 / self.b_bits, 1.0 - 0.5 / self.b_bits, self.b_bits, dtype=np.float32) * self.alpha1

    def encode_host_binary(self, x_np: np.ndarray) -> np.ndarray:
        feat = self.sess.run(None, {self.in_name: np.asarray(x_np, dtype=np.float32)})[0]
        bits = (feat[..., None] >= self.ths).astype(np.uint8)
        return bits.reshape(len(feat), self.n_metrics * self.f_m * self.b_bits)


def detect_kind(run_dir: Path) -> str:
    if (run_dir / "linear_model.npz").exists():
        return "linear_baseline"
    if ((run_dir / "hybrid_host.pt").exists() or (run_dir / "hybrid_host.onnx").exists()) and (run_dir / "altai_spec.npz").exists():
        return "hybrid_altai"
    if (run_dir / "hybrid_host.pt").exists():
        return "ann_hybrid"
    if (run_dir / "altai_spec.npz").exists():
        return "pure_altai"
    return "legacy_blifat"


def load_run(run_dir: Path) -> dict:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    encoder = TelemetryEncoder.from_dict(json.loads((run_dir / "encoder.json").read_text()))
    code = DeltaOutputCode.from_dict(json.loads((run_dir / "output_code.json").read_text()))
    kind = detect_kind(run_dir)
    bundle: dict = {"kind": kind, "run": run, "encoder": encoder, "code": code}

    if kind == "linear_baseline":
        with np.load(run_dir / "linear_model.npz", allow_pickle=False) as f:
            bundle["linear_weights"] = f["weights"].astype(np.float64)
            bundle["linear_bias"] = f["bias"].astype(np.float64)
            bundle["v_fill"] = f["v_fill"].astype(np.float64)
            bundle["window"] = int(f["window"])
        return bundle

    if kind == "ann_hybrid":
        from hybrid_model import load_hybrid_bundle

        model, ckpt = load_hybrid_bundle(run_dir, code)
        bundle["hybrid_model"] = model
        bundle["hybrid_ckpt"] = ckpt
        return bundle

    if kind == "legacy_blifat":
        with np.load(run_dir / "weights.npz") as f:
            weights = f["weights"]
            if float(f["threshold"]) != perceptron.THRESHOLD:
                raise ValueError("порог нейронов запуска отличается от текущего кода")
        if not np.array_equal(weights, perceptron.quantize(weights)):
            raise ValueError("веса запуска не квантованы")
        bundle["weights"] = weights
    elif kind == "pure_altai":
        bundle["spec"] = ah.load_altai_spec(run_dir / "altai_spec.npz")
        if (run_dir / "decoder_weights.npz").exists():
            with np.load(run_dir / "decoder_weights.npz") as f:
                bundle["dec_weights"] = f["dec_weights"].astype(np.float64)
    else:
        bundle["spec"] = ah.load_altai_spec(run_dir / "altai_spec.npz")
        # В чистом KNP-контейнере (без torch) приоритетно используем ONNX Runtime, если есть hybrid_host.onnx + meta
        if (run_dir / "hybrid_host.onnx").exists() and (run_dir / "hybrid_host_meta.npz").exists():
            try:
                runner = _OnnxHostRunner(run_dir)
                with np.load(run_dir / "hybrid_host_meta.npz") as mf:
                    bundle["hybrid_model"] = runner
                    bundle["hybrid_ckpt"] = {
                        "d_mad": mf["d_mad"].astype(np.float32),
                        "v_fill": mf["v_fill"].astype(np.float32),
                        "dec_weights": mf["dec_weights"].astype(np.float64),
                    }
                    bundle["hybrid_numpy_input"] = True
                    return bundle
            except ImportError:
                pass
        from hybrid_model import load_hybrid_bundle

        model, ckpt = load_hybrid_bundle(run_dir, code)
        bundle["hybrid_model"] = model
        bundle["hybrid_ckpt"] = ckpt
        bundle["hybrid_numpy_input"] = False
    return bundle


def _legacy_pairs_for(name: str, data_dir: Path, run: dict, encoder: TelemetryEncoder) -> tuple[Pairs, tuple[str, ...]]:
    if name in ("fit", "val"):
        split = load_split(data_dir, "train")
        start, stop = run["rows"][name]
        return make_pairs(split, encode_split(encoder, split), slice(start, stop)), split.metrics
    if name == "test":
        split = load_split(data_dir, "test")
        return make_pairs(split, encode_split(encoder, split), slice(0, split.rows)), split.metrics
    raise ValueError(f"неизвестный набор {name!r}")


def _write_prediction_artifacts(
    output: Path,
    name: str,
    metrics: tuple[str, ...],
    ts: np.ndarray,
    vals: np.ndarray,
    trues: np.ndarray,
    delta_pred: np.ndarray,
) -> list[dict]:
    """Сохраняет метрики ошибок и предсказания (parquet) для сплита."""
    rows = fm.error_rows(metrics, trues, delta_pred)
    fm.write_csv(output / f"{name}_metrics.csv", rows)
    columns = {
        "timestamp": pa.array(ts, pa.timestamp("ms", tz="UTC")),
        "target_timestamp": pa.array(ts + 60_000, pa.timestamp("ms", tz="UTC")),
    }
    for j, metric in enumerate(metrics):
        columns[f"{metric}:value"] = vals[:, j]
        columns[f"{metric}:true_delta"] = trues[:, j]
        columns[f"{metric}:pred_delta"] = delta_pred[:, j]
        columns[f"{metric}:pred_next"] = vals[:, j] + delta_pred[:, j]
    pq.write_table(pa.table(columns), output / f"{name}_predictions.parquet", compression="zstd")
    return rows


def evaluate_non_snn_splits(
    splits: list[str],
    data_dir: Path,
    bundle: dict,
    output: Path,
) -> tuple[dict, dict]:
    """Оценка референсных не-SNN моделей (Host 1D-CNN + float32 ANN, Linear AR-16)."""
    kind = bundle["kind"]
    run = bundle["run"]
    code: DeltaOutputCode = bundle["code"]
    results: dict = {}
    tables: dict = {}
    train_split = None

    for name in splits:
        if name in ("fit", "val"):
            if train_split is None:
                train_split = load_split(data_dir, "train")
            split = train_split
            start, stop = run["rows"][name]
            window = int(bundle["window"] if kind == "linear_baseline" else bundle["hybrid_model"].window)
            if name == "fit":
                start = max(start, window)
            pair_slice = slice(start, stop - 1)
        elif name == "test":
            split = load_split(data_dir, "test")
            pair_slice = slice(0, split.rows - 1)
        else:
            raise ValueError(f"неизвестный набор {name!r}")

        if list(split.metrics) != run["metrics"] or list(code.metrics) != run["metrics"]:
            raise ValueError(f"{name}: метрики данных не совпадают с метриками запуска")

        indices = np.arange(pair_slice.start, pair_slice.stop, dtype=np.int64)
        t0 = time.perf_counter()
        if kind == "linear_baseline":
            from train_ablation_baselines import predict_linear_ar

            delta_pred = predict_linear_ar(
                split.values,
                bundle["v_fill"],
                bundle["linear_weights"],
                bundle["linear_bias"],
                indices,
            )
        else:
            import torch

            model = bundle["hybrid_model"]
            ckpt = bundle["hybrid_ckpt"]
            x_np = _build_hybrid_inputs_np(
                split.values.astype(np.float32),
                ckpt["d_mad"],
                ckpt["v_fill"],
                indices,
                window=model.window,
            )
            delta_pred = model.predict_deltas(
                torch.from_numpy(x_np),
                code=code,
                dec_weights=ckpt.get("dec_weights"),
            )
        eval_seconds = time.perf_counter() - t0

        ts = split.timestamps[pair_slice]
        vals = split.values[pair_slice]
        trues = split.deltas[pair_slice]
        rows = _write_prediction_artifacts(output, name, split.metrics, ts, vals, trues, delta_pred)
        res = {
            "pairs": len(trues),
            "knp_vs_numpy_mismatched_spikes": None,
            "altai_compatible": False,
            "eval_seconds": round(eval_seconds, 3),
            "mean_rmse_ratio": float(np.nanmean([r["rmse_ratio"] for r in rows])),
            **fm.summary(rows),
        }
        print(f"{name}: {json.dumps(res, ensure_ascii=False)}")
        results[name] = res
        tables[name] = rows
    return results, tables


def evaluate_altai_splits(
    splits: list[str],
    data_dir: Path,
    bundle: dict,
    backend: str | None,
    output: Path,
) -> tuple[dict, dict]:
    kind = bundle["kind"]
    run = bundle["run"]
    encoder: TelemetryEncoder = bundle["encoder"]
    code: DeltaOutputCode = bundle["code"]
    spec: ah.AltAINetworkSpec = bundle["spec"]
    audit = ah.audit_altai_network(spec)

    results: dict = {}
    tables: dict = {}

    # Для train прогоняем всю последовательность целиком (сохраняет на-чипе состояние leaky
    # между fit и val без утечки), затем вырезаем нужные интервалы.
    train_cache = None
    for name in splits:
        if name in ("fit", "val"):
            if train_cache is None:
                train_split = load_split(data_dir, "train")
                if kind == "pure_altai":
                    all_in_sp = encode_split(encoder, train_split)
                else:
                    model = bundle["hybrid_model"]
                    ckpt = bundle["hybrid_ckpt"]
                    idx_all = np.arange(train_split.rows)
                    x_np = _build_hybrid_inputs_np(
                        train_split.values.astype(np.float32),
                        ckpt["d_mad"],
                        ckpt["v_fill"],
                        idx_all,
                        window=model.window,
                    )
                    if bundle.get("hybrid_numpy_input"):
                        all_in_sp = model.encode_host_binary(x_np)
                    else:
                        import torch

                        all_in_sp = model.encode_host_binary(torch.from_numpy(x_np))
                t0 = time.perf_counter()
                knp_all = ah.run_knp_altai_network(spec, all_in_sp, backend)
                knp_sec_all = time.perf_counter() - t0
                sim_all, sim_stats_all = ah.simulate_altai_network(spec, all_in_sp)
                mismatches_all = int(np.count_nonzero(knp_all != sim_all))
                train_cache = (train_split, knp_all, knp_sec_all, sim_stats_all, mismatches_all)

            split, knp_all, knp_sec_all, sim_stats, mismatches = train_cache
            start, stop = run["rows"][name]
            if kind == "hybrid_altai" and name == "fit":
                start = max(start, int(bundle["hybrid_model"].window))
            pair_slice = slice(start, stop - 1)
            knp_seconds = knp_sec_all * ((stop - 1 - start) / max(split.rows - 1, 1))
        elif name == "test":
            split = load_split(data_dir, "test")
            if kind == "pure_altai":
                all_in_sp = encode_split(encoder, split)
            else:
                model = bundle["hybrid_model"]
                ckpt = bundle["hybrid_ckpt"]
                idx_all = np.arange(split.rows)
                x_np = _build_hybrid_inputs_np(
                    split.values.astype(np.float32),
                    ckpt["d_mad"],
                    ckpt["v_fill"],
                    idx_all,
                    window=model.window,
                )
                if bundle.get("hybrid_numpy_input"):
                    all_in_sp = model.encode_host_binary(x_np)
                else:
                    import torch

                    all_in_sp = model.encode_host_binary(torch.from_numpy(x_np))
            t0 = time.perf_counter()
            knp_all = ah.run_knp_altai_network(spec, all_in_sp, backend)
            knp_seconds = time.perf_counter() - t0
            sim_all, sim_stats = ah.simulate_altai_network(spec, all_in_sp)
            mismatches = int(np.count_nonzero(knp_all != sim_all))
            pair_slice = slice(0, split.rows - 1)
        else:
            raise ValueError(f"неизвестный набор {name!r}")

        if list(split.metrics) != run["metrics"] or list(code.metrics) != run["metrics"]:
            raise ValueError(f"{name}: метрики данных не совпадают с метриками запуска")

        knp_spikes = knp_all[pair_slice]
        ts = split.timestamps[pair_slice]
        vals = split.values[pair_slice]
        trues = split.deltas[pair_slice]

        if kind == "hybrid_altai":
            ckpt = bundle["hybrid_ckpt"]
            delta_pred = _decode_learned_numpy(knp_spikes, code, ckpt["dec_weights"])
        elif "dec_weights" in bundle:
            delta_pred = _decode_learned_numpy(knp_spikes, code, bundle["dec_weights"])
        else:
            delta_pred = code.decode(knp_spikes)

        rows = _write_prediction_artifacts(output, name, split.metrics, ts, vals, trues, delta_pred)
        fm.write_csv(
            output / f"{name}_spikes.csv",
            fm.spike_rows(code.labels(), code.targets(trues), knp_spikes),
        )

        res = {
            "pairs": len(trues),
            "knp_vs_numpy_mismatched_spikes": mismatches,
            "knp_spike_rate": float(knp_spikes.mean()),
            "target_spike_rate": float(code.targets(trues).mean()),
            "knp_seconds": round(knp_seconds, 2),
            "within_16bit_potential": bool(sim_stats["within_16bit_potential"]),
            "min_potential": int(sim_stats["min_potential"]),
            "max_potential": int(sim_stats["max_potential"]),
            "mean_rmse_ratio": float(np.nanmean([r["rmse_ratio"] for r in rows])),
            **fm.summary(rows),
        }
        if kind == "hybrid_altai" or "dec_weights" in bundle:
            code_rows = fm.error_rows(split.metrics, trues, code.decode(knp_spikes))
            res["delta_output_code_mean_mae_ratio"] = fm.summary(code_rows)["mean_mae_ratio"]

        print(f"{name}: {json.dumps(res, ensure_ascii=False)}")
        results[name] = res
        tables[name] = rows

    results["_altai_audit"] = audit
    return results, tables


def evaluate_legacy(name, pairs, metrics, code, weights, backend, output: Path):
    started = time.perf_counter()
    knp_spikes = KnpForecaster(weights, backend).run(pairs.spikes)
    knp_seconds = time.perf_counter() - started
    numpy_spikes = perceptron.forward(perceptron.with_bias(pairs.spikes), weights)
    mismatches = int(np.count_nonzero(knp_spikes != numpy_spikes))

    delta_pred = code.decode(knp_spikes)
    rows = _write_prediction_artifacts(
        output, name, metrics, pairs.timestamps, pairs.values, pairs.deltas, delta_pred
    )
    fm.write_csv(output / f"{name}_spikes.csv", fm.spike_rows(code.labels(), code.targets(pairs.deltas), knp_spikes))

    result = {
        "pairs": len(pairs),
        "knp_vs_numpy_mismatched_spikes": mismatches,
        "knp_spike_rate": float(knp_spikes.mean()),
        "target_spike_rate": float(code.targets(pairs.deltas).mean()),
        "knp_seconds": round(knp_seconds, 2),
        "mean_rmse_ratio": float(np.nanmean([r["rmse_ratio"] for r in rows])),
        **fm.summary(rows),
    }
    print(f"{name}: {json.dumps(result, ensure_ascii=False)}")
    return result, rows


def write_split_tables(output: Path, tables: dict[str, list[dict]]) -> None:
    """metrics_by_split.csv — каждая метрика по всем наборам; metrics_mean.csv — средние."""
    splits = list(tables)
    metrics = [r["metric"] for r in tables[splits[0]]]
    columns = ("mae", "mae_zero", "mae_ratio", "rmse", "rmse_zero", "rmse_ratio")
    rows = []
    for i, metric in enumerate(metrics):
        row = {"metric": metric}
        for s in splits:
            for c in columns:
                row[f"{s}:{c}"] = tables[s][i][c]
        rows.append(row)
    mean = {"metric": "СРЕДНЕЕ (отношения)"}
    for s in splits:
        for c in columns:
            values = np.array([r[f"{s}:{c}"] for r in rows], dtype=np.float64)
            mean[f"{s}:{c}"] = np.nanmean(values) if c.endswith("ratio") else np.nan
    fm.write_csv(output / "metrics_by_split.csv", rows + [mean])

    summary_rows = []
    for s in splits:
        r = tables[s]
        summary_rows.append(
            {
                "split": s,
                **fm.summary(r),
                "mean_rmse_ratio": np.nanmean([x["rmse_ratio"] for x in r]),
                "mean_changed_share": np.mean([x["changed_share"] for x in r]),
                "mean_predicted_change_share": np.mean([x["predicted_change_share"] for x in r]),
            }
        )
    fm.write_csv(output / "metrics_mean.csv", summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="папка запуска")
    parser.add_argument("--data", type=Path, default=None, help="по умолчанию — из run.json")
    parser.add_argument("--output", type=Path, default=None, help="новая папка; по умолчанию RUN/eval")
    parser.add_argument("--splits", nargs="+", default=["val", "test"], choices=["fit", "val", "test"])
    parser.add_argument("--backend", default=None, help="путь к .so бэкенда; по умолчанию KNP_CPU_BACKEND")
    parser.add_argument("--overwrite", action="store_true", help="разрешить запись в существующую папку")
    args = parser.parse_args()

    bundle = load_run(args.run)
    run = bundle["run"]
    data_dir = args.data or Path(run["data"])
    if not data_dir.exists():
        data_dir = Path("data/train_test_20-03")
    output = args.output or args.run / "eval"
    output.mkdir(parents=True, exist_ok=args.overwrite)

    if bundle["kind"] == "legacy_blifat":
        results, tables = {}, {}
        for name in args.splits:
            pairs, metrics = _legacy_pairs_for(name, data_dir, run, bundle["encoder"])
            if list(metrics) != run["metrics"] or list(bundle["code"].metrics) != run["metrics"]:
                raise ValueError(f"{name}: метрики данных не совпадают с метриками запуска")
            results[name], tables[name] = evaluate_legacy(
                name, pairs, metrics, bundle["code"], bundle["weights"], args.backend, output
            )
    elif bundle["kind"] in ("linear_baseline", "ann_hybrid"):
        results, tables = evaluate_non_snn_splits(args.splits, data_dir, bundle, output)
    else:
        results, tables = evaluate_altai_splits(args.splits, data_dir, bundle, args.backend, output)

    write_split_tables(output, tables)
    (output / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    mismatches_total = sum(
        (v.get("knp_vs_numpy_mismatched_spikes") or 0) for k, v in results.items() if not k.startswith("_")
    )
    if mismatches_total:
        print("ОШИБКА: спайки KNP и numpy расходятся", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
