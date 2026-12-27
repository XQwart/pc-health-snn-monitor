"""Train the hybrid v2 host CNN as a five-class baseline on the March M100 folds."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from altai_hardware import load_altai_spec, simulate_altai_network
from audit_homeostatic_inputs import bounds, raw_splits, targets
from encoder_skip import BASE, MEM, encode, encoder
from evaluate_hybrid10 import summary
from hybrid_model import HybridAltAINetV2, build_hybrid_inputs
from multitick_head import load_data
from temporal_combined import predict as predict_joint
from temporal_cv import FOLDS, SEEDS
from temporal_joint_gain import KEYS
from temporal_report import collect, compare
from torch import nn

BATCH = 64
WINDOW = 16
N_METRICS = 84
N_CLASSES = 5
MODELS = ("joint_gain", "cnn84")


class CNNClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = HybridAltAINetV2(window=WINDOW, n_input_metrics=N_METRICS)
        self.head = nn.Linear(N_METRICS * self.encoder.f_m, N_CLASSES)

    def forward(self, x):
        return self.head(self.encoder.encode_host_raw(x).flatten(1))


def dataset(raw, limits, scale, fill):
    # Start each period with an empty history, including on the first val minute.
    a, b = limits
    values = raw.values[a:b]
    y = targets(values, raw.metrics)
    x = build_hybrid_inputs(values[:-1], scale, fill, np.arange(len(y)), window=WINDOW)
    return torch.from_numpy(x), torch.from_numpy(y)


def epoch_indices(y):
    # Two passes over class 0, eight over each of the rarer heating classes.
    zero = torch.where(y == 0)[0]
    heating = torch.where(y > 0)[0]
    for _ in range(2):
        for part in zero[torch.randperm(len(zero))].tensor_split(4):
            ids = torch.cat((part, heating))
            yield ids[torch.randperm(len(ids))]


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(batch).argmax(1) for batch in x.split(BATCH)]).numpy()


def train(fit, cal, seed):
    torch.manual_seed(seed)
    model = CNNClassifier()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    x, y = fit
    scores = []
    best = None
    for ids in epoch_indices(y):
        model.train()
        counts = torch.bincount(y[ids], minlength=N_CLASSES)
        weight = counts.float().clamp_min(1).rsqrt()
        loss_fn = nn.CrossEntropyLoss(weight=weight)
        for batch in ids.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
        score = summary(predict(model, cal[0]), cal[1].numpy())["macro_f1"]
        if not scores or score > max(scores):
            best = copy.deepcopy(model.state_dict())
        scores.append(score)
        print(f"  epoch {len(scores)} cal {score:.4f}", flush=True)
    model.load_state_dict(best)
    return model, {"epoch": int(np.argmax(scores)) + 1, "cal_macro_f1": scores}


def normalization(raw, limits):
    stop = limits["fit"][1]
    scale = np.maximum(np.quantile(abs(raw.deltas[: stop - 1]), 0.90, axis=0), 1e-3)
    fill = np.median(raw.values[:stop], axis=0)
    return scale, fill


def run_fold(raw, fold, out):
    limits = bounds(fold, raw.rows, 0)
    scale, fill = normalization(raw, limits)
    fit = dataset(raw, limits["fit"], scale, fill)
    cal = dataset(raw, limits["cal"], scale, fill)
    for seed in SEEDS:
        print(f"{fold}/seed{seed}", flush=True)
        model, history = train(fit, cal, seed)
        root = out / fold / f"seed{seed}"
        root.mkdir(parents=True, exist_ok=True)
        (root / "cal.json").write_text(json.dumps(history, indent=2) + "\n")
        torch.save(
            {
                "state_dict": model.state_dict(),
                "metrics": raw.metrics,
                "d_mad": torch.tensor(scale),
                "v_fill": torch.tensor(fill),
                "window": WINDOW,
            },
            root / "model.pt",
        )


def replay(raw, fold, split, limits, scale, fill, out, reference):
    """Run both frozen models from the original measurements with a fresh history."""
    a, b = limits[split]
    x, labels = dataset(raw, (a, b), scale, fill)
    y = labels.numpy()
    ts = raw.timestamps[a : b - 1]
    direct = encode(encoder(fold), slice(None), raw.values[a : b - 1], raw.metrics)
    memory, _ = simulate_altai_network(
        load_altai_spec(BASE / fold / "memory.npz"), direct
    )
    archived, expected = load_data(MEM / fold / "ordinal", split)
    np.testing.assert_array_equal(memory, archived[: len(y)])
    np.testing.assert_array_equal(y, expected[: len(y)])

    model = CNNClassifier()
    predictions = []
    for seed in SEEDS:
        run = Path(fold) / f"seed{seed}"
        ckpt = torch.load(out / run / "model.pt", map_location="cpu", weights_only=True)
        if ckpt["metrics"] != raw.metrics or ckpt["window"] != WINDOW:
            raise ValueError(f"{run}: incompatible CNN inputs")
        np.testing.assert_array_equal(ckpt["d_mad"].numpy(), scale)
        np.testing.assert_array_equal(ckpt["v_fill"].numpy(), fill)
        model.load_state_dict(ckpt["state_dict"])
        cnn = predict(model, x)
        with np.load(reference / run / "parameters.npz") as params:
            joint = predict_joint(memory, tuple(params[k] for k in KEYS))
        if split == "val":
            with np.load(reference / run / "val.npz") as z:
                np.testing.assert_array_equal(ts, z["ts"])
                np.testing.assert_array_equal(y, z["y"])
                np.testing.assert_array_equal(joint, z["joint_gain"])
        np.savez_compressed(
            out / run / f"{split}.npz", ts=ts, y=y, cnn84=cnn, joint_gain=joint
        )
        predictions.append(np.stack((joint, cnn)))
    print(f"{fold}/{split}: {len(y)} windows, {len(SEEDS)} seeds", flush=True)
    return y, np.stack(predictions)


def evaluate(raw, test, out, reference):
    for fold in FOLDS:
        limits = bounds(fold, raw.rows, test.rows)
        scale, fill = normalization(raw, limits)
        replay(raw, fold, "val", limits, scale, fill, out, reference)
    periods, data = collect(raw, out, MODELS)
    scores = compare(data, MODELS)
    # Only the last fold has a historical test in the original protocol.
    limits = bounds("f60", raw.rows, test.rows)
    scale, fill = normalization(raw, limits)
    historical = replay(test, "f60", "test", limits, scale, fill, out, reference)
    test_scores = compare([historical], MODELS)
    result = {
        "periods": periods,
        "scores": scores,
        "test": {
            "fold": "f60",
            "windows": len(historical[0]),
            "support": np.bincount(historical[0], minlength=N_CLASSES).tolist(),
            "scores": test_scores,
        },
    }
    (out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    for split, results in (("val", scores), ("test", test_scores)):
        for name, s in results.items():
            print(f"{split} {name}: {s['primary']:.4f} ± {s['sd']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("runs/temporal_cv19"))
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    raw, test = raw_splits(args.data)
    if len(raw.metrics) != N_METRICS:
        raise ValueError("Expected 84 M100 metrics")
    if not args.evaluate_only:
        for fold in FOLDS:
            run_fold(raw, fold, args.output)
    evaluate(raw, test, args.output, args.reference)


if __name__ == "__main__":
    main()
