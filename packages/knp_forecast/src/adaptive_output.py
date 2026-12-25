"""One-tick spike-triggered threshold adaptation for a frozen Pure AltAI export."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil

import numpy as np

import altai_hardware as ah
import forecast_metrics as fm
from evaluate_forecaster import load_run, _decode_learned_numpy
from forecast_data import load_split, encode_split


def adapt_output(spec: ah.AltAINetworkSpec, rank: int) -> ah.AltAINetworkSpec:
    """Reuse an existing weight magnitude at each output, smallest first."""
    pop = spec.population(spec.output_pop)
    ah.validate_output_adaptation(spec)
    if not 1 <= rank <= 4:
        raise ValueError("Expected rank 1 to 4")
    levels = [set() for _ in range(pop.n_neurons)]
    for proj in spec.projections:
        if proj.src_pop == pop.name:
            raise ValueError("Expected a feedforward output without existing feedback")
        if proj.dst_pop == pop.name:
            for post, weight in zip(proj.post, proj.weight):
                levels[post].add(abs(int(weight)))
    if any(not row or len(row) > 4 for row in levels):
        raise ValueError("Expected one to four incoming weight magnitudes per output")
    beta = np.array([sorted(row)[min(rank, len(row)) - 1] for row in levels])
    idx = np.arange(pop.n_neurons)
    feedback = ah.AltAIProjectionSpec("output_adaptation", pop.name, pop.name, idx, idx, -beta, delay=1)
    return replace(spec, projections=[*spec.projections, feedback])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    bundle = load_run(args.source)
    if bundle["kind"] != "pure_altai" or "dec_weights" not in bundle:
        parser.error("Expected Pure AltAI with a learned decoder")
    run = bundle["run"]
    train = load_split(Path(run["data"]), "train")
    inputs = encode_split(bundle["encoder"], train)
    start, stop = run["rows"]["val"]
    val = slice(start, stop - 1)
    scores = {}
    best = None
    for rank in range(1, 5):
        spec = adapt_output(bundle["spec"], rank)
        spikes, stats = ah.simulate_altai_network(spec, inputs)
        if not stats["within_16bit_potential"]:
            raise OverflowError("16-bit potential range exceeded")
        pred = _decode_learned_numpy(spikes[val], bundle["code"], bundle["dec_weights"])
        score = fm.summary(fm.error_rows(train.metrics, train.deltas[val], pred))
        scores[rank] = score["mean_mae_ratio"]
        print(rank, scores[rank], flush=True)
        if not np.isfinite(scores[rank]):
            raise ValueError("Non-finite validation error")
        if best is None or scores[rank] < scores[best[0]]:
            best = rank, spec, stats, score

    rank, spec, stats, score = best
    audit = ah.audit_altai_network(spec)
    result = {k: run[k] for k in ("data", "metrics", "rows", "n_inputs", "n_leaky_hidden", "n_outputs")}
    result.update(branch="pure_altai_adaptive_output", source_run=str(args.source),
                  adaptation={"delay": 1, "rank": rank, "val_mae_ratios": scores},
                  altai_audit=audit, train_sim_stats=stats, val_numpy=score)
    args.output.mkdir(parents=True)
    for name in ("encoder.json", "output_code.json", "decoder_weights.npz"):
        shutil.copyfile(args.source / name, args.output / name)
    ah.save_altai_spec(spec, args.output / "altai_spec.npz")
    (args.output / "run.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
