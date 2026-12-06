#!/usr/bin/env python3
"""Summarize model-level eviction and each layer's saved curvature distribution."""

import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from kv_cache_experiment.comparison_utils import DEFAULT_RATIOS
from kv_cache_experiment.curvature_press import SavedCurvaturePress, global_curvature_indices


def count_eviction(scores, ratio):
    """Reuse evaluation selection and return each layer's kept/evicted counts."""
    indices = global_curvature_indices(scores, ratio)
    return [(kept.numel(), importance.numel() - kept.numel())
            for importance, kept in zip(scores, indices)]


def save_prompt_average(layers, ratios, totals, fraction_sums, prompt_count, output_dir):
    """Save mean counts and fractions, giving each prompt equal weight."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, MultipleLocator

    with (output_dir / "layer_summary_prompt_average.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "compression_ratio", "layer_id", "prompt_count", "mean_prompt_tokens",
            "mean_kept_tokens", "mean_evicted_tokens", "mean_eviction_fraction",
        ])
        writer.writeheader()
        for ratio in ratios:
            for offset, (layer, (kept, evicted)) in enumerate(zip(layers, totals[ratio])):
                writer.writerow(dict(
                    compression_ratio=ratio, layer_id=layer, prompt_count=prompt_count,
                    mean_prompt_tokens=(kept + evicted) / prompt_count,
                    mean_kept_tokens=kept / prompt_count,
                    mean_evicted_tokens=evicted / prompt_count,
                    mean_eviction_fraction=fraction_sums[ratio][offset] / prompt_count,
                ))
    figure = Figure(figsize=(11, 5.5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for ratio in ratios:
        axis.plot(layers, np.array(fraction_sums[ratio]) / prompt_count,
                  label=f"{ratio:.0%}", linewidth=1.8, marker="o", markersize=3)
    axis.set(title="Model-level eviction by layer — equal weight per prompt",
             xlabel="Layer", ylabel="Mean eviction fraction across prompts",
             xlim=(layers.start, layers.stop - 1), ylim=(0, 1.025))
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=13))
    axis.yaxis.set_major_locator(MultipleLocator(.1))
    axis.grid(alpha=.25)
    axis.legend(title="Compression rate", ncol=4, loc="upper center", bbox_to_anchor=(.5, -.14))
    figure.savefig(output_dir / "layer_eviction_fraction_prompt_average.png", dpi=180)
    figure.clear()
    figure.set_canvas(None)


def save_curvature_distribution(directory, layers, prompt_count, bounds, output_dir, bins):
    """Read one layer at a time and plot pooled curvature statistics and counts."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LogNorm
    from matplotlib.figure import Figure

    # Signed-log spacing shows the negative tail and the dense positive range.
    transformed = np.sign(bounds) * np.log1p(np.abs(bounds))
    edges = np.linspace(*transformed, bins + 1)
    edges = np.sign(edges) * np.expm1(np.abs(edges))
    edges[0], edges[-1] = bounds
    rows, histograms = [], []
    for layer in layers:
        values = np.fromfile(directory / f"layer_{layer:03d}.bin", dtype=np.float32)
        quantiles = np.quantile(values, [.05, .25, .5, .75, .95])
        rows.append(dict(
            finite_count=values.size, mean=float(values.mean(dtype=np.float64)),
            **dict(zip(("p05", "p25", "median", "p75", "p95"), quantiles)),
        ))
        histograms.append(np.histogram(values, bins=edges)[0])

    figure = Figure(figsize=(14, 9), layout="constrained")
    FigureCanvasAgg(figure)
    top, bottom = figure.subplots(2, 1, sharex=True)
    top.fill_between(layers, [r["p05"] for r in rows], [r["p95"] for r in rows],
                     color="#dbeafe", label="5–95%")
    top.fill_between(layers, [r["p25"] for r in rows], [r["p75"] for r in rows],
                     color="#93c5fd", label="25–75%")
    top.plot(layers, [r["median"] for r in rows], "o-", markersize=3, label="Median")
    top.plot(layers, [r["mean"] for r in rows], "--", label="Mean", color="#c2410c")
    top.set(ylabel="Raw curvature", title="Curvature across all prompts, by layer")
    top.grid(alpha=.2)
    top.legend(ncol=4)
    fractions = np.array(histograms, dtype=np.float64)
    fractions /= np.array([r["finite_count"] for r in rows])[:, None]
    heatmap = bottom.pcolormesh(
        np.arange(layers.start, layers.stop + 1) - .5, edges,
        np.ma.masked_equal(fractions.T, 0),
        norm=LogNorm(vmin=fractions[fractions > 0].min(), vmax=1), cmap="viridis",
    )
    bottom.set_yscale("symlog", linthresh=1)
    bottom.set(xlabel="Layer", ylabel="Raw curvature (symlog)",
               title="Full distribution: common bins, normalized within each layer")
    figure.colorbar(heatmap, ax=bottom, label="Fraction of finite tokens in bin")
    figure.suptitle(
        f"Minimum across finite heads · pooled over {prompt_count} prompts · token 0 excluded")
    figure.savefig(output_dir / "layer_curvature_distribution.png", dpi=160)
    figure.clear()
    figure.set_canvas(None)


def analyze_run(run_dir, ratios, output_dir, layer_start=None, layer_end=None, bins=100):
    """Stream one prompt at a time, retaining only reduced CPU token scores."""
    settings = json.loads((run_dir / "settings.json").read_text())
    start = settings["layer_start"] if layer_start is None else layer_start
    end = settings["layer_end"] if layer_end is None else layer_end
    if not settings["layer_start"] <= start < end <= settings["layer_end"]:
        raise ValueError("Requested layers must be covered by the saved curvature run")
    layers = range(start, end)
    scorer = SavedCurvaturePress(curvature_dir=run_dir, reduction="min")
    totals = {ratio: [[0, 0] for _ in layers] for ratio in ratios}
    fraction_sums = {ratio: [0.0 for _ in layers] for ratio in ratios}
    output_dir.mkdir(parents=True, exist_ok=True)
    layer_fields = ["compression_ratio", "layer_id", "total_tokens", "kept_tokens",
                    "evicted_tokens", "eviction_fraction"]
    bounds = [float("inf"), -float("inf")]
    with TemporaryDirectory(prefix="curvature_", dir=output_dir) as temporary:
        directory = Path(temporary)
        for prompt in range(settings["prompt_count"]):
            scorer.prompt_id = prompt
            length = settings["prompt_tokens"][prompt]
            scores = [scorer.reduce_curvature(scorer.load_curvature(layer, length)) for layer in layers]
            for layer, importance in zip(layers, scores):
                raw = -importance[1:]
                values = raw[torch.isfinite(raw)].numpy().astype(np.float32, copy=False)
                if values.size:
                    bounds[0] = min(bounds[0], float(values.min()))
                    bounds[1] = max(bounds[1], float(values.max()))
                with (directory / f"layer_{layer:03d}.bin").open("ab") as stream:
                    values.tofile(stream)
            for ratio in ratios:
                counts = count_eviction(scores, ratio)
                for offset, (kept, evicted) in enumerate(counts):
                    totals[ratio][offset][0] += kept
                    totals[ratio][offset][1] += evicted
                    fraction_sums[ratio][offset] += evicted / length
            del scores
            if (prompt + 1) % 10 == 0 or prompt + 1 == settings["prompt_count"]:
                print(f"Counted {prompt + 1}/{settings['prompt_count']} prompts", flush=True)
        save_curvature_distribution(directory, layers, settings["prompt_count"],
                                    bounds, output_dir, bins)

    with (output_dir / "layer_summary.csv").open("w", newline="") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=layer_fields)
        writer.writeheader()
        for ratio in ratios:
            for layer, (kept, evicted) in zip(layers, totals[ratio]):
                writer.writerow(dict(
                    compression_ratio=ratio, layer_id=layer, total_tokens=kept + evicted,
                    kept_tokens=kept, evicted_tokens=evicted,
                    eviction_fraction=evicted / (kept + evicted),
                ))
    save_prompt_average(layers, ratios, totals, fraction_sums, settings["prompt_count"], output_dir)
    metadata = dict(
        curvature_dir=str(run_dir.resolve()), method="curvature_min", curvature_ranking="model",
        compression_ratios=ratios, layer_ids=list(layers), prompt_count=settings["prompt_count"],
        budget="selected_layer_count * compute_n_kept(prompt_length, compression_ratio), per prompt",
        eviction_fraction="evicted / all original tokens in that layer, including protected token 0",
        summary="sum evicted tokens / sum original tokens across prompts (token weighted)",
        prompt_average="mean(evicted_tokens / prompt_length) across prompts; each prompt has equal weight",
        ties="earlier layer, then earlier token retained first",
        nonfinite="finite head minimum; token 0 protected (-inf curvature); undefined tokens evicted first (+inf curvature)",
        token_counts="layer/token positions; all KV heads share selection, so eviction fractions also describe KV memory",
        curvature_distribution="all prompts pooled per layer; finite min across heads; token 0 and undefined scores excluded",
        histogram=f"{bins} shared signed-log-spaced bins across the full finite curvature range; final bin includes right edge",
        statistics="exact pooled token statistics, not averages of prompt statistics",
    )
    (output_dir / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved total and prompt-average eviction summaries and plots to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curvature-dir", type=Path, required=True)
    parser.add_argument("--compression-ratios", default=DEFAULT_RATIOS)
    parser.add_argument("--prune-layer-start", type=int)
    parser.add_argument("--prune-layer-end", type=int, help="Exclusive")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bins", type=int, default=100, help="Shared curvature histogram bins")
    args = parser.parse_args()
    ratios = sorted(set(float(value) for value in args.compression_ratios.split(",")))
    if not ratios or any(not 0 < ratio < 1 for ratio in ratios):
        parser.error("Compression ratios must be in (0, 1), as in the main evaluation")
    if args.bins < 1:
        parser.error("--bins must be positive")
    torch.set_num_threads(1)
    analyze_run(args.curvature_dir, ratios,
                args.output_dir or args.curvature_dir / "analysis" / "model_eviction",
                args.prune_layer_start, args.prune_layer_end, args.bins)


if __name__ == "__main__":
    main()
