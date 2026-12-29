#!/usr/bin/env python3
"""Compare pruning intervals for each method in a LongBench evaluation directory."""

import argparse
from pathlib import Path

from plot_evaluation_comparison import load_report, plt
from matplotlib.backends.backend_pdf import PdfPages


def load_curves(evaluation):
    curves = {}
    reference = None
    for path in sorted(evaluation.glob("*/comparison.json")):
        settings, cases = load_report(path)
        if reference is None:
            reference = settings
            baseline = cases[("baseline", 0.0)]
        for key in ("task", "model", "prompt_count", "seed", "generation", "curvature_dir"):
            if settings[key] != reference[key]:
                raise ValueError(f"Evaluation settings differ: {key} in {path}")
        if cases[("baseline", 0.0)] != baseline:
            raise ValueError(f"Baseline differs in {path}")
        bounds = settings["prune_layer_start"], settings["prune_layer_end"]
        for (method, ratio), score in cases.items():
            if method == "baseline":
                continue
            # Ranking affects direct curvature only. Score replacement affects presses only.
            panel, source = "", "native"
            if method in settings["curvature_ranking_methods"]:
                panel = settings["curvature_ranking"].capitalize() + " ranking"
            elif method in settings["curvature_score_methods"]:
                source = "curvature_" + settings["curvature_score_reduction"]
            series = curves.setdefault(method, {}).setdefault(panel, {})
            points = series.setdefault((source, bounds), {})
            if ratio in points and points[ratio] != score:
                raise ValueError(f"Conflicting {method} score at {ratio} in {path}")
            points[ratio] = score
    if not curves:
        raise ValueError(f"No evaluation curves in {evaluation}")
    return reference, baseline, curves


def plot_comparisons(evaluation):
    settings, baseline, curves = load_curves(evaluation)
    output = evaluation / "plots" / "prune_layers"
    output.mkdir(parents=True, exist_ok=True)
    task = settings["task"].removeprefix("longbench_").upper()
    ylabel = "LCC code similarity (%)" if task == "LCC" else "LongBench score (%)"
    bounds = sorted({interval for panels in curves.values() for series in panels.values()
                     for _, interval in series})
    markers = "os^DvPX"
    with PdfPages(output / "comparison_prune_layers.pdf") as pdf:
        for method, panels in curves.items():
            name = method.removesuffix("Press")
            fig, axes = plt.subplots(1, len(panels), sharey=True, squeeze=False,
                                     figsize=(9 + 4 * (len(panels) - 1), 5), layout="constrained")
            legend = {}
            for ax, (panel, series) in zip(axes.flat, sorted(panels.items())):
                for (source, interval), points in sorted(series.items(), reverse=True):
                    i = bounds.index(interval)
                    label = f"[{interval[0]}, {interval[1]})"
                    if not panel:
                        label += f" · {source}"
                    ratios = sorted(points)
                    line, = ax.plot(ratios, [points[r] for r in ratios], color=f"C{i % 10}",
                                    marker=markers[i % len(markers)], linewidth=2,
                                    markerfacecolor="auto" if source == "native" else "white",
                                    linestyle="-" if source == "native" else "--")
                    legend[label] = line
                legend[f"Uncompressed ({baseline:.2f}%)"] = ax.axhline(
                    baseline, color="#666666", linestyle=":", linewidth=1.5)
                ax.set(title=panel, xticks=sorted({r for points in series.values() for r in points}))
                ax.grid(alpha=0.2)
            axes[0, 0].set_ylabel(ylabel)
            axes[0, -1].legend(legend.values(), legend.keys(), title="Pruned layers [start, end)",
                               loc="upper left", bbox_to_anchor=(1, 1), handlelength=3.5, frameon=False)
            fig.suptitle(f"LongBench {task} · {name} · {settings['prompt_count']} prompts", fontsize=15)
            fig.supxlabel("KV removal ratio within the selected layers")
            fig.savefig(output / f"comparison_{name}.png", dpi=180)
            pdf.savefig(fig)
            plt.close(fig)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    plot_comparisons(parser.parse_args().evaluation)
