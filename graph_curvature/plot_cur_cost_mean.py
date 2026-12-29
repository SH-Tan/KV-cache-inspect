#!/usr/bin/env python3
"""Plot cur_cost_mean by layer, giving every prompt equal weight."""

import argparse
from pathlib import Path
import re
import statistics

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


def read_prompt_costs(path):
    """Read per-prompt costs from a layer summary, excluding its overall block."""
    text = path.read_text().split("\noverall:", 1)[0]
    return [float(value) for value in re.findall(r"^cur_cost_mean:\s*(\S+)", text, re.MULTILINE)]


def plot_dataset(dataset):
    rows = []
    for path in sorted((dataset / "analysis").glob("layer_*_A_summary.txt")):
        costs = read_prompt_costs(path)
        rows.append(dict(layer_id=int(path.name.split("_")[1]),
                         prompt_count=len(costs), cur_cost_mean=statistics.fmean(costs)))
    output = dataset / "analysis"
    figure = Figure(figsize=(11, 5.5), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.plot([row["layer_id"] for row in rows], [row["cur_cost_mean"] for row in rows],
              color="#2563eb", linewidth=1.8, marker="o", markersize=4)
    axis.set(title=f"{dataset.name} · cur_cost_mean averaged equally across prompts",
             xlabel="Layer index", ylabel="Mean cur_cost_mean across prompts",
             xlim=(rows[0]["layer_id"], rows[-1]["layer_id"]))
    axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=13))
    axis.grid(alpha=.25)
    path = output / "cur_cost_mean_by_layer.png"
    figure.savefig(path, dpi=180)
    figure.clear()
    figure.set_canvas(None)
    print(f"Saved {path} ({len(rows)} layers)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path, help="Run containing longbench_* datasets")
    args = parser.parse_args()
    for dataset in sorted(args.run_root.glob("longbench_*")):
        plot_dataset(dataset)


if __name__ == "__main__":
    main()
