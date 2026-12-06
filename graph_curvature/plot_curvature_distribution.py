#!/usr/bin/env python3
"""Plot token index versus saved curvature for random prompts at every layer."""

import argparse
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch


def reduce_curvature_heads(curvature):
    """Reduce [heads, tokens] using finite scores; second minimum counts ties."""
    finite = np.isfinite(curvature)
    counts = finite.sum(axis=0)
    mean = np.full(curvature.shape[1], np.nan)
    np.divide(np.sum(curvature, axis=0, where=finite, dtype=np.float64), counts,
              out=mean, where=counts > 0)
    ordered = np.where(finite, curvature, np.inf)
    second = np.full(curvature.shape[1], np.nan)
    if curvature.shape[0] >= 2:
        ordered.partition((0, 1), axis=0)
        second[:] = ordered[1]
        second[counts < 2] = np.nan
    minimum = ordered[0].copy()
    minimum[counts == 0] = np.nan
    return minimum, second, mean


def plot_curvature_distribution(record, output, yscale="linear", linthresh=0.1):
    """Preserve every token position after token 0, without smoothing or binning."""
    curvature = record["curvature_scores"]["A"].detach().numpy()[:, 1:]
    profiles = reduce_curvature_heads(curvature)
    positions = np.arange(1, curvature.shape[1] + 1)
    figure, axes = plt.subplots(3, 1, figsize=(16, 9), sharex=True, layout="constrained")
    try:
        for axis, values, title, color in zip(
            axes, profiles,
            ("Minimum across heads", "Second minimum across heads", "Mean across finite heads"),
            ("#8c3b8c", "#e69f00", "#2a8c68"),
        ):
            axis.plot(positions, values, color=color, linewidth=0.6)
            axis.set_title(title, loc="left")
        for axis in axes:
            if yscale == "symlog":
                axis.set_yscale("symlog", linthresh=linthresh)
            axis.set_ylabel("Curvature" + (" (symlog)" if yscale == "symlog" else ""))
            axis.axhline(0, color="#94a3b8", linewidth=0.5)
            axis.grid(alpha=0.2)
            axis.set_xlim(0.5, max(1, curvature.shape[1]) + 0.5)
        axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True))
        axes[-1].set_xlabel("Token index (zero-based original prompt position; token 0 excluded)")
        if not positions.size:
            axes[0].text(0.5, 0.5, "No tokens after token 0", ha="center", transform=axes[0].transAxes)
        figure.suptitle(
            f"Layer {record['layer_id']:03d} · prompt {record['prompt_id']:05d} · "
            f"{curvature.shape[1]:,} tokens after token 0\n"
            "Raw signed curvature; undefined values are gaps; each panel has its own y-axis range.",
            fontsize=13,
        )
        with matplotlib.rc_context({"path.simplify": False}):
            figure.savefig(output, dpi=160)
    finally:
        figure.clear()
        plt.close(figure)


def select_prompts(layer_dirs, count, seed):
    """Sample without replacement from prompt IDs available in every layer."""
    common = None
    for layer in layer_dirs:
        prompts = {int(path.stem.removeprefix("prompt_")) for path in layer.glob("prompt_*.pt")}
        common = prompts if common is None else common & prompts
    return sorted(random.Random(seed).sample(sorted(common), count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Dataset directory containing layer_*/prompt_*.pt")
    parser.add_argument("--num-prompts", type=int, default=2)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--yscale", choices=("linear", "symlog"), default="linear")
    parser.add_argument("--linthresh", type=float, default=0.1, help="Linear threshold for symlog")
    parser.add_argument("--output-dir", type=Path, help="Default: RUN_DIR/analysis/curvature_distribution")
    args = parser.parse_args()
    if args.num_prompts < 1 or args.linthresh <= 0:
        parser.error("--num-prompts and --linthresh must be positive")
    layers = sorted(path for path in args.run_dir.glob("layer_[0-9][0-9][0-9]") if path.is_dir())
    if not layers:
        parser.error("No layer directories found")
    try:
        prompts = select_prompts(layers, args.num_prompts, args.seed)
    except ValueError:
        parser.error("Not enough prompts present in every layer for --num-prompts")
    output = args.output_dir or args.run_dir / "analysis" / "curvature_distribution"
    output.mkdir(parents=True, exist_ok=True)
    selection = {"run_dir": str(args.run_dir.resolve()), "seed": args.seed,
                 "prompt_ids": prompts, "layer_ids": [int(layer.name.split("_")[1]) for layer in layers],
                 "yscale": args.yscale, "linthresh": args.linthresh, "excluded_token_indices": [0]}
    (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    torch.set_num_threads(1)
    print(f"Selected prompts {prompts} with seed {args.seed}; {len(layers)} layers", flush=True)
    for prompt in prompts:
        directory = output / f"prompt_{prompt:05d}"
        directory.mkdir(exist_ok=True)
        for index, layer in enumerate(layers):
            record = torch.load(layer / f"prompt_{prompt:05d}.pt",
                                map_location="cpu", weights_only=True, mmap=True)
            plot_curvature_distribution(record, directory / f"{layer.name}_curvature.png",
                                        args.yscale, args.linthresh)
            del record
            if (index + 1) % 10 == 0 or index + 1 == len(layers):
                print(f"Prompt {prompt:05d}: saved {index + 1}/{len(layers)} layers", flush=True)
    print(f"Saved {len(prompts) * len(layers)} curvature profiles to {output}", flush=True)


if __name__ == "__main__":
    main()
