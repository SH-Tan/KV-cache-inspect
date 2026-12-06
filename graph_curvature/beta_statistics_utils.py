"""Beta-only reports from native decoder inputs; no curvature calculation."""

from pathlib import Path

import torch

from graph_curvature.token_feature_utils import token_feature_beta


def save_beta_figure(path, beta):
    """Plot every computed beta against its original zero-based token index."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    path = Path(path)
    figure = Figure(figsize=(12, 4), layout="constrained")
    FigureCanvasAgg(figure)
    try:
        axis = figure.subplots()
        axis.plot(range(len(beta)), beta.numpy(), linewidth=0.8,
                  marker=".", markersize=2)
        axis.set(title=f"{path.parent.name} / {path.stem}: beta (including token 0)",
                 xlabel="Token index (zero-based)", ylabel="Beta")
        axis.set_ylim(bottom=0)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=0.25)
        if not len(beta):
            axis.text(0.5, 0.5, "No tokens", ha="center",
                      transform=axis.transAxes)
        with path.open("xb") as stream:
            figure.savefig(stream, format="png", dpi=150)
    finally:
        figure.clear()
        figure.set_canvas(None)


@torch.no_grad()
def write_beta_statistics_report(path, features, block_size=128, *, use_beta=True,
                                 normalization="minmax", temperature=1.0):
    """Log beta mean/min/max and its curve, keeping only one CPU value per token."""
    beta = token_feature_beta(features, block_size, use_beta=use_beta,
                              normalization=normalization, include_token0=True,
                              temperature=temperature)
    values = beta
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(f"{path.stem}: beta summary\n\n")
        stream.write(f"token_count = {len(beta)}\nbeta_count = {values.numel()}\n")
        stream.write("Source: raw decoder layer input before input normalization.\n")
        stream.write(f"use_beta = {int(use_beta)}; beta_normalization = {normalization}\n")
        stream.write(f"beta_temperature = {temperature}\n")
        description = ("Beta disabled: multiplier 1 for all tokens." if not use_beta else {
            "none": "Float32 token L2 norms divided by their sum, without further normalization.",
            "softmax": "Float32 token L2 norms divided by their sum, then softmax(beta / temperature) across all tokens.",
            "exp": "Float32 token L2 norms divided by their sum, then exp(beta), without sum normalization.",
            "minmax": "Float32 L2 norms divided by their sum, then min-max normalized; "
                      "minimum floored at 1e-4; equal norms use 1.",
        }[normalization])
        stream.write(description + "\n")
        stream.write("Token 0 is included in the beta calculation, statistics, and curve. "
                     "Token indices are zero-based prompt positions.\n\n")
        if values.numel():
            stream.write(f"mean = {values.mean().item():.9g}\n")
            stream.write(f"min = {values.min().item():.9g}; token_index = {values.argmin().item()}\n")
            stream.write(f"max = {values.max().item():.9g}; token_index = {values.argmax().item()}\n")
        else:
            stream.write("mean = nan\nmin = nan\nmax = nan\nNo tokens.\n")
        stream.write(f"\nToken index vs beta curve: {path.with_suffix('.png').name}\n")
    save_beta_figure(path.with_suffix(".png"), beta)
