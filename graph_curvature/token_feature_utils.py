"""CPU, blockwise token-feature summaries; no curvature or model mutations."""

from pathlib import Path

import torch


def token_feature_statistics(features, block_size=128):
    """Summarize [tokens, features] in float32; median averages the middle pair."""
    mean = features.mean(dim=-1)
    norm = torch.linalg.vector_norm(features, dim=-1)
    median = torch.cat([
        features[start:start + block_size].quantile(0.5, dim=-1)
        for start in range(0, len(features), block_size)
    ])
    return {"mean": mean, "median": median, "l2_norm": norm}


def token_relationship_summary(features, metric, block_size=128):
    """Summarize unique other-token pairs with O(block_size * tokens) storage.

    Cosine compares directions; Pearson centers each token across its features.
    Both are undefined for zero-norm vectors. Euclidean uses original magnitudes.
    Self-pairs and undefined/nonfinite pairs are excluded. Return only the
    count, minimum, maximum, mean, and extremal token pairs; no per-token
    scores are retained. Pair indices are zero-based.
    """
    count = len(features)
    is_similarity = metric != "euclidean"
    if metric == "pearson":
        vectors = features - features.mean(dim=-1, keepdim=True)
    elif metric == "cosine":
        vectors = features.clone()
    elif metric == "euclidean":
        vectors = features
    else:
        raise ValueError(f"Unknown metric: {metric}")
    if is_similarity:
        norms = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
        valid = norms[:, 0] > 0
        vectors.div_(norms.clamp_min_(torch.finfo(vectors.dtype).tiny))

    pair_count = 0
    total = 0.0
    minimum, maximum = float("inf"), float("-inf")
    min_pair = max_pair = None
    positions = torch.arange(count)
    for start in range(0, count, block_size):
        end = min(start + block_size, count)
        if is_similarity:
            pairs = (vectors[start:end] @ vectors[start:].T).clamp_(-1, 1)
            pairs.masked_fill_(~valid[None, start:], torch.nan)
            pairs.masked_fill_(~valid[start:end, None], torch.nan)
        else:
            # Direct differences avoid cancellation for nearly identical large vectors.
            pairs = torch.cdist(vectors[start:end], vectors[start:], p=2,
                                compute_mode="donot_use_mm_for_euclid_dist")
        pairs.masked_fill_(positions[None, start:] <= positions[start:end, None], torch.nan)
        finite = torch.isfinite(pairs)
        values = pairs[finite]
        if values.numel():
            pair_count += values.numel()
            total += values.sum(dtype=torch.float64).item()
            del values
            pairs.masked_fill_(~finite, torch.inf)
            block_min = pairs.min().item()
            if block_min < minimum:
                minimum = block_min
                row, column = divmod(pairs.argmin().item(), pairs.shape[1])
                min_pair = (start + row, start + column)
            pairs.masked_fill_(~finite, -torch.inf)
            block_max = pairs.max().item()
            if block_max > maximum:
                maximum = block_max
                row, column = divmod(pairs.argmax().item(), pairs.shape[1])
                max_pair = (start + row, start + column)
    if not pair_count:
        minimum = maximum = float("nan")
    return {"count": pair_count, "min": minimum, "max": maximum,
            "mean": total / pair_count if pair_count else float("nan"),
            "min_pair": min_pair, "max_pair": max_pair}


def save_token_feature_figure(path, stats):
    """Plot token summaries together, including mean/L2 views without token 0."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    path = Path(path)
    figure = Figure(figsize=(16, 10), layout="constrained")
    FigureCanvasAgg(figure)
    try:
        axes = figure.subplot_mosaic([
            ["mean", "mean_without_0"],
            ["l2_norm", "l2_norm_without_0"],
            ["median", "median"],
        ])
        for name, key, label, start in (
            ("mean", "mean", "Mean", 0),
            ("mean_without_0", "mean", "Mean", 1),
            ("l2_norm", "l2_norm", "L2 norm", 0),
            ("l2_norm_without_0", "l2_norm", "L2 norm", 1),
            ("median", "median", "Median", 0),
        ):
            axis = axes[name]
            positions = range(start, len(stats[key]))
            axis.plot(positions, stats[key][start:].numpy(), linewidth=0.8, marker=".", markersize=2)
            axis.set_title(f"{label} — {'excluding token 0' if start else 'all tokens'}")
            axis.set_ylabel(label)
            axis.set_xlabel("Token index (zero-based)")
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.set_xlim(start - 0.5, max(start, len(stats[key]) - 1) + 0.5)
            if not len(positions):
                axis.text(0.5, 0.5, "No tokens after token 0", ha="center", transform=axis.transAxes)
            axis.grid(alpha=0.25)
        figure.suptitle(f"{path.parent.name} / {path.stem}")
        with path.open("xb") as stream:
            figure.savefig(stream, format="png", dpi=150)
    finally:
        figure.clear()
        figure.set_canvas(None)


@torch.no_grad()
def write_token_feature_report(path, features, block_size=128):
    """Write one layer-level summary and a figure, without per-token tables."""
    features = features.detach().to(device="cpu", dtype=torch.float32)
    stats = token_feature_statistics(features, block_size)
    relationships = {
        metric: token_relationship_summary(features, metric, block_size)
        for metric in ("cosine", "pearson", "euclidean")
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(f"{path.stem}: layer input summary\n\n")
        stream.write(f"This layer receives {len(features)} tokens, each with {features.shape[-1]} feature coordinates, before input normalization.\n")
        stream.write("All text statistics include token 0. Token indices are zero-based positions in the prompt, not vocabulary IDs.\n")
        stream.write("For tied extrema, one matching token or token pair is shown.\n\n")
        for key, label in (("mean", "Token feature means"), ("median", "Token feature medians"),
                           ("l2_norm", "Token L2 norms")):
            values = stats[key]
            stream.write(f"{label} (one value per token, computed across feature coordinates):\n")
            stream.write(f"  minimum = {values.min().item():.6g}; token_index = {values.argmin().item()}\n")
            stream.write(f"  maximum = {values.max().item():.6g}; token_index = {values.argmax().item()}\n")
            stream.write(f"  median_across_tokens = {values.quantile(0.5).item():.6g}\n")
            stream.write(f"  mean_across_tokens = {values.mean().item():.6g}\n\n")
        energy = stats["l2_norm"].double().square()
        total_energy = energy.sum().item()
        stream.write(f"\nCombined feature magnitude (Frobenius norm of the token-feature matrix): {total_energy ** 0.5:.6g}.\n")
        if total_energy:
            stream.write(f"The largest token (token_index = {energy.argmax().item()}) contributes "
                         f"{100 * energy.max().item() / total_energy:.3g}% of total squared magnitude.\n")
        else:
            stream.write("All input feature vectors are zero.\n")
        stream.write("Magnitude concentration alone does not measure causal importance.\n\n")
        stream.write("Relationships across distinct token feature vectors (each unordered pair counted once; no self-pairs).\n")
        stream.write("Each minimum/maximum is one pair's value; the mean averages all defined pairs.\n\n")
        for metric, label, explanation in (
            ("cosine", "Cosine similarity",
             "Dot product divided by the two vector L2 norms. Range [-1, 1]: +1 = same direction, 0 = orthogonal, -1 = opposite directions; ignores magnitude."),
            ("pearson", "Pearson correlation",
             "Cosine similarity after subtracting each token's mean across feature coordinates. Range [-1, 1]: +1 = matching centered patterns, 0 = no linear correlation, -1 = opposite centered patterns."),
            ("euclidean", "Euclidean distance",
             "L2 norm of the difference between two token vectors. Range [0, infinity): 0 = identical vectors; larger = farther apart; includes magnitude differences."),
        ):
            result = relationships[metric]
            stream.write(f"{label}:\n  {explanation}\n")
            if result["count"]:
                stream.write(f"  minimum = {result['min']:.6g}; token_pair = {result['min_pair']}\n")
                stream.write(f"  maximum = {result['max']:.6g}; token_pair = {result['max_pair']}\n")
                stream.write(f"  mean_across_pairs = {result['mean']:.6g}\n")
                stream.write(f"  defined_pair_count = {result['count']}\n\n")
            else:
                stream.write("  No defined other-token pairs.\n\n")
        stream.write("Undefined/nonfinite pairs are excluded; zero-vector cosine and constant-vector Pearson are undefined.\n")
        stream.write("The matching PNG contains mean, median, and L2 norm for all tokens, plus mean and L2 norm excluding token 0.\n")
    save_token_feature_figure(path.with_suffix(".png"), stats)
