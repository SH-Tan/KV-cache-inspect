"""Compact A-curvature summaries for individual prompts and saved layer scores."""

from pathlib import Path

import numpy as np
import torch

from .curv_attention_utils import aggregate_attention_rows


def empty_cost_statistics():
    return {'sum': 0.0, 'count': 0, 'm2': 0.0, 'min': float('inf'), 'max': -float('inf')}


def merge_cost_statistics(total, stats):
    """Pool centered sums of squares, including variation between group means."""
    n, m = total['count'], stats['count']
    if not m:
        return
    if n:
        delta = stats['sum'] / m - total['sum'] / n
        total['m2'] += delta * delta * (n * m / (n + m))
    for key in ('sum', 'count', 'm2'):
        total[key] += stats[key]
    total['min'] = min(total['min'], stats['min'])
    total['max'] = max(total['max'], stats['max'])


def finite_cost_statistics(values, chunk_size=65536):
    """Accumulate finite costs in float64 with bounded temporary memory."""
    values = np.asarray(values).reshape(-1)
    stats = empty_cost_statistics()
    for start in range(0, values.size, chunk_size):
        chunk = values[start:start + chunk_size]
        finite = chunk[np.isfinite(chunk)].astype(np.float64, copy=False)
        if finite.size:
            total = float(finite.sum())
            low, high = float(finite.min()), float(finite.max())
            finite -= total / finite.size
            merge_cost_statistics(stats, dict(sum=total, count=finite.size, min=low, max=high,
                                              m2=float(np.square(finite, out=finite).sum())))
    return stats


def neighbor_cost_statistics(costs, frequencies, chunk_size=65536):
    """Count each finite projection edge once per retained neighbor occurrence."""
    active = np.flatnonzero(frequencies)
    indices = torch.as_tensor(active, device=costs.device)
    weights = torch.as_tensor(frequencies[active], device=costs.device)
    stats = empty_cost_statistics()
    blocks = []
    rows = max(1, chunk_size // costs.shape[1])
    for start in range(0, len(active), rows):
        weight = weights[start:start + rows]
        block = costs.index_select(0, indices[start:start + rows]).double()
        finite = torch.isfinite(block)
        low = block.masked_fill(~finite, torch.inf).amin()
        high = block.masked_fill(~finite, -torch.inf).amax()
        block.masked_fill_(~finite, 0)
        total = (block.sum(dim=1) * weight).sum()
        count = (finite.sum(dim=1) * weight).sum()
        block.sub_(total / count.clamp_min(1)).masked_fill_(~finite, 0).square_()
        m2 = (block.sum(dim=1) * weight).sum()
        blocks.append(torch.stack((total, count, m2, low, high)))
    # Transfer only five scalars per block, synchronizing CUDA once.
    if blocks:
        for total, count, m2, low, high in torch.stack(blocks).tolist():
            merge_cost_statistics(stats, dict(sum=total, count=int(count), m2=m2, min=low, max=high))
    return stats


def _summarize_curvatures(curvature):
    """Summarize measured curvatures including token 0, excluding undefined scores."""
    values = curvature.detach().cpu().numpy() if torch.is_tensor(curvature) else np.asarray(curvature)
    finite = values[np.isfinite(values)]
    return {
        'total_edges': int(values.size),
        'finite_edges': int(finite.size),
        'min_curvature': float(finite.min()) if finite.size else float('nan'),
        'max_curvature': float(finite.max()) if finite.size else float('nan'),
        'negative_curvature': int((finite < 0).sum()),
        'zero_curvature': int((finite == 0).sum()),
        'positive_curvature': int((finite > 0).sum()),
    }


def _summarize_beta(beta):
    """Summarize actual curvature multipliers, including token 0."""
    values = beta
    return {
        'sum': values.sum(dtype=torch.float64).item(), 'count': values.numel(),
        'min': values.min().item() if values.numel() else float('nan'),
        'max': values.max().item() if values.numel() else float('nan'),
    }


def _write_metrics(stream, metrics, curvature_summary):
    beta = metrics['beta']
    mean = beta['sum'] / beta['count'] if beta['count'] else float('nan')
    stream.write(f'beta_mean: {mean:.8g}\n')
    for name in ('min', 'max'):
        value = beta[name] if beta['count'] else float('nan')
        stream.write(f'beta_{name}: {value:.8g}\n')
    for part in ('prev', 'cur', 'next'):
        stats = metrics['costs'][part]
        count = stats['count']
        for name, key in (('mean', 'sum'), ('variance', 'm2'), ('min', 'min'), ('max', 'max')):
            value = stats[key] if count else float('nan')
            if count and name in ('mean', 'variance'):
                value /= count
            stream.write(f'{part}_cost_{name}: {value:.8g}\n')
    count = metrics['edge_evaluations']
    for part in ('in', 'out'):
        mean = metrics[f'{part}_neighbor_sum'] / count if count else float('nan')
        stream.write(f'mean_len({part}_neigh): {mean:.8g}\n')
    for name, value in curvature_summary.items():
        stream.write(f'{name}: {value}\n')


def rank_a_curvature(curvature):
    """Rank raw curvature descending (not importance); undefined entries are -1."""
    finite = torch.isfinite(curvature)
    ranking = torch.argsort(
        curvature.masked_fill(~finite, -torch.inf), dim=-1, descending=True, stable=True,
    )
    return ranking.masked_fill(~finite.gather(-1, ranking), -1)


def save_a_curvature(path, layer_id, prompt_id, operations, curvature, metrics):
    """Write the same score format from offline calculation and online prefill."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    token_count = operations['layer_input'].shape[1]
    query_count = operations['A'].shape[-2]
    query_aggregation = metrics.get('query_aggregation', 'attention_mean')
    torch.save({
        "layer_id": layer_id, "prompt_id": prompt_id,
        "token_count": token_count, "query_index": token_count - 1,
        "query_start_index": token_count - query_count,
        "query_count": query_count, "query_aggregation": query_aggregation,
        "attention_scores": aggregate_attention_rows(operations['A'], query_aggregation)[0].contiguous(),
        **({"attention_rows": operations['A'][0].contiguous()} if query_count > 1 else {}),
        "curvature_scores": {"A": curvature},
        "curvature_ranking": rank_a_curvature(curvature), "metrics": metrics,
    }, path)


def write_curvature_summary(log_path, prompt_tokens, prompt_records, prompt_ids=None):
    """Keep curvature summaries per prompt; pool only costs, neighbor stats, and counts."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    overall = {
        'beta': {'sum': 0.0, 'count': 0, 'min': float('inf'), 'max': -float('inf')},
        'costs': {part: empty_cost_statistics() for part in ('prev', 'cur', 'next')},
        'edge_evaluations': 0, 'in_neighbor_sum': 0, 'out_neighbor_sum': 0,
    }
    with log_path.open('w', encoding='utf-8') as stream:
        stream.write(f'prompt_count: {len(prompt_tokens)}\n')
        stream.write(f'total_token_length: {sum(prompt_tokens)}\n')
        stream.write(f'prompt_token_lengths: {prompt_tokens}\n')
        stream.write('beta_statistics: include token 0\n')
        if prompt_ids is None:
            prompt_ids = range(len(prompt_tokens))
        for sample_idx, tokens, record in zip(prompt_ids, prompt_tokens, prompt_records):
            stream.write(f'\nprompt {sample_idx}:\ntoken_length: {tokens}\n')
            _write_metrics(stream, record, record.get('curvature', {}))
            beta = record['beta']
            for key in ('sum', 'count'):
                overall['beta'][key] += beta[key]
            if beta['count']:
                overall['beta']['min'] = min(overall['beta']['min'], beta['min'])
                overall['beta']['max'] = max(overall['beta']['max'], beta['max'])
            for part, stats in record['costs'].items():
                merge_cost_statistics(overall['costs'][part], stats)
            for key in ('edge_evaluations', 'in_neighbor_sum', 'out_neighbor_sum'):
                overall[key] += record[key]
        stream.write('\noverall:\n')
        counts = {
            name: sum(record['curvature'][name] for record in prompt_records)
            for name in ('total_edges', 'finite_edges', 'negative_curvature',
                         'zero_curvature', 'positive_curvature')
        } if all('curvature' in record for record in prompt_records) else {}
        _write_metrics(stream, overall, counts)
    return log_path
