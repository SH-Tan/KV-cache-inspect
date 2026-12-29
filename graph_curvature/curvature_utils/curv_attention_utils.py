import numpy as np
import torch

from graph_curvature.curvature_utils.curv_dtype_utils import curvature_torch_dtype
from graph_curvature.curvature_utils.curv_tensor_utils import _min_plus_torch


def _get_a_head_dims(operations):
    """Return query/V head counts and head width, checking the GQA layout."""
    v_hidden_dim = operations["v_proj"].shape[-1]
    attn_out_hidden_dim = operations["Att_out"].shape[-1]
    num_q_heads = operations["A"].shape[1]

    assert attn_out_hidden_dim % num_q_heads == 0
    head_dim = attn_out_hidden_dim // num_q_heads
    assert v_hidden_dim % head_dim == 0

    num_v_heads = v_hidden_dim // head_dim
    assert num_q_heads % num_v_heads == 0
    return num_q_heads, num_v_heads, head_dim


def _attention_costs(attention, device="cpu"):
    costs = attention.detach().to(
        device=device, dtype=curvature_torch_dtype(), copy=True,
    ).abs_().reciprocal_()
    # Invalid coefficients are absent edges, never NaN/zero-cost shortcuts.
    return costs.masked_fill_(~torch.isfinite(costs) | (costs <= 0), torch.inf)


def aggregate_attention_rows(attention, query_aggregation):
    """Keep [batch, heads, tokens]; means exclude zero attention entries."""
    if attention.shape[-2] == 1:
        return attention[..., 0, :]
    if query_aggregation == "attention_max":
        return attention.amax(dim=-2).to(dtype=curvature_torch_dtype())
    counts = attention.count_nonzero(dim=-2).clamp_min_(1)
    return attention.sum(dim=-2, dtype=curvature_torch_dtype()).div_(counts)


def _get_a_head_costs(operations, device="cpu"):
    """Return selected-row attention costs, their CPU array, and valid-head mask."""
    head_costs = _attention_costs(operations["A"][0, :, 0], device=device)
    head_costs_np = head_costs.cpu().numpy()
    valid_heads = np.isfinite(head_costs_np)
    return head_costs, head_costs_np, valid_heads


def _normalize_a_head_costs(costs, valid_heads, prev_stats, next_stats):
    """Scale the private CPU copy once so path costs and OT use identical edges."""
    if not prev_stats['count'] or not next_stats['count'] or not valid_heads.any():
        return
    target_mean = (prev_stats['sum'] / prev_stats['count'] +
                   next_stats['sum'] / next_stats['count']) / 2
    if target_mean > 0:
        current_mean = costs.mean(where=valid_heads, dtype=np.float64)
        np.multiply(costs, target_mean / current_mean, out=costs, dtype=np.float64)
        # Underflowed edges must not become zero-cost shortcuts.
        costs[costs == 0] = np.inf
        np.isfinite(costs, out=valid_heads)


def _build_a_head_path_costs(
    prev_dist, next_dist, head_costs, head_dim,
    prev_active, next_active, chunk_k=256, chunk_p=256,
):
    """Exact sparse min-plus DP for fixed neighbors: A→O, then X→A→O.

    Each A output has exactly one V-feature source. Reduce over the repeated
    query heads first, then perform min-plus with the active input neighbors.
    Reduce features to head sets only at the boundaries, after complete paths
    have been composed. Infinite edges never block alternative finite paths.
    """
    num_v_heads = prev_dist.shape[1] // head_dim
    repeat = head_costs.numel() // num_v_heads
    device = prev_dist.device
    next_active = torch.as_tensor(next_active, dtype=torch.long, device=device)
    next_cost = next_dist[:, next_active]
    next_cost.add_(head_costs.repeat_interleave(head_dim).unsqueeze(1))
    curr_to_next = next_cost.reshape(
        num_v_heads, repeat, head_dim, next_active.numel(),
    ).amin(dim=1).reshape(prev_dist.shape[1], next_active.numel())
    del next_cost

    prev_active = torch.as_tensor(prev_active, dtype=torch.long, device=device)
    prev_cost = prev_dist[prev_active]
    prev_to_next = _min_plus_torch(
        prev_cost, curr_to_next, chunk_k=chunk_k, chunk_p=chunk_p,
    )
    prev_to_source = prev_cost.reshape(
        prev_active.numel(), num_v_heads, head_dim,
    ).amin(dim=-1)
    source_to_next = curr_to_next.reshape(
        num_v_heads, head_dim, len(next_active),
    ).amin(dim=1)
    return (prev_to_next.cpu().numpy(), prev_to_source.cpu().numpy(),
            source_to_next.cpu().numpy())
