"""Reuse saved curvature scores with kvpress's prefill compression hooks."""

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F
import kvpress
from kvpress import PyramidKVPress, ScorerPress, SnapKVPress
from kvpress.utils import compute_n_kept, get_query_states
from transformers import QuantizedCache
from transformers.models.llama.modeling_llama import repeat_kv


CURVATURE_SCORE_METHODS = ("SnapKVPress", "PyramidKVPress", "ExpectedAttentionPress")
DIRECT_CURVATURE_METHODS = ("curvature_min", "curvature_second_min", "curvature_mean")


def pruning_layer_range(press, layer_count):
    return range(press.prune_layer_start,
                 layer_count if press.prune_layer_end is None else press.prune_layer_end)


def layer_range_forward_hook(press, hook, module, inputs, kwargs, output):
    """Leave caches outside the selected layer interval untouched."""
    if module.layer_idx in pruning_layer_range(press, module.config.num_hidden_layers):
        return hook(module, inputs, kwargs, output)
    return output


def model_window_attention(module, hidden_states, keys, window_size, position_embeddings):
    """Reconstruct SnapKV's window attention with the model's actual QK scale."""
    cos, sin = position_embeddings
    query = get_query_states(module, hidden_states[:, -window_size:],
                             (cos[:, -window_size:], sin[:, -window_size:]))
    key = repeat_kv(keys, query.shape[1] // keys.shape[1])
    weights = query @ key.transpose(-2, -1)
    weights.mul_(getattr(module, "scaling", module.head_dim ** -0.5))
    length = keys.shape[2]
    future = torch.arange(length, device=keys.device)[None, :] > torch.arange(
        length - window_size, length, device=keys.device,
    )[:, None]
    weights.masked_fill_(future, -torch.inf)
    return weights.softmax(dim=-1, dtype=torch.float32).to(query.dtype)[..., :-window_size]


@dataclass
class ModelScaledSnapKVPress(SnapKVPress):
    compute_window_attention = staticmethod(model_window_attention)


@dataclass
class SavedCurvaturePress(ScorerPress):
    curvature_dir: Path = Path(".")
    reduction: str = "min"
    prompt_id: int = 0
    curvature_provider: object = None
    prune_layer_start: int = 0
    prune_layer_end: int | None = None

    def load_curvature(self, layer_idx, length):
        path = Path(self.curvature_dir) / f"layer_{layer_idx:03d}" / f"prompt_{self.prompt_id:05d}.pt"
        record = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if record["token_count"] != length or record["query_index"] != length - 1:
            raise ValueError(f"Saved curvature does not match the inference prompt length: {path}")
        return record["curvature_scores"]["A"]

    def score(self, module, hidden_states, keys, values, attentions, kwargs):
        if self.curvature_provider is not None:
            curvature = self.curvature_provider(module, hidden_states, keys, values, attentions, kwargs)
        else:
            curvature = self.load_curvature(module.layer_idx, keys.shape[2])
        importance = self.reduce_curvature(curvature)
        return importance.to(keys.device).view(1, 1, -1).expand(keys.shape[:3])

    def reduce_curvature(self, curvature):
        finite = torch.isfinite(curvature)
        finite[:, 0] = False  # Token 0 has a protection sentinel, not a measured score.
        if self.reduction == "min":
            reduced = curvature.masked_fill(~finite, torch.inf).amin(dim=0)
        elif self.reduction == "second_min":
            reduced = (curvature.masked_fill(~finite, torch.inf).kthvalue(2, dim=0).values
                       if curvature.shape[0] >= 2 else torch.full_like(curvature[0], torch.inf))
        elif self.reduction == "mean":
            reduced = curvature.masked_fill(~finite, 0).sum(dim=0, dtype=torch.float64) / finite.sum(dim=0)
        else:
            raise ValueError(f"Unknown curvature reduction: {self.reduction}")
        # Remove highest raw curvature first by retaining the lowest curvature.
        # kvpress keeps the highest importance scores; undefined tokens are last.
        importance = (-reduced).masked_fill(~torch.isfinite(reduced), -torch.inf)
        importance[0] = torch.inf
        return importance


def global_curvature_indices(scores, ratio):
    """Rank layer/token pairs on CPU using the existing comparison's total budget."""
    layers, length = len(scores), scores[0].numel()
    n_kept = layers * compute_n_kept(length, ratio)
    # Stable ties prefer earlier layers, then earlier tokens; undefined scores are last.
    selected = torch.cat(scores).argsort(descending=True, stable=True)[:n_kept].sort().values
    counts = torch.bincount(selected // length, minlength=layers).tolist()
    return (selected % length).split(counts)


@dataclass
class GlobalCurvaturePress(SavedCurvaturePress):
    """Share one curvature budget across the selected pruning layers."""

    def post_init_from_model(self, model):
        self._scores, self._indices = [], None
        if any(getattr(layer.self_attn, "sliding_window", None) is not None
               or getattr(layer.self_attn, "is_sliding", False)
               for layer in model.model.layers[self.prune_layer_start:self.prune_layer_end]):
            raise NotImplementedError("Full-model curvature ranking requires full attention")

    def compress(self, module, hidden_states, keys, values, attentions, kwargs):
        if self.compression_ratio == 0:
            return keys, values
        selected_layers = pruning_layer_range(self, module.config.num_hidden_layers)
        length = keys.shape[2]
        if self.curvature_provider is None:
            if self._indices is None:
                # Map/reduce one file at a time; retain only one CPU score per token/layer.
                scores = [self.reduce_curvature(self.load_curvature(index, length)) for index in selected_layers]
                self._indices = global_curvature_indices(scores, self.compression_ratio)
        else:
            cache = kwargs["past_key_values"]
            if isinstance(cache, QuantizedCache):
                raise NotImplementedError("Online full-model curvature ranking requires an unquantized cache")
            curvature = self.curvature_provider(module, hidden_states, keys, values, attentions, kwargs)
            self._scores.append(self.reduce_curvature(curvature).cpu())
            if module.layer_idx != selected_layers.stop - 1:
                return keys, values
            # All scores are now available. Earlier caches are referenced in place, never copied.
            self._indices = global_curvature_indices(self._scores, self.compression_ratio)
            self._scores.clear()
            for index in selected_layers[:-1]:
                layer = cache.layers[index]
                indices = self._indices[index - selected_layers.start].to(layer.keys.device)
                layer.keys = layer.keys.index_select(2, indices)
                layer.values = layer.values.index_select(2, indices)
        indices = self._indices[module.layer_idx - selected_layers.start].to(keys.device)
        if module.layer_idx == selected_layers.stop - 1:
            self._indices = None
        return keys.index_select(2, indices), values.index_select(2, indices)


def curvature_method_score(press, scorer, module, hidden_states, keys, values, attentions, kwargs):
    """Replace attention importance, retaining the method's pooling/window or sink policy.

    Curvature supplies one aggregated score per head/token.
    """
    scores = scorer.score(module, hidden_states, keys, values, attentions, kwargs)
    if isinstance(press, SnapKVPress):
        assert hidden_states.shape[1] > press.window_size, "Prompt must exceed the SnapKV window"
        scores = scores[..., :-press.window_size]
        finite = torch.isfinite(scores)
        pooling = dict(kernel_size=press.kernel_size, padding=press.kernel_size // 2, stride=1)
        pooled = F.avg_pool1d(scores.masked_fill(~finite, 0), **pooling)
        counts = F.avg_pool1d(finite.to(scores.dtype), **pooling)
        scores = (pooled / counts.clamp_min(torch.finfo(scores.dtype).tiny)).masked_fill(~finite, -torch.inf)
        scores = F.pad(scores, (0, press.window_size), value=torch.finfo(scores.dtype).max)
        scores[..., 0] = torch.inf
        return scores
    # ExpectedAttention's predicted attention is replaced by curvature importance.
    # Softmax supplies nonnegative weights before its optional value-norm scaling.
    assert keys.shape[2] > press.n_sink, "Prompt must exceed the sink-token count"
    n_sink = max(1, press.n_sink)
    scores = scores[..., n_sink:].softmax(dim=-1)
    scores = scores.masked_fill(~torch.isfinite(scores), 0)
    if press.use_vnorm:
        scores = (scores + press.epsilon) * values[..., n_sink:, :].norm(dim=-1)
    scores = F.pad(scores, (n_sink, 0), value=torch.finfo(scores.dtype).max)
    scores[..., 0] = torch.inf
    return scores


@dataclass
class BudgetMatchedPyramidKVPress(PyramidKVPress):
    """Keep PyramidKV's layer allocation, correcting rounding to an exact total."""

    compute_window_attention = staticmethod(model_window_attention)
    prune_layer_start: int = 0
    prune_layer_end: int | None = None

    def get_layer_budget(self, module, q_len):
        if getattr(self, "_budget_length", None) != q_len:
            layers = len(pruning_layer_range(self, module.config.num_hidden_layers))
            config = SimpleNamespace(num_hidden_layers=layers)
            budgets = [
                super(BudgetMatchedPyramidKVPress, self).get_layer_budget(
                    SimpleNamespace(config=config, layer_idx=index), q_len,
                )
                for index in range(layers)
            ]
            remaining = layers * compute_n_kept(q_len, self.compression_ratio) - sum(budgets)
            while remaining:
                step = 1 if remaining > 0 else -1
                indices = range(layers) if step > 0 else range(layers - 1, -1, -1)
                for index in indices:
                    budget = budgets[index]
                    if 1 <= budget + step <= q_len:
                        budgets[index] += step
                        remaining -= step
                        if not remaining:
                            break
            self._budget_length, self._budgets = q_len, budgets
        return self._budgets[module.layer_idx - self.prune_layer_start]


def make_press(method, ratio, curvature_dir=".", *, score_source="native", curvature_reduction="mean",
               curvature_provider=None, curvature_ranking="layer",
               prune_layer_start=0, prune_layer_end=None, **kwargs):
    """Create the same prefill-only methods in both comparison entry points."""
    if method in DIRECT_CURVATURE_METHODS:
        if curvature_ranking not in ("layer", "model"):
            raise ValueError(f"Unknown curvature ranking: {curvature_ranking}")
        cls = GlobalCurvaturePress if curvature_ranking == "model" else SavedCurvaturePress
        press = cls(compression_ratio=ratio, curvature_dir=Path(curvature_dir),
                    reduction=method.removeprefix("curvature_"),
                    curvature_provider=curvature_provider, **kwargs)
    else:
        if method == "PyramidKVPress":
            cls = BudgetMatchedPyramidKVPress
        elif method == "SnapKVPress":
            cls = ModelScaledSnapKVPress
        else:
            cls = getattr(kvpress, method)
        if cls.forward_hook is not kvpress.BasePress.forward_hook:
            raise ValueError(f"{method} does not use prefill-only compression")
        press = cls(compression_ratio=ratio, **kwargs)
    if score_source == "curvature" and method in CURVATURE_SCORE_METHODS:
        press.curvature_scorer = SavedCurvaturePress(
            curvature_dir=Path(curvature_dir), reduction=curvature_reduction,
            curvature_provider=curvature_provider,
        )
        press.score = partial(curvature_method_score, press, press.curvature_scorer)
    press.prune_layer_start, press.prune_layer_end = prune_layer_start, prune_layer_end
    if prune_layer_start != 0 or prune_layer_end is not None:
        press.forward_hook = partial(layer_range_forward_hook, press, press.forward_hook)
    return press
