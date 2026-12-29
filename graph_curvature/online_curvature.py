"""Calculate selected-query curvature from the live prefill, before KV compression."""

from contextlib import contextmanager
from pathlib import Path

import torch
from kvpress.utils import get_query_states

from graph_curvature.curvature_utils.cal_curvature_A import compute_a_curvature
from graph_curvature.curvature_utils.curv_analysis_utils import _summarize_curvatures, save_a_curvature
from graph_curvature.curvature_utils.curv_dtype_utils import curvature_torch_dtype
from graph_curvature.model_utils import build_a_layer_cache
from graph_curvature.token_feature_utils import token_feature_beta


class OnlineCurvature:
    def __init__(self, model, settings, output_dir):
        self.model, self.settings = model, settings
        self.output_dir = Path(output_dir)
        self.prompt_id = 0
        self.projection = None
        self.beta = None
        if any(getattr(layer.self_attn, "sliding_window", None) is not None
               for layer in model.model.layers):
            raise NotImplementedError("Online curvature requires full attention, not sliding-window attention")

    @contextmanager
    def capture(self, prompt_length):
        """Retain only the current layer's selected queries; ignore decoding."""
        last_k = self.settings.get("last_k", 1)
        def record_layer_input(module, inputs, kwargs):
            hidden = inputs[0] if inputs else kwargs["hidden_states"]
            if hidden.shape[1] == prompt_length:
                self.beta = token_feature_beta(
                    hidden[0], use_beta=self.settings.get("use_beta", 1),
                    normalization=self.settings.get("beta_normalization", "minmax"),
                    temperature=self.settings.get("beta_temperature", 1.0),
                )

        def record_projection(module, inputs, output):
            if inputs[0].shape[1] == prompt_length and self.projection is None:
                dtype = curvature_torch_dtype()
                self.projection = (
                    inputs[0][:, -last_k:].detach().to(device="cpu", dtype=dtype, copy=True),
                    output[:, -last_k:].detach().to(device="cpu", dtype=dtype, copy=True),
                )

        layers = self.model.model.layers[self.settings.get("prune_layer_start", 0):
                                         self.settings.get("prune_layer_end")]
        handles = [layer.self_attn.o_proj.register_forward_hook(record_projection)
                   for layer in layers]
        handles.extend(layer.register_forward_pre_hook(record_layer_input, with_kwargs=True)
                       for layer in layers)
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()
            self.projection = None
            self.beta = None

    @torch.no_grad()
    def __call__(self, module, hidden_states, keys, values, attentions, kwargs):
        """Use the native, uncompressed layer cache and actual O-projection output."""
        cos, sin = kwargs["position_embeddings"]
        last_k = self.settings.get("last_k", 1)
        query = get_query_states(module, hidden_states[:, -last_k:], (cos[:, -last_k:], sin[:, -last_k:]))
        batch, kv_heads, length, dim = keys.shape
        groups = query.shape[1] // kv_heads
        rows = query.shape[-2]
        # Broadcast GQA groups instead of copying the full key cache across heads.
        logits = query.reshape(batch, kv_heads, groups, rows, dim) @ keys.unsqueeze(2).transpose(-2, -1)
        logits = logits.reshape(batch, kv_heads * groups, rows, length)
        logits.mul_(getattr(module, "scaling", dim ** -0.5))
        if rows > 1:
            query_positions = torch.arange(length - rows, length, device=keys.device)
            future = torch.arange(length, device=keys.device)[None, :] > query_positions[:, None]
            logits.masked_fill_(future, -torch.inf)
        if self.settings.get("attention_softmax", 1):
            attention = logits.softmax(dim=-1, dtype=torch.float32).to(query.dtype)
        else:
            attention = logits.masked_fill_(~torch.isfinite(logits), 0)
        dtype = curvature_torch_dtype()
        attn_out, projected = self.projection
        self.projection = None
        operations = {
            "beta": self.beta,
            "layer_input": hidden_states.detach().to(device="cpu", dtype=dtype),
            # V values only supply the head dimensions; copy selected rows only.
            "v_proj": values[:, :, -last_k:].detach().to(device="cpu", dtype=dtype, copy=True)
                .transpose(1, 2).reshape(batch, rows, -1),
            "A": attention.cpu(), "Att_out": attn_out, "o_proj": projected,
        }
        self.beta = None
        del logits, query, attention
        layer_cache = build_a_layer_cache(self.model, module.layer_idx, self.settings["compute_device"])
        curvature, metrics = compute_a_curvature(
            operations, layer_cache, alpha=self.settings["alpha"],
            device=self.settings["compute_device"], workers=self.settings["workers"],
            normalize_cost=self.settings.get("normalize_cost", 0),
            query_aggregation=self.settings.get("query_aggregation", "attention_mean"),
        )
        if self.settings["save_curvature"]:
            metrics["curvature"] = _summarize_curvatures(curvature)
            path = self.output_dir / f"layer_{module.layer_idx:03d}" / f"prompt_{self.prompt_id:05d}.pt"
            save_a_curvature(path, module.layer_idx, self.prompt_id, operations, curvature, metrics)
        print(f"Online curvature: prompt={self.prompt_id} layer={module.layer_idx}", flush=True)
        return curvature
