#!/usr/bin/env python3
"""Log every token's layer features using the model's native forward pass, without curvature."""

import argparse
from functools import partial
from itertools import islice
import json
import os
from pathlib import Path
import sys

REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from graph_curvature.token_feature_utils import BETA_BASE, write_token_feature_report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tokenizer-path")
    parser.add_argument("--cache-dir", default=str(REPO_DIR / "llm_weights"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--prompt", help="One literal prompt, tokenized without a chat template")
    source.add_argument("--prompt-file", type=Path, help="UTF-8 text containing one complete prompt")
    source.add_argument("--task", help="Use rendered lm-eval test prompts; default: longbench_lcc")
    parser.add_argument("--prompt-index", type=int, default=0, help="First zero-based task document index")
    parser.add_argument("--num-samples", type=int, help="Number of task prompts; defaults to the complete test set")
    parser.add_argument("--max-length", type=int, help="Optional explicit prompt token cap")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    parser.add_argument("--block-size", type=int, default=128, help="CPU row-block size for statistics and pairwise summaries")
    parser.add_argument("--report", choices=("features", "beta"), default="features",
                        help="Write feature summaries or only beta statistics and its token-index curve")
    parser.add_argument("--use-beta", type=int, choices=(0, 1), default=1)
    parser.add_argument("--beta-normalization", choices=("none", "minmax", "softmax", "exp"), default="minmax")
    parser.add_argument("--beta-temperature", type=float, default=1.0,
                        help="Positive softmax temperature: softmax(beta / temperature)")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for name in ("block_size", "cpu_threads", "max_length", "num_samples"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.prompt_index < 0:
        parser.error("--prompt-index must be nonnegative")
    if not 0 < args.beta_temperature < float("inf"):
        parser.error("--beta-temperature must be positive and finite")
    return args


def iter_prompts(args):
    """Stream the same test-doc order and rendering used by the curvature runner."""
    if args.prompt is not None:
        yield 0, args.prompt
        return
    if args.prompt_file is not None:
        yield 0, args.prompt_file.read_text(encoding="utf-8")
        return
    from lm_eval.tasks import TaskManager
    task_name = args.task or "longbench_lcc"
    task = TaskManager().load([task_name])["tasks"][task_name]
    stop = None if args.num_samples is None else args.prompt_index + args.num_samples
    count = 0
    for index, doc in enumerate(islice(task.test_docs(), args.prompt_index, stop), args.prompt_index):
        yield index, task.doc_to_text(doc)
        count += 1
    if not count:
        raise ValueError(f"No document {args.prompt_index} in {task_name}")


@torch.no_grad()
def collect_token_features(model, tokens, output_dir, device="cpu", block_size=128,
                           report_writer=write_token_feature_report):
    """Log decoder inputs before normalization, using one native prefill pass."""
    output_dir = Path(output_dir)
    token_count = tokens["input_ids"].shape[1]
    base = model.model
    handles = []

    def hooks(layer_id):
        def record_layer_input(module, inputs, kwargs):
            module.to(device)
            hidden = inputs[0] if inputs else kwargs["hidden_states"]
            report_writer(output_dir / f"layer_{layer_id:03d}_input.txt",
                          hidden[0], block_size)

        def finish_layer(module, inputs, output):
            module.to("cpu")
            print(f"Saved layer {layer_id}: {token_count} tokens", flush=True)

        return record_layer_input, finish_layer

    # Embeddings/rotary/norm and one decoder layer occupy GPU memory; no logits or KV cache.
    try:
        for name, module in base.named_children():
            if name != "layers":
                module.to(device)
        for layer_id, layer in enumerate(base.layers):
            record, finish = hooks(layer_id)
            handles.append(layer.register_forward_pre_hook(record, with_kwargs=True))
            handles.append(layer.register_forward_hook(finish))
        base(**{key: value.to(device) for key, value in tokens.items()}, use_cache=False,
             output_attentions=False, output_hidden_states=False, return_dict=True)
    finally:
        for handle in handles:
            handle.remove()
        base.to("cpu")
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()


def main():
    args = parse_args()
    report_writer = write_token_feature_report
    if args.report == "beta":
        from graph_curvature.beta_statistics_utils import write_beta_statistics_report
        report_writer = partial(write_beta_statistics_report, use_beta=args.use_beta,
                                normalization=args.beta_normalization, temperature=args.beta_temperature)
    torch.set_num_threads(args.cpu_threads)
    set_seed(args.seed)
    # Avoid mixing reports from different prompts/settings on a repeated invocation.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    options = dict(cache_dir=args.cache_dir, local_files_only=args.local_files_only,
                   trust_remote_code=args.trust_remote_code)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path or args.model_path, **options)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=args.dtype, low_cpu_mem_usage=True,
        attn_implementation="sdpa", **options,
    ).eval()
    settings = vars(args) | {"output_dir": str(args.output_dir),
                             "prompt_file": str(args.prompt_file) if args.prompt_file else None,
                             "task": args.task or ("longbench_lcc" if args.prompt is None and args.prompt_file is None else None),
                             "resolved_model_dtype": str(model.dtype),
                             "statistics_dtype": "float32", "attention_implementation": "sdpa",
                             "feature_source": "decoder_layer_input_before_input_layernorm",
                             "forward_passes_per_prompt": 1, "stage": "prefill", "prompt_count": 0}
    if args.report == "beta":
        settings["beta_base"] = BETA_BASE
        settings["beta_include_token0"] = True
    del settings["prompt"]  # Literal prompt text is stored once in prompt_NNNNN/prompt.txt.
    args.output_dir.joinpath("settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    for index, prompt in iter_prompts(args):
        tokens = tokenizer(prompt, return_tensors="pt", truncation=args.max_length is not None,
                           max_length=args.max_length)
        directory = args.output_dir / f"prompt_{index:05d}"
        directory.mkdir()
        directory.joinpath("prompt.txt").write_text(prompt, encoding="utf-8")
        prompt_settings = {"prompt_index": index, "token_ids": tokens["input_ids"][0].tolist(),
                           "token_count": tokens["input_ids"].shape[1]}
        directory.joinpath("settings.json").write_text(json.dumps(prompt_settings, indent=2) + "\n")
        print(f"Prefill prompt {index}: {prompt_settings['token_count']} tokens", flush=True)
        collect_token_features(model, tokens, directory, args.device, args.block_size,
                               report_writer=report_writer)
        settings["prompt_count"] += 1
        args.output_dir.joinpath("settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        del tokens
    label = "Beta statistics" if args.report == "beta" else "Token feature"
    print(f"{label} reports: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
