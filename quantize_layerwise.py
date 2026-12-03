#!/usr/bin/env python3
"""Single-GPU layer-sequential calibration of routed-expert input amaxes.

Built for GLM-5.3-Flash fine-tunes (model_type glm5_next) headed for the
Local Inference Lab ModelOpt MIXED_PRECISION layout, where the only quantity
that needs activations is the static NVFP4 input scale of each routed-expert
projection in layers 3-44. Weight scales, MXFP8 and MTP are data-free and are
produced by tools/build_glm5_next_mixed_checkpoint.py.

Pipeline:
  1. Render + tokenize every calibration sample (text, tool-calling, images).
  2. Build the model on meta, materialize embed/vision/norm/lm_head on cuda:0.
  3. mtq.quantize(..., forward_loop=LayerwiseCalibrator.run): each decoder
     layer is loaded once per RAM-sized chunk of samples, every sample is run
     through it at batch 1 (no padding ever reaches an amax), and hidden states
     live in host RAM between layers.
  4. Post-process input amaxes (unhit experts, floors, gate/up tie) and save.

Example:
    CUDA_VISIBLE_DEVICES=0 python quantize_layerwise.py \\
        --model glm_steam_320b --model-dir /nvme/GLM-Steam-BF16 \\
        --calib-config configs/calib_glm_steam_320b.toml \\
        --save-amax /nvme/amax/glm_steam_input_amax.safetensors \\
        --amax-checkpoint /nvme/amax/glm_steam_calib_state.safetensors \\
        --spill-dir /nvme/spill --spill-every 8
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import inspect
import json
import os
import re
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

import torch

from layerwise_calib import (
    CheckpointReader,
    Glm5NextKeyMapper,
    LayerwiseCalibrator,
    LayerwiseOptions,
    ModuleMaterializer,
    Sample,
)
from models import AVAILABLE_MODELS, load_config
from quant_cfg import apply_quant_overrides, expand_enable_overrides

ROUTED_INPUT_Q_RE = re.compile(
    r"^model\.language_model\.layers\.(?P<layer>\d+)\.mlp\.experts\."
    r"(?P<proj>gate_proj|up_proj|down_proj)\.(?P<expert>\d+)\.input_quantizer$"
)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=AVAILABLE_MODELS)
    ap.add_argument("--model-dir", required=True, help="Dequantized BF16 checkpoint directory.")
    ap.add_argument("--calib-config", required=True, help="TOML with [[dataset]] entries (path, max_len, limit, multimodal).")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--save-amax", help="Output: post-processed routed-expert input amaxes (required unless --samples-only).")
    ap.add_argument("--amax-checkpoint", default=None, help="Live calibrator state, rewritten after every layer.")
    ap.add_argument("--chunk-gib", type=float, default=360.0,
                    help="Host RAM for hidden states per chunk. GLM-5.3 uses 32 KiB/token, so 360 GiB ~ 11.8M tokens.")
    ap.add_argument("--spill-dir", default=None, help="NVMe dir for resumable hidden-state snapshots.")
    ap.add_argument("--spill-every", type=int, default=8, help="Snapshot every N layers (0 = never).")
    ap.add_argument("--resume", action="store_true", help="Resume from the newest snapshot in --spill-dir.")
    ap.add_argument("--chat-template-kwargs", default='{"reasoning_effort": "high", "clear_thinking": false}',
                    help="JSON passed to apply_chat_template. Default matches the LIL glm53 serving preset.")
    ap.add_argument("--max-image-tokens", type=int, default=2048, help="Per-image visual token cap.")
    ap.add_argument("--w13-floor-ratio", type=float, default=0.75,
                    help="Raise gate/up input amaxes below this x the layer's expert median. Every expert "
                         "reads the same normalized hidden stream; NVIDIA's qualified GLM-5.3 checkpoint has "
                         "none below 0.80x. Under-estimates clip A4 prefill; over-estimates cost little.")
    ap.add_argument("--w2-floor-ratio", type=float, default=0.2,
                    help="Same for down_proj inputs, which genuinely differ per expert "
                         "(NVIDIA's lowest is 0.22x the layer median).")
    ap.add_argument("--allow-torch-kda", action="store_true",
                    help="Permit the pure-PyTorch KDA fallback (tests only; orders of magnitude slower).")
    ap.add_argument("--limit-samples", type=int, default=None, help="Use only the first N samples (smoke tests).")
    ap.add_argument("--inline-think-split", choices=("last", "first"), default="last",
                    help="Where a final assistant turn with several </think> is split: 'last' renders exactly "
                         "as GLM's template does; 'first' reproduces builds before 46334e6, only to resume a "
                         "calibration started with them (a resume needs the same samples).")
    ap.add_argument("--max-layers", type=int, default=None, help="Stop after N layers (equivalence tests).")
    ap.add_argument("--dump-hidden", default=None, help="Save every sample's final hidden state (equivalence tests, small runs).")
    ap.add_argument("--samples-only", action="store_true",
                    help="Render and tokenize every calibration sample (CPU, no weights, no GPU), "
                         "print per-file counts and exit. Validates a prebuilt calibration set.")
    ap.add_argument("--processor-dir", default=None,
                    help="Tokenizer/processor/chat-template directory (default: --model-dir).")
    ap.add_argument("--samples-report", default=None,
                    help="Write per-file sample/token counts as JSON.")
    ap.add_argument("--min-used-fraction", type=float, default=None,
                    help="Fail if any [[dataset]] yields fewer than this fraction of its rows "
                         "(after its limit) as samples, e.g. images skipped as too long.")
    ap.add_argument("--device", default="cuda:0", help=argparse.SUPPRESS)
    ap.add_argument("--no-quantize", action="store_true",
                    help="Skip mtq.quantize (plain BF16 replay; with --dump-hidden for equivalence tests).")
    args = ap.parse_args()
    if not args.save_amax and not (args.samples_only or args.no_quantize):
        ap.error("--save-amax is required")
    return args


# ---------------------------------------------------------------------------
# Environment checks.
# ---------------------------------------------------------------------------

def check_kernels(allow_torch_kda: bool):
    have_fla = importlib.util.find_spec("fla") is not None
    if have_fla:
        try:
            from fla.ops.kda import chunk_kda  # noqa: F401
        except Exception as exc:  # pragma: no cover - depends on install
            have_fla = False
            print(f"  fla is installed but fla.ops.kda.chunk_kda failed to import: {exc}")
    if not have_fla and not allow_torch_kda:
        raise SystemExit(
            "flash-linear-attention (fla) with fla.ops.kda is required: without it transformers runs "
            "GLM-5.3's KDA layers through a Python-loop reference implementation that is far too slow "
            "for calibration. `uv pip install flash-linear-attention`, or pass --allow-torch-kda for tests."
        )
    print(f"  KDA kernels: {'fla' if have_fla else 'PyTorch reference (slow)'}")
    if importlib.util.find_spec("causal_conv1d") is None:
        print("  causal_conv1d not installed: conv falls back to F.conv1d (fine for prefill-only calibration)")


# ---------------------------------------------------------------------------
# Samples.
# ---------------------------------------------------------------------------

def load_datasets(path, data_dir):
    with open(path, "rb") as f:
        spec = tomllib.load(f)
    datasets = spec.get("dataset", [])
    if not datasets:
        raise SystemExit(f"No [[dataset]] entries in {path}")
    for ds in datasets:
        if not os.path.isabs(ds["path"]):
            ds["path"] = os.path.join(data_dir, ds["path"])
    return datasets


def _media_path(ref, dataset_path, data_dir):
    p = Path(ref).expanduser()
    if p.is_absolute():
        return p
    for cand in (Path(data_dir) / p, Path(dataset_path).parent / p, Path.cwd() / p):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"image {ref} not found relative to {data_dir} or {Path(dataset_path).parent}")


def build_samples(datasets, processor, model_forward_params, template_kwargs, max_image_tokens, data_dir, limit,
                  think_split="last"):
    from PIL import Image

    samples, stats = [], defaultdict(int)
    for ds in datasets:
        max_len = ds.get("max_len")
        multimodal = bool(ds.get("multimodal", False))
        ds["rows"] = ds["samples"] = ds["tokens"] = 0
        with open(ds["path"], encoding="utf-8") as f:
            for i, line in enumerate(f):
                if ds.get("limit") is not None and i >= ds["limit"]:
                    break
                ds["rows"] += 1
                row = json.loads(line)
                messages = copy.deepcopy(row["messages"])
                images = []
                for msg in messages:
                    if isinstance(msg.get("content"), list):
                        for part in msg["content"]:
                            if part.get("type") == "image":
                                ref = part.get("image") or part.get("path") or part.get("url")
                                images.append(Image.open(_media_path(ref, ds["path"], data_dir)).convert("RGB"))
                extra = dict(template_kwargs)
                if row.get("tools"):
                    extra["tools"] = row["tools"]
                    stats["with_tools"] += 1
                last = messages[-1] if messages else {}
                if (last.get("role") == "assistant" and isinstance(last.get("content"), str)
                        and "</think>" in last["content"] and not isinstance(last.get("reasoning_content"), str)):
                    # Templates like GLM's split an inline <think>...</think> off the
                    # content and re-emit it with the remainder stripped, so the raw
                    # content is no longer a substring of the render and
                    # continue_final_message refuses it. Do the split up front, exactly
                    # as GLM's template does (reasoning = before the first </think>,
                    # content = after the last); the rendered text is unchanged.
                    parts = last["content"].split("</think>")
                    last["reasoning_content"] = parts[0].split("<think>")[-1]
                    last["content"] = parts[-1] if think_split == "last" else "</think>".join(parts[1:])
                    stats["split_inline_think"] += 1
                if last.get("role") == "assistant" and last.get("tool_calls"):
                    # continue_final_message truncates the render right after the
                    # final message's *content*, which would drop the trailing
                    # <tool_call> tokens. Render the whole conversation instead.
                    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, **extra)
                    stats["ends_with_tool_call"] += 1
                elif last.get("role") == "assistant":
                    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False,
                                                         continue_final_message=True, **extra)
                    stats["assistant_continuation"] += 1
                else:
                    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **extra)
                    stats["generation_prompt"] += 1

                kwargs = {"text": [text], "return_tensors": "pt"}
                if images:
                    kwargs.update(images=images, max_image_tokens=max_image_tokens)
                enc = processor(**kwargs)
                inputs = {k: v for k, v in enc.items() if k in model_forward_params and isinstance(v, torch.Tensor)}
                n = int(inputs["input_ids"].shape[1])
                if max_len is not None and n > max_len:
                    if images:
                        # Truncating could cut image placeholder tokens away from
                        # their pixel_values; skip instead.
                        stats["skipped_mm_too_long"] += 1
                        continue
                    for k in ("input_ids", "attention_mask", "mm_token_type_ids"):
                        if k in inputs:
                            inputs[k] = inputs[k][:, :max_len]
                    n = max_len
                    stats["truncated"] += 1
                # B=1 and no padding: the attention mask is all ones and adds nothing.
                inputs.pop("attention_mask", None)
                stats["image_samples" if images else "text_samples"] += 1
                ds["samples"] += 1
                ds["tokens"] += n
                samples.append(Sample(idx=len(samples), num_tokens=n, inputs=inputs))
                if limit is not None and len(samples) >= limit:
                    return samples, stats
    return samples, stats


# ---------------------------------------------------------------------------
# Model.
# ---------------------------------------------------------------------------

def build_meta_model(cfg, model_dir):
    from accelerate import init_empty_weights

    cls = cfg.get_model_cls()
    config = cls.config_class.from_pretrained(model_dir)
    if getattr(config, "quantization_config", None):
        raise SystemExit(f"{model_dir}/config.json still has quantization_config; point --model-dir at the BF16 dequant")
    for sub in (config, getattr(config, "text_config", None), getattr(config, "vision_config", None)):
        if sub is not None:
            sub._attn_implementation = "sdpa"
    with init_empty_weights():
        model = cls._from_config(config, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.eval()
    return model, config


def materialize_permanent(model, reader, mapper, materializer, device):
    """Load every non-decoder-layer module onto ``device``, strictly."""
    lm = model.model.language_model
    targets = [
        (model.model.visual, "model.visual."),
        (lm.embed_tokens, "model.language_model.embed_tokens."),
        (lm.norm, "model.language_model.norm."),
        (model.lm_head, "lm_head."),
    ]
    covered = [mapper.layer_prefix] + [p for _, p in targets]
    leftover = [k for k in reader.weight_map if not mapper.ignored(k) and not any(k.startswith(p) for p in covered)]
    if leftover:
        raise SystemExit(f"{len(leftover)} checkpoint tensor(s) belong to no known module, e.g. {leftover[:8]}")
    for module, prefix in targets:
        materializer.materialize(module, prefix, device, model_key_prefix=prefix)
    # Parameter-free modules (hc_head) and computed buffers.
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        if t.device.type == "meta" and not name.startswith("model.language_model.layers."):
            raise SystemExit(f"permanent tensor {name} is still on meta after loading")


def validate_enabled_quantizers(model, num_layers, first_moe, num_experts):
    enabled, bad = 0, []
    for name, mod in model.named_modules():
        flag = getattr(mod, "is_enabled", None)
        if flag is None or not bool(flag):
            continue
        m = ROUTED_INPUT_Q_RE.match(name)
        if not m or not (first_moe <= int(m.group("layer")) < num_layers):
            bad.append(name)
        else:
            enabled += 1
    expected = (num_layers - first_moe) * num_experts * 3
    if bad:
        raise RuntimeError(f"{len(bad)} quantizer(s) enabled outside routed-expert inputs: {bad[:16]}")
    if enabled != expected:
        raise RuntimeError(f"expected {expected} routed-expert input quantizers enabled, found {enabled}")
    print(f"  enabled quantizers: {enabled} routed-expert input quantizers (layers {first_moe}-{num_layers - 1})")


def use_plain_conv3d(model):
    """Run ModelOpt's Conv3d wrappers (the vision patch_embed) as plain conv.

    ModelOpt routes a QuantConv3d whose quantizers are *configured* NVFP4 to a
    JIT-compiled implicit-GEMM kernel even when they are disabled, as all of
    ours outside the routed experts are (validate_enabled_quantizers). That
    kernel is not cuDNN's conv and needs nvcc at run time. Disabled quantizers
    pass tensors through, so the default path is exactly nn.Conv3d.
    """
    n = 0
    for name, mod in model.named_modules():
        if hasattr(mod, "_should_use_implicit_gemm"):
            if any(getattr(getattr(mod, q, None), "is_enabled", False)
                   for q in ("input_quantizer", "weight_quantizer", "output_quantizer")):
                raise RuntimeError(f"{name}: Conv3d quantizer unexpectedly enabled")
            mod._should_use_implicit_gemm = lambda: False
            n += 1
    if n:
        print(f"  {n} Conv3d module(s) set to plain conv (quantizers disabled)")


# ---------------------------------------------------------------------------
# Post-processing.
# ---------------------------------------------------------------------------

def postprocess_input_amax(model, floor_ratio):
    """Collect, repair and tie routed-expert input amaxes.

    gate_proj and up_proj of one expert read the same input tensor, and vLLM
    fuses them into one w13 with a single input_scale, so they are max-tied.
    Experts that natural routing never selected have no statistics (ModelOpt
    leaves NaN or no amax): gate/up fall back to the layer's max over experts
    (every expert in a layer reads the same normalized hidden stream), and
    down_proj to the median of its peers. Low outliers are floored to
    floor_ratio x peer median (a float, or {"w13": ratio, "w2": ratio}).
    """
    raw = defaultdict(dict)  # (layer, kind) -> {expert: value}
    for name, mod in model.named_modules():
        m = ROUTED_INPUT_Q_RE.match(name)
        if not m:
            continue
        amax = getattr(mod, "_amax", None)
        value = float("nan") if amax is None else float(amax.detach().float().max().item())
        kind = "w13" if m.group("proj") in ("gate_proj", "up_proj") else "w2"
        layer, expert = int(m.group("layer")), int(m.group("expert"))
        # gate and up share one input: keep the larger valid value of the two.
        prev = raw[(layer, kind)].get(expert, float("nan"))
        valid = [v for v in (prev, value) if v == v]
        raw[(layer, kind)][expert] = max(valid) if valid else float("nan")

    out, report = {}, defaultdict(int)
    for (layer, kind), experts in sorted(raw.items()):
        seen = [v for v in experts.values() if v == v and v > 0]
        if not seen:
            raise RuntimeError(f"layer {layer} {kind}: no expert received calibration data")
        seen.sort()
        median = seen[len(seen) // 2]
        fallback = max(seen) if kind == "w13" else median
        ratio = floor_ratio[kind] if isinstance(floor_ratio, dict) else floor_ratio
        for expert, value in experts.items():
            if not (value == value and value > 0):
                value = fallback
                report[f"{kind}_unhit"] += 1
            elif ratio > 0 and value < ratio * median:
                value = ratio * median
                report[f"{kind}_floored"] += 1
            projs = ("gate_proj", "up_proj") if kind == "w13" else ("down_proj",)
            for proj in projs:
                out[f"model.language_model.layers.{layer}.mlp.experts.{proj}.{expert}.input_quantizer"] = (
                    torch.tensor([value], dtype=torch.float32))
    return out, report


# ---------------------------------------------------------------------------
# Main.
# ---------------------------------------------------------------------------

def report_samples(args, datasets, samples, stats):
    """Per-file counts; enforce --min-used-fraction; write --samples-report."""
    print(f"  {'file':<52} {'rows':>6} {'used':>6} {'tokens':>12}")
    short = []
    for ds in datasets:
        frac = ds["samples"] / ds["rows"] if ds["rows"] else 0.0
        flag = ""
        if args.min_used_fraction is not None and frac < args.min_used_fraction:
            flag = "  << SHORT"
            short.append(ds["path"])
        print(f"  {os.path.basename(ds['path']):<52} {ds['rows']:>6} {ds['samples']:>6} {ds['tokens']:>12,}{flag}")
    if args.samples_report:
        with open(args.samples_report, "w", encoding="utf-8") as f:
            json.dump({
                "samples": len(samples),
                "tokens": sum(s.num_tokens for s in samples),
                "stats": dict(stats),
                "datasets": [{k: ds.get(k) for k in ("path", "max_len", "limit", "multimodal", "rows", "samples", "tokens")}
                             for ds in datasets],
            }, f, indent=2)
    if short:
        raise SystemExit(f"{len(short)} dataset(s) below --min-used-fraction {args.min_used_fraction}: {short}")


def samples_only(args):
    """Render + tokenize the whole calibration set without touching weights."""
    from transformers import AutoProcessor

    cfg = load_config(args.model)
    cls = cfg.get_model_cls()
    forward_params = set(inspect.signature(cls.forward).parameters) - {"self", "kwargs"}
    processor = AutoProcessor.from_pretrained(args.processor_dir or args.model_dir)
    datasets = load_datasets(args.calib_config, args.data_dir)
    samples, stats = build_samples(datasets, processor, forward_params, json.loads(args.chat_template_kwargs),
                                   args.max_image_tokens, args.data_dir, args.limit_samples,
                                   args.inline_think_split)
    total_tokens = sum(s.num_tokens for s in samples)
    print(f"  {len(samples)} samples, {total_tokens:,} tokens; " + ", ".join(f"{k}={v}" for k, v in sorted(stats.items())))
    report_samples(args, datasets, samples, stats)


def main():
    args = parse_args()
    if args.samples_only:
        samples_only(args)
        return
    from transformers import AutoProcessor

    device = args.device
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is required")
        if torch.cuda.device_count() != 1:
            print(f"  NOTE: {torch.cuda.device_count()} GPUs visible; only {device} is used. "
                  "Set CUDA_VISIBLE_DEVICES=0 to make that explicit.")

    cfg = load_config(args.model)
    print(f"Model config: {args.model}  checkpoint: {args.model_dir}")
    check_kernels(args.allow_torch_kda)
    if not args.no_quantize:
        from streaming_loader import patch_quant_fused_experts_setup_for_meta

        cfg.register_moe()
        patch_quant_fused_experts_setup_for_meta()

    model, config = build_meta_model(cfg, args.model_dir)
    text_cfg = config.text_config
    layer_types = list(text_cfg.layer_types)
    mlp_types = list(text_cfg.mlp_layer_types)
    num_layers = text_cfg.num_hidden_layers
    first_moe = mlp_types.index("sparse")
    num_experts = text_cfg.num_local_experts
    hc, hidden = text_cfg.hc_mult, text_cfg.hidden_size
    print(f"  {num_layers} layers ({layer_types.count('linear_attention')} KDA), MoE from layer {first_moe}, "
          f"{num_experts} experts, residual {hc}x{hidden}")

    # Samples first: a bad template or a missing image should fail before
    # minutes of weight loading.
    processor = AutoProcessor.from_pretrained(args.processor_dir or args.model_dir)
    datasets = load_datasets(args.calib_config, args.data_dir)
    forward_params = set(inspect.signature(model.forward).parameters) - {"kwargs"}
    samples, stats = build_samples(datasets, processor, forward_params, json.loads(args.chat_template_kwargs),
                                   args.max_image_tokens, args.data_dir, args.limit_samples,
                                   args.inline_think_split)
    total_tokens = sum(s.num_tokens for s in samples)
    print(f"  {len(samples)} samples, {total_tokens:,} tokens; " + ", ".join(f"{k}={v}" for k, v in sorted(stats.items())))
    if args.limit_samples is None:
        report_samples(args, datasets, samples, stats)

    reader = CheckpointReader(args.model_dir)
    mapper = Glm5NextKeyMapper()
    materializer = ModuleMaterializer(reader, mapper, model)
    print("Loading vision tower, embeddings, norm and lm_head onto cuda:0 ...")
    materialize_permanent(model, reader, mapper, materializer, device)

    bytes_per_token = hc * hidden * 2
    chunk_tokens = int(args.chunk_gib * 1024**3 // bytes_per_token)
    opts = LayerwiseOptions(
        chunk_tokens=chunk_tokens,
        device=device,
        spill_dir=args.spill_dir,
        spill_every=args.spill_every,
        amax_checkpoint=args.amax_checkpoint,
        resume=args.resume,
        max_layers=args.max_layers,
        dump_hidden=args.dump_hidden,
    )
    layers = model.model.language_model.layers
    engine = LayerwiseCalibrator(model, layers, materializer, mapper.layer_prefix, layer_types, samples, opts)

    if args.no_quantize:
        engine.run()
        return

    import modelopt.torch.quantization as mtq

    base_qcfg = copy.deepcopy(cfg.get_base_quant_cfg())
    qcfg = copy.deepcopy(base_qcfg)
    apply_quant_overrides(qcfg, expand_enable_overrides(base_qcfg, cfg.get_all_quant_overrides()))
    qcfg["algorithm"] = "max"

    def forward_loop(m):
        validate_enabled_quantizers(m, num_layers, first_moe, num_experts)
        use_plain_conv3d(m)
        engine.run()

    print("\nInserting quantizers and calibrating (ModelOpt max, routed-expert inputs only) ...")
    mtq.quantize(model, qcfg, forward_loop)

    amaxes, report = postprocess_input_amax(model, {"w13": args.w13_floor_ratio, "w2": args.w2_floor_ratio})
    os.makedirs(os.path.dirname(os.path.abspath(args.save_amax)), exist_ok=True)
    from safetensors.torch import save_file

    save_file(amaxes, args.save_amax)
    print(f"\nSaved {len(amaxes)} routed-expert input amaxes to {args.save_amax}")
    for key in ("w13_unhit", "w2_unhit", "w13_floored", "w2_floored"):
        print(f"  {key}: {report.get(key, 0)}")
    expected = (num_layers - first_moe) * num_experts * 3
    if len(amaxes) != expected:
        raise SystemExit(f"expected {expected} amaxes, wrote {len(amaxes)}")


if __name__ == "__main__":
    sys.exit(main())
