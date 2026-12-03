#!/usr/bin/env python3
"""ModelOpt path test: layerwise calibration amaxes vs an independent reference.

On a tiny random glm5_next model (CPU, needs nvidia-modelopt):
  * mtq.quantize runs with LayerwiseCalibrator as the forward loop, on a meta
    model whose experts are unfused lazily (patch_quant_fused_experts_setup_for_meta)
    and materialized per layer from safetensors,
  * the enabled-quantizer allow-list must hold (routed-expert inputs only),
  * every routed-expert input amax must match (within 2 BF16 ulps, see below)
    the reference computed from HF's own fused experts: max|x| over the tokens top-k routing sends to each expert
    (gate/up), and max|silu(clamp(gate)) * clamp(up)| (down). This checks the
    _QuantGlm5NextExperts clamp, the unfused weight mapping and accumulation
    across chunks in one go.

    python tests/test_layerwise_glm5_next_quant.py
"""

from __future__ import annotations

import copy
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_layerwise_glm5_next import tiny_config  # noqa: E402


def reference_amax(ref, samples_in):
    """{(layer, expert, 'w13'|'w2'): amax} from HF's fused experts."""
    out = defaultdict(float)
    handles = []
    for li, layer in enumerate(ref.model.language_model.layers):
        experts = getattr(layer.mlp, "experts", None)
        if experts is None:
            continue

        def hook(mod, args, li=li):
            hs, top_k_index, _ = args
            for e in range(mod.num_experts):
                tok = (top_k_index == e).any(dim=-1)
                if not tok.any():
                    continue
                x = hs[tok]
                out[(li, e, "w13")] = max(out[(li, e, "w13")], x.abs().max().float().item())
                act = mod._apply_gate(F.linear(x, mod.gate_up_proj[e]))
                out[(li, e, "w2")] = max(out[(li, e, "w2")], act.abs().max().float().item())

        handles.append(experts.register_forward_pre_hook(hook))
    with torch.no_grad():
        for inp in samples_in:
            ref(**inp, use_cache=False)
    for h in handles:
        h.remove()
    return out


def main() -> int:
    import modelopt.torch.quantization as mtq
    from accelerate import init_empty_weights
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextForConditionalGeneration

    from layerwise_calib import (CheckpointReader, Glm5NextKeyMapper, LayerwiseCalibrator,
                                 LayerwiseOptions, ModuleMaterializer, Sample)
    from models import load_config
    from quant_cfg import apply_quant_overrides, expand_enable_overrides
    from quantize_layerwise import postprocess_input_amax, use_plain_conv3d, validate_enabled_quantizers
    from streaming_loader import patch_quant_fused_experts_setup_for_meta

    torch.manual_seed(0)
    cfg = tiny_config()
    src = Glm5NextForConditionalGeneration._from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    with torch.no_grad():
        for name, p in src.named_parameters():
            if p.is_floating_point() and p.numel() > 1 and "norm" not in name:
                p.normal_(0, 0.05)
        # Push some expert activations past swiglu_limit so the clamp matters.
        for layer in src.model.language_model.layers[3:]:
            layer.mlp.experts.gate_up_proj.mul_(40.0)

    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        src.save_pretrained(tmp)
        ref = Glm5NextForConditionalGeneration.from_pretrained(tmp, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
        lengths = [37, 64, 21, 50]
        samples_in = [{"input_ids": torch.randint(10, 400, (1, n))} for n in lengths]
        # An image sample: the vision tower runs inside mtq.quantize, where
        # ModelOpt has wrapped its Conv3d patch_embed (disabled quantizers must
        # leave it a plain conv; ModelOpt's NVFP4 implicit-GEMM kernel is CUDA
        # only, so on CPU this fails unless use_plain_conv3d ran).
        img_ids = torch.cat([torch.randint(10, 400, (1, 9)),
                             torch.tensor([[cfg.image_start_token_id] + [cfg.image_token_id] * 4 + [cfg.image_end_token_id]]),
                             torch.randint(10, 400, (1, 7))], dim=1)
        samples_in.append({"input_ids": img_ids, "pixel_values": torch.randn(16, 3 * 2 * 14 * 14),
                           "image_grid_thw": torch.tensor([[1, 4, 4]])})
        lengths.append(img_ids.shape[1])
        want = reference_amax(ref, samples_in)

        model_cfg = load_config("glm_steam_320b")
        model_cfg.register_moe()
        patch_quant_fused_experts_setup_for_meta()
        with init_empty_weights():
            meta = Glm5NextForConditionalGeneration._from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
        meta.eval()
        reader = CheckpointReader(tmp)
        mapper = Glm5NextKeyMapper()
        mat = ModuleMaterializer(reader, mapper, meta)
        lm = meta.model.language_model
        for module, prefix in ((meta.model.visual, "model.visual."),
                               (lm.embed_tokens, "model.language_model.embed_tokens."),
                               (lm.norm, "model.language_model.norm."),
                               (meta.lm_head, "lm_head.")):
            mat.materialize(module, prefix, "cpu", model_key_prefix=prefix)

        samples = [Sample(idx=i, num_tokens=n, inputs=dict(inp)) for i, (n, inp) in enumerate(zip(lengths, samples_in))]
        engine = LayerwiseCalibrator(meta, lm.layers, mat, mapper.layer_prefix, list(cfg.text_config.layer_types),
                                     samples, LayerwiseOptions(chunk_tokens=90, device="cpu"))

        base = copy.deepcopy(model_cfg.get_base_quant_cfg())
        qcfg = copy.deepcopy(base)
        apply_quant_overrides(qcfg, expand_enable_overrides(base, model_cfg.get_all_quant_overrides()))
        qcfg["algorithm"] = "max"

        def forward_loop(m):
            validate_enabled_quantizers(m, 6, 3, 8)
            use_plain_conv3d(m)
            engine.run()

        mtq.quantize(meta, qcfg, forward_loop)
        got, report = postprocess_input_amax(meta, floor_ratio=0.0)
        print(f"postprocess report: {dict(report)}; {len(got)} amaxes")

        if len(got) != 3 * 8 * 3:
            print(f"FAIL: expected 72 amaxes, got {len(got)}")
            failures += 1
        worst = 0.0
        unhit = 0
        for (li, e, kind), ref_v in sorted(want.items()):
            projs = ("gate_proj", "up_proj") if kind == "w13" else ("down_proj",)
            for proj in projs:
                v = got[f"model.language_model.layers.{li}.mlp.experts.{proj}.{e}.input_quantizer"].item()
                rel = abs(v - ref_v) / max(ref_v, 1e-12)
                worst = max(worst, rel)
                # 2 BF16 ulps. Unfused experts run gate and up as separate GEMMs
                # where HF runs one fused gate_up GEMM; the rounding difference
                # reaches the next MoE layer's input as ~1 ulp. Anything larger
                # is a real mapping/clamp/accumulation bug.
                if rel > 2 * 2.0 ** -7:
                    failures += 1
                    print(f"FAIL L{li} E{e} {proj}: layerwise {v:.6g} vs reference {ref_v:.6g}")
        unhit = 3 * 8 * 2 - len(want)
        clamp_hit = max(v for (li, e, k), v in want.items() if k == "w2")
        print(f"compared {len(want)} (layer, expert, kind) amaxes; worst relative diff {worst:.2e}; "
              f"{unhit} unhit expert groups filled by fallback; max down_proj input {clamp_hit:.3g} "
              f"(clamp limit {cfg.text_config.swiglu_limit} on gate/up)")
    print("PASS" if failures == 0 else "FAIL")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
