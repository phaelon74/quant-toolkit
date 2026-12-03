#!/usr/bin/env python3
"""CPU equivalence test for the layerwise engine on a tiny random GLM-5.3 (glm5_next).

Builds a 6-layer glm5_next model (KDA layers 0-2,4-5, DSA layer 3, MoE from
layer 3), saves it with save_pretrained -- which writes the *original*
checkpoint key layout (per-expert keys, f_a_proj, hc_attn_fn, q/k/v_conv1d)
via transformers' reverse conversion mapping -- then:

  1. runs HF's own full forward with output_hidden_states=True, and
  2. rebuilds the model on meta, materializes it strictly from the saved
     safetensors with ModuleMaterializer, and replays it layer by layer with
     LayerwiseCalibrator (stage-0 capture, chunking, CPU hidden buffers),

and checks the final per-sample hidden states match bit-for-bit. A text-only
input exercises the KDA (torch fallback) and DSA paths.

Runs without ModelOpt or a GPU:
    python tests/test_layerwise_glm5_next.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from layerwise_calib import (  # noqa: E402
    CheckpointReader,
    Glm5NextKeyMapper,
    LayerwiseCalibrator,
    LayerwiseOptions,
    ModuleMaterializer,
    Sample,
)


def tiny_config():
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig

    text = dict(
        vocab_size=512, hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
        num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=4,
        n_shared_experts=1, n_routed_experts=8, num_experts_per_tok=2,
        kv_lora_rank=16, q_lora_rank=24, qk_rope_head_dim=0, v_head_dim=16, qk_nope_head_dim=16,
        index_topk=8, index_head_dim=16, index_n_heads=2, index_kpool=4,
        linear_head_dim=16, linear_num_heads=4, hc_mult=4, hc_sinkhorn_iters=5,
        max_position_embeddings=4096, pad_token_id=0,
    )
    vision = dict(depth=1, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=64,
                  projection_intermediate_size=64, patch_size=14, spatial_merge_size=2)
    cfg = Glm5NextConfig(text_config=text, vision_config=vision, image_token_id=500, video_token_id=501,
                         image_start_token_id=502, image_end_token_id=503,
                         video_start_token_id=504, video_end_token_id=505)
    for sub in (cfg, cfg.text_config, cfg.vision_config):
        sub._attn_implementation = "sdpa"
    return cfg


def main() -> int:
    from accelerate import init_empty_weights
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextForConditionalGeneration

    torch.manual_seed(0)
    cfg = tiny_config()
    ref = Glm5NextForConditionalGeneration._from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
    # Make routing and the mHC mix non-trivial.
    with torch.no_grad():
        for name, p in ref.named_parameters():
            if p.is_floating_point() and p.numel() > 1 and "norm" not in name:
                p.normal_(0, 0.05)

    with tempfile.TemporaryDirectory() as tmp:
        ref.save_pretrained(tmp)
        reader = CheckpointReader(tmp)
        keys = sorted(reader.weight_map)
        assert any(".mlp.experts.0.gate_proj.weight" in k for k in keys), "expected per-expert checkpoint keys"
        print(f"saved {len(keys)} tensors; sample keys:",
              [k for k in keys if "layers.0." in k][:6])

        # The reference is the checkpoint loaded back through HF's own
        # from_pretrained (conversion mapping + keep-in-fp32 rules), which is
        # exactly what the materializer has to reproduce.
        ref = Glm5NextForConditionalGeneration.from_pretrained(tmp, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
        lengths = [37, 64, 21]
        samples_in = [{"input_ids": torch.randint(10, 400, (1, n))} for n in lengths]
        # One image sample: a 4x4 patch grid merges 2x2 into 4 placeholder
        # tokens, exercising the vision tower + masked_scatter capture path.
        tc = cfg
        img_ids = torch.cat([torch.randint(10, 400, (1, 9)),
                             torch.tensor([[tc.image_start_token_id] + [tc.image_token_id] * 4 + [tc.image_end_token_id]]),
                             torch.randint(10, 400, (1, 7))], dim=1)
        samples_in.append({"input_ids": img_ids,
                           "pixel_values": torch.randn(16, 3 * 2 * 14 * 14),
                           "image_grid_thw": torch.tensor([[1, 4, 4]])})
        lengths.append(img_ids.shape[1])
        with torch.no_grad():
            want = [ref(**inp, output_hidden_states=True, use_cache=False).hidden_states for inp in samples_in]

        with init_empty_weights():
            meta = Glm5NextForConditionalGeneration._from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
        meta.eval()
        mapper = Glm5NextKeyMapper()
        mat = ModuleMaterializer(reader, mapper, meta)
        lm = meta.model.language_model
        for module, prefix in ((meta.model.visual, "model.visual."),
                               (lm.embed_tokens, "model.language_model.embed_tokens."),
                               (lm.norm, "model.language_model.norm."),
                               (meta.lm_head, "lm_head.")):
            mat.materialize(module, prefix, "cpu", model_key_prefix=prefix)

        from safetensors.torch import load_file

        def make_samples():
            return [Sample(idx=i, num_tokens=n, inputs=dict(inp))
                    for i, (n, inp) in enumerate(zip(lengths, samples_in))]

        layer_types = list(cfg.text_config.layer_types)
        spill = Path(tmp) / "spill"
        # chunk_tokens=110 -> chunks [s0, s1] (101 tokens) and [s2, s3]: exercises a
        # multi-sample chunk and a chunk boundary. Spill every 2 layers.
        dump = Path(tmp) / "dump.safetensors"
        opts = LayerwiseOptions(chunk_tokens=110, device="cpu", dump_hidden=str(dump),
                                spill_dir=str(spill), spill_every=2)
        LayerwiseCalibrator(meta, lm.layers, mat, mapper.layer_prefix, layer_types, make_samples(), opts).run()
        got = load_file(str(dump))

        # Resume: the newest spill is chunk 1 (s2, image s3) after layer 3. A fresh engine
        # must restore it and finish layers 4-5 to the same result.
        spills = sorted(p.name for p in spill.glob("chunk*_layer*"))
        print(f"spills left on disk: {spills}")
        dump2 = Path(tmp) / "dump_resume.safetensors"
        opts2 = LayerwiseOptions(chunk_tokens=110, device="cpu", dump_hidden=str(dump2),
                                 spill_dir=str(spill), spill_every=0, resume=True)
        LayerwiseCalibrator(meta, lm.layers, mat, mapper.layer_prefix, layer_types, make_samples(), opts2).run()
        resumed = load_file(str(dump2))

        failures = 0
        if sorted(resumed) != ["h2", "h3"]:
            print(f"FAIL: resume should only process samples 2-3, got {sorted(resumed)}")
            failures += 1
        elif not all(torch.equal(resumed[k], got[k]) for k in ("h2", "h3")):
            print("FAIL: resumed hidden state differs from the uninterrupted run")
            failures += 1
        else:
            print("resume from spill: identical")

        # Crash between chunks (as in a capture failure at the start of chunk 2):
        # with spill_every=6 the only spill is the end-of-chunk-0 marker, which
        # holds no hidden states. Resume must skip chunk 0 and redo chunk 1.
        spill_b = Path(tmp) / "spill_b"
        opts3 = LayerwiseOptions(chunk_tokens=110, device="cpu", spill_dir=str(spill_b), spill_every=6)
        LayerwiseCalibrator(meta, lm.layers, mat, mapper.layer_prefix, layer_types, make_samples(), opts3).run()
        markers = sorted(p.name for p in spill_b.glob("chunk*_layer*"))
        marker_files = sorted(f.name for f in (spill_b / "chunk000_layer005").iterdir()) if markers else []
        dump3 = Path(tmp) / "dump_after_chunk.safetensors"
        opts4 = LayerwiseOptions(chunk_tokens=110, device="cpu", dump_hidden=str(dump3),
                                 spill_dir=str(spill_b), spill_every=0, resume=True)
        LayerwiseCalibrator(meta, lm.layers, mat, mapper.layer_prefix, layer_types, make_samples(), opts4).run()
        after = load_file(str(dump3))
        if markers != ["chunk000_layer005"] or any(f.startswith("hidden") for f in marker_files):
            print(f"FAIL: expected one hidden-free end-of-chunk marker, got {markers} {marker_files}")
            failures += 1
        elif sorted(after) != ["h2", "h3"] or not all(torch.equal(after[k], got[k]) for k in ("h2", "h3")):
            print(f"FAIL: resume after a finished chunk should redo only samples 2-3 identically, got {sorted(after)}")
            failures += 1
        else:
            print("resume after a finished chunk: identical")

        for i in range(len(lengths)):
            # HF hidden_states[-1] is post-norm; the decoder output before
            # hc_head+norm is what the engine holds, so compare via the same
            # collapse HF applies.
            h = got[f"h{i}"]
            collapsed = lm.norm(lm.hc_head(h))
            diff = (collapsed.float() - want[i][-1].float()).abs().max().item()
            print(f"sample {i}: tokens={lengths[i]} max|diff| = {diff:.3e}")
            failures += diff != 0.0
        # Every layer must be back on meta (weights freed) after the run.
        on_device = [n for n, p in lm.layers.named_parameters() if p.device.type != "meta"]
        if on_device:
            print(f"FAIL: {len(on_device)} layer params still materialized, e.g. {on_device[:3]}")
            failures += 1
    print("PASS" if failures == 0 else "FAIL")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
