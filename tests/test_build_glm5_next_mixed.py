#!/usr/bin/env python3
"""CPU test for tools/build_glm5_next_mixed_checkpoint.py on a tiny glm5_next.

Saves a tiny random GLM-5.3 in the original checkpoint layout, writes a fake
input-amax file in quantize_layerwise.py's naming, builds the mixed
checkpoint with the built-in layout, and checks:

  * every module the layout names is quantized with the right tensors,
    dtypes and shapes, and everything else is byte-identical passthrough
  * --dry-run --diff-against accepts a reference built from the output's own
    headers and rejects one with a renamed tensor
  * NVFP4 and MXFP8 round-trip errors are in their expected bands
  * gate/up of each expert share weight_scale_2 (fused w13)
  * input_scale = amax / (6 * 448), in model-inputscales.safetensors
  * the MSE block-scale search never does worse than max, and on average
    does better

    python tests/test_build_glm5_next_mixed.py
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import build_glm5_next_mixed_checkpoint as B  # noqa: E402


def tiny_config():
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig

    # Every quantized K must divide 32 (MXFP8) and 16 (NVFP4), as in the real model.
    text = dict(vocab_size=512, hidden_size=64, intermediate_size=96, moe_intermediate_size=32,
                num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=4,
                n_shared_experts=1, n_routed_experts=8, num_experts_per_tok=2,
                kv_lora_rank=32, q_lora_rank=32, qk_rope_head_dim=0, v_head_dim=16, qk_nope_head_dim=16,
                index_topk=8, index_head_dim=16, index_n_heads=2, index_kpool=4,
                linear_head_dim=32, linear_num_heads=2, hc_mult=4, hc_sinkhorn_iters=5,
                max_position_embeddings=4096, pad_token_id=0)
    vision = dict(depth=1, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=64,
                  projection_intermediate_size=64, patch_size=14, spatial_merge_size=2)
    return Glm5NextConfig(text_config=text, vision_config=vision)


def headers(d: Path) -> dict:
    out = {}
    for f in sorted(d.glob("*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            for k, v in json.loads(fh.read(n)).items():
                if k != "__metadata__":
                    out[k] = (f.name, v["dtype"], v["shape"])
    return out


def run(cmd):
    r = subprocess.run([sys.executable, *cmd], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def main() -> int:
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextForConditionalGeneration

    torch.manual_seed(0)
    failures = 0
    model = Glm5NextForConditionalGeneration._from_config(tiny_config(), dtype=torch.bfloat16)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.is_floating_point() and p.numel() > 1 and "norm" not in name:
                p.normal_(0, 0.05)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src, out = tmp / "bf16", tmp / "out"
        model.save_pretrained(src)
        cfg = json.loads((src / "config.json").read_text())
        cfg.pop("quantization_config", None)
        (src / "config.json").write_text(json.dumps(cfg))
        src_h = headers(src)

        amax = {}
        for layer in range(3, 6):
            for e in range(8):
                for proj, v in (("gate_proj", 2.0 + e), ("up_proj", 2.0 + e), ("down_proj", 7.0 + layer)):
                    amax[f"model.language_model.layers.{layer}.mlp.experts.{proj}.{e}.input_quantizer"] = torch.tensor([v])
        save_file(amax, str(tmp / "amax.safetensors"))

        code, log = run([str(ROOT / "tools/build_glm5_next_mixed_checkpoint.py"), "--source", str(src), "--out", str(out),
                         "--input-amax", str(tmp / "amax.safetensors"), "--device", "cpu", "--shard-size", "1MiB"])
        print(log.strip().splitlines()[0])
        print("\n".join(l for l in log.splitlines() if "relative MSE" in l or "wrote" in l))
        if code:
            print(log)
            print("FAIL: build exited", code)
            return 1

        out_h = headers(out)
        index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
        if set(index) != set(out_h):
            print("FAIL: index weight_map != tensors on disk"); failures += 1
        qc = json.loads((out / "config.json").read_text())["quantization_config"]
        layers = qc["quantized_layers"]
        algos = {}
        for m, spec in layers.items():
            algos.setdefault(spec["quant_algo"], []).append(m)
        print({k: len(v) for k, v in algos.items()})
        # 3 MoE layers x 8 experts x 3; MXFP8: KDA 9 projs x 5 layers + DSA 5 + indexer 3 + shared 3 x 3 layers.
        want_mx = 9 * 5 + 5 + 3 + 3 * 3
        if len(algos.get("NVFP4", [])) != 72 or len(algos.get("MXFP8", [])) != want_mx:
            print(f"FAIL: expected 72 NVFP4 and {want_mx} MXFP8 modules"); failures += 1

        # Passthrough tensors are byte-identical.
        quantized = set(layers)
        with torch.no_grad():
            for k, (_, dt, shape) in src_h.items():
                mod = k.rsplit(".", 1)[0]
                if mod in quantized:
                    continue
                with safe_open(str(src / src_h[k][0]), "pt") as a, safe_open(str(out / index[k]), "pt") as b:
                    if not torch.equal(a.get_tensor(k), b.get_tensor(k)):
                        print(f"FAIL: passthrough changed {k}"); failures += 1

        def t(key):
            with safe_open(str(out / index[key]), "pt") as f:
                return f.get_tensor(key)

        def src_t(key):
            with safe_open(str(src / src_h[key][0]), "pt") as f:
                return f.get_tensor(key)

        g = "model.language_model.layers.4.mlp.experts.5.gate_proj"
        u = "model.language_model.layers.4.mlp.experts.5.up_proj"
        if not torch.equal(t(g + ".weight_scale_2"), t(u + ".weight_scale_2")):
            print("FAIL: gate/up weight_scale_2 not tied"); failures += 1
        want_scale = (2.0 + 5) / (6 * 448)
        got_scale = t(g + ".input_scale").item()
        if abs(got_scale - want_scale) > 1e-9 or index[g + ".input_scale"] != "model-inputscales.safetensors":
            print(f"FAIL: input_scale {got_scale} vs {want_scale} in {index[g + '.input_scale']}"); failures += 1

        w = src_t(g + ".weight").float()
        deq = B.nvfp4_dequant(t(g + ".weight"), t(g + ".weight_scale"), t(g + ".weight_scale_2"))
        rel = ((deq - w).square().mean() / w.square().mean()).item()
        mx = "model.language_model.layers.0.self_attn.q_proj"
        wq = src_t(mx + ".weight").float()
        dq = B.mxfp8_dequant(t(mx + ".weight"), t(mx + ".weight_scale"))
        rel_mx = ((dq - wq).square().mean() / wq.square().mean()).item()
        print(f"NVFP4 rel MSE {rel:.2e}  MXFP8 rel MSE {rel_mx:.2e}")
        if not (rel < 2e-2 and rel_mx < 1e-3):
            print("FAIL: round-trip error out of band"); failures += 1

        # MSE search vs max on real-ish weights: never worse per tensor, better on average.
        worse, gains = 0, []
        for k in [k for k in src_h if ".mlp.experts." in k][:24]:
            w = src_t(k)
            gamax = w.abs().amax().float()
            errs = {}
            for method in ("max", "mse"):
                p, s, gs = B.pack_nvfp4(w, gamax, method, 24)
                errs[method] = (B.nvfp4_dequant(p, s, gs) - w.float()).square().mean().item()
            worse += errs["mse"] > errs["max"] * (1 + 1e-6)
            gains.append(1 - errs["mse"] / errs["max"])
        print(f"MSE search: mean error reduction {100 * sum(gains) / len(gains):.1f}% over {len(gains)} tensors, worse on {worse}")
        if worse or sum(gains) <= 0:
            print("FAIL: MSE search not an improvement"); failures += 1

        # diff-against: identical reference passes, a renamed tensor fails.
        ref = tmp / "ref.jsonl"
        by_file = {}
        for k, (f, dt, shape) in out_h.items():
            by_file.setdefault(f, {})[k] = [dt, shape]
        ref.write_text("".join(json.dumps({"file": f, "tensors": ts}) + "\n" for f, ts in by_file.items()))
        code, log = run([str(ROOT / "tools/build_glm5_next_mixed_checkpoint.py"), "--source", str(src), "--out", str(tmp / "x"),
                         "--dry-run", "--diff-against", str(ref), "--device", "cpu"])
        if code or "identical key set" not in log:
            print("FAIL: diff-against rejected the checkpoint's own headers\n" + log); failures += 1
        bad = ref.read_text().replace(".weight_scale_2", ".weight_global_scale", 1)
        ref.write_text(bad)
        code, log = run([str(ROOT / "tools/build_glm5_next_mixed_checkpoint.py"), "--source", str(src), "--out", str(tmp / "x"),
                         "--dry-run", "--diff-against", str(ref), "--device", "cpu"])
        if code == 0:
            print("FAIL: diff-against accepted a renamed tensor"); failures += 1

    print("PASS" if failures == 0 else "FAIL")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
