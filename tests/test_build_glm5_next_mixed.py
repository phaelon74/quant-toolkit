#!/usr/bin/env python3
"""CPU test for tools/build_glm5_next_mixed_checkpoint.py on a tiny glm5_next.

Makes a tiny random GLM-5.3 in the original checkpoint layout, then a
block-FP8 copy of it the way the fine-tune ships (routed/shared experts,
dense MLP and MLA projections as 128x128 FP8 with weight_scale_inv) and that
copy's BF16 dequant. Builds the Hyperflare layout from them and checks:

  * tools/check_hyperflare_glm53.py passes on the written checkpoint, and fails
    once an input_scale is zeroed
  * quantized_layers: per-layer csf_32x2_v1 expert declarations, FP8_PB_WO for
    MLA/shared/dense MLP, MXFP8 for KDA q/k/v/o and lm_head
  * FP8_PB_WO tensors are the FP8 source's bytes; scales reshaped [R/128,1,C/128,1]
  * every expert's CSF components decode, and with them the NVFP4 weights
    round-trip within the expected band of the FP32 dequant of the FP8 source
  * MXFP8 bytes equal Hyperflare's own quantizer (scripts/quantize_glm53_attention.py)
  * gate/up share weight_scale_2; input_scale = amax / (6 * 448), in model-inputscales
  * everything else is byte-identical passthrough
  * --nvidia-exact plans pass the checker too; --layout lil still builds
  * --dry-run --diff-against accepts the output's own headers, rejects a rename
  * the MSE block-scale search never does worse than max, on average better

    python tests/test_build_glm5_next_mixed.py
"""

from __future__ import annotations

import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import build_glm5_next_mixed_checkpoint as B  # noqa: E402
import csf32  # noqa: E402

BUILD = str(ROOT / "tools/build_glm5_next_mixed_checkpoint.py")
CHECK = str(ROOT / "tools/check_hyperflare_glm53.py")
FP8_RE = re.compile(r"(\.mlp\.experts\.\d+\.|\.mlp\.shared_experts\.|\.layers\.[0-2]\.mlp\.|"
                    r"\.self_attn\.(q_a_proj|kv_a_proj_with_mqa|q_b_proj)\.|\.layers\.3\.self_attn\.o_proj\.)")


def tiny_config():
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig

    # FP8 block modules need 128-multiples; NVFP4/MXFP8 K must divide 16/32, as in the real model.
    text = dict(vocab_size=512, hidden_size=128, intermediate_size=256, moe_intermediate_size=128,
                num_hidden_layers=6, num_attention_heads=8, num_key_value_heads=8,
                n_shared_experts=1, n_routed_experts=8, num_experts_per_tok=2,
                kv_lora_rank=128, q_lora_rank=128, qk_rope_head_dim=0, v_head_dim=16, qk_nope_head_dim=16,
                index_topk=8, index_head_dim=16, index_n_heads=2, index_kpool=4,
                linear_head_dim=32, linear_num_heads=2, hc_mult=4, hc_sinkhorn_iters=5,
                max_position_embeddings=4096, pad_token_id=0)
    vision = dict(depth=1, hidden_size=32, num_heads=2, intermediate_size=64, out_hidden_size=128,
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


def to_block_fp8(w: torch.Tensor):
    r, c = w.shape
    blocks = w.float().reshape(r // 128, 128, c // 128, 128)
    scale = (blocks.abs().amax(dim=(1, 3)) / 448.0).clamp(min=1e-12)
    q = (blocks / scale[:, None, :, None]).to(torch.float8_e4m3fn).reshape(r, c)
    return q, scale


def hyperflare_quantize_mxfp8(weight):
    """Verbatim rule of hyperflare-recipes scripts/quantize_glm53_attention.py quantize_mxfp8."""
    rows, cols = weight.shape
    blocked = weight.float().reshape(rows, cols // 32, 32)
    max_abs = blocked.abs().amax(dim=-1)
    safe = torch.where(max_abs > 0, max_abs / 448.0, torch.ones_like(max_abs))
    exponent = torch.ceil(torch.log2(safe)).clamp(-127.0, 127.0)
    q = (blocked / torch.exp2(exponent).unsqueeze(-1)).clamp(-448.0, 448.0)
    return q.to(torch.float8_e4m3fn).reshape(rows, cols), (exponent + 127.0).to(torch.uint8)


def main() -> int:
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextForConditionalGeneration

    torch.manual_seed(0)
    failures = 0

    def fail(msg):
        nonlocal failures
        print("FAIL:", msg)
        failures += 1

    model = Glm5NextForConditionalGeneration._from_config(tiny_config(), dtype=torch.bfloat16)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.is_floating_point() and p.numel() > 1 and "norm" not in name:
                p.normal_(0, 0.05)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        raw, src, fp8, out = tmp / "raw", tmp / "bf16", tmp / "fp8", tmp / "out"
        model.save_pretrained(raw)
        cfg = json.loads((raw / "config.json").read_text())
        cfg.pop("quantization_config", None)
        tensors = {}
        for f in raw.glob("*.safetensors"):
            tensors.update(load_file(str(f)))

        # The fine-tune's FP8 release and its BF16 dequant.
        fp8_t, bf16_t, fp8_names = {}, {}, []
        for k, v in tensors.items():
            if k.endswith(".weight") and v.ndim == 2 and FP8_RE.search(k):
                q, s = to_block_fp8(v)
                fp8_t[k], fp8_t[k[:-len("weight")] + "weight_scale_inv"] = q, s
                bf16_t[k] = B.fp8_block_dequant(q, s).to(torch.bfloat16)
                fp8_names.append(k)
            else:
                fp8_t[k] = bf16_t[k] = v
        for d, t, c in ((src, bf16_t, cfg),
                        (fp8, fp8_t, dict(cfg, quantization_config={"quant_method": "fp8", "fmt": "e4m3",
                                                                    "weight_block_size": [128, 128]}))):
            d.mkdir()
            save_file(t, str(d / "model.safetensors"))
            (d / "config.json").write_text(json.dumps(c))
        print(f"tiny FP8 source: {len(fp8_names)} block-FP8 weights")
        src_h = headers(src)

        amax = {}
        for layer in range(3, 6):
            for e in range(8):
                for proj, v in (("gate_proj", 2.0 + e), ("up_proj", 2.0 + e), ("down_proj", 7.0 + layer)):
                    amax[f"model.language_model.layers.{layer}.mlp.experts.{proj}.{e}.input_quantizer"] = torch.tensor([v])
        save_file(amax, str(tmp / "amax.safetensors"))

        common = ["--source", str(src), "--fp8-source", str(fp8), "--device", "cpu", "--no-template-check"]
        code, log = run([BUILD, *common, "--out", str(out), "--input-amax", str(tmp / "amax.safetensors"),
                         "--shard-size", "1MiB"])
        print("\n".join(l for l in log.splitlines() if "relative MSE" in l or "wrote" in l or "csf_32x2" in l))
        if code:
            print(log)
            fail(f"build exited {code}")
            return 1

        code, log = run([CHECK, str(out), "--any-geometry", "--no-template-check"])
        print(log.strip().splitlines()[-1])
        if code:
            fail("Hyperflare preflight rejected the checkpoint\n" + log)

        out_h = headers(out)
        index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
        if set(index) != set(out_h):
            fail("index weight_map != tensors on disk")
        layers = json.loads((out / "config.json").read_text())["quantization_config"]["quantized_layers"]
        by_algo = {}
        for m, spec in layers.items():
            by_algo.setdefault(json.dumps(spec, sort_keys=True), []).append(m)
        print({k: len(v) for k, v in by_algo.items()})
        experts = [m for m, s in layers.items() if s == B.SPEC_NVFP4_CSF]
        if sorted(experts) != [f"model.language_model.layers.{i}.mlp.experts" for i in (3, 4, 5)]:
            fail(f"expert declarations {experts}")
        fp8_mods = sorted(m for m, s in layers.items() if s == B.SPEC_FP8_PB)
        if fp8_mods != sorted(k[:-len(".weight")] for k in fp8_names if ".mlp.experts." not in k):
            fail(f"FP8_PB_WO modules {fp8_mods}")
        mx = sorted(m for m, s in layers.items() if s == B.SPEC_MXFP8)
        want_mx = sorted([f"model.language_model.layers.{i}.self_attn.{p}" for i in (0, 1, 2, 4, 5)
                          for p in ("q_proj", "k_proj", "v_proj", "o_proj")] + ["lm_head"])
        if mx != want_mx:
            fail(f"MXFP8 modules {mx}")

        def t(key):
            with safe_open(str(out / index[key]), "pt") as f:
                return f.get_tensor(key)

        with torch.no_grad():
            # Lossless FP8 passthrough.
            for k in fp8_names:
                if ".mlp.experts." in k:
                    continue
                m = k[:-len(".weight")]
                s8 = fp8_t[m + ".weight_scale_inv"]
                if not (torch.equal(t(k).view(torch.uint8), fp8_t[k].view(torch.uint8))
                        and torch.equal(t(m + ".weight_scale"), s8.reshape(s8.shape[0], 1, s8.shape[1], 1))):
                    fail(f"{m} is not the FP8 source's bytes")
            # Passthrough.
            quantized = set(layers)
            for k in src_h:
                mod = k.rsplit(".", 1)[0]
                if mod in quantized or re.sub(r"\.\d+\.(gate|up|down)_proj$", "", mod) in quantized:
                    continue
                if not torch.equal(bf16_t[k], t(k)):
                    fail(f"passthrough changed {k}")
            # CSF experts decode; NVFP4 round trip vs the FP32 dequant of the FP8 original.
            worst = 0.0
            for layer in (3, 4, 5):
                for e in range(8):
                    for proj in ("gate_proj", "up_proj", "down_proj"):
                        p = f"model.language_model.layers.{layer}.mlp.experts.{e}.{proj}"
                        if p + ".weight_scale" in index:
                            fail(f"{p} has a plain weight_scale")
                        packed = t(p + ".weight")
                        parts = {c: t(f"{p}.weight_scale.csf32_{c}").numpy() for c in csf32.COMPONENTS}
                        dec = csf32.validate_components(parts, packed.shape[0], packed.shape[1] * 2 // 16)
                        scales = torch.from_numpy(dec).view(torch.float8_e4m3fn)
                        deq = B.nvfp4_dequant(packed, scales, t(p + ".weight_scale_2"))
                        ref = B.fp8_block_dequant(fp8_t[p + ".weight"], fp8_t[p + ".weight_scale_inv"])
                        worst = max(worst, ((deq - ref).square().mean() / ref.square().mean()).item())
            print(f"NVFP4 (CSF) worst relative MSE vs FP32 dequant: {worst:.2e}")
            if not worst < 2e-2:
                fail("NVFP4 round trip out of band")
            # MXFP8 byte parity with Hyperflare's quantizer.
            mxp = "model.language_model.layers.0.self_attn.q_proj"
            hq, hs = hyperflare_quantize_mxfp8(bf16_t[mxp + ".weight"])
            if not (torch.equal(t(mxp + ".weight").view(torch.uint8), hq.view(torch.uint8))
                    and torch.equal(t(mxp + ".weight_scale"), hs)):
                fail("MXFP8 bytes differ from Hyperflare's quantize_mxfp8")

        g = "model.language_model.layers.4.mlp.experts.5.gate_proj"
        u = "model.language_model.layers.4.mlp.experts.5.up_proj"
        if not torch.equal(t(g + ".weight_scale_2"), t(u + ".weight_scale_2")):
            fail("gate/up weight_scale_2 not tied")
        want_scale = (2.0 + 5) / (6 * 448)
        got_scale = t(g + ".input_scale").item()
        if abs(got_scale - want_scale) > 1e-9 or index[g + ".input_scale"] != "model-inputscales.safetensors":
            fail(f"input_scale {got_scale} vs {want_scale} in {index[g + '.input_scale']}")

        # The checker catches a bad input scale.
        bad = load_file(str(out / "model-inputscales.safetensors"))
        bad[g + ".input_scale"] = torch.zeros((), dtype=torch.float32)
        save_file(bad, str(out / "model-inputscales.safetensors"))
        code, log = run([CHECK, str(out), "--any-geometry", "--no-template-check"])
        if code == 0 or "finite positive" not in log:
            fail("checker accepted a zero input_scale\n" + log)

        # --nvidia-exact plan passes the checker.
        plan = tmp / "plan"
        code, log = run([BUILD, *common, "--out", str(tmp / "y"), "--dry-run", "--nvidia-exact", "--write-plan", str(plan)])
        code2, log2 = run([CHECK, "--config", str(plan / "config.json"), "--headers", str(plan / "headers.jsonl"),
                           "--any-geometry", "--no-template-check"])
        if code or code2:
            fail("--nvidia-exact plan rejected\n" + log + log2)

        # --layout lil still builds.
        code, log = run([BUILD, "--source", str(src), "--out", str(tmp / "lil"), "--layout", "lil", "--device", "cpu",
                         "--input-amax", str(tmp / "amax.safetensors")])
        lil = json.loads((tmp / "lil/config.json").read_text())["quantization_config"]["quantized_layers"] if not code else {}
        n_nv = sum(s["quant_algo"] == "NVFP4" for s in lil.values())
        n_mx = sum(s["quant_algo"] == "MXFP8" for s in lil.values())
        if code or n_nv != 72 or n_mx != 9 * 5 + 5 + 3 + 3 * 3:
            fail(f"lil layout: exit {code}, {n_nv} NVFP4, {n_mx} MXFP8\n" + log[-2000:])

        # MSE search vs max: never worse per tensor, better on average.
        worse, gains = 0, []
        for k in [k for k in src_h if ".mlp.experts." in k][:24]:
            w = bf16_t[k]
            gamax = w.abs().amax().float()
            errs = {}
            for method in ("max", "mse"):
                p, s, gs = B.pack_nvfp4(w, gamax, method, 24)
                errs[method] = (B.nvfp4_dequant(p, s, gs) - w.float()).square().mean().item()
            worse += errs["mse"] > errs["max"] * (1 + 1e-6)
            gains.append(1 - errs["mse"] / errs["max"])
        print(f"MSE search: mean error reduction {100 * sum(gains) / len(gains):.1f}% over {len(gains)} tensors, worse on {worse}")
        if worse or sum(gains) <= 0:
            fail("MSE search not an improvement")

        # diff-against: identical reference passes, a renamed tensor fails.
        ref = tmp / "ref.jsonl"
        by_file = {}
        for k, (f, dt, shape) in out_h.items():
            by_file.setdefault(f, {})[k] = [dt, shape]
        ref.write_text("".join(json.dumps({"file": f, "tensors": ts}) + "\n" for f, ts in by_file.items()))
        code, log = run([BUILD, *common, "--out", str(tmp / "x"), "--dry-run", "--diff-against", str(ref)])
        if code or "identical key set" not in log:
            fail("diff-against rejected the checkpoint's own headers\n" + log)
        ref.write_text(ref.read_text().replace(".weight_scale_2", ".weight_global_scale", 1))
        code, log = run([BUILD, *common, "--out", str(tmp / "x"), "--dry-run", "--diff-against", str(ref)])
        if code == 0:
            fail("diff-against accepted a renamed tensor")

    print("PASS" if failures == 0 else "FAIL")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
