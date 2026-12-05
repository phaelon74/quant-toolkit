#!/usr/bin/env python3
"""CPU test for tools/patch_glm_mtp_layout.py.

Makes the tiny block-FP8 GLM-5.3 of test_build_glm5_next_mixed.py with an MTP
layer (a copy of MLA layer 3 plus eh_proj/enorm/hnorm/shared_head), builds it
twice (--mtp lossless and --mtp nvidia), patches the lossless build, and checks
the patched checkpoint equals the --mtp nvidia build: same tensors byte for
byte, same quantized_layers, index consistent, and the Hyperflare preflight
passes. Untouched shards must be hard links of the originals.

    python tests/test_patch_glm_mtp_layout.py
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))
import build_glm5_next_mixed_checkpoint as B  # noqa: E402
import test_build_glm5_next_mixed as T  # noqa: E402

PATCH = str(ROOT / "tools/patch_glm_mtp_layout.py")
TEXT = "model.language_model"
FP8_RE = re.compile(T.FP8_RE.pattern + r"|\.layers\.6\.self_attn\.o_proj\.")


def tensors_of(d: Path) -> dict[str, torch.Tensor]:
    out = {}
    for f in sorted(d.glob("*.safetensors")):
        out.update(load_file(str(f)))
    return out


def main() -> int:
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextForConditionalGeneration

    torch.manual_seed(0)
    failures = 0

    def fail(msg):
        nonlocal failures
        print("FAIL:", msg)
        failures += 1

    model = Glm5NextForConditionalGeneration._from_config(T.tiny_config(), dtype=torch.bfloat16)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.is_floating_point() and p.numel() > 1 and "norm" not in name:
                p.normal_(0, 0.05)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        raw, src, fp8 = tmp / "raw", tmp / "bf16", tmp / "fp8"
        model.save_pretrained(raw)
        cfg = json.loads((raw / "config.json").read_text())
        cfg.pop("quantization_config", None)
        tensors = tensors_of(raw)
        # MTP layer 6: layer 3's MLA + MoE without mHC, plus the MTP-only tensors.
        hidden = cfg["text_config"]["hidden_size"]
        for k in list(tensors):
            if k.startswith(f"{TEXT}.layers.3.") and ".hc_" not in k:
                tensors[k.replace(".layers.3.", ".layers.6.", 1)] = tensors[k].clone()
        tensors[f"{TEXT}.layers.6.eh_proj.weight"] = torch.randn(hidden, 2 * hidden).mul(0.05).to(torch.bfloat16)
        for n in ("enorm", "hnorm", "shared_head.norm"):
            tensors[f"{TEXT}.layers.6.{n}.weight"] = torch.ones(hidden, dtype=torch.bfloat16)

        fp8_t, bf16_t = {}, {}
        for k, v in tensors.items():
            if k.endswith(".weight") and v.ndim == 2 and FP8_RE.search(k):
                q, s = T.to_block_fp8(v)
                fp8_t[k], fp8_t[k[:-len("weight")] + "weight_scale_inv"] = q, s
                bf16_t[k] = B.fp8_block_dequant(q, s).to(torch.bfloat16)
            else:
                fp8_t[k] = bf16_t[k] = v
        for d, t, c in ((src, bf16_t, cfg),
                        (fp8, fp8_t, dict(cfg, quantization_config={"quant_method": "fp8", "fmt": "e4m3",
                                                                    "weight_block_size": [128, 128]}))):
            d.mkdir()
            save_file(t, str(d / "model.safetensors"))
            (d / "config.json").write_text(json.dumps(c))

        amax = {}
        for layer in range(3, 6):
            for e in range(8):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    amax[f"{TEXT}.layers.{layer}.mlp.experts.{proj}.{e}.input_quantizer"] = torch.tensor([3.0 + e])
        save_file(amax, str(tmp / "amax.safetensors"))

        common = ["--source", str(src), "--fp8-source", str(fp8), "--device", "cpu", "--no-template-check",
                  "--input-amax", str(tmp / "amax.safetensors"), "--shard-size", "1MiB"]
        built = {}
        for mtp in ("lossless", "nvidia"):
            built[mtp] = tmp / f"out-{mtp}"
            code, log = T.run([T.BUILD, *common, "--mtp", mtp, "--out", str(built[mtp])])
            if code:
                print(log)
                fail(f"build --mtp {mtp} exited {code}")
                return 1

        patched = tmp / "patched"
        code, log = T.run([PATCH, str(built["lossless"]), "--out", str(patched)])
        print(log.strip())
        if code:
            fail(f"patch exited {code}")
            return 1

        want, got = tensors_of(built["nvidia"]), tensors_of(patched)
        if set(want) != set(got):
            fail(f"tensor names differ: {sorted(set(want) ^ set(got))[:8]}")
        diff = [k for k in set(want) & set(got)
                if want[k].dtype != got[k].dtype or not torch.equal(want[k].view(torch.uint8) if want[k].element_size() == 1
                                                                    else want[k], got[k].view(torch.uint8)
                                                                    if got[k].element_size() == 1 else got[k])]
        if diff:
            fail(f"{len(diff)} tensors differ from the --mtp nvidia build, e.g. {sorted(diff)[:6]}")
        print(f"{len(got)} tensors equal the --mtp nvidia build" if not diff and set(want) == set(got) else "")

        layers = lambda d: json.loads((d / "config.json").read_text())["quantization_config"]["quantized_layers"]
        if layers(patched) != layers(built["nvidia"]):
            fail("quantized_layers differ from the --mtp nvidia build")
        hfq = lambda d: json.loads((d / "hf_quant_config.json").read_text())["quantized_layers"]
        if hfq(patched) != layers(patched):
            fail("hf_quant_config.json quantized_layers not updated")
        changed = [m for m, s in layers(patched).items() if ".layers.6." in m and s == B.SPEC_MXFP8]
        if len(changed) != 11:   # q_a, kv_a, q_b, o, kv_b, 3 indexer, 3 shared experts
            fail(f"expected 11 MTP modules in MXFP8, got {len(changed)}: {changed}")

        index = json.loads((patched / "model.safetensors.index.json").read_text())
        on_disk = set()
        for f in set(index["weight_map"].values()):
            with safe_open(str(patched / f), "pt") as fh:
                on_disk.update(fh.keys())
        if on_disk != set(index["weight_map"]):
            fail("patched index weight_map != tensors on disk")
        linked = sum((patched / f).stat().st_ino == (built["lossless"] / f).stat().st_ino
                     for f in set(index["weight_map"].values()))
        if linked == 0:
            fail("no untouched shard was hard-linked")
        print(f"{linked}/{len(set(index['weight_map'].values()))} shards hard-linked")

        code, log = T.run([T.CHECK, str(patched), "--any-geometry", "--no-template-check"])
        print(log.strip().splitlines()[-1])
        if code:
            fail("Hyperflare preflight rejected the patched checkpoint\n" + log)

        code, log = T.run([PATCH, str(patched), "--out", str(tmp / "again")])
        if code == 0 or "nothing to do" not in log:
            fail("patching an already-patched checkpoint should refuse")

    print("PASS" if failures == 0 else "FAIL")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
