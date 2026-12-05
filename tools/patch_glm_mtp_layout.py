#!/usr/bin/env python3
"""Rewrite a built GLM-5.3 Hyperflare checkpoint's MTP layer into NVIDIA's layout.

tools/build_glm5_next_mixed_checkpoint.py --mtp lossless (the default) keeps the
MTP layer's (L45) MLA and shared-expert projections as the fine-tune's block
FP8 and its kv_b/indexer projections as BF16. NVIDIA's qualified checkpoint
stores all of them as MXFP8, and at TP2 Hyperflare's speculative graphs fault
in the MTP layer's MLA query chain with the lossless layout. This produces the
--mtp nvidia checkpoint without a rebuild: it reads those modules from the
built checkpoint (FP32 dequant of the FP8 blocks, or the BF16 copy, both the
exact inputs a --mtp nvidia build quantizes), packs them as MXFP8 with the
builder's own quantizer, and writes a new directory. Shards it does not touch
are hard-linked (same filesystem) or copied; config.json, hf_quant_config.json
and the index are updated. CPU only.

    python tools/patch_glm_mtp_layout.py \\
        /media/fmodels2/TheHouseOfTheDude/GLM-Steam-320B-A18B-v2/nvfp4-csf \\
        --out /media/fmodels2/TheHouseOfTheDude/GLM-Steam-320B-A18B-v2/nvfp4-csf-mtpnv
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_glm5_next_mixed_checkpoint as B  # noqa: E402

MLA_Q_A = re.compile(r"^model\.language_model\.layers\.(\d+)\.self_attn\.q_a_proj\.weight$")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--copy", action="store_true", help="Copy untouched shards instead of hard-linking them.")
    args = ap.parse_args()
    src = args.checkpoint
    if args.out.exists():
        sys.exit(f"{args.out} exists")

    cfg = json.loads((src / "config.json").read_text())
    qc = cfg["quantization_config"]
    layers = qc["quantized_layers"]
    num_layers = int(cfg.get("text_config", cfg)["num_hidden_layers"])
    index = json.loads((src / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]
    mla_layers = frozenset(int(m.group(1)) for k in weight_map if (m := MLA_Q_A.match(k)))
    layout = B.Layout("hyperflare", num_layers, mla_layers=mla_layers, mtp="nvidia")

    # Modules of the MTP layer(s) whose declaration changes.
    changes: dict[str, tuple[dict | None, dict]] = {}
    for key in weight_map:
        if not key.endswith(".weight"):
            continue
        module = key[: -len(".weight")]
        lm = B.LAYER_RE.match(module)
        if not lm or int(lm.group("layer")) < num_layers or B.EXPERT_RE.match(module):
            continue
        new, old = layout.spec(module), layers.get(module)
        if new != old:
            if new != B.SPEC_MXFP8 or old not in (None, B.SPEC_FP8_PB):
                sys.exit(f"{module}: unexpected change {old} -> {new}")
            changes[module] = (old, new)
    if not changes:
        sys.exit("the MTP layer already has NVIDIA's layout; nothing to do")
    print(f"{len(changes)} MTP modules -> MXFP8:")

    by_shard: dict[str, list[str]] = {}
    for module in changes:
        by_shard.setdefault(weight_map[module + ".weight"], []).append(module)

    args.out.mkdir(parents=True)
    new_map = dict(weight_map)
    for shard in sorted({*weight_map.values()}):
        dst = args.out / shard
        if shard not in by_shard:
            if args.copy:
                shutil.copy2(src / shard, dst)
            else:
                try:
                    os.link(src / shard, dst)
                except OSError:
                    shutil.copy2(src / shard, dst)
            continue
        with safe_open(str(src / shard), framework="pt") as f:
            meta = f.metadata()
            tensors = {k: f.get_tensor(k) for k in f.keys()}
        for module in sorted(by_shard[shard]):
            old, _ = changes[module]
            w = tensors.pop(module + ".weight")
            if old == B.SPEC_FP8_PB:
                s = tensors.pop(module + ".weight_scale")
                w32 = B.fp8_block_dequant(w, s)
                was = f"FP8_PB_WO {tuple(w.shape)}"
            else:
                if not w.is_floating_point() or w.dtype == torch.float8_e4m3fn:
                    sys.exit(f"{module}: expected an unquantized weight, found {w.dtype}")
                w32 = w.float()
                was = f"{str(w.dtype).replace('torch.', '')} {tuple(w.shape)}"
            leftovers = [k for k in tensors if k.startswith(module + ".") and k != module + ".bias"]
            if leftovers:
                sys.exit(f"{module}: unexpected tensors {leftovers}")
            q, sc = B.pack_mxfp8(w32)
            tensors[module + ".weight"] = q
            tensors[module + ".weight_scale"] = sc
            new_map.pop(module + ".weight_scale", None)
            new_map[module + ".weight"] = new_map[module + ".weight_scale"] = shard
            deq = B.mxfp8_dequant(q, sc)
            rel = ((deq - w32).square().mean() / w32.square().mean().clamp(min=1e-30)).item()
            print(f"  {module}: {was} -> MXFP8, relative MSE {rel:.2e}")
            layers[module] = dict(B.SPEC_MXFP8)
        save_file(tensors, str(dst), metadata=meta)
        print(f"  rewrote {shard}")

    qc["quantized_layers"] = dict(sorted(layers.items()))
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    hfq_path = src / "hf_quant_config.json"
    if hfq_path.exists():
        hfq = json.loads(hfq_path.read_text())
        holder = hfq.get("quantization", hfq)
        holder["quantized_layers"] = copy.deepcopy(qc["quantized_layers"])
        (args.out / "hf_quant_config.json").write_text(json.dumps(hfq, indent=2) + "\n")
    total = sum((args.out / f).stat().st_size for f in set(new_map.values()))
    out_index = {**index, "metadata": {**index.get("metadata", {}), "total_size": total},
                 "weight_map": dict(sorted(new_map.items()))}
    (args.out / "model.safetensors.index.json").write_text(json.dumps(out_index, indent=2) + "\n")
    for item in src.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors") and item.name not in {
                "config.json", "hf_quant_config.json", "model.safetensors.index.json"}:
            shutil.copy2(item, args.out / item.name)

    # Every tensor on disk is in the index and vice versa.
    on_disk = set()
    for shard in set(new_map.values()):
        with safe_open(str(args.out / shard), framework="pt") as f:
            on_disk.update(f.keys())
    if on_disk != set(new_map):
        sys.exit(f"index and shards disagree: {sorted(on_disk ^ set(new_map))[:6]}")
    print(f"wrote {args.out} ({len(new_map)} tensors, {total / 1024**3:.1f} GiB); "
          f"next: python tools/check_hyperflare_glm53.py {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
