#!/usr/bin/env python3
"""Build a ModelOpt MIXED_PRECISION GLM-5.3-Flash checkpoint from BF16 + amaxes.

Two built-in layouts (--layout):

hyperflare (default): what Hyperflare's glm53 recipe loads. It is modelled on
`nvidia/GLM-5.3-Flash-FP4-Local`, the checkpoint that recipe is qualified
with, and uses the same declarations, tensor names, dtypes and shapes:

  routed experts L3..L44      NVFP4 W4A4, group 16. weight (u8 packed), weight_scale_2 (fp32),
                              input_scale (fp32, in model-inputscales.safetensors), and the
                              E4M3 block scales stored losslessly as csf_32x2_v1
                              (weight_scale.csf32_{bases,codes,page_bases,offsets,exceptions})
  MTP L45 routed experts      W4A16_NVFP4, plain weight_scale, no input_scale
  MLA q_a/kv_a/q_b/o (L3..43), FP8_PB_WO, 128x128 blocks: the fine-tune's own FP8 bytes and
  shared experts L3..44       scales, copied from --fp8-source (lossless)
  KDA q/k/v/o, lm_head        MXFP8 (E4M3, UE8M0 per 32), rounded exactly as Hyperflare's
                              scripts/quantize_glm53_attention.py does
  KDA gates, indexer, kv_b,   BF16/FP32, copied byte-identical
  norms, router, mHC, embed

  Where this layout differs from NVIDIA's, it keeps more of the fine-tune
  (each choice can be set back with a flag, or all at once with --nvidia-exact):
    --dense-mlp fp8  (L0-2 MLP lossless FP8 blocks; NVIDIA: MXFP8)
    --mtp lossless   (L45 MLA/shared lossless FP8 blocks, indexer/kv_b BF16; NVIDIA: MXFP8)
    --vision bf16    (vision tower unquantized; NVIDIA: MXFP8 attention, W4A16 NVFP4 MLP)
    --lm-head mxfp8  (same as NVIDIA; bf16 keeps it unquantized for +0.3 GiB/GPU at TP2)

lil: the Local Inference Lab vLLM layout (GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD,
"original" form, served with --quantization modelopt_mixed): NVFP4 experts
with plain scales, MXFP8 for every attention/indexer/shared-expert projection,
BF16 elsewhere.

--layout-from CONFIG takes the module -> format map from a reference
checkpoint's quantization_config instead.

NVFP4 weight scales: --weight-scale-method mse (default) searches FP8 block
scales per 16-element block to minimise weight reconstruction error, under
the per-tensor global scale (gate/up share one global so the fused w13 is
exact). Decode on SM120 runs routed experts W4A16, so this is the quantity
that decides decode quality. --weight-scale-method max reproduces the plain
ModelOpt max packing.

With --fp8-source, every weight the fine-tune shipped as block FP8 is
dequantized from those FP8 bytes in FP32 before it is quantized again (the
BF16 dequant rounds once more), and FP8_PB_WO modules are copied from it
after checking they dequantize to exactly the --source BF16 tensor.

Input scales come from quantize_layerwise.py's --save-amax file:
input_scale = amax / (6 * 448), gate/up already tied.

Usage:
    python tools/build_glm5_next_mixed_checkpoint.py \\
        --source /nvme/GLM-Steam-BF16 --fp8-source /nvme/GLM-Steam-FP8 \\
        --out /nvme/GLM-Steam-NVFP4 \\
        --input-amax /nvme/amax/glm_steam_input_amax.safetensors \\
        --chat-template glm53-ref/nvidia/chat_template.jinja
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_glm52_nvfp4_routed_experts as g52  # noqa: E402
import csf32  # noqa: E402

FP4_MAX = 6.0
FP8_MAX = 448.0
NVFP4_BLOCK = 16
MXFP8_BLOCK = 32
FP8_BLOCK = 128
E2M1_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

NVFP4 = "NVFP4"
W4A16_NVFP4 = "W4A16_NVFP4"
MXFP8 = "MXFP8"
FP8_PB_WO = "FP8_PB_WO"

# quantized_layers entries, as nvidia/GLM-5.3-Flash-FP4-Local declares them.
SPEC_NVFP4_CSF = {"quant_algo": NVFP4, "group_size": 16, "weight_scale_encoding": csf32.ENCODING}
SPEC_NVFP4 = {"quant_algo": NVFP4, "group_size": 16}
SPEC_W4A16 = {"quant_algo": W4A16_NVFP4, "group_size": 16}
SPEC_MXFP8 = {"quant_algo": MXFP8, "group_size": 32}
SPEC_FP8_PB = {"quant_algo": FP8_PB_WO, "weight_block_size": [128, 128]}

# chat_template.jinja digests Hyperflare's glm53 frontend accepts
# (hyperflare_recipes/recipes/glm53/frontend.py): NVIDIA's bundled template,
# annotated in place, and LIL's calibrated checkpoint's, replaced by the
# canonical zai-org template. Any other bytes fail `ignition export`.
HYPERFLARE_TEMPLATES = {
    "0c4099f3382d6c92700dfb99725025360966fd73032f0ecf32377c0d9e6309c5":
        "nvidia/GLM-5.3-Flash-FP4-Local@76348ddb2be2e35e39ecfc00e75dc07703f4f3d5",
    "34d5ee66b12fa6446cdae131c352b8f68cd85369e0e6fda115583805fada3891":
        "local-inference-lab/GLM-5.3-Flash-NVFP4@378ca54585c46542bad1f3cb3ed0d73ae51cdb62",
}

EXPERT_RE = re.compile(
    r"^(?P<pre>.*\.layers\.(?P<layer>\d+)\.mlp\.experts)\.(?P<expert>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)$"
)
LAYER_RE = re.compile(r"^model\.language_model\.layers\.(?P<layer>\d+)\.(?P<rest>.+)$")
ATTN_PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "b_proj", "f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj",
             "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj")
INDEXER_PROJ = ("wq_b", "wk", "weights_proj")
MLP_PROJ = ("gate_proj", "up_proj", "down_proj")
MLA_FP8 = ("q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "o_proj")
KDA_MXFP8 = ("q_proj", "k_proj", "v_proj", "o_proj")


# ---------------------------------------------------------------------------
# Layout.
# ---------------------------------------------------------------------------

class Layout:
    """Module path (checkpoint naming, no '.weight') -> quantized_layers spec dict."""

    def __init__(self, kind: str, num_layers: int, *, entries: dict[str, dict] | None = None,
                 mla_layers: frozenset[int] = frozenset(), dense_mlp: str = "fp8", mtp: str = "lossless",
                 vision: str = "bf16", lm_head: str = "mxfp8"):
        self.kind = kind
        self.entries = entries
        self.num_layers = num_layers
        self.mla_layers = mla_layers
        self.dense_mlp, self.mtp, self.vision, self.lm_head = dense_mlp, mtp, vision, lm_head
        # Longest prefix first so 'layers.45.mlp.experts' beats 'layers.4'.
        self._sorted = sorted(entries, key=len, reverse=True) if entries else []

    @classmethod
    def from_config(cls, path: Path, num_layers: int) -> tuple["Layout", dict]:
        cfg = json.loads(path.read_text())
        holder = cfg if "quantization_config" in cfg else cfg.get("text_config", {})
        qc = holder.get("quantization_config") or cfg.get("quantization")
        if qc is None:
            raise SystemExit(f"{path} has no quantization_config")
        if qc.get("quant_method") == "nvfp4_csf":
            qc = qc["source_quantization_config"]
        layers = qc.get("quantized_layers")
        if not layers:
            raise SystemExit(f"{path}: quantization_config has no quantized_layers map")
        entries = {name: dict(spec) for name, spec in layers.items()}
        # This builder writes csf_32x2_v1 or plain block scales only. Any other
        # declared encoding (e.g. vLLM's slab "csf") would describe tensors it
        # never wrote, so drop it and write plain scales.
        stripped = 0
        for spec in entries.values():
            enc = spec.get("weight_scale_encoding")
            if enc is not None and enc != csf32.ENCODING:
                del spec["weight_scale_encoding"]
                stripped += 1
        if stripped:
            print(f"  --layout-from: dropped an unsupported weight_scale_encoding from {stripped} entries "
                  f"(writing plain scales); only {csf32.ENCODING} is packed")
        qc = {**qc, "quantized_layers": copy.deepcopy(entries)}   # the config we write matches what we write
        return cls("from-config", num_layers, entries=entries), qc

    def spec(self, module: str) -> dict | None:
        if self.entries is not None:
            for prefix in self._sorted:
                if module == prefix or module.startswith(prefix + "."):
                    return self.entries[prefix]
            return None
        return self._lil(module) if self.kind == "lil" else self._hyperflare(module)

    def _lil(self, module: str) -> dict | None:
        m = EXPERT_RE.match(module)
        if m:
            return SPEC_NVFP4 if int(m.group("layer")) < self.num_layers else SPEC_W4A16
        leaf = module.rsplit(".", 1)[-1]
        if ".shared_experts." in module and leaf in MLP_PROJ:
            return {"quant_algo": MXFP8}
        if ".self_attn.indexer." in module and leaf in INDEXER_PROJ:
            return {"quant_algo": MXFP8}
        if ".self_attn." in module and leaf in ATTN_PROJ:
            return {"quant_algo": MXFP8}
        return None

    def _hyperflare(self, module: str) -> dict | None:
        m = EXPERT_RE.match(module)
        if m:
            return SPEC_NVFP4_CSF if int(m.group("layer")) < self.num_layers else SPEC_W4A16
        if module == "lm_head":
            return SPEC_MXFP8 if self.lm_head == "mxfp8" else None
        if module.startswith("model.visual."):
            if self.vision != "nvidia":
                return None
            if re.fullmatch(r"model\.visual\.blocks\.\d+\.attn\.(qkv|proj)", module):
                return SPEC_MXFP8
            if re.fullmatch(r"model\.visual\.(blocks\.\d+\.mlp\.(gate|up|down)_proj|merger\.(gate_proj|up_proj|down_proj|proj))",
                            module):
                return SPEC_W4A16
            return None
        lm = LAYER_RE.match(module)
        if not lm:
            return None
        layer, rest = int(lm.group("layer")), lm.group("rest")
        mtp = layer >= self.num_layers
        nvidia_mtp = mtp and self.mtp == "nvidia"
        leaf = rest.rsplit(".", 1)[-1]
        if rest in tuple(f"mlp.{p}" for p in MLP_PROJ):
            return SPEC_FP8_PB if self.dense_mlp == "fp8" else SPEC_MXFP8
        if rest in tuple(f"mlp.shared_experts.{p}" for p in MLP_PROJ):
            return SPEC_MXFP8 if nvidia_mtp else SPEC_FP8_PB
        if not rest.startswith("self_attn."):
            return None
        if layer in self.mla_layers:
            if rest in tuple(f"self_attn.{p}" for p in MLA_FP8):
                return SPEC_MXFP8 if nvidia_mtp else SPEC_FP8_PB
            if rest == "self_attn.kv_b_proj" or (rest.startswith("self_attn.indexer.") and leaf in INDEXER_PROJ):
                return SPEC_MXFP8 if nvidia_mtp else None
            return None
        if rest in tuple(f"self_attn.{p}" for p in KDA_MXFP8):
            return SPEC_MXFP8
        return None


def config_entries(plan: dict[str, dict], kind: str) -> dict[str, dict]:
    """quantized_layers for config.json. Hyperflare declares experts once per layer."""
    out: dict[str, dict] = {}
    for module, spec in sorted(plan.items()):
        m = EXPERT_RE.match(module)
        key = m.group("pre") if (m and kind == "hyperflare") else module
        if key in out and out[key] != spec:
            raise SystemExit(f"{key}: experts of one layer must share one declaration")
        out[key] = dict(spec)
    return out


# ---------------------------------------------------------------------------
# Quantizers.
# ---------------------------------------------------------------------------

def e2m1_round(x: torch.Tensor) -> torch.Tensor:
    """Round to the E2M1 grid exactly as g52.pack_fp4_e2m1 encodes (ties to even)."""
    bounds = g52.E2M1_BOUNDS.to(x.device)
    a = x.abs()
    ordinals = torch.searchsorted(bounds, a.contiguous())
    odd = bounds[[1, 3, 5]]
    ordinals = ordinals + torch.any(a.unsqueeze(-1) == odd, dim=-1).to(ordinals.dtype)
    return E2M1_VALUES.to(x.device)[ordinals.clamp(max=7)] * torch.sign(x)


def nvfp4_block_scales(weight: torch.Tensor, global_scale: torch.Tensor, method: str,
                       candidates: int) -> torch.Tensor:
    """Per-16-block E4M3 scales (as fp32 values), max or MSE-searched."""
    w = weight.float().reshape(*weight.shape[:-1], -1, NVFP4_BLOCK)
    amax = w.abs().amax(dim=-1)
    base = (amax / (FP4_MAX * global_scale)).clamp(min=g52.FP8_MIN, max=FP8_MAX)
    best = base.to(torch.float8_e4m3fn).float()
    if method == "max":
        return best

    def err(scale):
        s = (scale * global_scale).unsqueeze(-1)
        q = e2m1_round((w / s).clamp(-FP4_MAX, FP4_MAX))
        return (q * s - w).square().sum(dim=-1)

    best_err = err(best)
    # Smaller scales trade clipping of the block max for finer resolution of
    # everything else; larger ones rarely help but cost nothing to try.
    for r in torch.linspace(0.70, 1.10, candidates).tolist():
        cand = (base * r).clamp(min=g52.FP8_MIN, max=FP8_MAX).to(torch.float8_e4m3fn).float()
        e = err(cand)
        better = e < best_err
        best = torch.where(better, cand, best)
        best_err = torch.where(better, e, best_err)
    return best


def pack_nvfp4(weight: torch.Tensor, global_amax: torch.Tensor, method: str, candidates: int):
    global_scale = (global_amax.float() / (FP4_MAX * FP8_MAX)).clamp(min=torch.finfo(torch.float32).tiny)
    scales = nvfp4_block_scales(weight, global_scale, method, candidates)
    w = weight.float().reshape(*weight.shape[:-1], -1, NVFP4_BLOCK)
    scaled = (w / (scales * global_scale).unsqueeze(-1)).reshape(weight.shape)
    packed = g52.pack_fp4_e2m1(scaled.clamp(-FP4_MAX, FP4_MAX))
    return packed, scales.to(torch.float8_e4m3fn), global_scale.reshape(())


def nvfp4_dequant(packed: torch.Tensor, scales: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    lo = packed & 0x0F
    hi = packed >> 4
    codes = torch.stack([lo, hi], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2).long()
    vals = E2M1_VALUES.to(packed.device)[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
    vals = vals.reshape(*vals.shape[:-1], -1, NVFP4_BLOCK)
    return (vals * (scales.float() * global_scale.float()).unsqueeze(-1)).reshape(*packed.shape[:-1], -1)


def pack_mxfp8(weight: torch.Tensor):
    """E4M3 elements with one power-of-two (UE8M0) scale per 32 along K.

    Byte-for-byte the rule of Hyperflare's scripts/quantize_glm53_attention.py
    quantize_mxfp8: the smallest power of two with amax / scale <= 448 (never
    saturates), exponent 0 for an all-zero block.
    """
    k = weight.shape[-1]
    if k % MXFP8_BLOCK:
        raise ValueError(f"MXFP8 needs K % 32 == 0, got {tuple(weight.shape)}")
    w = weight.float().reshape(*weight.shape[:-1], -1, MXFP8_BLOCK)
    amax = w.abs().amax(dim=-1)
    safe = torch.where(amax > 0, amax / FP8_MAX, torch.ones_like(amax))
    exp = torch.ceil(torch.log2(safe)).clamp(-127.0, 127.0)
    q = (w / torch.exp2(exp).unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.reshape(weight.shape), (exp + 127.0).to(torch.uint8)


def mxfp8_dequant(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    w = q.float().reshape(*q.shape[:-1], -1, MXFP8_BLOCK)
    return (w * torch.exp2(scale.float() - 127).unsqueeze(-1)).reshape(q.shape)


def fp8_block_dequant(weight: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """Block-128 FP8 -> FP32, the convention of the fine-tune's weight_scale_inv (a multiplier)."""
    rows, cols = weight.shape
    s = scale_inv.float()
    if s.ndim == 4:  # ModelOpt FP8_PB_WO stores [R/128, 1, C/128, 1]
        s = s.reshape(s.shape[0], s.shape[2])
    s = s.repeat_interleave(FP8_BLOCK, 0)[:rows].repeat_interleave(FP8_BLOCK, 1)[:, :cols]
    return weight.float() * s


# ---------------------------------------------------------------------------
# Reference diff.
# ---------------------------------------------------------------------------

_SLAB_CSF_RE = re.compile(r"^(?P<base>.*)\.nvfp4_csf_(?:fixed|exceptions)$")


def load_reference_headers(path: Path) -> dict[str, tuple[str, list[int] | None]]:
    """{tensor: (dtype, shape)} from a headers .jsonl ({"file", "tensors": {name: [dtype, shape]}} per line).

    Slab CSF pairs (vLLM nvfp4_csf) map back to the logical F8_E4M3
    weight_scale. csf_32x2_v1 components are kept; their exception count is
    data-dependent, so its shape is not compared.
    """
    out: dict[str, tuple[str, list[int] | None]] = {}
    with open(path) as f:
        for line in f:
            for name, (dtype, shape) in json.loads(line)["tensors"].items():
                m = _SLAB_CSF_RE.match(name)
                if m:
                    out[m.group("base")] = ("F8_E4M3", None)
                elif name.endswith(".csf32_exceptions"):
                    out[name] = (dtype, None)
                else:
                    out[name] = (dtype, shape)
    return out


def diff_against(ours: dict[str, tuple[str, list[int] | None]], ref: dict[str, tuple[str, list[int] | None]],
                 lenient: set[str] | frozenset[str] = frozenset()) -> tuple[list[str], list[str]]:
    """(problems, notes). For keys in `lenient` (copied tensors), dtype differences are notes."""
    problems, notes = [], []
    missing = sorted(set(ref) - set(ours))
    extra = sorted(set(ours) - set(ref))
    if missing:
        problems.append(f"{len(missing)} reference tensors missing from ours, e.g. {missing[:6]}")
    if extra:
        problems.append(f"{len(extra)} tensors not in the reference, e.g. {extra[:6]}")
    mism, soft = [], []
    for k in sorted(set(ours) & set(ref)):
        (od, os_), (rd, rs) = ours[k], ref[k]
        shape_bad = rs is not None and os_ is not None and list(os_) != list(rs)
        if shape_bad or (od != rd and k not in lenient):
            mism.append(f"{k}: ours {od}{os_} vs ref {rd}{rs}")
        elif od != rd:
            soft.append(f"{k}: ours {od} vs ref {rd}")
    if mism:
        problems.append(f"{len(mism)} dtype/shape mismatches, e.g. {mism[:6]}")
    if soft:
        kinds = Counter(re.sub(r"\.\d+\.", ".N.", s.split(":")[0]) + ":" + s.split(":", 1)[1] for s in soft)
        notes.append(f"{len(soft)} copied tensors keep the source dtype where the reference differs: "
                     + "; ".join(f"{k} (x{n})" for k, n in kinds.most_common(6)))
    return problems, notes


# ---------------------------------------------------------------------------
# Build.
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True, help="BF16 dequantized checkpoint dir.")
    ap.add_argument("--fp8-source", type=Path, default=None,
                    help="The fine-tune's original block-FP8 checkpoint. Required by the hyperflare layout's "
                         "FP8_PB_WO modules; also used for FP32 dequant of every FP8 weight before re-quantizing.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--input-amax", type=Path, required=False,
                    help="quantize_layerwise.py --save-amax output (required unless --dry-run).")
    ap.add_argument("--layout", choices=["hyperflare", "lil"], default="hyperflare")
    ap.add_argument("--layout-from", type=Path, default=None,
                    help="Reference config.json whose quantization_config.quantized_layers defines the layout.")
    ap.add_argument("--dense-mlp", choices=["fp8", "mxfp8"], default="fp8", help="hyperflare: dense MLP L0-2.")
    ap.add_argument("--mtp", choices=["lossless", "nvidia"], default="lossless", help="hyperflare: L45 non-expert layout.")
    ap.add_argument("--vision", choices=["bf16", "nvidia"], default="bf16", help="hyperflare: vision tower.")
    ap.add_argument("--lm-head", choices=["mxfp8", "bf16"], default="mxfp8", help="hyperflare: vocabulary head.")
    ap.add_argument("--nvidia-exact", action="store_true",
                    help="hyperflare: mirror nvidia/GLM-5.3-Flash-FP4-Local exactly "
                         "(--dense-mlp mxfp8 --mtp nvidia --vision nvidia --lm-head mxfp8).")
    ap.add_argument("--chat-template", type=Path, default=None,
                    help="chat_template.jinja for the output. The hyperflare layout requires one Hyperflare accepts "
                         "(NVIDIA's); the source's own template is kept as chat_template.finetune.jinja.")
    ap.add_argument("--no-template-check", action="store_true", help="tests only: accept any chat template")
    ap.add_argument("--diff-against", type=Path, default=None, help="Reference headers .jsonl to match tensor-for-tensor.")
    ap.add_argument("--weight-scale-method", choices=["mse", "max"], default="max")
    ap.add_argument("--mse-candidates", type=int, default=24)
    ap.add_argument("--inputscales-shard", default="model-inputscales.safetensors",
                    help="Put every input_scale in this one file, as the references do. Empty string = inline.")
    ap.add_argument("--shard-size", type=g52.parse_size, default=5 * 1024**3)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry-run", action="store_true", help="Plan + validate keys/shapes (and --diff-against) without writing.")
    ap.add_argument("--write-plan", type=Path, default=None,
                    help="Write the planned config.json, headers.jsonl and chat_template.jinja to this dir "
                         "(for tools/check_hyperflare_glm53.py --config/--headers before building).")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-size-gib", type=float, default=None, help="Fail if the output exceeds this size.")
    args = ap.parse_args()
    if args.nvidia_exact:
        args.dense_mlp, args.mtp, args.vision, args.lm_head = "mxfp8", "nvidia", "nvidia", "mxfp8"
    return args


def read_weight_map(d: Path) -> dict[str, str]:
    index_path = d / "model.safetensors.index.json"
    if index_path.exists():
        return json.loads(index_path.read_text())["weight_map"]
    weight_map = {}  # single-shard checkpoints ship no index
    for shard in sorted(d.glob("*.safetensors")):
        weight_map.update({k: shard.name for k in read_header(shard)})
    return weight_map


def read_header(path: Path) -> dict[str, tuple[str, list[int]]]:
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(n))
    return {k: (v["dtype"], v["shape"]) for k, v in hdr.items() if k != "__metadata__"}


def read_headers(d: Path, weight_map: dict[str, str]) -> dict[str, tuple[str, list[int]]]:
    meta = {}
    for shard in sorted(set(weight_map.values())):
        meta.update(read_header(d / shard))
    return meta


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    src_cfg = json.loads((args.source / "config.json").read_text())
    if src_cfg.get("quantization_config") or src_cfg.get("text_config", {}).get("quantization_config"):
        raise SystemExit("--source config.json still has quantization_config; use the BF16 dequant")
    text_cfg = src_cfg.get("text_config", src_cfg)
    num_layers = int(text_cfg["num_hidden_layers"])

    weight_map = read_weight_map(args.source)
    src_meta = read_headers(args.source, weight_map)
    fp8_map: dict[str, str] = {}
    fp8_meta: dict[str, tuple[str, list[int]]] = {}
    if args.fp8_source:
        fp8_map = read_weight_map(args.fp8_source)
        fp8_meta = read_headers(args.fp8_source, fp8_map)
        fp8_cfg = json.loads((args.fp8_source / "config.json").read_text())
        fqc = fp8_cfg.get("quantization_config") or fp8_cfg.get("text_config", {}).get("quantization_config") or {}
        if fqc.get("weight_block_size", [128, 128]) != [128, 128]:
            raise SystemExit(f"--fp8-source uses {fqc.get('weight_block_size')} blocks; FP8_PB_WO needs [128, 128]")

    mla_layers = frozenset(int(m.group(1)) for k in weight_map
                           if (m := re.match(r"^model\.language_model\.layers\.(\d+)\.self_attn\.q_a_proj\.weight$", k)))
    if args.layout_from:
        layout, ref_qc = Layout.from_config(args.layout_from, num_layers)
        kind = "from-config"
    else:
        layout = Layout(args.layout, num_layers, mla_layers=mla_layers, dense_mlp=args.dense_mlp, mtp=args.mtp,
                        vision=args.vision, lm_head=args.lm_head)
        ref_qc, kind = None, args.layout

    # ---- plan --------------------------------------------------------------
    plan: dict[str, dict] = {}          # module -> spec
    passthrough: list[str] = []
    for key in sorted(weight_map):
        if key.endswith(".weight"):
            module = key[: -len(".weight")]
            spec = layout.spec(module)
            if spec is not None:
                plan[module] = spec
                continue
        passthrough.append(key)
    counts = Counter(json.dumps(s, sort_keys=True) for s in plan.values())
    print(f"layout {kind}: source tensors {len(weight_map)}, passthrough {len(passthrough)}, quantized modules:")
    for s, n in counts.most_common():
        print(f"  {n:6d}  {s}")
    if args.layout_from:
        unmatched = [p for p in layout.entries if not any(m == p or m.startswith(p + ".") for m in plan)]
        if unmatched:
            raise SystemExit(f"{len(unmatched)} reference quantized_layers entries match no source weight, e.g. {unmatched[:6]}")

    # Expected output keys/dtypes/shapes, from source headers alone.
    ours: dict[str, tuple[str, list[int] | None]] = {k: src_meta[k] for k in passthrough}
    for module, spec in plan.items():
        algo = spec["quant_algo"]
        out_f, in_f = src_meta[module + ".weight"][1]
        if algo in (NVFP4, W4A16_NVFP4):
            if in_f % NVFP4_BLOCK:
                raise SystemExit(f"{module}: K={in_f} not a multiple of 16")
            ours[module + ".weight"] = ("U8", [out_f, in_f // 2])
            if spec.get("weight_scale_encoding") == csf32.ENCODING:
                for comp, shape in csf32.component_shapes(out_f, in_f // NVFP4_BLOCK).items():
                    ours[f"{module}.weight_scale.csf32_{comp}"] = (csf32.COMPONENT_DTYPES[comp], shape)
            else:
                ours[module + ".weight_scale"] = ("F8_E4M3", [out_f, in_f // NVFP4_BLOCK])
            ours[module + ".weight_scale_2"] = ("F32", [])
            if algo == NVFP4:
                ours[module + ".input_scale"] = ("F32", [])
        elif algo == MXFP8:
            if in_f % MXFP8_BLOCK:
                raise SystemExit(f"{module}: K={in_f} not a multiple of 32")
            ours[module + ".weight"] = ("F8_E4M3", [out_f, in_f])
            ours[module + ".weight_scale"] = ("U8", [out_f, in_f // MXFP8_BLOCK])
        elif algo == FP8_PB_WO:
            if not args.fp8_source:
                raise SystemExit(f"{module} is FP8_PB_WO in this layout: pass --fp8-source (the fine-tune's FP8 checkpoint)")
            w8, s8 = fp8_meta.get(module + ".weight"), fp8_meta.get(module + ".weight_scale_inv")
            if (w8 is None or s8 is None or w8[0] != "F8_E4M3" or w8[1] != [out_f, in_f]
                    or s8[1] != [math.ceil(out_f / FP8_BLOCK), math.ceil(in_f / FP8_BLOCK)]
                    or out_f % FP8_BLOCK or in_f % FP8_BLOCK):
                raise SystemExit(f"{module}: --fp8-source has no 128x128 block-FP8 weight for it "
                                 f"(weight {w8}, weight_scale_inv {s8}); choose a layout that quantizes it")
            ours[module + ".weight"] = ("F8_E4M3", [out_f, in_f])
            ours[module + ".weight_scale"] = ("F32", [out_f // FP8_BLOCK, 1, in_f // FP8_BLOCK, 1])
        else:
            raise SystemExit(f"unsupported quant_algo {algo!r} for {module}")
    width = {"U8": 1, "F8_E4M3": 1, "BF16": 2, "F32": 4, "F16": 2, "I64": 8, "I32": 4, "BOOL": 1, "U16": 2, "U32": 4}
    est = sum(math.prod(s) * width[d] for d, s in ours.values() if s is not None)
    print(f"planned output: {len(ours)} tensors, {est / 1024**3:.1f} GiB "
          f"(+ CSF exceptions, typically ~1% of the expert scales)")
    if args.max_size_gib and est / 1024**3 > args.max_size_gib:
        raise SystemExit(f"planned size {est / 1024**3:.1f} GiB exceeds --max-size-gib {args.max_size_gib}")

    template_bytes = args.chat_template.read_bytes() if args.chat_template else None
    if kind == "hyperflare" and not args.no_template_check:
        tb = template_bytes if template_bytes is not None else (
            (args.source / "chat_template.jinja").read_bytes() if (args.source / "chat_template.jinja").exists() else b"")
        digest = hashlib.sha256(tb).hexdigest()
        if digest not in HYPERFLARE_TEMPLATES:
            raise SystemExit(f"chat template sha256 {digest} is not one Hyperflare's glm53 recipe accepts; pass "
                             f"--chat-template with NVIDIA's ({next(iter(HYPERFLARE_TEMPLATES.values()))})")
        print(f"chat template: {HYPERFLARE_TEMPLATES[digest]}")

    if ref_qc is not None:
        qc = copy.deepcopy(ref_qc)
    else:
        qc = {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "producer": {"name": "quant-toolkit", "version": f"build_glm5_next_mixed_checkpoint/{kind}"},
            "kv_cache_quant_algo": None,
            "quantized_layers": config_entries(plan, kind),
            "exclude_modules": [],
        }
    out_cfg = copy.deepcopy(src_cfg)
    out_cfg["quantization_config"] = qc
    if args.write_plan:
        args.write_plan.mkdir(parents=True, exist_ok=True)
        (args.write_plan / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")
        with open(args.write_plan / "headers.jsonl", "w") as f:
            f.write(json.dumps({"file": "planned", "tensors": {k: [d, s if s is not None else [0]]
                                                               for k, (d, s) in sorted(ours.items())}}) + "\n")
        if template_bytes is not None:
            (args.write_plan / "chat_template.jinja").write_bytes(template_bytes)
        print(f"plan written to {args.write_plan}")

    if args.diff_against:
        ref = load_reference_headers(args.diff_against)
        problems, notes = diff_against(ours, ref, lenient=set(passthrough))
        for n in notes:
            print(f"  note: {n}")
        if problems:
            print("DIFF vs reference FAILED:")
            for p in problems:
                print(f"  - {p}")
            return 1
        print(f"DIFF vs reference: identical key set, quantized dtypes and shapes ({len(ref)} tensors)")
    if args.dry_run:
        return 0

    if args.input_amax is None:
        raise SystemExit("--input-amax is required to build")
    amax = load_file(str(args.input_amax))
    input_amax: dict[str, float] = {}
    for name, v in amax.items():
        m = re.match(r"^(?P<pre>.*\.mlp\.experts)\.(?P<proj>gate_proj|up_proj|down_proj)\.(?P<e>\d+)\.input_quantizer$", name)
        if m:
            input_amax[f"{m.group('pre')}.{m.group('e')}.{m.group('proj')}"] = float(v.float().max())
    need = [m for m, s in plan.items() if s["quant_algo"] == NVFP4]
    missing = [m for m in need if m not in input_amax]
    if missing:
        raise SystemExit(f"{len(missing)} NVFP4 modules have no input amax, e.g. {missing[:6]}")
    bad = [m for m in need if not (math.isfinite(input_amax[m]) and input_amax[m] > 0)]
    if bad:
        raise SystemExit(f"{len(bad)} NVFP4 modules have a non-positive or non-finite input amax, e.g. {bad[:6]}")

    # ---- write -------------------------------------------------------------
    if args.out.exists():
        if not args.overwrite:
            raise SystemExit(f"{args.out} exists; pass --overwrite")
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)
    writer = g52.ShardWriter(args.out, args.shard_size)
    input_scales: dict[str, torch.Tensor] = {}
    t0 = time.time()
    err_stats = defaultdict(list)
    csf_exceptions = csf_bytes = plain_scale_bytes = 0

    passthrough_set = set(passthrough)
    with g52.TensorStore(args.source, weight_map) as store, g52.TensorStore(args.fp8_source or args.source,
                                                                             fp8_map) as fp8_store:
        def weight_fp32(module: str) -> torch.Tensor:
            """The most exact copy of a weight: FP32 dequant of the FP8 original when there is one."""
            if module + ".weight_scale_inv" in fp8_map:
                return fp8_block_dequant(fp8_store.get_tensor(module + ".weight").to(device),
                                         fp8_store.get_tensor(module + ".weight_scale_inv").to(device))
            return store.get_tensor(module + ".weight").to(device).float()

        done_modules = set()
        # Source-shard order: one sequential pass per shard instead of name
        # order (layers.10 before layers.2), which seeks across all 640 GB.
        for i, key in enumerate(sorted(weight_map, key=lambda k: (weight_map[k], k))):
            module = key[: -len(".weight")] if key.endswith(".weight") else None
            spec = plan.get(module) if module else None
            if spec is None:
                if key in passthrough_set:
                    writer.add(key, store.get_tensor(key))
                continue
            if module in done_modules:
                continue
            algo = spec["quant_algo"]

            if algo in (NVFP4, W4A16_NVFP4):
                m = EXPERT_RE.match(module)
                group = [module]
                if m and m.group("proj") in ("gate_proj", "up_proj"):
                    other = f"{m.group('pre')}.{m.group('expert')}.{'up_proj' if m.group('proj') == 'gate_proj' else 'gate_proj'}"
                    if plan.get(other) == spec:
                        group = sorted([module, other])  # gate_proj, up_proj
                weights = {g: weight_fp32(g) for g in group}
                # gate/up share one global so a fused w13 needs one weight_scale_2.
                global_amax = torch.stack([w.abs().amax().float() for w in weights.values()]).max()
                for g, w in weights.items():
                    packed, scales, gscale = pack_nvfp4(w, global_amax, args.weight_scale_method, args.mse_candidates)
                    writer.add(g + ".weight", packed.cpu())
                    if spec.get("weight_scale_encoding") == csf32.ENCODING:
                        raw = scales.view(torch.uint8).cpu().numpy()
                        parts = csf32.encode_scales(raw, "nvfp4")  # asserts lossless decode
                        for comp in csf32.COMPONENTS:
                            writer.add(f"{g}.weight_scale.csf32_{comp}", torch.from_numpy(parts[comp].copy()))
                        csf_exceptions += len(parts["exceptions"])
                        csf_bytes += sum(p.nbytes for p in parts.values())
                        plain_scale_bytes += raw.nbytes
                    else:
                        writer.add(g + ".weight_scale", scales.cpu())
                    writer.add(g + ".weight_scale_2", gscale.float().cpu().reshape(()))
                    if len(err_stats["nvfp4"]) < 4096:
                        deq = nvfp4_dequant(packed, scales, gscale)
                        err_stats["nvfp4"].append(((deq - w).square().mean() / w.square().mean().clamp(min=1e-30)).item())
                    if algo == NVFP4:
                        scale = torch.tensor(input_amax[g] / (FP4_MAX * FP8_MAX), dtype=torch.float32)
                        if args.inputscales_shard:
                            input_scales[g + ".input_scale"] = scale.reshape(())
                        else:
                            writer.add(g + ".input_scale", scale.reshape(()))
                    done_modules.add(g)
                del weights
            elif algo == MXFP8:
                w = weight_fp32(module)
                q, s = pack_mxfp8(w)
                writer.add(key, q.cpu())
                writer.add(module + ".weight_scale", s.cpu())
                if len(err_stats["mxfp8"]) < 4096:
                    deq = mxfp8_dequant(q, s)
                    err_stats["mxfp8"].append(((deq - w).square().mean() / w.square().mean().clamp(min=1e-30)).item())
                done_modules.add(module)
                del w, q, s
            elif algo == FP8_PB_WO:
                w8 = fp8_store.get_tensor(module + ".weight")
                s8 = fp8_store.get_tensor(module + ".weight_scale_inv").float()
                # The BF16 dir must be this FP8 checkpoint's dequant, or the calibration ran on other weights.
                if not torch.equal(fp8_block_dequant(w8, s8).to(torch.bfloat16), store.get_tensor(key)):
                    raise SystemExit(f"{module}: --fp8-source does not dequantize to the --source BF16 tensor")
                writer.add(key, w8)
                writer.add(module + ".weight_scale", s8.reshape(s8.shape[0], 1, s8.shape[1], 1).contiguous())
                err_stats["fp8_pb_wo (lossless)"].append(0.0)
                done_modules.add(module)
            if i % 2000 == 0:
                print(f"  {i}/{len(weight_map)} source tensors, {time.time() - t0:.0f}s", flush=True)

    out_map = writer.finalize()
    if args.inputscales_shard and input_scales:
        save_file(input_scales, str(args.out / args.inputscales_shard))
        out_map.update({k: args.inputscales_shard for k in input_scales})

    # ---- config + index + aux files ----------------------------------------
    (args.out / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")
    if kind == "hyperflare":  # flat, as nvidia/GLM-5.3-Flash-FP4-Local ships it
        hf_quant = {k: v for k, v in qc.items() if k not in ("producer", "kv_cache_quant_algo")}
    else:
        hf_quant = {"producer": qc.get("producer", {}),
                    "quantization": {k: v for k, v in qc.items() if k not in ("quant_method", "producer")}}
    (args.out / "hf_quant_config.json").write_text(json.dumps(hf_quant, indent=2) + "\n")

    total = sum((args.out / f).stat().st_size for f in set(out_map.values()))
    index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(out_map.items()))}
    (args.out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    for item in args.source.iterdir():
        if item.is_file() and item.suffix in {".json", ".jinja", ".txt", ".model"} and item.name not in {
                "config.json", "model.safetensors.index.json", "hf_quant_config.json"}:
            shutil.copy2(item, args.out / item.name)
    if template_bytes is not None:
        if (args.source / "chat_template.jinja").exists():
            shutil.copy2(args.source / "chat_template.jinja", args.out / "chat_template.finetune.jinja")
        (args.out / "chat_template.jinja").write_bytes(template_bytes)

    # ---- verify what was written against the plan ---------------------------
    written = {}
    for shard in set(out_map.values()):
        with safe_open(str(args.out / shard), framework="pt") as f:
            for k in f.keys():
                sl = f.get_slice(k)
                written[k] = (sl.get_dtype(), list(sl.get_shape()))
    problems, _ = diff_against(written, ours)
    for kind_, errs in err_stats.items():
        errs.sort()
        print(f"  {kind_} relative MSE over {len(errs)} sampled tensors: median {errs[len(errs) // 2]:.3e}, max {errs[-1]:.3e}")
    if plain_scale_bytes:
        print(f"  csf_32x2_v1: expert scales {plain_scale_bytes / 1024**3:.2f} GiB -> {csf_bytes / 1024**3:.2f} GiB, "
              f"{csf_exceptions} exceptions")
    print(f"wrote {len(written)} tensors, {total / 1024**3:.1f} GiB, in {(time.time() - t0) / 60:.1f} min to {args.out}")
    if problems:
        print("WRITTEN CHECKPOINT DOES NOT MATCH PLAN:")
        for p in problems:
            print(f"  - {p}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
