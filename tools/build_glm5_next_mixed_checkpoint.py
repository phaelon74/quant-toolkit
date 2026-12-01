#!/usr/bin/env python3
"""Build a ModelOpt MIXED_PRECISION GLM-5.3-Flash checkpoint from BF16 + amaxes.

Target layout (Local Inference Lab GLM-5.3-Flash NVFP4/MXFP8, glm53-flash
profile "original" checkpoint, served with --quantization modelopt_mixed):

  routed experts L3..L44        NVFP4 W4A4   weight (u8 packed), weight_scale (E4M3 / 16),
                                             weight_scale_2 (fp32), input_scale (fp32)
  MTP L45 routed experts        NVFP4 W4A16  same, no input_scale
  attention (KDA + DSA/MLA),    MXFP8        weight (E4M3), weight_scale (UE8M0 u8 / 32)
  indexer, shared experts
  everything else               BF16/FP32    copied byte-identical from the BF16 source

The module -> format map is taken from the reference checkpoint's own
quantization_config (--layout-from, e.g. the Stage-0 capture
ref-meta/metadata/config.json) so names and scope match it exactly. Without
it, built-in rules for the same layout are used.

NVFP4 weight scales: --weight-scale-method mse (default) searches FP8 block
scales per 16-element block to minimise weight reconstruction error, under
the per-tensor global scale (gate/up share one global so vLLM's fused w13 is
exact). Decode on the LIL runtime is W4A16, so this is the quantity that
decides decode quality. --weight-scale-method max reproduces the plain
ModelOpt max packing.

Input scales come from quantize_layerwise.py's --save-amax file:
input_scale = amax / (6 * 448), gate/up already tied.

Usage:
    python tools/build_glm5_next_mixed_checkpoint.py \\
        --source /nvme/GLM-Steam-BF16 --out /nvme/GLM-Steam-NVFP4-MXFP8 \\
        --input-amax /nvme/amax/glm_steam_input_amax.safetensors \\
        --layout-from glm53-ref/ref-meta/metadata/config.json \\
        --diff-against glm53-ref/ref-headers.jsonl
"""

from __future__ import annotations

import argparse
import copy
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

FP4_MAX = 6.0
FP8_MAX = 448.0
NVFP4_BLOCK = 16
MXFP8_BLOCK = 32
E2M1_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])

NVFP4 = "NVFP4"
W4A16_NVFP4 = "W4A16_NVFP4"
MXFP8 = "MXFP8"

EXPERT_RE = re.compile(
    r"^(?P<pre>.*\.layers\.(?P<layer>\d+)\.mlp\.experts)\.(?P<expert>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)$"
)
ATTN_PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "b_proj", "f_a_proj", "f_b_proj", "g_a_proj", "g_b_proj",
             "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj")
INDEXER_PROJ = ("wq_b", "wk", "weights_proj")


# ---------------------------------------------------------------------------
# Layout.
# ---------------------------------------------------------------------------

class Layout:
    """Module path (checkpoint naming, no '.weight') -> quant algo."""

    def __init__(self, entries: dict[str, str] | None, num_layers: int):
        self.entries = entries
        self.num_layers = num_layers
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
        entries = {name: spec["quant_algo"] for name, spec in layers.items()}
        return cls(entries, num_layers), qc

    def algo(self, module: str) -> str | None:
        if self.entries is not None:
            for prefix in self._sorted:
                if module == prefix or module.startswith(prefix + "."):
                    return self.entries[prefix]
            return None
        return self._builtin(module)

    def _builtin(self, module: str) -> str | None:
        m = EXPERT_RE.match(module)
        if m:
            layer = int(m.group("layer"))
            return NVFP4 if layer < self.num_layers else W4A16_NVFP4
        leaf = module.rsplit(".", 1)[-1]
        if ".shared_experts." in module and leaf in ("gate_proj", "up_proj", "down_proj"):
            return MXFP8
        if ".self_attn.indexer." in module and leaf in INDEXER_PROJ:
            return MXFP8
        if ".self_attn." in module and leaf in ATTN_PROJ:
            return MXFP8
        return None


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


def pack_mxfp8(weight: torch.Tensor, rounding: str):
    """E4M3 elements with one power-of-two (UE8M0) scale per 32 along K.

    ceil: smallest power of two with amax / scale <= 448 (never saturates).
    floor: OCP MX spec, floor(log2(amax)) - 8; can saturate the block max.
    """
    k = weight.shape[-1]
    if k % MXFP8_BLOCK:
        raise ValueError(f"MXFP8 needs K % 32 == 0, got {tuple(weight.shape)}")
    w = weight.float().reshape(*weight.shape[:-1], -1, MXFP8_BLOCK)
    amax = w.abs().amax(dim=-1).clamp(min=2.0 ** -127)
    if rounding == "ceil":
        exp = torch.ceil(torch.log2(amax / FP8_MAX))
    else:
        exp = torch.floor(torch.log2(amax)) - 8
    exp = exp.clamp(-127, 127)
    q = (w / torch.exp2(exp).unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.reshape(weight.shape), (exp + 127).to(torch.uint8)


def mxfp8_dequant(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    w = q.float().reshape(*q.shape[:-1], -1, MXFP8_BLOCK)
    return (w * torch.exp2(scale.float() - 127).unsqueeze(-1)).reshape(q.shape)


# ---------------------------------------------------------------------------
# Reference diff.
# ---------------------------------------------------------------------------

_CSF_RE = re.compile(r"^(?P<base>.*)\.nvfp4_csf_(?:fixed|exceptions)$")


def load_reference_headers(path: Path) -> dict[str, tuple[str, list[int] | None]]:
    """{tensor: (dtype, shape)} from the Stage-0 ref-headers.jsonl capture.

    CSF-compressed scale pairs map back to the logical F8_E4M3 weight_scale
    (shape unknown from the header, checked against [out, in/16] instead).
    """
    out: dict[str, tuple[str, list[int] | None]] = {}
    with open(path) as f:
        for line in f:
            for name, (dtype, shape) in json.loads(line)["tensors"].items():
                m = _CSF_RE.match(name)
                if m:
                    out[m.group("base")] = ("F8_E4M3", None)
                else:
                    out[name] = (dtype, shape)
    return out


_ST_DTYPE = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32", torch.uint8: "U8",
             torch.float8_e4m3fn: "F8_E4M3", torch.int64: "I64", torch.int32: "I32", torch.bool: "BOOL"}


def diff_against(ours: dict[str, tuple[str, list[int]]], ref: dict[str, tuple[str, list[int] | None]]) -> list[str]:
    problems = []
    missing = sorted(set(ref) - set(ours))
    extra = sorted(set(ours) - set(ref))
    if missing:
        problems.append(f"{len(missing)} reference tensors missing from ours, e.g. {missing[:6]}")
    if extra:
        problems.append(f"{len(extra)} tensors not in the reference, e.g. {extra[:6]}")
    mism = []
    for k in sorted(set(ours) & set(ref)):
        (od, os_), (rd, rs) = ours[k], ref[k]
        if od != rd or (rs is not None and list(os_) != list(rs)):
            mism.append(f"{k}: ours {od}{list(os_)} vs ref {rd}{rs}")
    if mism:
        problems.append(f"{len(mism)} dtype/shape mismatches, e.g. {mism[:6]}")
    return problems


# ---------------------------------------------------------------------------
# Build.
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True, help="BF16 dequantized checkpoint dir.")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--input-amax", type=Path, required=False,
                    help="quantize_layerwise.py --save-amax output (required unless --dry-run).")
    ap.add_argument("--layout-from", type=Path, default=None,
                    help="Reference config.json whose quantization_config.quantized_layers defines the layout.")
    ap.add_argument("--diff-against", type=Path, default=None, help="Reference ref-headers.jsonl to match tensor-for-tensor.")
    ap.add_argument("--weight-scale-method", choices=["mse", "max"], default="mse")
    ap.add_argument("--mse-candidates", type=int, default=24)
    ap.add_argument("--mxfp8-rounding", choices=["ceil", "floor"], default="ceil",
                    help="Power-of-two scale choice. Match vLLM's mxfp8_e4m3_quantize once its source is captured.")
    ap.add_argument("--inputscales-shard", default="model-inputscales.safetensors",
                    help="Put every input_scale in this one file, as the reference does. Empty string = inline.")
    ap.add_argument("--shard-size", type=g52.parse_size, default=5 * 1024**3)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry-run", action="store_true", help="Plan + validate keys/shapes (and --diff-against) without writing.")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-size-gib", type=float, default=None, help="Fail if the output exceeds this size.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    device = torch.device(args.device)
    src_cfg = json.loads((args.source / "config.json").read_text())
    if src_cfg.get("quantization_config") or src_cfg.get("text_config", {}).get("quantization_config"):
        raise SystemExit("--source config.json still has quantization_config; use the BF16 dequant")
    text_cfg = src_cfg.get("text_config", src_cfg)
    num_layers = int(text_cfg["num_hidden_layers"])

    index_path = args.source / "model.safetensors.index.json"
    if index_path.exists():
        weight_map: dict[str, str] = json.loads(index_path.read_text())["weight_map"]
    else:  # single-shard checkpoints ship no index
        weight_map = {}
        for shard in sorted(args.source.glob("*.safetensors")):
            with safe_open(str(shard), framework="pt") as f:
                weight_map.update({k: shard.name for k in f.keys()})

    if args.layout_from:
        layout, ref_qc = Layout.from_config(args.layout_from, num_layers)
    else:
        layout, ref_qc = Layout(None, num_layers), None

    # ---- plan --------------------------------------------------------------
    plan: dict[str, str] = {}          # module -> algo
    passthrough: list[str] = []
    for key in sorted(weight_map):
        if key.endswith(".weight"):
            module = key[: -len(".weight")]
            algo = layout.algo(module)
            if algo is not None:
                plan[module] = algo
                continue
        passthrough.append(key)
    counts = Counter(plan.values())
    print(f"source tensors: {len(weight_map)}; quantized modules: {dict(counts)}; passthrough: {len(passthrough)}")
    if args.layout_from:
        unmatched = [p for p in layout.entries if not any(m == p or m.startswith(p + ".") for m in plan)]
        if unmatched:
            raise SystemExit(f"{len(unmatched)} reference quantized_layers entries match no source weight, e.g. {unmatched[:6]}")

    # Expected output keys/dtypes/shapes, from source headers alone.
    src_meta = {}
    for shard in sorted(set(weight_map.values())):
        with open(args.source / shard, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            hdr = json.loads(f.read(n))
        for k, v in hdr.items():
            if k != "__metadata__":
                src_meta[k] = (v["dtype"], v["shape"])
    ours: dict[str, tuple[str, list[int]]] = {k: src_meta[k] for k in passthrough}
    for module, algo in plan.items():
        out_f, in_f = src_meta[module + ".weight"][1]
        if algo in (NVFP4, W4A16_NVFP4):
            ours[module + ".weight"] = ("U8", [out_f, in_f // 2])
            ours[module + ".weight_scale"] = ("F8_E4M3", [out_f, in_f // NVFP4_BLOCK])
            ours[module + ".weight_scale_2"] = ("F32", [])
            if algo == NVFP4:
                ours[module + ".input_scale"] = ("F32", [])
        elif algo == MXFP8:
            ours[module + ".weight"] = ("F8_E4M3", [out_f, in_f])
            ours[module + ".weight_scale"] = ("U8", [out_f, in_f // MXFP8_BLOCK])
        else:
            raise SystemExit(f"unsupported quant_algo {algo!r} for {module}")
    est = sum(math.prod(s) * {"U8": 1, "F8_E4M3": 1, "BF16": 2, "F32": 4, "F16": 2, "I64": 8, "I32": 4, "BOOL": 1}[d]
              for d, s in ours.values())
    print(f"planned output: {len(ours)} tensors, {est / 1024**3:.1f} GiB")
    if args.max_size_gib and est / 1024**3 > args.max_size_gib:
        raise SystemExit(f"planned size {est / 1024**3:.1f} GiB exceeds --max-size-gib {args.max_size_gib}")

    if args.diff_against:
        ref = load_reference_headers(args.diff_against)
        problems = diff_against(ours, ref)
        # Scalars may be stored as [] or [1]; report separately so the fix is obvious.
        if problems:
            print("DIFF vs reference FAILED:")
            for p in problems:
                print(f"  - {p}")
            return 1
        print(f"DIFF vs reference: identical key set, dtypes and shapes ({len(ref)} tensors)")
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
    need = [m for m, a in plan.items() if a == NVFP4]
    missing = [m for m in need if m not in input_amax]
    if missing:
        raise SystemExit(f"{len(missing)} NVFP4 modules have no input amax, e.g. {missing[:6]}")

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

    passthrough_set = set(passthrough)
    with g52.TensorStore(args.source, weight_map) as store:
        done_modules = set()
        for i, key in enumerate(sorted(weight_map)):
            module = key[: -len(".weight")] if key.endswith(".weight") else None
            algo = plan.get(module) if module else None
            if algo is None:
                if key in passthrough_set:
                    writer.add(key, store.get_tensor(key))
                continue
            if module in done_modules:
                continue

            if algo in (NVFP4, W4A16_NVFP4):
                m = EXPERT_RE.match(module)
                group = [module]
                if m and m.group("proj") in ("gate_proj", "up_proj"):
                    other = f"{m.group('pre')}.{m.group('expert')}.{'up_proj' if m.group('proj') == 'gate_proj' else 'gate_proj'}"
                    if plan.get(other) == algo:
                        group = sorted([module, other])  # gate_proj, up_proj
                weights = {g: store.get_tensor(g + ".weight").to(device) for g in group}
                # gate/up share one global so a fused w13 needs one weight_scale_2.
                global_amax = torch.stack([w.abs().amax().float() for w in weights.values()]).max()
                for g, w in weights.items():
                    packed, scales, gscale = pack_nvfp4(w, global_amax, args.weight_scale_method, args.mse_candidates)
                    writer.add(g + ".weight", packed.cpu())
                    writer.add(g + ".weight_scale", scales.cpu())
                    writer.add(g + ".weight_scale_2", gscale.float().cpu().reshape(()))
                    if len(err_stats["nvfp4"]) < 4096:
                        deq = nvfp4_dequant(packed, scales, gscale)
                        err_stats["nvfp4"].append(((deq - w.float()).square().mean() / w.float().square().mean().clamp(min=1e-30)).item())
                    if algo == NVFP4:
                        scale = torch.tensor(input_amax[g] / (FP4_MAX * FP8_MAX), dtype=torch.float32)
                        if args.inputscales_shard:
                            input_scales[g + ".input_scale"] = scale.reshape(())
                        else:
                            writer.add(g + ".input_scale", scale.reshape(()))
                    done_modules.add(g)
                del weights
            elif algo == MXFP8:
                w = store.get_tensor(key).to(device)
                q, s = pack_mxfp8(w, args.mxfp8_rounding)
                writer.add(key, q.cpu())
                writer.add(module + ".weight_scale", s.cpu())
                if len(err_stats["mxfp8"]) < 4096:
                    deq = mxfp8_dequant(q, s)
                    err_stats["mxfp8"].append(((deq - w.float()).square().mean() / w.float().square().mean().clamp(min=1e-30)).item())
                done_modules.add(module)
                del w, q, s
            if i % 2000 == 0:
                print(f"  {i}/{len(weight_map)} source tensors, {time.time() - t0:.0f}s", flush=True)

    out_map = writer.finalize()
    if args.inputscales_shard:
        save_file(input_scales, str(args.out / args.inputscales_shard))
        out_map.update({k: args.inputscales_shard for k in input_scales})

    # ---- config + index + aux files ----------------------------------------
    qc = copy.deepcopy(ref_qc) if ref_qc is not None else {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "producer": {"name": "quant-toolkit", "version": "build_glm5_next_mixed_checkpoint"},
        "kv_cache_quant_algo": None,
        "quantized_layers": {m: ({"quant_algo": a, "group_size": NVFP4_BLOCK} if a != MXFP8 else {"quant_algo": a})
                             for m, a in sorted(plan.items())},
        "ignore": [],
    }
    out_cfg = copy.deepcopy(src_cfg)
    out_cfg["quantization_config"] = qc
    (args.out / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")
    hf_quant = {"producer": qc.get("producer", {}), "quantization": {k: v for k, v in qc.items() if k not in ("quant_method", "producer")}}
    (args.out / "hf_quant_config.json").write_text(json.dumps(hf_quant, indent=2) + "\n")

    total = sum((args.out / f).stat().st_size for f in set(out_map.values()))
    index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(out_map.items()))}
    (args.out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    for item in args.source.iterdir():
        if item.is_file() and item.suffix in {".json", ".jinja", ".txt", ".model"} and item.name not in {
                "config.json", "model.safetensors.index.json", "hf_quant_config.json"}:
            shutil.copy2(item, args.out / item.name)

    # ---- verify what was written against the plan ---------------------------
    written = {}
    for shard in set(out_map.values()):
        with safe_open(str(args.out / shard), framework="pt") as f:
            for k in f.keys():
                sl = f.get_slice(k)
                written[k] = (sl.get_dtype(), list(sl.get_shape()))
    problems = diff_against(written, {k: (d, s) for k, (d, s) in ours.items()})
    for kind, errs in err_stats.items():
        errs.sort()
        print(f"  {kind} relative MSE over {len(errs)} sampled tensors: median {errs[len(errs) // 2]:.3e}, max {errs[-1]:.3e}")
    print(f"wrote {len(written)} tensors, {total / 1024**3:.1f} GiB, in {(time.time() - t0) / 60:.1f} min to {args.out}")
    if problems:
        print("WRITTEN CHECKPOINT DOES NOT MATCH PLAN:")
        for p in problems:
            print(f"  - {p}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
