#!/usr/bin/env python3
"""Preflight a GLM-5.3-Flash checkpoint against Hyperflare's glm53 recipe.

`ignition export` spends a long time loading, tuning and compiling before a
rank finds a tensor it cannot load. This checks, on the CPU and in minutes,
the rules the recipe's weight loader applies
(hyperflare_recipes/recipes/glm53/weights.py, components/weights.py and
ignition/preparation/quantization.py), for every module it loads:

  * config: model_type / architectures / the text geometry GlmWeightLoader pins
  * quantization_config: modelopt MIXED_PRECISION, no KV quantization, and a
    declaration Hyperflare accepts for every projection and expert layer
  * each projection's tensors, dtypes and shapes for its declared format;
    gate/up (dense, shared) declared alike; MLA kv_b BF16 or MXFP8
  * routed experts: csf_32x2_v1 component geometry, FP32 scalar
    weight_scale_2/input_scale for every expert and projection
  * chat_template.jinja is one the glm53 frontend accepts
  * the index: total_size, every shard present and agreeing with it
  * values (checkpoint dir, unless --no-values): finite positive scalars, gate/up
    weight_scale_2 equal, every CSF matrix passing the specification and decoding

With Hyperflare installed (its .venv), the format rules come from the
installed `ignition`; otherwise from the copy below, taken from
NVIDIA/hyperflare-inference@2acc3f3a5fa5b3b3e5c334cdcf2619a840104c77.

    python tools/check_hyperflare_glm53.py /nvme/GLM-Steam-NVFP4
    python tools/check_hyperflare_glm53.py --config c.json --headers h.jsonl --template t.jinja   # headers only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import csf32  # noqa: E402

TEXT = "model.language_model"
GEOMETRY = {
    "hidden_size": 4096, "num_hidden_layers": 45, "intermediate_size": 12288,
    "moe_intermediate_size": 2048, "n_routed_experts": 288, "n_shared_experts": 1,
    "first_k_dense_replace": 3, "num_attention_heads": 64, "q_lora_rank": 1536,
    "kv_lora_rank": 512, "qk_nope_head_dim": 256, "qk_rope_head_dim": 0,
    "v_head_dim": 256, "linear_num_heads": 64, "linear_head_dim": 128,
    "linear_conv_kernel_dim": 4, "index_n_heads": 32, "index_head_dim": 128,
    "swiglu_limit": 10.0, "hc_mult": 4,
}
ACCEPTED_TEMPLATES = {
    "0c4099f3382d6c92700dfb99725025360966fd73032f0ecf32377c0d9e6309c5": "nvidia/GLM-5.3-Flash-FP4-Local@76348dd",
    "34d5ee66b12fa6446cdae131c352b8f68cd85369e0e6fda115583805fada3891": "local-inference-lab/GLM-5.3-Flash-NVFP4@378ca54",
}


# --- ignition/preparation/quantization.py (vendored; see module docstring) ---

def _quantized_layers(config):
    quant = config.get("quantization_config")
    if (not isinstance(quant, Mapping) or quant.get("quant_method") not in ("modelopt", "modelopt_mixed")
            or quant.get("quant_algo") != "MIXED_PRECISION"
            or quant.get("kv_cache_quant_algo") is not None):
        raise ValueError("expected modelopt MIXED_PRECISION with unquantized KV")
    layers = quant.get("quantized_layers")
    if not isinstance(layers, Mapping):
        raise ValueError("missing quantized_layers mapping")
    return layers


def _linear_format(layers, prefix):
    entry = layers.get(prefix)
    if not isinstance(entry, Mapping):
        raise ValueError(f"{prefix}: missing quantized_layers declaration")
    algo = entry.get("quant_algo")
    if algo == "FP8_PB_WO":
        if (entry.get("weight_block_size") != [128, 128] or entry.get("group_size") is not None
                or entry.get("weight_scale_encoding") is not None):
            raise ValueError(f"{prefix}: unsupported block-FP8 quantization {entry!r}")
        return "block_fp8"
    if algo in ("IQ2_XXS", "Q8_0"):
        group, payload = (256, 66) if algo == "IQ2_XXS" else (32, 34)
        if (entry.get("group_size") != group or entry.get("block_payload_bytes") != payload
                or entry.get("packing") != "ggml" or entry.get("weight_scale_encoding") is not None):
            raise ValueError(f"{prefix}: invalid {algo} block encoding {entry!r}")
        return algo.lower()
    if algo == "FP8" and entry.get("group_size") is None and entry.get("weight_scale_encoding") is None:
        return "tensor_fp8"
    group = {"MXFP8": 32, "MXFP4": 32, "NVFP4": 16, "W4A16_NVFP4": 16}.get(algo)
    declared_group = entry.get("group_size")
    block = entry.get("weight_block_size")
    if algo == "MXFP8" and block == [1, 32] and declared_group is None:
        declared_group = 32
    if (group is None or declared_group != group
            or (block is not None and block != [1, group])):
        raise ValueError(f"{prefix}: unsupported linear quantization {entry!r}")
    if entry.get("weight_scale_encoding") is not None:
        raise ValueError(f"{prefix}: dense projections require ordinary block scales")
    return algo.lower() if algo in ("MXFP8", "MXFP4") else "nvfp4"


def _expert_format(layers, prefix):
    entry = layers.get(prefix)
    if not isinstance(entry, Mapping):
        raise ValueError(f"{prefix}: missing expert quantization declaration")
    if entry.get("weight_scale_encoding") in ("csf", "csf_32x2_v1"):
        if entry.get("quant_algo") == "NVFP4" and entry.get("group_size") == 16:
            return "nvfp4_csf", "a4"
        raise ValueError(f"{prefix}: unsupported compressed expert scales")
    fmt = _linear_format(layers, prefix)
    if fmt in ("iq2_xxs", "q8_0"):
        return fmt, "a16"
    if fmt == "mxfp8":
        return fmt, "a8"
    if fmt not in ("nvfp4", "mxfp4"):
        raise ValueError(f"{prefix}: expected FP4 or GGML block-quantized experts")
    mode = "a16" if entry["quant_algo"] == "W4A16_NVFP4" else "a8" if fmt == "mxfp4" else "a4"
    return fmt, mode


try:  # the authoritative rules, when running in Hyperflare's environment
    from ignition.preparation.quantization import expert_format, linear_format, quantized_layers
    RULES = "installed ignition"
except ImportError:
    quantized_layers, linear_format, expert_format = _quantized_layers, _linear_format, _expert_format
    RULES = "vendored ignition@2acc3f3"


# ---------------------------------------------------------------------------

class Checker:
    """`strict_geometry` pins the real GLM-5.3-Flash shape, as GlmWeightLoader does.

    Without it (tests on tiny models), layer count, experts and widths come from
    the config, and attention types from which projections exist.
    """

    def __init__(self, config: dict, tensors: dict[str, tuple[str, list[int]]], *, strict_geometry: bool = True):
        self.config = config
        self.t = tensors
        self.strict = strict_geometry
        self.errors: list[str] = []
        self.notes: list[str] = []
        self.formats: Counter = Counter()
        text = config.get("text_config", config)
        self.num_layers = int(text.get("num_hidden_layers", 45))
        self.n_experts = int(text.get("n_routed_experts", 288))
        self.first_dense = int(text.get("first_k_dense_replace", 3))
        self.hidden = int(text.get("hidden_size", 4096))
        self.moe_inter = int(text.get("moe_intermediate_size", 2048))
        try:
            self.layers = quantized_layers(config)
        except ValueError as e:
            self.layers = {}
            self.errors.append(f"quantization_config: {e}")

    def err(self, msg):
        self.errors.append(msg)

    def need(self, name, dtype=None, shape=None) -> bool:
        got = self.t.get(name)
        if got is None:
            self.err(f"missing tensor {name}")
            return False
        dtypes = (dtype,) if isinstance(dtype, str) else dtype
        if dtypes and got[0] not in dtypes:
            self.err(f"{name}: dtype {got[0]}, expected {'/'.join(dtypes)}")
            return False
        if shape is not None and list(got[1]) not in ([list(s) for s in shape] if isinstance(shape, tuple) else [list(shape)]):
            self.err(f"{name}: shape {got[1]}, expected {shape}")
            return False
        return True

    def scalar(self, name):
        got = self.t.get(name)
        if got is None:
            self.err(f"missing tensor {name}")
        elif got[0] != "F32" or math.prod(got[1]) != 1:
            self.err(f"{name}: expected an FP32 scalar, got {got[0]}{got[1]}")

    def linear(self, prefix) -> str | None:
        """Mirror DirectWeightLoader.linear_format + load_linear_group's tensor checks."""
        if prefix in self.layers:
            try:
                fmt = linear_format(self.layers, prefix)
            except ValueError as e:
                self.err(str(e))
                return None
        else:
            w = self.t.get(prefix + ".weight")
            if w is None:
                self.err(f"missing tensor {prefix}.weight")
                return None
            extra = [n for n in self.t if n.startswith(prefix + ".") and n not in (prefix + ".weight", prefix + ".bias")]
            if w[0] not in ("BF16", "F32") or len(w[1]) != 2 or extra:
                self.err(f"{prefix}: missing quantized_layers declaration for non-plain weight storage ({w[0]}, {extra[:3]})")
                return None
            fmt = {"BF16": "bfloat16", "F32": "float32"}[w[0]]
        self.formats[fmt] += 1
        w = self.t.get(prefix + ".weight")
        if w is None:
            self.err(f"missing tensor {prefix}.weight")
            return fmt
        if len(w[1]) != 2:
            self.err(f"{prefix}.weight: expected 2-D, got {w[1]}")
            return fmt
        n, k = w[1]
        if fmt == "block_fp8":
            self.need(prefix + ".weight", "F8_E4M3")
            if n % 128 or k % 128:
                self.err(f"{prefix}: block-FP8 needs 128-aligned [N, K], got {w[1]}")
            self.need(prefix + ".weight_scale", "F32", ((n // 128, k // 128), (n // 128, 1, k // 128, 1)))
        elif fmt == "mxfp8":
            self.need(prefix + ".weight", "F8_E4M3")
            s = self.t.get(prefix + ".weight_scale")
            if s is None or s[0] not in ("U8", "F8_E8M0") or len(s[1]) != 2 or s[1][0] < n or s[1][1] < k // 32:
                self.err(f"{prefix}.weight_scale: MXFP8 block scale geometry mismatch ({s})")
        elif fmt == "nvfp4":
            self.need(prefix + ".weight", "U8")
            self.need(prefix + ".weight_scale", "F8_E4M3", [n, k * 2 // 16])
            self.scalar(prefix + ".weight_scale_2")
            if self.layers[prefix].get("quant_algo") == "NVFP4":
                self.scalar(prefix + ".input_scale")
        elif fmt not in ("bfloat16", "float32"):
            self.notes.append(f"{prefix}: format {fmt} not checked in detail")
        return fmt

    def group(self, prefixes):
        fmts = {self.linear(p) for p in prefixes}
        if len(fmts) != 1:
            self.err(f"fused projections must use the same quantization format: {prefixes} -> {fmts}")

    def experts(self, layer):
        prefix = f"{TEXT}.layers.{layer}.mlp.experts"
        try:
            fmt, mode = expert_format(self.layers, prefix)
        except ValueError as e:
            self.err(str(e))
            return
        self.formats[f"experts:{fmt}/{mode}"] += 1
        h, i = self.hidden, self.moe_inter
        shapes = {"gate_proj": (i, h), "up_proj": (i, h), "down_proj": (h, i)}
        for e in range(self.n_experts):
            for proj, (n, k) in shapes.items():
                p = f"{prefix}.{e}.{proj}"
                if fmt == "mxfp8":
                    self.need(p + ".weight", "F8_E4M3", [n, k])
                    self.need(p + ".weight_scale", ("U8", "F8_E8M0"), [n, k // 32])
                    continue
                self.need(p + ".weight", "U8", [n, k // 2])
                self.scalar(p + ".weight_scale_2")
                if fmt == "nvfp4_csf":
                    want = csf32.component_shapes(n, k // 16)
                    if f"{p}.weight_scale.csf32_bases" not in self.t and f"{p}.weight_scale.nvfp4_csf_fixed" in self.t:
                        self.need(f"{p}.weight_scale.nvfp4_csf_exceptions", "U32")
                        continue
                    for comp, shape in want.items():
                        self.need(f"{p}.weight_scale.csf32_{comp}", csf32.COMPONENT_DTYPES[comp], shape)
                    self.scalar(p + ".input_scale")
                else:
                    self.need(p + ".weight_scale", "F8_E4M3", [n, k // 16])
                    if mode == "a4":
                        self.scalar(p + ".input_scale")

    def run(self):
        cfg = self.config
        if cfg.get("model_type") != "glm5_next" or cfg.get("architectures") != ["Glm5NextForConditionalGeneration"]:
            self.err("GLM weights require model_type glm5_next and Glm5NextForConditionalGeneration")
        text = dict(cfg.get("text_config", {}))
        try:
            from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig
            text = Glm5NextConfig.from_dict(cfg).text_config.to_dict()
        except Exception:  # noqa: BLE001 - checked with raw keys below
            self.notes.append("transformers glm5_next unavailable: config defaults not resolved")
        for key, want in (GEOMETRY.items() if self.strict else ()):
            if key not in text:
                self.notes.append(f"text_config.{key} absent (transformers default applies)")
            elif text[key] != want:
                self.err(f"GLM {key} requires {want}, got {text[key]}")

        self.linear("lm_head")
        for name in (f"{TEXT}.embed_tokens.weight", f"{TEXT}.norm.weight"):
            self.need(name)
        mtp = f"{TEXT}.layers.{self.num_layers}.eh_proj.weight" in self.t
        if not mtp:
            if self.strict:
                self.notes.append(f"no MTP layer {self.num_layers}: export with --no-mtp")
        for layer in range(self.num_layers + int(mtp)):
            pre = f"{TEXT}.layers.{layer}"
            a = pre + ".self_attn"
            kda = (layer < self.num_layers and layer % 4 != 3) if self.strict else f"{a}.q_a_proj.weight" not in self.t
            if kda:
                for name in ("f_b_proj", "g_b_proj", "q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj", "o_proj"):
                    self.linear(f"{a}.{name}")
                for name in ("A_log", "dt_bias", "o_norm.weight", "q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"):
                    self.need(f"{a}.{name}")
            else:
                for name in ("indexer.wq_b", "q_a_proj", "kv_a_proj_with_mqa", "indexer.wk", "indexer.weights_proj",
                             "q_b_proj", "o_proj"):
                    self.linear(f"{a}.{name}")
                if self.linear(f"{a}.kv_b_proj") not in ("mxfp8", "bfloat16"):
                    self.err(f"{a}.kv_b_proj: MLA absorption requires BF16 or MXFP8 weights")
                for name in ("q_a_layernorm.weight", "kv_a_layernorm.weight", "indexer.k_norm.weight",
                             "indexer.k_norm.bias", "indexer.index_kpool_compress_ape", "indexer.index_kpool_compress_gate"):
                    self.need(f"{a}.{name}")
            m = pre + ".mlp"
            if layer < self.first_dense:
                self.group((f"{m}.gate_proj", f"{m}.up_proj"))
                self.linear(f"{m}.down_proj")
            else:
                self.group((f"{m}.shared_experts.gate_proj", f"{m}.shared_experts.up_proj"))
                self.linear(f"{m}.shared_experts.down_proj")
                self.need(f"{m}.gate.weight")
                self.need(f"{m}.gate.e_score_correction_bias")
                self.experts(layer)
            residual = ("input_layernorm.weight", "post_attention_layernorm.weight")
            if layer < self.num_layers:  # the MTP layer has no mHC parameters
                residual += ("hc_attn_base", "hc_attn_fn", "hc_attn_scale", "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale")
            for name in residual:
                self.need(f"{pre}.{name}")
        for name in ("enorm", "hnorm", "eh_proj", "shared_head.norm") if mtp else ():
            self.need(f"{TEXT}.layers.{self.num_layers}.{name}.weight")
        # Vision: every 2-D projection loads through load_linear.
        vision = sorted({n.rsplit(".", 1)[0] for n, (_, s) in self.t.items()
                         if n.startswith("model.visual.") and n.endswith(".weight") and len(s) == 2
                         and "norm" not in n})
        if not vision:
            self.notes.append("no vision tower tensors (prepare with --language-model-only)")
        for p in vision:
            self.linear(p)
        # Every declaration must name something that exists.
        prefixes = set()
        for n in self.t:
            parts = n.split(".")
            prefixes.update(".".join(parts[:i]) for i in range(1, len(parts)))
        stale = [p for p in self.layers if p not in prefixes]
        if stale:
            self.err(f"{len(stale)} quantized_layers entries name no tensors, e.g. {stale[:4]}")


def load_dir_tensors(d: Path) -> tuple[dict, dict, list[str]]:
    errors = []
    index = json.loads((d / "model.safetensors.index.json").read_text())
    total = index.get("metadata", {}).get("total_size")
    if type(total) is not int or total <= 0:
        errors.append(f"index metadata.total_size must be a positive int, got {total!r}")
    tensors, owner = {}, {}
    files = sorted(set(index["weight_map"].values()))
    nbytes = 0
    for f in files:
        p = d / f
        if not p.is_file():
            errors.append(f"index names missing shard {f}")
            continue
        with open(p, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            tensors[k] = (v["dtype"], v["shape"])
            owner[k] = f
            nbytes += v["data_offsets"][1] - v["data_offsets"][0]
            if index["weight_map"].get(k) != f:
                errors.append(f"{f} holds {k}, which the index maps to {index['weight_map'].get(k)}")
    if set(index["weight_map"]) - set(tensors):
        errors.append(f"{len(set(index['weight_map']) - set(tensors))} indexed tensors are in no shard")
    # ignition's rule: the declared size covers every tensor's bytes (ours
    # declares whole shard files, NVIDIA's the tensor bytes; both pass).
    if type(total) is int and total < nbytes:
        errors.append(f"index total_size {total} < tensor bytes {nbytes}")
    return tensors, owner, errors


def check_values(d: Path, tensors: dict, owner: dict, csf_limit: int | None, checker: "Checker") -> list[str]:
    import numpy as np
    from safetensors import safe_open

    errors: list[str] = []
    handles = {}

    def get(name):
        f = owner[name]
        if f not in handles:
            handles[f] = safe_open(str(d / f), framework="np")
        return handles[f].get_tensor(name)

    checked = csf_checked = 0
    for layer in range(checker.first_dense, checker.num_layers + 1):
        pre = f"{TEXT}.layers.{layer}.mlp.experts"
        if f"{pre}.0.down_proj.weight" not in tensors:
            continue
        for e in range(checker.n_experts):
            p = f"{pre}.{e}"
            vals = {}
            for proj in ("gate_proj", "up_proj", "down_proj"):
                for s in ("weight_scale_2", "input_scale"):
                    n = f"{p}.{proj}.{s}"
                    if n in owner:
                        v = float(np.asarray(get(n)).reshape(-1)[0])
                        vals[proj, s] = v
                        if not (math.isfinite(v) and v > 0 and math.isfinite(1.0 / v)):
                            errors.append(f"{n} = {v}: expected a finite positive scalar")
                        checked += 1
                comps = {c: f"{p}.{proj}.weight_scale.csf32_{c}" for c in csf32.COMPONENTS}
                if all(c in owner for c in comps.values()) and (csf_limit is None or csf_checked < csf_limit):
                    w = tensors[f"{p}.{proj}.weight"][1]
                    try:
                        dec = csf32.validate_components({c: np.asarray(get(n)) for c, n in comps.items()},
                                                        w[0], w[1] * 2 // 16)
                        if int(dec.max()) > 0x7E:
                            errors.append(f"{p}.{proj}: decoded E4M3 scales include negative/NaN bytes")
                    except ValueError as ex:
                        errors.append(f"{p}.{proj}.weight_scale: {ex}")
                    csf_checked += 1
            if ("gate_proj", "weight_scale_2") in vals and vals["gate_proj", "weight_scale_2"] != vals.get(("up_proj", "weight_scale_2")):
                errors.append(f"{p}: gate/up weight global scales differ")
        if len(errors) > 50:
            break
    print(f"values: {checked} expert scalars, {csf_checked} CSF matrices validated and decoded")
    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", nargs="?", type=Path)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--headers", type=Path, help="headers .jsonl (tools/fetch_hf_headers.py) instead of a directory")
    ap.add_argument("--template", type=Path)
    ap.add_argument("--no-values", action="store_true", help="skip reading scalar and CSF tensor values")
    ap.add_argument("--csf-limit", type=int, default=None, help="validate at most this many CSF matrices")
    ap.add_argument("--tp", type=int, default=2, help="tensor-parallel size for the memory estimate")
    ap.add_argument("--any-geometry", action="store_true", help="tests: take the model shape from the config")
    ap.add_argument("--no-template-check", action="store_true", help="tests: skip the chat template digest")
    args = ap.parse_args()

    errors: list[str] = []
    if args.checkpoint:
        d = args.checkpoint
        config = json.loads((d / "config.json").read_text())
        tensors, owner, errors = load_dir_tensors(d)
        template = d / "chat_template.jinja"
    else:
        if not (args.config and args.headers):
            ap.error("give a checkpoint directory, or --config and --headers")
        config = json.loads(args.config.read_text())
        tensors, owner = {}, {}
        for line in open(args.headers):
            for k, (dt, sh) in json.loads(line)["tensors"].items():
                tensors[k] = (dt, sh)
        template = args.template
    print(f"{len(tensors)} tensors; format rules: {RULES}")

    c = Checker(config, tensors, strict_geometry=not args.any_geometry)
    c.run()
    errors += c.errors
    if args.no_template_check:
        pass
    elif template is None or not Path(template).is_file():
        errors.append("no chat_template.jinja: the glm53 frontend reads it from the checkpoint")
    else:
        digest = hashlib.sha256(Path(template).read_bytes()).hexdigest()
        if digest in ACCEPTED_TEMPLATES:
            print(f"chat template: {ACCEPTED_TEMPLATES[digest]}")
        else:
            errors.append(f"chat_template.jinja sha256 {digest} is not one Hyperflare's glm53 frontend accepts")
    if args.checkpoint and not args.no_values and not errors:
        errors += check_values(args.checkpoint, tensors, owner, args.csf_limit, c)

    width = {"U8": 1, "F8_E4M3": 1, "F8_E8M0": 1, "BF16": 2, "F16": 2, "F32": 4, "U16": 2, "U32": 4, "I64": 8, "I32": 4}
    total = sum(math.prod(s) * width.get(dt, 1) for dt, s in tensors.values())
    vision = sum(math.prod(s) * width.get(dt, 1) for n, (dt, s) in tensors.items() if n.startswith("model.visual."))
    embed = sum(math.prod(s) * width.get(dt, 1) for n, (dt, s) in tensors.items() if n.endswith("embed_tokens.weight"))
    # Vision and embeddings are replicated; the rest is (approximately) split.
    per_rank = (total - vision - embed) / args.tp + vision + embed
    print(f"formats: {dict(c.formats)}")
    print(f"weights {total / 1024**3:.1f} GiB; ~{per_rank / 1024**3:.1f} GiB per GPU at TP{args.tp} before "
          f"graphs (~6.5 GiB), state rows and KV pages")
    for n in c.notes[:10]:
        print(f"note: {n}")
    if errors:
        print(f"FAIL: {len(errors)} problem(s)")
        for e in errors[:40]:
            print(f"  - {e}")
        return 1
    print("PASS: Hyperflare glm53 preflight")
    return 0


if __name__ == "__main__":
    sys.exit(main())
