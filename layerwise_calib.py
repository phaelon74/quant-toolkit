"""Single-GPU, layer-sequential calibration with host-RAM activation buffers.

Why this exists
---------------
quantize.py's streaming mode runs a whole-model forward per batch and moves
every decoder layer's weights onto cuda:0 for each batch. With one GPU and a
640 GB BF16 checkpoint that means ~640 GB of weight traffic per batch, which
does not finish for thousands of batches. ModelOpt 0.46's own ``layerwise``
mode keeps every calibration sample's activations in memory at once, and
GLM-5.3-Flash's mHC residual is [S, 4, 4096] BF16 = 32 KiB per token, so 40M
tokens would be ~1.3 TB.

This engine inverts the loops instead:

    for chunk of samples sized to fit host RAM:
        capture every sample's layer-0 input (HF does embeds, vision, masks)
        for layer in decoder layers:
            load layer weights from safetensors onto cuda:0     (once per chunk)
            run every sample of the chunk through it             (B=1, no padding)
            overwrite each sample's hidden state in host RAM
            free the layer, keep quantizer/calibrator state

It runs as the ``forward_loop`` passed to ``mtq.quantize``, so ModelOpt still
owns quantizer insertion, calibration statistics and amax finalization.
Calibrator maxima simply accumulate across chunks.

Model-specific knowledge (checkpoint key renames for glm5_next) lives in
``Glm5NextKeyMapper``; everything else is written against the HF module tree.
"""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file, save_file

HIDDEN_BYTES_PER_ELEM = 2  # BF16


# ---------------------------------------------------------------------------
# Checkpoint access + key mapping.
# ---------------------------------------------------------------------------

class CheckpointReader:
    """Read tensors from a sharded safetensors checkpoint by key."""

    def __init__(self, ckpt_dir: str | os.PathLike):
        self.dir = Path(ckpt_dir)
        index_path = self.dir / "model.safetensors.index.json"
        if index_path.exists():
            with open(index_path) as f:
                self.weight_map: dict[str, str] = json.load(f)["weight_map"]
            missing = {s for s in set(self.weight_map.values()) if not (self.dir / s).exists()}
            if missing:
                raise FileNotFoundError(f"{len(missing)} indexed shard(s) missing from {self.dir}, e.g. {sorted(missing)[:3]}")
        else:
            self.weight_map = {}
            for shard in sorted(self.dir.glob("*.safetensors")):
                with safe_open(str(shard), framework="pt", device="cpu") as f:
                    for key in f.keys():
                        self.weight_map[key] = shard.name

    def keys_with_prefix(self, prefix: str) -> list[str]:
        return [k for k in self.weight_map if k.startswith(prefix)]

    def load(self, keys: list[str], device: str | torch.device) -> dict[str, torch.Tensor]:
        by_shard: dict[str, list[str]] = defaultdict(list)
        for key in keys:
            by_shard[self.weight_map[key]].append(key)
        out = {}
        for shard, shard_keys in by_shard.items():
            with safe_open(str(self.dir / shard), framework="pt", device=str(device)) as f:
                for key in shard_keys:
                    out[key] = f.get_tensor(key)
        return out


class Glm5NextKeyMapper:
    """Checkpoint -> HF module key mapping for glm5_next (GLM-5.3-Flash).

    Mirrors transformers' conversion_mapping.py entry for "glm5_next", which
    from_pretrained applies but a direct safetensors reader must redo:
      * self_attn.{f_a_proj,f_b_proj,dt_bias,A_log} -> self_attn.forget_gate.*
      * hc_{attn,ffn}_{fn,base,scale}               -> {attn,ffn}_hc.{fn,base,scale}
      * self_attn.{q,k,v}_conv1d.weight            -> concat(dim 0) self_attn.conv1d.weight
      * mlp.experts.E.{gate,up,down}_proj.weight   -> fused 3D gate_up_proj/down_proj, or the
                                                      per-expert mlp.experts.{proj}.E.weight
                                                      layout after ModelOpt unfusing.
    """

    layer_prefix = "model.language_model.layers."
    # Checkpoint tensors HF deliberately does not load (MTP layer, shared head).
    ignore_patterns = (re.compile(r"(^|\.)layers\.45\."), re.compile(r"(^|\.)shared_head\."))

    _RENAMES = (
        (re.compile(r"self_attn\.f_a_proj\."), "self_attn.forget_gate.f_a_proj."),
        (re.compile(r"self_attn\.f_b_proj\."), "self_attn.forget_gate.f_b_proj."),
        (re.compile(r"self_attn\.dt_bias$"), "self_attn.forget_gate.dt_bias"),
        (re.compile(r"self_attn\.A_log$"), "self_attn.forget_gate.A_log"),
        (re.compile(r"hc_attn_fn"), "attn_hc.fn"),
        (re.compile(r"hc_attn_base"), "attn_hc.base"),
        (re.compile(r"hc_attn_scale"), "attn_hc.scale"),
        (re.compile(r"hc_ffn_fn"), "ffn_hc.fn"),
        (re.compile(r"hc_ffn_base"), "ffn_hc.base"),
        (re.compile(r"hc_ffn_scale"), "ffn_hc.scale"),
    )
    _CONV_RE = re.compile(r"^(?P<pre>.*self_attn)\.(?P<qkv>[qkv])_conv1d\.weight$")
    _EXPERT_RE = re.compile(r"^(?P<pre>.*mlp\.experts)\.(?P<e>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.weight$")

    def ignored(self, key: str) -> bool:
        return any(p.search(key) for p in self.ignore_patterns)

    def rename(self, key: str) -> str:
        for pattern, repl in self._RENAMES:
            key = pattern.sub(repl, key)
        return key


def _keep_fp32_matcher(model: nn.Module):
    names = list(getattr(model, "_keep_in_fp32_modules_strict", None) or [])
    names += list(getattr(model, "_keep_in_fp32_modules", None) or [])
    if not names:
        return lambda _name: False
    pattern = re.compile(r"(^|\.)(" + "|".join(re.escape(n) for n in names) + r")(\.|$)")
    return lambda name: bool(pattern.search(name))


def _is_quantizer_state(name: str) -> bool:
    return any(part.endswith("quantizer") for part in name.split("."))


def _assign(module: nn.Module, dotted: str, tensor: torch.Tensor):
    parts = dotted.split(".")
    target = module
    for part in parts[:-1]:
        target = target[int(part)] if part.isdigit() else getattr(target, part)
    leaf = parts[-1]
    if leaf in target._parameters:
        target._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in target._buffers:
        target._buffers[leaf] = tensor
    else:
        raise KeyError(f"{dotted} is neither a parameter nor a buffer")


class ModuleMaterializer:
    """Load checkpoint tensors into a (meta) module subtree, strictly.

    Strict means: every checkpoint key under the prefix must land on a module
    tensor, and every module parameter must receive a checkpoint tensor. The
    generic streaming loader silently skipped unmapped keys, which for
    glm5_next would leave the forget gate, mHC params and conv1d unloaded.
    """

    def __init__(self, reader: CheckpointReader, mapper: Glm5NextKeyMapper, model: nn.Module,
                 dtype: torch.dtype = torch.bfloat16):
        self.reader = reader
        self.mapper = mapper
        self.dtype = dtype
        self.keep_fp32 = _keep_fp32_matcher(model)

    def _target_dtype(self, model_key: str, src: torch.Tensor) -> torch.dtype:
        if not src.is_floating_point():
            return src.dtype
        return torch.float32 if self.keep_fp32(model_key) else self.dtype

    def materialize(self, module: nn.Module, ckpt_prefix: str, device: str, *,
                    exclude_prefixes: tuple[str, ...] = (), model_key_prefix: str = "") -> None:
        """Fill ``module`` from checkpoint keys starting with ``ckpt_prefix``.

        ``exclude_prefixes`` are relative checkpoint prefixes handled elsewhere
        (e.g. ``layers.`` when materializing the permanent modules).
        ``model_key_prefix`` is prepended for fp32-rule matching only.
        """
        raw_keys = [
            k for k in self.reader.keys_with_prefix(ckpt_prefix)
            if not self.mapper.ignored(k)
            and not any(k[len(ckpt_prefix):].startswith(x) for x in exclude_prefixes)
        ]
        state = {n: t for n, t in module.named_parameters() if not _is_quantizer_state(n)}
        buffers = {n: t for n, t in module.named_buffers() if not _is_quantizer_state(n)}
        fused_experts = {n.rsplit(".", 1)[0] for n in state if n.endswith("experts.gate_up_proj")}

        tensors = self.reader.load(raw_keys, device)
        assigned: set[str] = set()
        conv_parts: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
        fused: dict[str, dict[str, dict[int, torch.Tensor]]] = defaultdict(lambda: defaultdict(dict))
        unexpected: list[str] = []

        for raw_key in raw_keys:
            tensor = tensors.pop(raw_key)
            rel = self.mapper.rename(raw_key[len(ckpt_prefix):])

            m = Glm5NextKeyMapper._CONV_RE.match(rel)
            if m:
                conv_parts[f"{m.group('pre')}.conv1d.weight"][m.group("qkv")] = tensor
                continue

            m = Glm5NextKeyMapper._EXPERT_RE.match(rel)
            if m and m.group("pre") in fused_experts:
                fused[m.group("pre")][m.group("proj")][int(m.group("e"))] = tensor
                continue
            if m:
                rel = f"{m.group('pre')}.{m.group('proj')}.{m.group('e')}.weight"

            if rel not in state and rel not in buffers:
                unexpected.append(raw_key)
                continue
            self._put(module, rel, tensor, state, buffers, model_key_prefix)
            assigned.add(rel)

        for rel, parts in conv_parts.items():
            if set(parts) != {"q", "k", "v"}:
                raise RuntimeError(f"{ckpt_prefix}{rel}: conv1d parts {sorted(parts)} incomplete")
            if rel not in state:
                unexpected.append(f"{ckpt_prefix}{rel} (from q/k/v_conv1d)")
                continue
            self._put(module, rel, torch.cat([parts["q"], parts["k"], parts["v"]], dim=0), state, buffers, model_key_prefix)
            assigned.add(rel)

        for pre, projs in fused.items():
            n = len(projs.get("down_proj", {}))
            if any(len(projs.get(p, {})) != n for p in ("gate_proj", "up_proj")) or n == 0:
                raise RuntimeError(f"{ckpt_prefix}{pre}: incomplete per-expert tensors")
            gate_up = torch.stack([torch.cat([projs["gate_proj"][e], projs["up_proj"][e]], dim=0) for e in range(n)])
            down = torch.stack([projs["down_proj"][e] for e in range(n)])
            self._put(module, f"{pre}.gate_up_proj", gate_up, state, buffers, model_key_prefix)
            self._put(module, f"{pre}.down_proj", down, state, buffers, model_key_prefix)
            assigned.update({f"{pre}.gate_up_proj", f"{pre}.down_proj"})

        if unexpected:
            raise RuntimeError(
                f"{len(unexpected)} checkpoint tensor(s) under {ckpt_prefix!r} map to no module tensor, "
                f"e.g. {unexpected[:6]}"
            )
        missing = sorted(set(state) - assigned)
        if missing:
            raise RuntimeError(
                f"{len(missing)} parameter(s) under {ckpt_prefix!r} got no checkpoint tensor, e.g. {missing[:6]}"
            )
        # Buffers absent from the checkpoint are computed in __init__ (they are
        # created for real even under init_empty_weights); just move them.
        for name, buf in buffers.items():
            if name not in assigned:
                if buf.device.type == "meta":
                    raise RuntimeError(f"buffer {ckpt_prefix}{name} is on meta and absent from the checkpoint")
                _assign(module, name, buf.to(device))

    def _put(self, module, rel, tensor, state, buffers, model_key_prefix):
        old = state.get(rel)
        if old is None:
            old = buffers[rel]
        if tuple(old.shape) != tuple(tensor.shape):
            raise RuntimeError(f"shape mismatch for {rel}: checkpoint {tuple(tensor.shape)} vs module {tuple(old.shape)}")
        tensor = tensor.to(dtype=self._target_dtype(model_key_prefix + rel, tensor))
        _assign(module, rel, tensor)


def move_quantizer_state(module: nn.Module, device: str | torch.device) -> None:
    """Move TensorQuantizer buffers/params (and calibrator amax) to ``device``."""
    target = torch.device(device)
    for name, child in module.named_modules():
        if not (type(child).__name__.endswith("Quantizer") or name.rsplit(".", 1)[-1].endswith("quantizer")):
            continue
        for buf_name, buf in list(child._buffers.items()):
            if buf is not None and buf.device != target and buf.device.type != "meta":
                child._buffers[buf_name] = buf.to(target)
        for p_name, p in list(child._parameters.items()):
            if p is not None and p.device != target and p.device.type != "meta":
                child._parameters[p_name] = nn.Parameter(p.data.to(target), requires_grad=False)
        cal = getattr(child, "_calibrator", None)
        amax = getattr(cal, "_calib_amax", None) if cal is not None else None
        if isinstance(amax, torch.Tensor) and amax.device != target:
            cal._calib_amax = amax.to(target)


def unload_module(module: nn.Module) -> None:
    """Drop a layer's weights from GPU, keeping quantizer state on CPU."""
    move_quantizer_state(module, "cpu")
    for name, sub in module.named_modules():
        if _is_quantizer_state(name) or type(sub).__name__.endswith("Quantizer"):
            continue
        for p_name, p in list(sub._parameters.items()):
            if p is not None:
                # Keep the real shape on meta: the next chunk re-materializes
                # this layer and checks checkpoint shapes against it.
                sub._parameters[p_name] = nn.Parameter(torch.empty_like(p, device="meta"), requires_grad=False)
        for b_name, b in list(sub._buffers.items()):
            if b is not None:
                sub._buffers[b_name] = b.to("cpu")


# ---------------------------------------------------------------------------
# Samples.
# ---------------------------------------------------------------------------

@dataclass
class Sample:
    idx: int
    num_tokens: int
    inputs: dict | None            # CPU tensors for the top-level forward; dropped after capture
    hidden: torch.Tensor | None = None   # [1, S, hc, H] on CPU
    kwargs: dict = field(default_factory=dict)
    topk: torch.Tensor | None = None


def chunk_samples(samples: list[Sample], max_tokens: int) -> list[list[Sample]]:
    chunks, cur, cur_tokens = [], [], 0
    for s in samples:
        if cur and cur_tokens + s.num_tokens > max_tokens:
            chunks.append(cur)
            cur, cur_tokens = [], 0
        cur.append(s)
        cur_tokens += s.num_tokens
    if cur:
        chunks.append(cur)
    return chunks


class _Captured(Exception):
    def __init__(self, hidden, kwargs):
        super().__init__("layer-0 input captured")
        self.hidden = hidden
        self.kwargs = kwargs


class _CaptureStub(nn.Module):
    def forward(self, hidden_states, *args, **kwargs):
        if args:
            raise RuntimeError("decoder layer called with positional args beyond hidden_states; update _CaptureStub")
        raise _Captured(hidden_states, kwargs)


_DROP_KWARGS = {"past_key_values", "use_cache", "cache_position", "output_attentions", "output_hidden_states"}


def _to(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _to(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to(v, device) for v in obj)
    return obj


# ---------------------------------------------------------------------------
# Engine.
# ---------------------------------------------------------------------------

@dataclass
class LayerwiseOptions:
    chunk_tokens: int
    device: str = "cuda:0"
    spill_dir: str | None = None
    spill_every: int = 0
    amax_checkpoint: str | None = None
    resume: bool = False
    max_layers: int | None = None      # for tests: stop after this many layers
    dump_hidden: str | None = None     # for tests: save every sample's final hidden state (small runs only)


class LayerwiseCalibrator:
    def __init__(self, model: nn.Module, layers: nn.ModuleList, materializer: ModuleMaterializer,
                 layer_ckpt_prefix: str, layer_types: list[str], samples: list[Sample],
                 opts: LayerwiseOptions, log=print):
        self.model = model
        self.layers = layers
        self.materializer = materializer
        self.layer_ckpt_prefix = layer_ckpt_prefix
        self.layer_types = layer_types
        self.samples = samples
        self.opts = opts
        self.log = log

    # -- calibrator state ---------------------------------------------------

    def _calibrators(self):
        try:
            from modelopt.torch.quantization.nn import TensorQuantizer
        except ImportError:  # plain BF16 replay (--no-quantize / tests): no calibrators exist
            return

        for name, mod in self.model.named_modules():
            if isinstance(mod, TensorQuantizer) and getattr(mod, "_calibrator", None) is not None:
                yield name, mod._calibrator

    def save_calib_state(self, path: str) -> int:
        amaxes = {}
        for name, cal in self._calibrators():
            v = getattr(cal, "_calib_amax", None)
            if isinstance(v, torch.Tensor):
                v = v.detach().float().cpu()
                amaxes[name] = v.reshape(1) if v.dim() == 0 else v
        tmp = f"{path}.tmp"
        save_file(amaxes, tmp)
        os.replace(tmp, path)
        return len(amaxes)

    def load_calib_state(self, path: str) -> int:
        saved = load_file(path)
        n = 0
        for name, cal in self._calibrators():
            if name in saved:
                v = saved[name]
                cal._calib_amax = (v.squeeze(0) if v.shape == torch.Size([1]) else v).to(self.opts.device)
                n += 1
        return n

    # -- spill / resume -----------------------------------------------------

    def _spill(self, chunk_idx: int, layer_idx: int, chunk: list[Sample]) -> None:
        root = Path(self.opts.spill_dir)
        target = root / f"chunk{chunk_idx:03d}_layer{layer_idx:03d}"
        tmp = root / (target.name + ".partial")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        t0 = time.time()
        # After a chunk's last layer the hidden states are spent: the marker
        # carries only the calibrator maxima and tells a resume to skip the chunk.
        finished = layer_idx == len(self.layers) - 1
        shard, shard_bytes, shard_no = {}, 0, 0
        for s in ([] if finished else chunk):
            shard[f"h{s.idx}"] = s.hidden.contiguous()
            if s.topk is not None:
                shard[f"t{s.idx}"] = s.topk.contiguous()
            shard_bytes += s.hidden.numel() * s.hidden.element_size()
            if shard_bytes >= 4 * 1024**3:
                save_file(shard, str(tmp / f"hidden-{shard_no:05d}.safetensors"))
                shard, shard_bytes, shard_no = {}, 0, shard_no + 1
        if shard:
            save_file(shard, str(tmp / f"hidden-{shard_no:05d}.safetensors"))
        if not finished:
            torch.save({s.idx: s.kwargs for s in chunk}, tmp / "kwargs.pt")
        self.save_calib_state(str(tmp / "calib_amax.safetensors"))
        with open(tmp / "state.json", "w") as f:
            json.dump({"chunk": chunk_idx, "layer": layer_idx, "samples": [s.idx for s in chunk]}, f)
        os.replace(tmp, target)
        for old in root.glob("chunk*_layer*"):
            if old != target and not old.name.endswith(".partial"):
                shutil.rmtree(old, ignore_errors=True)
        self.log(f"    [spill] {target} in {time.time() - t0:.0f}s")

    def _latest_spill(self):
        if not self.opts.spill_dir:
            return None
        found = sorted(p for p in Path(self.opts.spill_dir).glob("chunk*_layer*")
                       if not p.name.endswith(".partial") and (p / "state.json").exists())
        return found[-1] if found else None

    def _restore_spill(self, path: Path, chunk: list[Sample]) -> None:
        by_idx = {s.idx: s for s in chunk}
        for shard in sorted(path.glob("hidden-*.safetensors")):
            for key, tensor in load_file(str(shard)).items():
                s = by_idx[int(key[1:])]
                if key[0] == "h":
                    s.hidden = tensor
                else:
                    s.topk = tensor
        for idx, kw in torch.load(path / "kwargs.pt", weights_only=False).items():
            by_idx[idx].kwargs = kw
        n = self.load_calib_state(str(path / "calib_amax.safetensors"))
        self.log(f"Resumed from {path}: {len(chunk)} samples, {n} calibrator amaxes")

    # -- stage 0 ------------------------------------------------------------

    @torch.no_grad()
    def capture(self, chunk: list[Sample]) -> None:
        real = self.layers[0]
        self.layers[0] = _CaptureStub()
        try:
            for s in chunk:
                try:
                    self.model(**_to(s.inputs, self.opts.device), use_cache=False)
                except _Captured as cap:
                    s.hidden = cap.hidden.detach().to("cpu")
                    s.kwargs = {k: _to(v, "cpu") for k, v in cap.kwargs.items()
                                if k not in _DROP_KWARGS and k != "prev_topk_indices"}
                else:
                    raise RuntimeError("model forward finished without reaching decoder layer 0")
                s.inputs = None
        finally:
            self.layers[0] = real

    # -- main loop ----------------------------------------------------------

    @torch.no_grad()
    def run(self) -> None:
        chunks = chunk_samples(self.samples, self.opts.chunk_tokens)
        n_layers = len(self.layers) if self.opts.max_layers is None else min(self.opts.max_layers, len(self.layers))
        total_tokens = sum(s.num_tokens for s in self.samples)
        self.log(f"\nLayerwise calibration: {len(self.samples)} samples, {total_tokens:,} tokens, "
                 f"{len(chunks)} chunk(s) of <= {self.opts.chunk_tokens:,} tokens, {n_layers} layers")

        resume_from = self._latest_spill() if self.opts.resume else None
        resume_state = json.loads((resume_from / "state.json").read_text()) if resume_from else None
        run_start = time.time()
        work_total = n_layers * total_tokens
        work_done = 0
        work_resumed = None
        dumped: dict[str, torch.Tensor] = {}

        for c_idx, chunk in enumerate(chunks):
            chunk_tokens = sum(s.num_tokens for s in chunk)
            start_layer = 0
            if resume_state is not None:
                if c_idx < resume_state["chunk"]:
                    work_done += n_layers * chunk_tokens
                    continue
                if c_idx == resume_state["chunk"]:
                    if [s.idx for s in chunk] != resume_state["samples"]:
                        raise RuntimeError("spill does not match the current sample set; rebuild with the same inputs")
                    if resume_state["layer"] == len(self.layers) - 1:
                        n = self.load_calib_state(str(resume_from / "calib_amax.safetensors"))
                        self.log(f"Resumed after chunk {c_idx + 1} ({resume_from}): {n} calibrator amaxes")
                        work_done += n_layers * chunk_tokens
                        resume_state = None
                        continue
                    self._restore_spill(resume_from, chunk)
                    start_layer = resume_state["layer"] + 1
                    work_done += start_layer * chunk_tokens
                    resume_state = None

            self.log(f"\n=== chunk {c_idx + 1}/{len(chunks)}: {len(chunk)} samples, {chunk_tokens:,} tokens ===")
            if start_layer == 0:
                t0 = time.time()
                self.capture(chunk)
                self.log(f"  captured layer-0 inputs in {time.time() - t0:.0f}s")

            for l_idx in range(start_layer, n_layers):
                layer = self.layers[l_idx]
                t0 = time.time()
                self.materializer.materialize(
                    layer, f"{self.layer_ckpt_prefix}{l_idx}.", self.opts.device,
                    model_key_prefix=f"{self.layer_ckpt_prefix}{l_idx}.")
                move_quantizer_state(layer, self.opts.device)
                t_load = time.time() - t0
                next_uses_topk = l_idx + 1 < n_layers and self.layer_types[l_idx + 1] != "linear_attention"

                t1 = time.time()
                for s in chunk:
                    kwargs = _to(s.kwargs, self.opts.device)
                    if s.topk is not None:
                        kwargs["prev_topk_indices"] = s.topk.to(self.opts.device, non_blocking=True)
                    out, topk = layer(s.hidden.to(self.opts.device, non_blocking=True), **kwargs)
                    s.hidden = out.to("cpu")
                    s.topk = topk.to("cpu") if (next_uses_topk and topk is not None) else None
                    del out, topk, kwargs
                if self.opts.device.startswith("cuda"):
                    torch.cuda.synchronize(self.opts.device)
                t_run = time.time() - t1

                unload_module(layer)
                gc.collect()
                if self.opts.device.startswith("cuda"):
                    torch.cuda.empty_cache()

                work_done += chunk_tokens
                if work_resumed is None:
                    work_resumed = work_done - chunk_tokens  # restored from a spill, not timed here
                elapsed = time.time() - run_start
                eta = elapsed / max(work_done - work_resumed, 1) * (work_total - work_done)
                self.log(f"  layer {l_idx:2d} [{self.layer_types[l_idx]}] load {t_load:5.1f}s  "
                         f"run {t_run:6.1f}s  {chunk_tokens / max(t_run, 1e-6):,.0f} tok/s  "
                         f"ETA {eta / 3600:.1f}h")
                if self.opts.amax_checkpoint:
                    self.save_calib_state(self.opts.amax_checkpoint)
                if (self.opts.spill_dir and self.opts.spill_every
                        and (l_idx + 1) % self.opts.spill_every == 0 and l_idx + 1 < n_layers):
                    self._spill(c_idx, l_idx, chunk)
            if (self.opts.spill_dir and self.opts.spill_every and n_layers == len(self.layers)
                    and c_idx + 1 < len(chunks)):
                self._spill(c_idx, n_layers - 1, chunk)

            if self.opts.dump_hidden:
                dumped.update({f"h{s.idx}": s.hidden.contiguous() for s in chunk})
            for s in chunk:
                s.hidden, s.kwargs, s.topk = None, {}, None
            gc.collect()

        if self.opts.dump_hidden:
            save_file(dumped, self.opts.dump_hidden)
            self.log(f"  dumped final hidden states of {len(dumped)} samples to {self.opts.dump_hidden}")
        self.log(f"\nLayerwise calibration finished in {(time.time() - run_start) / 3600:.2f}h")
