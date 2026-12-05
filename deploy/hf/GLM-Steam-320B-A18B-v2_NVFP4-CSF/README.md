---
license: mit
base_model: TheDrummer/GLM-Steam-320B-A18B-v2-FP8
base_model_relation: quantized
pipeline_tag: image-text-to-text
library_name: transformers
tags:
  - nvfp4
  - modelopt
  - hyperflare
  - glm5_next
  - roleplay
  - creative-writing
---

# GLM-Steam-320B-A18B-v2 — NVFP4 + CSF scales, for Hyperflare

An NVFP4 quantization of [TheDrummer/GLM-Steam-320B-A18B-v2-FP8](https://huggingface.co/TheDrummer/GLM-Steam-320B-A18B-v2-FP8),
a creative-writing and roleplay fine-tune of [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash).
It is built for [Hyperflare](https://github.com/local-inference-lab/hyperflare-recipes) (Flare), whose stock `glm53`
recipe loads it unchanged, and it serves on **two** RTX PRO 6000 (SM120) cards at TP2 with 1M-token context and MTP
speculative decoding.

**This checkpoint is for Hyperflare only.** Its expert scales use the `csf_32x2_v1` encoding, which vLLM and SGLang do
not read.

## What is quantized, and how

The layout follows NVIDIA's qualified checkpoint `nvidia/GLM-5.3-Flash-FP4-Local@76348dd` tensor for tensor (same
`quantized_layers` declarations, names, dtypes and shapes), and keeps more of the fine-tune where that costs nothing:

| Modules | Format | Notes |
|---|---|---|
| Routed experts, layers 3–44 | NVFP4 W4A4, group 16, `csf_32x2_v1` scales | Weight block scales from the FP32 dequant of the fine-tune's FP8 (amax/6). Static input scales calibrated on 14,000 samples (below). |
| MTP layer 45 routed experts | W4A16 NVFP4 | Data-free, as NVIDIA's |
| MLA q_a/kv_a/q_b/o and shared experts, layers 3–44 | FP8 128×128 block | **The fine-tune's own FP8 bytes, copied unchanged** |
| Dense MLP, layers 0–2 | FP8 128×128 block | Copied unchanged (NVIDIA: MXFP8) |
| MTP layer 45 MLA, indexer, kv_b and shared experts | MXFP8 | As NVIDIA's |
| KDA q/k/v/o, lm_head | MXFP8 | Rounded exactly as Hyperflare's own quantizer |
| Vision tower | BF16 | Unquantized (NVIDIA: MXFP8 + W4A16) |
| Gates, routers, norms, kv_b/indexer (0–44), embeddings | BF16/FP32 | Copied |

`csf_32x2_v1` is a lossless re-encoding of the expert block scales (bases, 4-bit codes and exact exceptions). Every
matrix was decoded and compared with its source before being written. At TP2 Hyperflare keeps the compressed scales
resident, which is what frees the memory for 1M-token context on two cards.

On SM120 Hyperflare runs the routed experts with 16-bit activations for decode and 4-bit activations for prefill; the
calibrated input scales govern prefill only.

**Calibration set** (14,000 samples, rendered with GLM-Steam's own chat template at `reasoning_effort: high`):

| Bucket | Share |
|---|---|
| Creative writing (incl. 700 long-form at 8192 tokens) | 40% |
| Roleplay | 15% |
| Code | 10% |
| Agentic tool use (incl. multi-turn trajectories at 8192 tokens) | 10% |
| Reasoning | 10% |
| General breadth | 8% |
| Vision (COCO captions, ChartQA) | 7% |

## Chat template

Hyperflare accepts only known chat-template digests. GLM-Steam's template is zai-org's with the default reasoning effort
changed from `max` to `high`, which Hyperflare rejects, so this repository ships NVIDIA's bytes as `chat_template.jinja`
and keeps the fine-tune's as `chat_template.finetune.jinja`. The two render identically whenever a request names the
effort. **Send `reasoning_effort: "high"`** (or `chat_template_kwargs: {"reasoning_effort": "high"}`) to get the
fine-tune's default behaviour.

## Serving with Hyperflare

Tested with:

- `local-inference-lab/hyperflare-recipes` at `3e90bb53` (its locked `ignition` is hyperflare-inference `c513e46a`)
- `local-inference-lab/flashinfer` at `a1940f14`
- 2 × RTX PRO 6000 Blackwell (96 GB, SM120), TP2

```bash
cd ~/src/hyperflare-recipes && git checkout 3e90bb53 && uv sync --locked --extra test
uv pip install --python .venv/bin/python --no-deps \
    "flashinfer-python @ git+https://github.com/local-inference-lab/flashinfer.git@a1940f1406e20245bc9bb19742df6936355ab687"

hf download TheHouseOfTheDude/GLM-Steam-320B-A18B-v2_NVFP4-CSF --local-dir GLM-Steam-NVFP4-CSF
.venv/bin/ignition export GLM-Steam-NVFP4-CSF --gpus 0,1 --max-concurrency 8
.venv/bin/ignition convert CACHE_ENTRY --form packed --output glm-steam-tp2.safetensors   # CACHE_ENTRY: printed by export
flare run glm-steam-tp2.safetensors --gpus 0,1 --api-key-file API_KEY_FILE --port 8000
```

Export tunes kernels and captures graphs; the first run takes a while and later ones reuse the tuning cache.

The core fixes sampling to the GLM recipe's ranges: temperature and top_p between 0.95 and 1.0, no top_k, min_p or
penalties.

## Results

Measured on 2 × RTX PRO 6000 at TP2, concurrency 8, MTP on:

| | |
|---|---|
| Weights per GPU | 88.07 GiB |
| KV cache | 1,802,752 tokens shared across 8 requests (context 1,048,576) |
| Prefill | ~13,200 tok/s (27k and 109k-token prompts) |
| Decode, single request | 207 tok/s on prose, 240 tok/s after a long prompt (140 tok/s without MTP) |
| MTP | 2.2 tokens per step, 57% of drafted tokens accepted (mixed prose and retrieval) |

Functional checks, all passing: streaming prose with reasoning, a tool call (`get_weather` with correct JSON arguments
and `finish_reason: tool_calls`), image description (shapes and colours), and needle retrieval at 27k and 109k tokens.

MTP acceptance is lower than the base model's on prose: the draft layer predicts every next token, and sampling is fixed
at temperature 0.95–1.0. Speculation never changes the output; every drafted token is checked by the full model.

**Not yet measured:** KL divergence against the FP8 original, and TP4. GLM-5.3 is qualified upstream at TP4 only; TP2
is not qualified by the Hyperflare maintainers, though it serves as described here.

## Credits

- [TheDrummer](https://huggingface.co/TheDrummer) for GLM-Steam.
- [Z.ai](https://huggingface.co/zai-org) for GLM-5.3-Flash.
- NVIDIA and Local Inference Lab for Hyperflare, b12x, CSF, and the qualified GLM-5.3 layout this follows.
