---
language:
- en
library_name: hyperflare
pipeline_tag: image-text-to-text
tags:
- text-generation
- conversational
- roleplay
- creative-writing
- modelopt
- nvfp4
- mxfp8
- csf
- PTQ
- quantized
- hyperflare
- glm5_next
base_model_relation: quantized
quantized_by: TheHouseOfTheDude
license: mit
base_model:
- TheDrummer/GLM-Steam-320B-A18B-v2-FP8
---

# GLM-Steam-320B-A18B-v2_NVFP4-CSF (NVFP4 + lossless CSF scales, for Hyperflare)

## Overview

This repository provides an **NVFP4 Post-Training Quantized** version of
**[TheDrummer/GLM-Steam-320B-A18B-v2-FP8](https://huggingface.co/TheDrummer/GLM-Steam-320B-A18B-v2-FP8)**,
a creative-writing and roleplay fine-tune of [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)
(320B total, 18B active, mixture of experts, with vision and an MTP draft layer).

It is built for **[Hyperflare](https://github.com/local-inference-lab/hyperflare-recipes)** (Flare), NVIDIA's native
serving runtime for Blackwell, and serves on **two RTX PRO 6000 cards (TP2) with a 1M-token context and MTP
speculative decoding**.

> **Hyperflare only.** The expert scales use the `csf_32x2_v1` encoding, which vLLM and SGLang do not read.

---

## Key Highlights

- **Quantization Type:** PTQ (Post-Training Quantization) with activation calibration
- **Routed experts:** NVFP4 (FP4 E2M1 weights, group 16), scales stored as lossless **CSF** (`csf_32x2_v1`)
- **Attention and shared experts:** the fine-tune's **own FP8 bytes, copied unchanged** (lossless)
- **Calibration Dataset:** ✅ 14,000 samples weighted towards creative writing and roleplay (below)
- **Layout:** matches NVIDIA's qualified GLM-5.3 checkpoint tensor for tensor, so the stock Hyperflare `glm53`
  recipe loads it unchanged
- **Runs on:** 2 × RTX PRO 6000 Blackwell (96 GB, SM120), TP2
- **Context:** 1,048,576 tokens
- **MTP speculative decoding:** on, about 1.5–1.7× faster decode
- **Vision:** kept in full BF16
- **Size:** about 166 GiB

---

## Quantization Details

The layout follows NVIDIA's qualified checkpoint `nvidia/GLM-5.3-Flash-FP4-Local@76348dd`: the same
`quantized_layers` declarations, tensor names, dtypes and shapes. Where it departs from NVIDIA, it keeps more of the
fine-tune at no extra memory cost.

| Modules | Format | Source |
|---|---|---|
| Routed experts, layers 3–44 | **NVFP4 W4A4**, group 16, CSF scales | Weight block scales (amax/6) from the FP32 dequant of the fine-tune's FP8; static input scales calibrated |
| MTP layer 45 routed experts | W4A16 NVFP4 | Data-free, as NVIDIA's |
| MLA q_a/kv_a/q_b/o and shared experts, layers 3–44 | FP8 128×128 block | **Fine-tune bytes copied unchanged** |
| Dense MLP, layers 0–2 | FP8 128×128 block | **Fine-tune bytes copied unchanged** (NVIDIA: MXFP8) |
| MTP layer 45 attention, indexer and shared experts | MXFP8 | As NVIDIA's (required for MTP at TP2) |
| KDA q/k/v/o, lm_head | MXFP8 | Rounded exactly as Hyperflare's own quantizer |
| Vision tower | **BF16** | Copied unchanged (NVIDIA: MXFP8 + W4A16) |
| Gates, routers, norms, kv_b/indexer (0–44), embeddings | BF16/FP32 | Copied unchanged |

**CSF scales.** `csf_32x2_v1` re-encodes the NVFP4 block scales losslessly (bases, 4-bit codes and exact exceptions).
Every matrix was decoded and compared with its source before being written. At TP2 Hyperflare keeps the compressed
scales resident, which frees the memory for a 1M-token context on two cards.

**Activations.** On SM120 Hyperflare runs the routed experts with 16-bit activations for decode and 4-bit activations
for prefill. Decode quality therefore depends only on the NVFP4 weights; the calibrated input scales govern prefill.

**Input-scale floors.** Rarely routed experts can calibrate too low from too few tokens, which would clip 4-bit prefill.
Gate/up scales are floored at 0.75× and down scales at 0.2× of the layer median (NVIDIA's qualified checkpoint has none
below 0.80× and 0.22×). Experts never routed during calibration get the layer maximum (gate/up) or median (down).

**Calibration.** A layer-by-layer calibrator loads each decoder layer once per chunk and runs every sample at batch 1, so
no padding reaches a scale. It replays the Hugging Face forward pass bit-exactly. Samples are rendered with
GLM-Steam's own chat template at `reasoning_effort: high`.

| Bucket | Share | Sources |
|---|---|---|
| Creative writing | 40% | incl. 700 long-form samples at 8192 tokens |
| Roleplay | 15% | |
| Code | 10% | Magicoder, OpenCodeReasoning, OpenCodeInstruct, agentic coding |
| Agentic tool use | 10% | Hermes function calling, APIGen-MT, OpenHands and SWE-agent trajectories (8192 tokens) |
| Reasoning | 10% | |
| General breadth | 8% | |
| Vision | 7% | COCO captions, ChartQA |

Tool-use samples keep GLM's real `<tool_call>`/`<arg_key>`/`<tool_response>` tokens.

---

## Quality and Performance

Measured on 2 × RTX PRO 6000 at TP2, concurrency 8, MTP on:

| Metric | Result |
|---|---|
| Weights per GPU | 88.07 GiB |
| KV cache | 1,802,752 tokens shared across 8 requests |
| Prefill | ~13,200 tok/s (27k- and 109k-token prompts) |
| Decode, single request | **207 tok/s** on prose, **240 tok/s** after a long prompt (140 tok/s without MTP) |
| MTP | 2.2 tokens per step, 57% of drafted tokens accepted (mixed prose and retrieval) |

Functional checks, all passing:

- Streaming prose with reasoning
- Tool call: `get_weather` with valid JSON arguments and `finish_reason: tool_calls`
- Image understanding: shapes and colours identified correctly
- Needle retrieval at 27k and 109k tokens

**KL divergence against the FP8 original: not yet measured.** It will be added here.

MTP acceptance on prose is lower than on code. Sampling is fixed at temperature 0.95–1.0, and creative text is harder to
predict. Speculation never changes the output, because the full model checks every drafted token.

---

## Running it in Hyperflare

### Requirements

- 2 × NVIDIA RTX PRO 6000 Blackwell (96 GB, SM120). Other Blackwell GPUs and TP4 are untested with this checkpoint.
- Python 3.12, `uv`, a CUDA toolkit with `nvcc`, Rust, and the build packages Hyperflare lists:
  ```bash
  sudo apt-get install build-essential cmake ninja-build pkg-config protobuf-compiler libssl-dev python3-dev liburing-dev
  ```

### Tested versions

| Component | Version |
|---|---|
| `local-inference-lab/hyperflare-recipes` | `3e90bb53` |
| `ignition` (NVIDIA/hyperflare-inference, locked by the recipes commit) | `c513e46a` |
| `local-inference-lab/flashinfer` | `a1940f1406e20245bc9bb19742df6936355ab687` |
| Flare server | `ghcr.io/local-inference-lab/flare:release` (Docker), or `flare` built from hyperflare-inference |

### 1. Install Hyperflare

```bash
git clone https://github.com/local-inference-lab/hyperflare-recipes ~/src/hyperflare-recipes
cd ~/src/hyperflare-recipes
git checkout 3e90bb53
uv sync --locked --extra test
uv pip install --python .venv/bin/python --no-deps \
  "flashinfer-python @ git+https://github.com/local-inference-lab/flashinfer.git@a1940f1406e20245bc9bb19742df6936355ab687"
```

Do not run `uv sync` again afterwards: it replaces this FlashInfer build with the locked one.

### 2. Download the checkpoint

```bash
hf download TheHouseOfTheDude/GLM-Steam-320B-A18B-v2_NVFP4-CSF --local-dir ~/models/GLM-Steam-NVFP4-CSF
```

### 3. Export a runtime core

Export tunes kernels for your GPUs, captures CUDA graphs and writes a "core", the file Flare serves. The first export
takes a while; later ones reuse the tuning cache.

```bash
cd ~/src/hyperflare-recipes
.venv/bin/ignition export ~/models/GLM-Steam-NVFP4-CSF --gpus 0,1 --max-concurrency 8
.venv/bin/ignition convert CACHE_ENTRY --form packed --output ~/cores/glm-steam-tp2.safetensors
```

Replace `CACHE_ENTRY` with the path printed on the export's `Exported cache entry:` line. No extra recipe is needed:
Hyperflare reads `Glm5NextForConditionalGeneration` from `config.json` and uses its stock `glm53` recipe.

### 4. Serve

```bash
flare run ~/cores/glm-steam-tp2.safetensors --gpus 0,1 \
  --served-model-name GLM-Steam-320B-A18B-v2 --api-key-file ~/.config/flare/api-key \
  --host 0.0.0.0 --port 8000
```

Or with Docker (`network_mode: host`, both GPUs, the core mounted read-only):

```yaml
services:
  glm-steam-flare:
    image: ghcr.io/local-inference-lab/flare:release
    network_mode: host
    stdin_open: true
    tty: true
    deploy:
      resources:
        reservations:
          devices: [{driver: nvidia, device_ids: ["0", "1"], capabilities: [gpu]}]
    volumes:
      - ./cores:/cores:ro
      - ./keys:/keys:ro          # copy of ~/.config/flare/development-publisher.json
      - ./secrets:/secrets:ro    # api-key, one line
      - ./state:/state           # trust store, writable by UID 10001
    command: [run, /cores/glm-steam-tp2.safetensors, --gpus, "0,1",
              --publisher-keys, /keys/publisher.json, --trust-store, /state/trust.toml,
              --served-model-name, GLM-Steam-320B-A18B-v2, --api-key-file, /secrets/api-key,
              --host, 0.0.0.0, --port, "8000"]
```

The core is signed with your local development key. The first start asks you to trust it, so run it once interactively
(`docker compose run --rm glm-steam-flare`, accept, Ctrl-C), then `docker compose up -d`.

### 5. Client settings

Flare exposes an OpenAI-compatible API at `/v1/chat/completions`.

- **Send `reasoning_effort: "high"`** (or `chat_template_kwargs: {"reasoning_effort": "high"}`). See the chat template
  note below.
- **Sampling is fixed** to the GLM recipe's ranges: `temperature` and `top_p` between 0.95 and 1.0. `top_k`, `min_p`,
  repetition and presence penalties are not supported, so turn them off in front ends that send them by default.
- **Tools** use OpenAI-style `tools`; images go in `image_url` parts (up to 4 per request).
- **MTP statistics:** `GET /metrics?format=json` (`accepted_drafts`, `verification_drafts`, `draft_rounds`).

### Recipe availability

Today you load this checkpoint **from a local folder** with the stock `glm53` recipe, as shown above. A named alias in
hyperflare-recipes (so that `ignition export` can fetch it by name) depends on the Hyperflare maintainers. If one is
added, this section will give the alias and the recipes commit that includes it.

---

## Chat Template

Hyperflare accepts only known chat-template digests. GLM-Steam's template is zai-org's with one change: the default
reasoning effort is `high` instead of `max`. Hyperflare rejects those bytes, so this repository ships:

- `chat_template.jinja`: NVIDIA's GLM-5.3 template, which Hyperflare accepts
- `chat_template.finetune.jinja`: GLM-Steam's original

The two render identically whenever the request names the effort. **Send `reasoning_effort: "high"` to get the
fine-tune's default behaviour**; without it, prompts render at `max`.

---

## Notes and Limitations

- **Hyperflare only.** vLLM and SGLang cannot read the CSF scale encoding.
- **TP2 is not qualified upstream.** Hyperflare's maintainers qualify GLM-5.3 at TP4. This checkpoint has been
  exported and served at TP2 as described above; TP4 has not been tested with it.
- **The MTP layer uses MXFP8.** With the fine-tune's original FP8 in that layer, Hyperflare's speculative graphs fail
  at TP2, so it uses NVIDIA's MXFP8 layout. If you hit problems with MTP, `ignition export ... --no-mtp` disables it.
  That also frees about 2.5 GiB per GPU for KV cache.
- **Exports are tied to their environment.** A core is specific to the GPU type, TP size and Flare build that made it,
  so export your own rather than sharing cores between machines.

---

## Credits

- Base model: [TheDrummer/GLM-Steam-320B-A18B-v2](https://huggingface.co/TheDrummer/GLM-Steam-320B-A18B-v2-FP8)
- Original model: [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)
- Runtime, CSF and the qualified GLM-5.3 layout: NVIDIA and Local Inference Lab (Hyperflare, b12x, FlashInfer)
- Quantization: TheHouseOfTheDude
