# GLM-Steam-320B-A18B-v2 → NVFP4 (lossless CSF scales) for Hyperflare

Runbook for `scripts/quantize_glm_steam_320b.sh` and `scripts/serve_glm_steam_hyperflare.sh`. They quantize
[TheDrummer/GLM-Steam-320B-A18B-v2-FP8](https://huggingface.co/TheDrummer/GLM-Steam-320B-A18B-v2-FP8), a
creative-writing/RP fine-tune of `zai-org/GLM-5.3-Flash`. The output is a checkpoint that
[Hyperflare](https://github.com/local-inference-lab/hyperflare-recipes)'s `glm53` recipe loads.

- **Calibration:** one RTX PRO 6000 (`cuda:0`) plus host RAM.
- **Serving:** Flare at TP2 on two cards.

## How the pieces fit

| Step | Tool | Where |
|---|---|---|
| Quantize: calibration, NVFP4/MXFP8 packing, CSF scale encoding | this toolkit | quant box, `cuda:0` |
| Prepare a runtime core: kernel tuning, graph capture | Hyperflare `ignition export` | serving GPUs |
| Serve (OpenAI-compatible) | `flare run` | serving GPUs |

Hyperflare does not quantize or calibrate. It prepares an already-quantized ModelOpt checkpoint for its native runtime.
Any directory whose `config.json` names `Glm5NextForConditionalGeneration` is served by the stock `glm53` recipe. Its
memory placement is scaled from the recipe's qualified checkpoint, `nvidia/GLM-5.3-Flash-FP4-Local`.

## Target layout

The layout follows `nvidia/GLM-5.3-Flash-FP4-Local@76348dd`, the checkpoint the recipe is qualified with. It keeps the
same `quantized_layers` declarations, tensor names, dtypes and shapes, and keeps more of the fine-tune where that costs
nothing:

| Modules | Format | Source | NVIDIA |
|---|---|---|---|
| Routed experts L3–44 (42 × 288 × 3) | NVFP4 W4A4, group 16, scales **`csf_32x2_v1`** | Weights: block scales from the FP32 dequant of the FP8 original (`max` by default; `mse` variant for A/B). Inputs: **calibrated** static `input_scale` | same |
| MTP L45 routed experts | W4A16_NVFP4 | Data-free | same |
| MLA q_a/kv_a/q_b/o (L3…43), shared experts L3–44 | FP8_PB_WO 128×128 | **The fine-tune's own FP8 bytes, copied** (lossless) | same |
| Dense MLP L0–2 | FP8_PB_WO (`--dense-mlp fp8`) | Copied, lossless | MXFP8 |
| L45 MLA/shared experts; L45 indexer, kv_b | FP8_PB_WO; BF16 (`--mtp lossless`) | Copied, lossless | MXFP8 |
| KDA q/k/v/o (34 layers), lm_head | MXFP8 (E4M3, UE8M0 per 32) | Rounded exactly like Hyperflare's `quantize_glm53_attention.py` | same |
| KDA gates, indexer, kv_b (L0–44), norms, router, mHC, conv1d, embed | BF16/FP32 | Copied | same |
| Vision tower | BF16 (`--vision bf16`) | Copied | MXFP8 attention + W4A16 NVFP4 MLP |

`--nvidia-exact` switches every deviation back. The script uses that mode as a conformance gate: planned from GLM-Steam's
real metadata, it matches NVIDIA's checkpoint across all 295,041 tensor names, dtypes and shapes. The only differences are
46 copied norms, which stay BF16 where NVIDIA's QAD-trained ones are FP32.

**Size:** 165.8 GiB (178 GB). That is about 84 GiB per GPU at TP2 before Hyperflare's ~6.5 GiB of graphs, state rows
and KV pages, versus NVIDIA's 165.2 GiB. `--lm-head bf16` adds 0.3 GiB per GPU.

**CSF.** `csf_32x2_v1` is a lossless re-encoding of the expert block scales: 19.0 GB → ~10.3 GB in NVIDIA's checkpoint. It stores per-row bases,
4-bit codes and exact exceptions (spec: `local-inference-lab/flashinfer` `docs/csf-scale-blocks.md`). `tools/csf32.py`
is FlashInfer's public encoder (`scripts/encode_csf.py@f3c1130`), so the bytes match it. Every matrix is decoded and
compared before it is written.

At TP2 Hyperflare keeps the compressed scales resident and expands them into a shared scratch per layer. That is where
the memory for 1M context comes from.

**Activations.** On SM120, Hyperflare runs routed experts **W4A16 for decode** and **A4 for prefill**. Prefill uses
`a1 = max(gate, up)` and `a2 = down` from the checkpoint's `input_scale` (`B12X_W4A16_A4_PREFILL=1`). The recipe sets
that unconditionally for CSF experts (`recipes/glm53/weights.py`, `bootstrap.py`), and there is no A16-prefill switch,
so the calibration pass cannot be skipped. So:
- decode quality is entirely the NVFP4 *weight* error;
- the calibrated input scales govern prefill, per expert (Hyperflare passes a vector of 288 values per layer).

**Input-scale floors.** An under-estimated input scale clips A4 prefill; an over-estimate only costs a little FP8
block-scale resolution. NVIDIA's qualified checkpoint has no gate/up scale below 0.80× its layer's expert median and no
down scale below 0.22× (measured on all 12,096 experts in its `model-inputscales.safetensors`). Rarely routed experts can
calibrate far lower on too few tokens, so the calibrator floors gate/up at 0.75× and down at 0.2× of the layer median
(`--w13-floor-ratio`, `--w2-floor-ratio`). Experts never routed get the layer max (gate/up) or median (down).

**Weight block scales: `max` vs `mse`.** `max` (amax/6) is ModelOpt's rule and never clips a weight. `mse` searches
each 16-weight block's scale over 0.70–1.10× for the lowest unweighted squared error: about 17% lower average error,
but it can clip a block's largest weight, and nothing weights the error by how much the activations use that weight.
The default build is `max`. `WEIGHT_SCALE=mse` builds the other variant from the same calibration (Stage F only), so
KLD can decide.

### Chat template

The `glm53` frontend accepts only two `chat_template.jinja` digests: NVIDIA's, which it annotates in place, and LIL
NVFP4's, which it replaces with the canonical zai-org template. GLM-Steam's template is zai-org's with one line
changed: the default `reasoning_effort` is `high` where zai-org and NVIDIA default to `max`. Hyperflare rejects those
bytes.

The builder therefore writes NVIDIA's template as `chat_template.jinja` and keeps GLM-Steam's as
`chat_template.finetune.jinja`. The two render identically whenever the request names the effort. Tool results also
render identically; NVIDIA's copy matches them by scanning rather than sorting. **So send `reasoning_effort: "high"`**
(or `chat_template_kwargs.reasoning_effort`) to get the fine-tune's default behaviour. Calibration renders with
GLM-Steam's own template at `high`.

## Why a new calibrator

`quantize.py --streaming` runs the whole model per batch and moves every decoder layer onto `cuda:0` each time. On one
GPU that is ~640 GB of weight traffic per batch.

`quantize_layerwise.py` inverts the loops:

1. Capture each sample's layer-0 input through HF's own forward. HF does the vision tower, `masked_scatter`, mHC expand
   and masks.
2. Load each decoder layer **once per chunk** of samples.
3. Run every sample through it at batch 1, so no pad tokens ever reach an amax.
4. Keep hidden states in host RAM between layers.

GLM-5.3's mHC residual is `[S, 4, 4096]` BF16, which is 32 KiB/token. `--chunk-gib 360` therefore holds ~11.8M tokens.
Every `--spill-every` layers it snapshots to NVMe, and re-running the script resumes from the newest snapshot.

The weight loader is strict. Every checkpoint tensor must land on a module tensor and every parameter must be filled. It
applies the glm5_next conversion rules itself:
- `f_a_proj`/`f_b_proj`/`dt_bias`/`A_log` → `forget_gate`
- `hc_*` → `attn_hc`/`ffn_hc`
- q/k/v `conv1d` concatenated
- per-expert keys
- HF's keep-in-fp32 dtypes

Tests check the replay is **bit-exact** against HF `from_pretrained`.

## Calibration mix

The set is 14,000 samples (`data/glm_steam_320b_calib.yaml` plus `configs/calib_glm_steam_320b.toml`):

| Bucket | Share | Sources |
|---|---|---|
| Creative writing | 40% | Behemoth sources ×0.58, incl. 700 long-form at 8192 |
| Roleplay | 15% | Behemoth sources |
| Code | 10% | Magicoder, OpenCodeReasoning, OpenCodeInstruct, 800 from `agentic_coding_calib_v3.jsonl` |
| Agentic tool use | 10% | Hermes function calling, hermes_reasoning_tool_use, APIGen-MT (8192), OpenHands + SWE-agent trajectories (8192) |
| Reasoning | 10% | Behemoth sources, `--think-tag think` |
| Breadth | 8% | Behemoth sources |
| Vision | 7% | 730 COCO with captions as answers + 250 ChartQA |

The `tool_calling` formatter keeps tool use structured, so the template renders GLM's real
`<tools>`/`<tool_call>`/`<arg_key>`/`<|observation|>`/`<tool_response>` tokens. Hyperflare's frontend uses the same GLM
argument-tag syntax. `Agent-Ark/Toucan-1.5M` was rejected because its rows embed Kimi template tokens.

## Prerequisites (quant box)

```bash
uv pip install -e ".[glm53]"     # transformers>=5.16, flash-linear-attention, datasets, pyyaml
hf auth login                    # some calibration sources are gated
python tools/check_modelopt.py   # ModelOpt 0.46.0 + the installed transformers
python tests/test_layerwise_glm5_next.py          # CPU, seconds
python tests/test_layerwise_glm5_next_quant.py    # CPU, needs ModelOpt
python tests/test_build_glm5_next_mixed.py        # CPU: Hyperflare layout, CSF, FP8 passthrough, preflight
```

`quantize_layerwise.py` refuses to run without `fla.ops.kda`. Without it, transformers runs KDA through a Python-loop
reference implementation.

## Build the calibration set (separately, first)

```bash
scripts/build_glm_steam_calib.sh 2>&1 | tee glm_steam_calib.log
```

The set is built, checked and frozen on its own, before any GPU work. The quant script only verifies it and never
rebuilds it. Output goes to `$CALIB` (default `/media/fmodels2/working/glm-steam-calib`): the JSONLs, images, `calib.toml`,
the processor files, reports, `SHA256SUMS` and `READY`. Hub caches go to `/media/fmodels2/hf-cache`.

It guards against a short set:
- Each Hub source is retried 3 times (30 s, 60 s backoff) on a load or mid-stream failure, instead of being skipped.
- `--top-up`: a bucket that ends short is refilled from its other sources that met their quota, extending their own
  seeded draw, so reruns reproduce the same set.
- Failed COCO downloads are replaced by the next image; downloads are written atomically and verified.
- Every sample is rendered and tokenized through the fine-tune's real chat template and processor (CPU,
  `quantize_layerwise.py --samples-only`).
- The script fails, and writes no `READY`, if any bucket keeps under `FILL` (97%) of its plan, the vision set is under
  99%, or any file has under 97% usable rows (e.g. images too long for `max_len`).

A last stage writes a held-out KLD eval set to `$CALIB/eval/` (5% of the mix, seed 1234, calibration rows excluded).
It is not part of the frozen set.

To rebuild one part, delete `$CALIB/text`, `$CALIB/multimodal` or `$CALIB/processor` and rerun. `READY` is cleared
automatically. Image paths in the vision JSONL are absolute, so don't move `$CALIB` after building.

## Run

```bash
SMOKE=64 scripts/quantize_glm_steam_320b.sh 2>&1 | tee glm_steam_smoke.log   # first: 64 samples, dry-run export
scripts/quantize_glm_steam_320b.sh 2>&1 | tee glm_steam.log                  # then the full run
```

| Stage | What | Output |
|---|---|---|
| A | Checks the FP8 source on `/media/fmodels` (every shard in its index), the frozen calibration set (`READY`, `SHA256SUMS`, same chat template), base non-weight files, NVIDIA's metadata via `tools/fetch_hf_headers.py` (~40 MB, no weights) | `$BASE_META`, `$REF_NV` |
| B | Free-space check (1.6 TB), `tools/dequantize_fp8.py` (block-128 FP8 → BF16), `tools/check_dequant.py` | `$BF16` (~640 GB) |
| D/E | `quantize_layerwise.py` on `cuda:0`, reading `$CALIB/calib.toml` | `$AMAX_DIR/glm_steam_320b_input_amax.safetensors` |
| F | `build_glm5_next_mixed_checkpoint.py`, three steps below, then `tools/check_hyperflare_glm53.py` on the result | `$WORK` → `$FINAL` (~166 GiB) |

Stage F runs three steps:
1. A dry run with `--nvidia-exact --diff-against` NVIDIA's headers (conformance).
2. A dry run of our layout with `--write-plan`, preflighted.
3. The build.

The builder checks that every copied FP8 module dequantizes to exactly the BF16 tensor calibration ran on. The FP8
source stays on `/media/fmodels` and is only read.

Everything written goes to `/media/fmodels2`. Peak use is ~1.55 TB: 640 GB BF16, ~178 GB output, and up to 2 ×
`CHUNK_GIB` of spill.

**`SMOKE=64`** runs Stages A–B for real (the dequant is reused by the full run), calibrates on the first 64 samples
into separate `smoke64_*` files and its own spill directory, runs both Stage F dry runs, and stops. It checks kernels,
memory and tok/s, and the per-layer log line prints an ETA for the full run.

Things to watch in the log:
- `enabled quantizers: 36288 routed-expert input quantizers (layers 3-44)`. Anything else aborts the run.
- The end report `w13_unhit`/`w2_unhit`/`w13_floored`/`w2_floored`. Hyperflare needs a finite positive `input_scale` for
  every expert. Hundreds of floored experts in one layer would mean that layer saw too little data.
- The builder's summary: NVFP4/MXFP8 relative MSE, `fp8_pb_wo (lossless) … 0.000e+00`, and CSF bytes and exceptions.
- `PASS: Hyperflare glm53 preflight`.

## Install Hyperflare (serving box)

Python 3.12, CUDA toolkit with `nvcc`/CUPTI, Rust, and the build packages from the Hyperflare docs:

```bash
sudo apt-get install build-essential cmake ninja-build pkg-config protobuf-compiler libssl-dev python3-dev liburing-dev
git clone https://github.com/local-inference-lab/hyperflare-recipes ~/src/hyperflare-recipes
cd ~/src/hyperflare-recipes && uv sync --extra test      # ignition[prepare] + flashinfer from Git (torch cu132)
git clone https://github.com/NVIDIA/hyperflare-inference ~/src/hyperflare-inference
cd ~/src/hyperflare-inference && cargo build --release --manifest-path flare-cli/Cargo.toml
```

Both track `main`. `uv sync` installs `ignition` from `NVIDIA/hyperflare-inference@main` too, so the `flare` you build
must be the **same hyperflare-inference commit** as that `ignition`, or `flare run` can reject a fresh core. After any
update, check out the commit `uv sync` resolved (`grep -A3 'name = "ignition"' ~/src/hyperflare-recipes/uv.lock`) in
`~/src/hyperflare-inference` and rebuild. Record the commits you serve with:

```bash
git -C ~/src/hyperflare-recipes rev-parse HEAD
git -C ~/src/hyperflare-inference rev-parse HEAD
```

The checker below was verified against hyperflare-recipes `557eae9` / hyperflare-inference `2acc3f3`.

**Known-good export (2026-12-04, GPUs 0,1, TP2).** recipes main ran ahead of its own `uv.lock`: #150 needs
`AsyncTransferChannel` and #147 needs `contract.default_field_encoding`, neither in the locked ignition `c513e46a`.
What exported:

- recipes `3e90bb53` (the last `uv.lock` update), `uv sync --locked --extra test`. Check out other recipes commits
  without re-syncing: the package is editable and a sync undoes the patch below.
- FlashInfer `5a8ceed8` patched by hand: `experimental/b12x/.../catalog.py` and `comm/pcie/_preparation.py` must
  declare `__b12x_source_dependencies__` (fixed upstream in `fb816e742`).
- `liburing-dev` installed (io_uring bounce reads).
- `--no-mtp` with the default `--mtp lossless` layout: warming the speculative graphs hits
  `cudaErrorIllegalAddress`. With `CUDA_LAUNCH_BLOCKING=1` the fault is in the MTP layer's MLA query chain (cuBLAS
  absorb after the block-FP8 `q_b_proj`), a path NVIDIA's qualified layout never takes. FlashInfer `a1940f14` does
  not fix it. For MTP, convert L45 to NVIDIA's MXFP8 (identical to a `--mtp nvidia` build, CPU, minutes):
  `python tools/patch_glm_mtp_layout.py nvfp4-csf --out nvfp4-csf-mtpnv`, then export that directory.

## Serve

```bash
MODEL=/media/fmodels2/.../nvfp4-csf GPUS=0,1 API_KEY_FILE=~/.config/flare/api-key \
    scripts/serve_glm_steam_hyperflare.sh
```

The script:
1. Preflights with the *installed* `ignition`'s format rules.
2. Runs `ignition export MODEL --gpus 0,1 --max-concurrency 8`. This loads, tunes, compiles and captures; it is long but
   one-off.
3. Packs the core with `ignition convert … --form packed`.
4. Runs `flare run CORE --gpus 0,1 --host 0.0.0.0 --port 8001`.

Pass extra `ignition export` flags as arguments.

**Container.** `ghcr.io/local-inference-lab/flare` contains only the `flare` binary, so export on the host with
`EXPORT_ONLY=1` (the script stops once `$CORE` is written), then serve it with
`deploy/glm-steam-flare/docker-compose.yaml`; its header lists the directories, the signing profile and the first
interactive start. The image's `org.opencontainers.image.revision` label names its hyperflare-inference commit: use the
same commit for `ignition` as for the image (or an image built from a newer, compatible commit).

**Memory and context.** The recipe's logical context is 1,048,576 tokens. KV pages fill whatever memory is free after
graph capture. At TP2 each GPU holds ~84 GiB of weights plus ~6.5 GiB of graphs, leaving ~5 GiB on a 95.6 GiB card.
1M tokens of sparse-attention pages cost ~3.3 GiB per GPU at TP2, and each request's state row is ~80 MB.

`--max-concurrency 8` should therefore leave room for ~1M tokens. Check the export's printed plan. If it does not fit,
these each free memory:
- lower `CONCURRENCY`
- `--no-mtp` (~2 GiB/GPU; drops speculative decoding)
- `--language-model-only` (drops the vision tower and image graphs)

**Requests.** Send `reasoning_effort: "high"` to match the fine-tune's default. Tool calls use GLM's argument-tag syntax.
Images go through the replicated vision tower: up to 4 per request, 32 MiB each.

## Validate

1. `tools/check_hyperflare_glm53.py $FINAL`: structure, scalars, and decode of every CSF matrix. Stage F already runs it.
2. Smoke tests against Flare:
   - plain chat
   - a tool call with `tools=[…]`
   - `<think>` output at `reasoning_effort` high
   - an image question
   - a long-context prompt
   - MTP acceptance in the dashboard
3. KLD vs the FP8 original with `tools/kld_eval.py` on the held-out set the calibration script writes
   (`$CALIB/eval/glm_steam_eval_{4096,8192}.jsonl`: same sources, seed 1234, every calibration row excluded, bucket
   labels kept). Pass `--tokenizer $CALIB/processor --chat-template-kwargs '{"reasoning_effort": "high"}'` to both
   runs; tool rows are rendered with their tool definitions. KLD scores token IDs, so vision is covered by the smoke
   tests, not KLD. (`make_kld_eval_set.py` reads `{"text"}` rows only and does not apply here.) Compare the `max` and
   `mse` builds this way. Two things to settle:
   - The reference is FP8 served by vLLM at TP4.
   - `kld_eval.py` needs `prompt_logprobs` from `/v1/completions`. Flare returns them in vLLM's schema only from a
     core exported with `--prompt-logprobs`, and rejects more than 20 per token (HTTP 400). Pass **`-k 20`** to both
     collects, the FP8 vLLM reference included, so the reference does not have to be rerun.
   - Export a separate core for KLD (`CORE=…-kld.safetensors scripts/serve_glm_steam_hyperflare.sh --prompt-logprobs`).
     That flag adds scored-prefill graphs and turns off a prefill memory saving, so at TP2 it may also need `--no-mtp`,
     `--language-model-only` or a lower `CONCURRENCY` (or export it at TP4).
4. `tools/longform_ab.py` for creative/RP.

## Known risks

- **GLM at TP2 is not qualified upstream.** Hyperflare's docs qualify GLM-5.3 at TP4 only. Their `docs/TODO.txt` lists
  open GLM items, including a speculation error (`INVALID_SPECULATION`) and MLA replay tests. If TP2 misbehaves, try
  `--no-mtp`, or export at TP4 on all four cards (`GPUS=0,1,2,3`, the qualified configuration).
- **A different fine-tune changes nothing structurally.** The architecture, shapes and declarations are NVIDIA's, which
  the conformance gate proves. Numerics differ only through our PTQ weights.
- **vLLM fallback.** The LIL vLLM image does not read `csf_32x2_v1`. For vLLM, build `--layout lil` instead: plain NVFP4
  scales, `--quantization modelopt_mixed`, ~650k context at TP2 (see the git history of this file for that serving
  recipe).
