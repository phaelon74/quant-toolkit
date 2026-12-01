# GLM-Steam-320B-A18B-v2 → NVFP4/MXFP8 for the LIL glm53 runtime

Runbook for `scripts/quantize_glm_steam_320b.sh`. It quantizes
[TheDrummer/GLM-Steam-320B-A18B-v2-FP8](https://huggingface.co/TheDrummer/GLM-Steam-320B-A18B-v2-FP8)
into the checkpoint layout the Local Inference Lab vLLM image serves for GLM-5.3-Flash. The model is a creative-writing/RP
fine-tune of `zai-org/GLM-5.3-Flash`. Calibration needs one RTX PRO 6000 (`cuda:0`) and host RAM.
Serving is TP2 on two cards.

## Target layout

This mirrors `local-inference-lab/GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD`, which is what the `glm53-tp2` preset serves.
Its `quantization_config` is ModelOpt `MIXED_PRECISION`:

| Modules | Format | Where the scales come from |
|---|---|---|
| Routed experts L3–44 (42 × 288 × 3) | NVFP4 W4A4, group 16 | Weights: MSE block-scale search. Inputs: **calibrated** static `input_scale` |
| MTP L45 routed experts | NVFP4 W4A16 | Weights only, data-free |
| KDA q/k/v/o/b/f_a/f_b/g_a/g_b, DSA q_a/q_b/kv_a/kv_b/o, indexer wq_b/wk/weights_proj (incl. L45), shared experts L3–45 | MXFP8 (E4M3, UE8M0 per 32) | Data-free |
| Dense MLP L0–2, router, mHC, norms, conv1d, embed, lm_head, vision, L45 eh_proj | BF16/FP32 | Copied byte-identical |

The LIL runtime decodes routed experts **W4A16**: `expert-activations: bf16`. So decode quality depends entirely on the
NVFP4 *weight* error, which is why the builder searches block scales by MSE instead of using plain max. That search cuts
weight error by ~18% vs max on test weights, and it never does worse on any tensor. Prefill runs **A4** in the TP2
preset, which is where the calibrated input scales matter.

The reference's routed-expert scales are also *lossless CSF-compressed*, which saves 9.2 GB. LIL's encoder
(`trellis_quant`) is not public, so this pipeline emits the uncompressed `original` form and serves it with
`--quantization modelopt_mixed`. That costs about 4.6 GiB per GPU of KV cache, leaving roughly 650k tokens at FP8 KV
instead of the reference's 1.84M.

## Why a new calibrator

`quantize.py --streaming` runs the whole model per batch and moves every decoder layer onto `cuda:0` each time. On one GPU
that is ~640 GB of weight traffic per batch.

`quantize_layerwise.py` inverts the loops:

1. Capture each sample's layer-0 input through HF's own forward. HF does the vision tower, `masked_scatter`, mHC expand
   and masks.
2. Load each decoder layer **once per chunk** of samples.
3. Run every sample through it at batch 1, so no pad tokens ever reach an amax.
4. Keep hidden states in host RAM between layers.

GLM-5.3's mHC residual is `[S, 4, 4096]` BF16, which is 32 KiB/token. `--chunk-gib 360` therefore holds ~11.8M tokens,
and the ~14k-sample set runs in about 3–4 chunks. Every `--spill-every` layers it snapshots to NVMe, and re-running the
script resumes from the newest snapshot.

The weight loader is strict. Every checkpoint tensor must land on a module tensor and every parameter must be filled. It
applies the glm5_next conversion rules itself:
- `f_a_proj`/`f_b_proj`/`dt_bias`/`A_log` → `forget_gate`
- `hc_*` → `attn_hc`/`ffn_hc`
- q/k/v `conv1d` concatenated
- per-expert keys
- HF's keep-in-fp32 dtypes

Tests (`tests/`) check the replay is **bit-exact** against HF `from_pretrained`. That covers text and image samples,
multi-sample chunks and spill→resume. They also check the calibrated amaxes against an independent reference.

## Calibration mix

The set is 14,000 samples (`data/glm_steam_320b_calib.yaml` plus `configs/calib_glm_steam_320b.toml`):

| Bucket | Share | Sources |
|---|---|---|
| Creative writing | 40% | Behemoth sources ×0.58, incl. 700 long-form at 8192 |
| Roleplay | 15% | Behemoth sources |
| Code | 10% | Magicoder, OpenCodeReasoning, OpenCodeInstruct, 800 from `agentic_coding_calib_v3.jsonl` |
| Agentic tool use | 10% | Hermes function calling (single/multi-turn), hermes_reasoning_tool_use, APIGen-MT (8192), OpenHands + SWE-agent trajectories (8192) |
| Reasoning | 10% | Behemoth sources, `--think-tag think` |
| Breadth | 8% | Behemoth sources |
| Vision | 7% | 730 COCO with captions as answers + 250 ChartQA |

The `tool_calling` formatter keeps tool use structured, so the fine-tune's own template renders GLM's real
`<tools>`/`<tool_call>`/`<arg_key>`/`<|observation|>`/`<tool_response>` tokens. Each tool source was checked by rendering
real rows. `Agent-Ark/Toucan-1.5M` was rejected because its rows embed Kimi template tokens.

Samples are rendered with `reasoning_effort=high, clear_thinking=false`, matching the serving preset.

`tools/check_calib_spec.py` reports 3 known false positives inherited from the Behemoth spec (datasets-server 501/404 on
plain JSONL/parquet repos).

## Prerequisites (quant box)

```bash
uv pip install -e ".[glm53]"     # transformers>=5.16, flash-linear-attention, datasets, pyyaml
python tools/check_modelopt.py   # ModelOpt 0.46.0 + the installed transformers
python tests/test_layerwise_glm5_next.py          # CPU, seconds
python tests/test_layerwise_glm5_next_quant.py    # CPU, needs ModelOpt
python tests/test_build_glm5_next_mixed.py        # CPU
```

`quantize_layerwise.py` refuses to run without `fla.ops.kda`. Without it, transformers runs KDA through a Python-loop
reference implementation.

### Stage 0: capture the reference layout

Run this once, on the host with the `lil-glm53-tp2` container up. It is read-only. Copy the files into `glm53-ref/`,
which is gitignored because it holds your API key.

```bash
cd ~/glm53-ref
S=/media/fmodels2/containers/huggingface/hub/models--local-inference-lab--GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD/snapshots/4f90b74165cb1542cca35730b7dfa4d550bcf0ce
mkdir -p ref-meta && cp -rL "$S"/metadata "$S"/receipts "$S"/manifest.json "$S"/lil-manifest.json "$S"/verification.json "$S"/README.md ref-meta/
python3 -c 'import json,struct,glob,os,sys; d=sys.argv[1]; fs=sorted(glob.glob(d+"/tensors/*.safetensors"))+sorted(glob.glob(d+"/*.safetensors")); [print(json.dumps({"file":os.path.basename(f),"tensors":{k:[v["dtype"],v["shape"]] for k,v in json.loads(open(f,"rb").read(8+struct.unpack("<Q",open(f,"rb").read(8))[0])[8:]).items() if k!="__metadata__"}})) for f in fs]' "$S" > ref-headers.jsonl
SP=/opt/venv/lib/python3.12/site-packages
docker exec lil-glm53-tp2 sh -c "cd $SP && grep -rlE 'nvfp4_csf|modelopt_mixed|MIXED_PRECISION|Glm5Next|glm5_next|mxfp8_e4m3_quantize|_quantize_moe_weight_to_nvfp4' vllm b12x 2>/dev/null" > vllm-src-files.txt
mkdir -p vllm-src && for f in $(cat vllm-src-files.txt); do mkdir -p "vllm-src/$(dirname $f)"; docker cp "lil-glm53-tp2:$SP/$f" "vllm-src/$f"; done
docker cp lil-glm53-tp2:/opt/lil/runtime/templates/glm53-flash.jinja ./glm53-flash.jinja
```

The script uses these files as follows:
- **`ref-meta/metadata/config.json`** (`--layout-from`): the module→format map comes from the reference's own
  `quantized_layers`.
- **`ref-headers.jsonl`** (`--diff-against`): a dry run checks our planned key set, dtypes and shapes tensor-for-tensor
  before anything is written.
- **`vllm-src/`** settles the items under "Open items" below.

## Run

```bash
NVME=/path/to/3tb-nvme FINAL=/media/fmodels2/.../nvfp4-mxfp8 scripts/quantize_glm_steam_320b.sh 2>&1 | tee glm_steam.log
```

| Stage | What | Output |
|---|---|---|
| A | `hf download` fine-tune + base non-weight files | `$SRC_FP8`, `$BASE_META` |
| B | `tools/dequantize_fp8.py` (block-128 FP8 → BF16), `tools/check_dequant.py` | `$BF16` (~640 GB) |
| C | `build_calib_from_yaml.py`, `build_mm_calib.py` | `data/text/glm_steam_320b_calib_{4096,8192}.jsonl`, `data/multimodal/glm_steam_vision_calib.jsonl` |
| D/E | `quantize_layerwise.py` on `cuda:0` | `$AMAX_DIR/glm_steam_320b_input_amax.safetensors` |
| F | `build_glm5_next_mixed_checkpoint.py`: dry run + diff, then build (`--max-size-gib 182`) | `$WORK` → `$FINAL` (~175 GiB) |

Peak disk on the NVMe is ~1.9 TB:
- 328 GB FP8 source
- 640 GB BF16 dequant
- ~175 GiB output
- up to 2 × `CHUNK_GIB` while a spill snapshot replaces the previous one

**Do a smoke run first.** Run Stage D by hand with `--limit-samples 64 --spill-dir /tmp/x`. That checks kernels, memory
and tok/s, and the per-layer log line prints an ETA.

Things to watch in the log:
- The sample summary: `with_tools`, `ends_with_tool_call`, `image_samples`, `truncated`.
- `enabled quantizers: 36288 routed-expert input quantizers (layers 3-44)`. Anything else aborts the run.
- Per layer: load time, tokens/s and ETA.
- The end report `w13_unhit`/`w2_unhit`. These are experts natural top-8 routing never selected. gate/up fall back to
  the layer max, down to the peer median.
- The builder's NVFP4/MXFP8 relative MSE summary.

## Serve (LIL image, TP2)

The `glm53-tp2` preset is tied to its own CSF checkpoint. The launcher refuses to swap in a non-CSF one ("Choose the
checkpoint with the model profile, without this preset"). So serve with the profile and pass the preset's settings
explicitly.

Mount `$FINAL` into the container, e.g. `/media/fmodels2/TheHouseOfTheDude/GLM-Steam-320B-A18B-v2:/models/glm-steam:ro`.
**Check the resolved plan with `--print-config` before launching:**

```yaml
    entrypoint: ["/usr/local/bin/lil-serve"]
    command:
      - --profile
      - glm53-flash
      - --hardware
      - rtx-pro-6000-pcie
      - --
      - --model
      - /models/glm-steam/nvfp4-mxfp8
      - --quantization
      - modelopt_mixed
      - --served-model-name
      - GLM-Steam
      - --tensor-parallel-size
      - "2"
      - --decode-context-parallel-size
      - "2"
      - --max-model-len
      - "524288"
      - --max-num-seqs
      - "8"
      - --kv-cache-memory-bytes
      - "2684354560"        # 2.5 GiB; the CSF preset uses 7.1 GiB. Raise until startup OOMs, then back off.
      - --gpu-memory-utilization
      - "0.985"
      - --port
      - "8001"
      - --api-key
      - ${VLLM_API_KEY}
```

The profile already supplies everything else:
- `mode: mtp` (3 draft tokens)
- B12X attention/MoE/linear backends
- the `glm45` reasoning and `glm47` tool parsers
- the template defaults (`reasoning_effort: high`, `clear_thinking: false`)
- `expert-activations: bf16`

The TP2 preset additionally sets `prefill-activations: a4`. Pass it through if the launcher accepts it as an override
(`--print-config` shows it), or the profile default A16 prefill applies. A16 prefill is slower but never worse in
accuracy.

## Validate

1. `tools/verify_nvfp4_export.py` / `tools/audit_nvfp4_scales.py` on `$FINAL`. Also check the builder's own end-of-run
   check, which compares the written checkpoint against its plan.
2. Run these smoke tests in the container: plain chat, a tool call with `tools=[…]`, `<think>` output, an image
   question, and the MTP acceptance rate in the vLLM logs.
3. KLD vs the FP8 original: `tools/make_kld_eval_set.py` + `tools/kld_eval.py`, with held-out buckets including code,
   agentic and vision, built with `--exclude` against the calibration JSONLs. FP8 needs TP4 at shorter context, so it is
   a separate reference pass. Then run `tools/longform_ab.py` for creative/RP.

## Open items (settled by the Stage-0 vLLM source capture)

- **MXFP8 scale rounding.** `--mxfp8-rounding ceil` (default, never saturates) vs `floor` (OCP spec). Both encodings
  decode correctly. Match vLLM's `mxfp8_e4m3_quantize` once its source is in `glm53-ref/vllm-src/`.
- **Scalar shapes.** `weight_scale_2`/`input_scale` are written 0-d. If `--diff-against` reports `[]` vs `[1]`, that is
  the fix.
- **Per-expert vs shared input scale.** Per-expert input amaxes are kept, and ModelOpt 0.46's layer-wide sync is
  disabled for this model. If the B12X MoE kernel wants one scale per layer it takes the max itself. Confirm in the
  captured `b12x`/`modelopt_mixed` loader.
- **CSF packing** (`tools/pack_nvfp4_csf.py`, optional) to recover the full 1M+ context, if the captured decoder makes
  the `byte-window4-fixed-stream-u24-exceptions/1` codec unambiguous.
