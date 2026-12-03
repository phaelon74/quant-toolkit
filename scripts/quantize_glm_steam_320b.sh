#!/bin/bash
# NVFP4 quant of TheDrummer/GLM-Steam-320B-A18B-v2 (GLM-5.3-Flash fine-tune)
# for Hyperflare (Flare/Helios, glm53 recipe), TP2 on 2x RTX PRO 6000.
#
# Output layout = nvidia/GLM-5.3-Flash-FP4-Local, the checkpoint Hyperflare's
# glm53 recipe is qualified with (ModelOpt MIXED_PRECISION): NVFP4 W4A4 routed
# experts L3-44 with lossless csf_32x2_v1 block scales, W4A16 NVFP4 MTP
# experts, the fine-tune's own FP8 blocks (lossless) for MLA/shared experts
# (and dense MLP + MTP), MXFP8 for KDA q/k/v/o and lm_head, BF16 elsewhere
# including the vision tower. See GLM-Steam-320B.md.
#
# Calibration uses ONE GPU (cuda:0) and host RAM: quantize_layerwise.py loads
# each decoder layer once per RAM-sized chunk of samples and keeps hidden
# states in RAM, with resumable snapshots on NVMe.
#
# Prerequisite: the calibration set, built and frozen separately by
#   scripts/build_glm_steam_calib.sh
# This script only verifies it (READY + SHA256SUMS) and never rebuilds it.
#
# Disks:
#   /media/fmodels   the FP8 source, read only (Stage B dequantizes it, Stage F
#                    copies its FP8 blocks); never downloaded or written here
#   /media/fmodels2  everything this writes, peak ~1.55 TB: BF16 dequant 640 GB
#                    + output ~178 GB + spill snapshots up to 2 x CHUNK_GIB
#
# WEIGHT_SCALE=mse builds the MSE-scaled variant next to the default one
# (Stage F only; calibration is reused) for a KLD A/B.
#
# SMOKE=64 calibrates on the first 64 samples into separate files, then runs
# only the Stage F dry runs (no checkpoint is written), to prove the pipeline
# end to end before the full run.
#
# Stages skip work that is already done, so re-running after a failure
# resumes. Every path below can be overridden from the environment.
set -euo pipefail

cd "$(dirname "$0")/.."
VENV=${VENV:-.venv}
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"

export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export SAFETENSORS_FAST_GPU=1

SRC_FP8=${SRC_FP8:-/media/fmodels/TheDrummer/GLM-Steam-320B-A18B-v2-FP8}
DISK=${DISK:-/media/fmodels2}
W=${W:-$DISK/working}
CALIB=${CALIB:-$W/glm-steam-calib}          # from scripts/build_glm_steam_calib.sh
BASE_META=${BASE_META:-$DISK/zai-org/GLM-5.3-Flash-meta}
BF16=${BF16:-$W/GLM-Steam-320B-A18B-v2-BF16}
# NVFP4 expert weight block scales: max (amax/6, ModelOpt's and NVIDIA's PTQ
# rule; never clips a weight) or mse (per-block search over 0.70-1.10x by
# unweighted squared error: lower average error, but may clip a block's largest
# weight). Both reuse the same calibration; build each and pick by KLD.
WEIGHT_SCALE=${WEIGHT_SCALE:-max}
case "$WEIGHT_SCALE" in max) SUFFIX="" ;; mse) SUFFIX="-mse" ;; *) echo "WEIGHT_SCALE must be max or mse"; exit 1 ;; esac
WORK=${WORK:-$W/GLM-Steam-320B-A18B-v2-NVFP4-CSF$SUFFIX}
FINAL=${FINAL:-$DISK/TheHouseOfTheDude/GLM-Steam-320B-A18B-v2/nvfp4-csf$SUFFIX}
AMAX_DIR=${AMAX_DIR:-$W/amax}
SPILL=${SPILL:-$W/glm_steam_spill}
REF_NV=${REF_NV:-$W/ref/nvidia-GLM-5.3-Flash-FP4-Local}   # metadata only, no weights
NV_REPO=nvidia/GLM-5.3-Flash-FP4-Local
NV_REV=76348ddb2be2e35e39ecfc00e75dc07703f4f3d5  # the revision Hyperflare's glm53 recipe pins
CHUNK_GIB=${CHUNK_GIB:-360}                 # host RAM for hidden states (768 GB box)
SMOKE=${SMOKE:-}                            # e.g. 64: calibrate on N samples, dry-run Stage F, stop
# 'first' only to resume a calibration started before commit 46334e6 (renders
# the 5 multi-</think> samples as that run did, so the chunks match).
THINK_SPLIT=${THINK_SPLIT:-last}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$DISK/hf-cache/hub}

INPUT_AMAX=$AMAX_DIR/glm_steam_320b_input_amax.safetensors
CALIB_STATE=$AMAX_DIR/glm_steam_320b_calib_state.safetensors
if [ -n "$SMOKE" ]; then
    INPUT_AMAX=$AMAX_DIR/smoke${SMOKE}_input_amax.safetensors
    CALIB_STATE=$AMAX_DIR/smoke${SMOKE}_calib_state.safetensors
    SPILL=$SPILL-smoke
fi
mkdir -p "$AMAX_DIR" "$SPILL" "$(dirname "$BF16")" "$(dirname "$WORK")"

stage() { echo; echo "=================== $* ==================="; }

# --- A: inputs ----------------------------------------------------------------
stage "A: inputs"
# The FP8 source is already on disk: check every shard its index names is there.
python - "$SRC_FP8" <<'PY'
import json, os, sys
src = sys.argv[1]
idx = os.path.join(src, "model.safetensors.index.json")
if not os.path.isfile(idx):
    sys.exit(f"{idx} not found: SRC_FP8 must point at the downloaded FP8 checkpoint")
shards = sorted(set(json.load(open(idx))["weight_map"].values()))
missing = [s for s in shards if not os.path.isfile(os.path.join(src, s))]
if missing:
    sys.exit(f"{len(missing)}/{len(shards)} shard(s) missing from {src}, e.g. {missing[:3]}")
size = sum(os.path.getsize(os.path.join(src, s)) for s in shards)
print(f"  FP8 source: {len(shards)} shards, {size / 1e9:.1f} GB")
PY
# The frozen calibration set.
if [ ! -f "$CALIB/READY" ]; then
    echo "No calibration set at $CALIB. Run scripts/build_glm_steam_calib.sh first."
    exit 1
fi
(cd "$CALIB" && sha256sum --quiet -c SHA256SUMS) || { echo "$CALIB changed since it was frozen; rebuild it"; exit 1; }
cmp -s "$SRC_FP8/chat_template.jinja" "$CALIB/processor/chat_template.jinja" \
    || { echo "the calibration set was built from a different chat template than $SRC_FP8's"; exit 1; }
echo "  calibration set: $CALIB ($(head -1 "$CALIB/READY"))"
if [ ! -f "$BASE_META/processor_config.json" ]; then
    # Tokenizer + processor_config.json (the fine-tune ships no processor config).
    hf download zai-org/GLM-5.3-Flash --local-dir "$BASE_META" --exclude "*.safetensors"
fi
if [ ! -f "$REF_NV/headers.jsonl" ]; then
    # Header-only (~40 MB): names/dtypes/shapes to match, and the chat template
    # Hyperflare's glm53 frontend accepts.
    python tools/fetch_hf_headers.py "$NV_REPO" --revision "$NV_REV" --out "$REF_NV/headers.jsonl" \
        --files config.json chat_template.jinja
fi

# --- B: dequant FP8 -> BF16 -----------------------------------------------
stage "B: dequant FP8 -> BF16"
if [ ! -f "$BF16/model.safetensors.index.json" ]; then
    FREE_GB=$(df --output=avail -BG "$W" | tail -1 | tr -dc 0-9)
    echo "  $W: ${FREE_GB} GB free"
    if [ "$FREE_GB" -lt 1600 ]; then
        echo "Need ~1.6 TB free on $W (BF16 640 GB + output ~178 GB + spill up to 2 x ${CHUNK_GIB} GiB)."
        exit 1
    fi
    python tools/dequantize_fp8.py TheDrummer/GLM-Steam-320B-A18B-v2-FP8 \
        --model-dir "$SRC_FP8" -o "$BF16" --extra-files-source "$BASE_META" -j 8
fi
python tools/check_dequant.py --source "$SRC_FP8" --output "$BF16" \
    --require model.language_model.layers.45. --require model.visual. \
    --require model.language_model.layers.44.mlp.experts.287.
test -f "$BF16/processor_config.json" || { echo "BF16 dir has no processor_config.json"; exit 1; }
cmp -s "$BF16/chat_template.jinja" "$CALIB/processor/chat_template.jinja" \
    || { echo "BF16 chat template differs from the calibration set's"; exit 1; }

# --- D/E: layerwise calibration on cuda:0 --------------------------------
stage "D/E: layerwise calibration (cuda:0 only)${SMOKE:+, SMOKE=$SMOKE samples}"
if [ ! -f "$INPUT_AMAX" ]; then
    EXTRA=()
    [ -n "$SMOKE" ] && EXTRA=(--limit-samples "$SMOKE")
    if compgen -G "$SPILL/chunk*_layer*/state.json" > /dev/null; then
        echo "Found a calibration snapshot in $SPILL; resuming."
        EXTRA+=(--resume)
    fi
    CUDA_VISIBLE_DEVICES=0 python quantize_layerwise.py \
        --model glm_steam_320b \
        --model-dir "$BF16" \
        --data-dir "$CALIB" --calib-config "$CALIB/calib.toml" --min-used-fraction 0.97 \
        --save-amax "$INPUT_AMAX" \
        --amax-checkpoint "$CALIB_STATE" \
        --chunk-gib "$CHUNK_GIB" \
        --spill-dir "$SPILL" --spill-every 8 --inline-think-split "$THINK_SPLIT" \
        "${EXTRA[@]}"
    rm -rf "$SPILL"/chunk*_layer*
fi

# --- F: export ----------------------------------------------------------------
stage "F: build Hyperflare NVFP4 checkpoint"
BUILD=(python tools/build_glm5_next_mixed_checkpoint.py --source "$BF16" --fp8-source "$SRC_FP8"
       --chat-template "$REF_NV/chat_template.jinja" --max-size-gib 170)
# 1. Conformance: NVIDIA's exact layout, planned from our source, must match the
#    qualified checkpoint tensor-for-tensor (names, dtypes, shapes).
"${BUILD[@]}" --out "$WORK" --dry-run --nvidia-exact --diff-against "$REF_NV/headers.jsonl"
# 2. Our layout (lossless where NVIDIA re-quantizes), preflighted against the
#    glm53 loader's rules before any weight is written.
"${BUILD[@]}" --out "$WORK" --dry-run --write-plan "$WORK.plan"
python tools/check_hyperflare_glm53.py --config "$WORK.plan/config.json" \
    --headers "$WORK.plan/headers.jsonl" --template "$WORK.plan/chat_template.jinja"
if [ -n "$SMOKE" ]; then
    echo
    echo "SMOKE=$SMOKE passed: calibration ($INPUT_AMAX) and both Stage F dry runs."
    echo "Full run: rerun without SMOKE (the BF16 dequant is reused)."
    exit 0
fi
# 3. Build, then preflight the written checkpoint, values included.
# The index is written last, so a $WORK without one is a crashed build: redo it.
if [ ! -f "$WORK/model.safetensors.index.json" ]; then
    CUDA_VISIBLE_DEVICES=0 "${BUILD[@]}" --out "$WORK" --input-amax "$INPUT_AMAX" \
        --weight-scale-method "$WEIGHT_SCALE" --overwrite
fi
python tools/check_hyperflare_glm53.py "$WORK"

# --- publish --------------------------------------------------------------
if [ -e "$FINAL" ]; then
    echo "$FINAL already exists. Export left in $WORK; move it yourself."
    exit 1
fi
mkdir -p "$(dirname "$FINAL")"
mv "$WORK" "$FINAL"
echo "Done: $FINAL"
echo "Serve: MODEL=$FINAL scripts/serve_glm_steam_hyperflare.sh (see GLM-Steam-320B.md)."
