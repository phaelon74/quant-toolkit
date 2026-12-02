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
# Disk (all on the fast NVMe unless overridden), peak ~1.9 TB:
#   FP8 source 328 GB (kept: Stage F copies and dequantizes from it)
#   + BF16 dequant 640 GB + output ~178 GB
#   + spill snapshots up to 2 x CHUNK_GIB while a new one replaces the old.
#
# Stages skip work that is already done, so re-running after a failure
# resumes. Every path below can be overridden from the environment.
set -euo pipefail

cd "$(dirname "$0")/.."
source .venv/bin/activate

export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export SAFETENSORS_FAST_GPU=1

NVME=${NVME:-/media/nvme}
SRC_FP8=${SRC_FP8:-$NVME/TheDrummer/GLM-Steam-320B-A18B-v2-FP8}
BASE_META=${BASE_META:-$NVME/zai-org/GLM-5.3-Flash-meta}
BF16=${BF16:-$NVME/working/GLM-Steam-320B-A18B-v2-BF16}
WORK=${WORK:-$NVME/working/GLM-Steam-320B-A18B-v2-NVFP4-CSF}
FINAL=${FINAL:-/media/fmodels2/TheHouseOfTheDude/GLM-Steam-320B-A18B-v2/nvfp4-csf}
AMAX_DIR=${AMAX_DIR:-$NVME/working/amax}
SPILL=${SPILL:-$NVME/working/glm_steam_spill}
REF_NV=${REF_NV:-glm53-ref/nvidia}          # nvidia/GLM-5.3-Flash-FP4-Local metadata (no weights)
NV_REPO=nvidia/GLM-5.3-Flash-FP4-Local
NV_REV=76348ddb2be2e35e39ecfc00e75dc07703f4f3d5  # the revision Hyperflare's glm53 recipe pins
CHUNK_GIB=${CHUNK_GIB:-360}                 # host RAM for hidden states (768 GB box)
CALIB_TOML=configs/calib_glm_steam_320b.toml

INPUT_AMAX=$AMAX_DIR/glm_steam_320b_input_amax.safetensors
CALIB_STATE=$AMAX_DIR/glm_steam_320b_calib_state.safetensors
mkdir -p "$AMAX_DIR" "$SPILL" "$(dirname "$BF16")" "$(dirname "$WORK")"

stage() { echo; echo "=================== $* ==================="; }

# --- A: fetch ---------------------------------------------------------------
stage "A: fetch"
if [ ! -f "$SRC_FP8/model.safetensors.index.json" ]; then
    hf download TheDrummer/GLM-Steam-320B-A18B-v2-FP8 --local-dir "$SRC_FP8"
fi
if [ ! -f "$BASE_META/config.json" ]; then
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
    python tools/dequantize_fp8.py TheDrummer/GLM-Steam-320B-A18B-v2-FP8 \
        --model-dir "$SRC_FP8" -o "$BF16" --extra-files-source "$BASE_META" -j 8
fi
python tools/check_dequant.py --source "$SRC_FP8" --output "$BF16" \
    --require model.language_model.layers.45. --require model.visual. \
    --require model.language_model.layers.44.mlp.experts.287.
test -f "$BF16/processor_config.json" || { echo "BF16 dir has no processor_config.json"; exit 1; }

# --- C: calibration data ----------------------------------------------------
stage "C: calibration data"
if [ ! -f data/text/glm_steam_320b_calib_4096.jsonl ]; then
    python tools/build_calib_from_yaml.py --yaml data/glm_steam_320b_calib.yaml \
        --output data/text/glm_steam_320b_calib.jsonl --think-tag think
fi
if [ ! -f data/multimodal/glm_steam_vision_calib.jsonl ]; then
    python tools/build_mm_calib.py --output data/multimodal/glm_steam_vision_calib.jsonl \
        --image-dir data/multimodal/images --count 730 --with-captions \
        --hf-source HuggingFaceM4/ChartQA:train:image:query:label:250
fi

# --- D/E: layerwise calibration on cuda:0 --------------------------------
stage "D/E: layerwise calibration (cuda:0 only)"
if [ ! -f "$INPUT_AMAX" ]; then
    RESUME=()
    if compgen -G "$SPILL/chunk*_layer*/state.json" > /dev/null; then
        echo "Found a calibration snapshot in $SPILL; resuming."
        RESUME=(--resume)
    fi
    CUDA_VISIBLE_DEVICES=0 python quantize_layerwise.py \
        --model glm_steam_320b \
        --model-dir "$BF16" \
        --calib-config "$CALIB_TOML" \
        --save-amax "$INPUT_AMAX" \
        --amax-checkpoint "$CALIB_STATE" \
        --chunk-gib "$CHUNK_GIB" \
        --spill-dir "$SPILL" --spill-every 8 \
        "${RESUME[@]}"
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
# 3. Build, then preflight the written checkpoint, values included.
if [ ! -f "$WORK/model.safetensors.index.json" ]; then
    CUDA_VISIBLE_DEVICES=0 "${BUILD[@]}" --out "$WORK" --input-amax "$INPUT_AMAX" --weight-scale-method mse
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
