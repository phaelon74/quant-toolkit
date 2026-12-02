#!/bin/bash
# Build, validate and freeze the GLM-Steam-320B calibration set, separately
# from the quantization run (scripts/quantize_glm_steam_320b.sh only consumes
# what this writes, and refuses to start without it).
#
# Output ($CALIB, on /media/fmodels2 by default):
#   processor/                tokenizer + chat template + processor config the
#                             calibrator renders with: the fine-tune's files, with
#                             processor_config.json filled in from zai-org's base
#                             (exactly what the BF16 dequant will contain)
#   text/glm_steam_320b_calib_{4096,8192}.jsonl   data/glm_steam_320b_calib.yaml
#   text/agentic_coding_calib_v3.jsonl            local code set (TOML takes 800)
#   multimodal/glm_steam_vision_calib.jsonl       COCO 730 + ChartQA 250 images
#   multimodal/images/                            the images (absolute paths in the
#                                                 JSONL, so don't move $CALIB)
#   calib.toml                the [[dataset]] list, paths relative to $CALIB
#   reports/{text,samples}.json  per-source and per-file counts
#   SHA256SUMS, READY         freeze: the quant script checks both
#
# Guards against short sets: every Hub source is retried on failure; a short
# bucket is topped up from the same bucket's sources that have rows to spare;
# failed image downloads are replaced; then every sample is rendered and
# tokenized through the real chat template and processor. Any bucket under
# FILL (default 97%) of plan, or any file under FILL of its rows usable, fails
# the script, and READY is not written.
#
# Stages whose output exists are skipped. Delete a stage's directory (or all
# of $CALIB) to rebuild it; READY is cleared whenever anything is rebuilt.
set -euo pipefail
cd "$(dirname "$0")/.."

VENV=${VENV:-.venv}
[ -f "$VENV/bin/activate" ] && source "$VENV/bin/activate"
export PYTHONUNBUFFERED=1

SRC_FP8=${SRC_FP8:-/media/fmodels/TheDrummer/GLM-Steam-320B-A18B-v2-FP8}
DISK=${DISK:-/media/fmodels2}
CALIB=${CALIB:-$DISK/working/glm-steam-calib}
BASE_META=${BASE_META:-$DISK/zai-org/GLM-5.3-Flash-meta}
FILL=${FILL:-0.97}
# Hub downloads (datasets can be tens of GB) go to the work disk, not ~/.cache.
# Only the caches move: the HF token stays where `hf auth login` put it.
export HF_HUB_CACHE=${HF_HUB_CACHE:-$DISK/hf-cache/hub}
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-$DISK/hf-cache/datasets}
export HF_XET_HIGH_PERFORMANCE=${HF_XET_HIGH_PERFORMANCE:-1}

stage() { echo; echo "=================== $* ==================="; }
unready() { rm -f "$CALIB/READY" "$CALIB/SHA256SUMS"; }
mkdir -p "$CALIB/reports" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE"

stage "0: checks"
for f in config.json tokenizer.json tokenizer_config.json chat_template.jinja model.safetensors.index.json; do
    [ -f "$SRC_FP8/$f" ] || { echo "missing $SRC_FP8/$f"; exit 1; }
done
python - <<'EOF'
import importlib.util, sys
missing = [m for m in ("transformers", "datasets", "yaml", "PIL", "requests") if importlib.util.find_spec(m) is None]
if missing:
    sys.exit(f"missing python packages: {missing} (pip install -e '.[glm53]')")
import transformers
from transformers.models.glm5_next import modeling_glm5_next  # noqa: F401  (needs transformers >= 5.16)
print(f"  transformers {transformers.__version__}")
EOF
hf auth whoami || echo "  WARNING: not logged in to the Hub; gated sources will be skipped (hf auth login)"
df -h "$DISK" | tail -1

stage "1: processor files"
if [ ! -f "$BASE_META/processor_config.json" ]; then
    # Non-weight files only (~25 MB): the fine-tune ships no processor_config.json.
    hf download zai-org/GLM-5.3-Flash --local-dir "$BASE_META" --exclude "*.safetensors"
fi
if [ ! -f "$CALIB/processor/processor_config.json" ]; then
    unready
    mkdir -p "$CALIB/processor"
    # Same rule as tools/dequantize_fp8.py --extra-files-source: the fine-tune's
    # own files first, then anything missing from the base (never config.json).
    find "$SRC_FP8" -maxdepth 1 -type f \( -name '*.json' -o -name '*.jinja' -o -name '*.txt' -o -name '*.model' \) \
        ! -name 'model.safetensors.index.json' -exec cp -n {} "$CALIB/processor/" \;
    find "$BASE_META" -maxdepth 1 -type f \( -name '*.json' -o -name '*.jinja' -o -name '*.txt' -o -name '*.model' \) \
        ! -name 'config.json' ! -name 'model.safetensors.index.json' -exec cp -n {} "$CALIB/processor/" \;
fi
ls "$CALIB/processor"
cmp -s "$SRC_FP8/chat_template.jinja" "$CALIB/processor/chat_template.jinja" \
    || { echo "processor/chat_template.jinja differs from the fine-tune's; delete $CALIB/processor"; exit 1; }

stage "2: text set (data/glm_steam_320b_calib.yaml)"
if [ ! -f "$CALIB/text/.done" ]; then
    unready
    mkdir -p "$CALIB/text"
    python tools/check_calib_spec.py --yaml data/glm_steam_320b_calib.yaml \
        || echo "  (spec check reported problems; 3 known false positives are listed in the YAML header)"
    python tools/build_calib_from_yaml.py --yaml data/glm_steam_320b_calib.yaml \
        --output "$CALIB/text/glm_steam_320b_calib.jsonl" --think-tag think \
        --top-up --require-fill "$FILL" --report "$CALIB/reports/text.json"
    touch "$CALIB/text/.done"
fi
if ! cmp -s data/text/agentic_coding_calib_v3.jsonl "$CALIB/text/agentic_coding_calib_v3.jsonl"; then
    unready
    cp data/text/agentic_coding_calib_v3.jsonl "$CALIB/text/"
fi

stage "3: vision set"
if [ ! -f "$CALIB/multimodal/.done" ]; then
    unready
    mkdir -p "$CALIB/multimodal"
    python tools/build_mm_calib.py --output "$CALIB/multimodal/glm_steam_vision_calib.jsonl" \
        --image-dir "$CALIB/multimodal/images" --count 730 --with-captions \
        --hf-source HuggingFaceM4/ChartQA:train:image:query:label:250 --require-fill 0.99
    touch "$CALIB/multimodal/.done"
fi

stage "4: calib.toml"
# The repo's TOML lists paths relative to the data dir; quantize_layerwise.py
# resolves them against --data-dir $CALIB.
if ! cmp -s configs/calib_glm_steam_320b.toml "$CALIB/calib.toml"; then
    unready
    cp configs/calib_glm_steam_320b.toml "$CALIB/calib.toml"
fi
grep -E '^(path|limit|max_len)' "$CALIB/calib.toml"

stage "5: render + tokenize every sample (CPU)"
if [ ! -f "$CALIB/READY" ]; then
    python quantize_layerwise.py --model glm_steam_320b --model-dir "$CALIB/processor" \
        --data-dir "$CALIB" --calib-config "$CALIB/calib.toml" \
        --samples-only --samples-report "$CALIB/reports/samples.json" --min-used-fraction "$FILL"
fi

stage "6: freeze"
if [ ! -f "$CALIB/READY" ]; then
    (cd "$CALIB" && find calib.toml processor text multimodal -type f ! -name '.done' ! -name '*.part' -print0 \
        | sort -z | xargs -0 sha256sum > SHA256SUMS)
    python - "$CALIB" <<'EOF'
import json, sys, datetime
root = sys.argv[1]
text = json.load(open(f"{root}/reports/text.json"))
samples = json.load(open(f"{root}/reports/samples.json"))
lines = [f"built {datetime.datetime.now().isoformat(timespec='seconds')}",
         f"text set: {text['kept']}/{text['planned']} kept"]
lines += [f"  {b:<18} {v['kept']:>6}/{v['planned']}" for b, v in text["buckets"].items()]
lines.append(f"calibration samples: {samples['samples']}, tokens: {samples['tokens']:,}")
lines += [f"  {d['path'].split('/')[-1]:<44} {d['samples']:>6}/{d['rows']}  {d['tokens']:>12,} tok"
          for d in samples["datasets"]]
open(f"{root}/READY", "w").write("\n".join(lines) + "\n")
EOF
fi
(cd "$CALIB" && sha256sum --quiet -c SHA256SUMS)

stage "7: held-out KLD eval set (not used for calibration)"
# Same sources and mix at 5% scale, a different seed, and an explicit
# exclusion of every calibration row (a new seed alone can redraw the same
# rows). Bucket labels are kept for tools/kld_eval.py's per-domain breakdown.
# Text only: KLD scores token IDs, which cannot carry images.
if [ ! -f "$CALIB/eval/.done" ]; then
    mkdir -p "$CALIB/eval"
    python tools/build_calib_from_yaml.py --yaml data/glm_steam_320b_calib.yaml \
        --output "$CALIB/eval/glm_steam_eval.jsonl" --think-tag think --seed 1234 --sample-scale 0.05 \
        --keep-bucket --top-up --exclude "$CALIB"/text/glm_steam_320b_calib_*.jsonl \
        --report "$CALIB/reports/eval.json"
    touch "$CALIB/eval/.done"
fi
cat "$CALIB/READY"
echo
echo "Calibration set ready: $CALIB"
echo "Next: scripts/quantize_glm_steam_320b.sh (it reads CALIB=$CALIB)"
