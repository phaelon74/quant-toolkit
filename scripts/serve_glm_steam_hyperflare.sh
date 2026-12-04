#!/bin/bash
# Prepare and serve the GLM-Steam-320B NVFP4/CSF checkpoint with Hyperflare.
#
#   1. preflight   tools/check_hyperflare_glm53.py, with the installed ignition's
#                  own format rules (Hyperflare's venv)
#   2. export      ignition export: loads the checkpoint on the GPUs, tunes the
#                  b12x kernels, compiles and captures the CUDA graphs, and
#                  publishes a runtime core in the Flare cache (long, one-off)
#   3. convert     packs that core into one .safetensors file ($CORE)
#   4. run         flare run $CORE (OpenAI-compatible server)
#
# Hyperflare picks its glm53 recipe from config.json's architecture; a local
# directory is served as an unregistered checkpoint of that recipe, with its
# placement scaled from nvidia/GLM-5.3-Flash-FP4-Local.
#
# One-time setup (see GLM-Steam-320B.md, "Install Hyperflare"):
#   $HF_RECIPES   clone of local-inference-lab/hyperflare-recipes, `uv sync --extra test` done
#   $FLARE        flare binary built from NVIDIA/hyperflare-inference (flare-cli)
#
# Steps whose output exists are skipped; delete $CORE to re-export.
# EXPORT_ONLY=1 stops after step 3, for serving $CORE from the Flare container
# (ghcr.io/local-inference-lab/flare holds only the flare binary, so the export
# runs here; see deploy/glm-steam-flare/docker-compose.yaml).
# Extra arguments go to `ignition export` (e.g. --no-mtp, --language-model-only).
set -euo pipefail
cd "$(dirname "$0")/.."

HF_RECIPES=${HF_RECIPES:-$HOME/src/hyperflare-recipes}
FLARE=${FLARE:-$HOME/src/hyperflare-inference/flare-cli/target/release/flare}
MODEL=${MODEL:-/media/fmodels2/TheHouseOfTheDude/GLM-Steam-320B-A18B-v2/nvfp4-csf}
GPUS=${GPUS:-2,3}                     # TP2; indices as nvidia-smi lists them
CONCURRENCY=${CONCURRENCY:-8}         # fewer requests leaves more memory for KV pages
CORE=${CORE:-/data/flare-runtime/glm-steam-320b-tp2.safetensors}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-8001}
API_KEY_FILE=${API_KEY_FILE:-}        # a file holding the serving key; never put the key itself here
SERVED_NAME=${SERVED_NAME:-GLM-Steam-320B-A18B-v2}   # /v1/models alias (the core's own is GLM-5.3-Flash)
EXPORT_ONLY=${EXPORT_ONLY:-}

IGNITION="$HF_RECIPES/.venv/bin/ignition"
PY="$HF_RECIPES/.venv/bin/python"
NEED=("$IGNITION" "$PY"); [ -z "$EXPORT_ONLY" ] && NEED+=("$FLARE")
for f in "${NEED[@]}"; do
    [ -x "$f" ] || { echo "missing $f: install Hyperflare first (GLM-Steam-320B.md)"; exit 1; }
done

echo "=== preflight ==="
[[ "$GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "GPUS must be a comma list, e.g. 0,1"; exit 1; }
"$PY" tools/check_hyperflare_glm53.py "$MODEL" --tp "$(tr -cd , <<< "$GPUS" | wc -c | awk '{print $1 + 1}')"

if [ ! -f "$CORE" ]; then
    echo "=== export (GPUs $GPUS) ==="
    nvidia-smi --query-gpu=index,name,memory.used --format=csv
    LOG=$(mktemp -t glm-steam-export.XXXXXX.log)
    "$IGNITION" export "$MODEL" --gpus "$GPUS" --max-concurrency "$CONCURRENCY" "$@" 2>&1 | tee "$LOG"
    # Export ends with "Exported cache entry: <dir>"; fall back to the last existing directory it names.
    ENTRY=$(sed -n 's/^Exported cache entry: //p' "$LOG" | tail -1)
    [ -d "$ENTRY" ] || ENTRY=$(grep -oE '/[^[:space:]"'"'"']+' "$LOG" | while read -r p; do [ -d "$p" ] && echo "$p"; done | tail -1)
    if [ -z "$ENTRY" ]; then
        echo "Could not find the cache entry in $LOG. Run: $IGNITION convert CACHE_ENTRY --form packed --output $CORE"
        exit 1
    fi
    echo "=== convert $ENTRY -> $CORE ==="
    mkdir -p "$(dirname "$CORE")"
    "$IGNITION" convert "$ENTRY" --form packed --output "$CORE"
    rm -f "$LOG"
fi

if [ -n "$EXPORT_ONLY" ]; then
    echo "Core ready: $CORE"
    exit 0
fi

echo "=== run ==="
KEY=()
[ -n "$API_KEY_FILE" ] && KEY=(--api-key-file "$API_KEY_FILE")
exec "$FLARE" run "$CORE" --gpus "$GPUS" --host "$HOST" --port "$PORT" --served-model-name "$SERVED_NAME" "${KEY[@]}"
