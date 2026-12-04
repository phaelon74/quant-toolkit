#!/usr/bin/env python3
"""Write the end-of-chunk resume marker for a calibration that crashed between chunks.

Runs from before 2417020 only snapshot every --spill-every layers, so a crash
at the start of chunk N+1 would resume from chunk N's last snapshot and redo its
final layers. The --amax-checkpoint file, though, is saved after every layer,
so after a crash in the next chunk's capture it holds chunk N's complete maxima.
This turns it into the marker newer code writes itself (chunkNNN_layer<last>,
calibrator maxima only), and the resume then starts at chunk N+1.

    python tools/mark_chunk_done.py            # GLM-Steam defaults
"""

import argparse
import json
import os
import shutil
import sys

from safetensors.torch import load_file


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spill-dir", default="/media/fmodels2/working/glm_steam_spill")
    ap.add_argument("--amax-checkpoint", default="/media/fmodels2/working/amax/glm_steam_320b_calib_state.safetensors")
    ap.add_argument("--last-layer", type=int, default=44)
    args = ap.parse_args()

    spills = sorted(d for d in os.listdir(args.spill_dir) if d.startswith("chunk") and not d.endswith(".partial"))
    if not spills:
        sys.exit(f"no snapshot in {args.spill_dir}")
    latest = os.path.join(args.spill_dir, spills[-1])
    state = json.load(open(os.path.join(latest, "state.json")))
    if state["layer"] == args.last_layer:
        sys.exit(f"{latest} already marks chunk {state['chunk']} finished; nothing to do")
    if state["chunk"] != 0:
        # Layer-last maxima from an earlier chunk stay in the checkpoint, so for
        # chunk 1+ their presence does not prove this chunk finished.
        sys.exit(f"{latest} is in chunk {state['chunk'] + 1}: only a chunk-1 crash can be proven finished; "
                 "resume normally (runs since 2417020 write the marker themselves)")
    amax = load_file(args.amax_checkpoint)
    in_last = sum(1 for k in amax if f".layers.{args.last_layer}." in k)
    print(f"latest snapshot {spills[-1]} (chunk {state['chunk']}, layer {state['layer']}); "
          f"checkpoint: {len(amax)} amaxes, {in_last} in layer {args.last_layer}")
    if in_last == 0:
        sys.exit(f"the checkpoint has no layer-{args.last_layer} maxima: the chunk did not finish; resume normally")
    target = os.path.join(args.spill_dir, f"chunk{state['chunk']:03d}_layer{args.last_layer:03d}")
    os.makedirs(target)
    shutil.copy(args.amax_checkpoint, os.path.join(target, "calib_amax.safetensors"))
    with open(os.path.join(target, "state.json"), "w") as f:
        json.dump({"chunk": state["chunk"], "layer": args.last_layer, "samples": state["samples"]}, f)
    print(f"marker written: {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
