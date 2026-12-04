#!/usr/bin/env python3
"""Per-layer report of the routed-expert input scales in one exported checkpoint.

The preflight proves every input_scale is finite and positive; this shows
whether they are *plausible*: per MoE layer, the min / median / max over the
experts for the gate/up input (w13) and the down input (w2), and how far the
extremes sit from the median. Flags:
  NONFINITE / NONPOS   would already fail the preflight
  GATE!=UP             gate and up must share one scale (Hyperflare's a1)
  HIGH                 an expert's scale > --high x its layer median (one
                       outlier token dominated it; that expert's small inputs
                       lose resolution at A4 prefill)
  ALL-FLOORED          many experts sit exactly on the floor (calibration barely
                       reached that layer)

    python tools/report_input_scales.py /media/fmodels2/TheHouseOfTheDude/GLM-Steam-320B-A18B-v2/nvfp4-csf
"""

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from safetensors import safe_open

KEY = re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.input_scale$")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--high", type=float, default=8.0, help="Flag experts above this multiple of the layer median.")
    args = ap.parse_args()

    wm = json.load(open(args.checkpoint / "model.safetensors.index.json"))["weight_map"]
    by_shard = defaultdict(list)
    for k, shard in wm.items():
        if KEY.search(k):
            by_shard[shard].append(k)
    vals: dict[tuple[int, int, str], float] = {}
    for shard, keys in sorted(by_shard.items()):
        with safe_open(str(args.checkpoint / shard), framework="pt") as f:
            for k in keys:
                L, e, proj = KEY.search(k).groups()
                vals[(int(L), int(e), proj)] = f.get_tensor(k).float().item()
    if not vals:
        sys.exit("no routed-expert input_scale tensors found")

    problems = 0
    layers = sorted({L for L, _, _ in vals})
    print(f"{len(vals)} input scales, layers {layers[0]}-{layers[-1]}\n")
    print(f"{'layer':>5} {'kind':>4} {'min':>10} {'median':>10} {'max':>10} {'max/med':>8} {'min/med':>8} "
          f"{'#floor':>6} {'#high':>5}  flags")
    for L in layers:
        experts = sorted({e for l, e, _ in vals if l == L})
        mismatched = [e for e in experts if vals.get((L, e, "gate")) != vals.get((L, e, "up"))]
        for kind, proj in (("w13", "gate"), ("w2", "down")):
            xs = [vals[(L, e, proj)] for e in experts if (L, e, proj) in vals]
            flags = []
            if any(not math.isfinite(x) for x in xs):
                flags.append("NONFINITE")
            if any(x <= 0 for x in xs):
                flags.append("NONPOS")
            fin = [x for x in xs if math.isfinite(x) and x > 0]
            med = statistics.median(fin) if fin else float("nan")
            lo, hi = (min(fin), max(fin)) if fin else (float("nan"),) * 2
            n_floor = sum(1 for x in fin if x == lo) if lo < med else 0
            n_high = sum(1 for x in fin if x > args.high * med)
            if kind == "w13" and mismatched:
                flags.append(f"GATE!=UP x{len(mismatched)}")
            if n_high:
                flags.append("HIGH")
            if n_floor > len(fin) // 4:
                flags.append("ALL-FLOORED")
            problems += bool(flags)
            print(f"{L:>5} {kind:>4} {lo:10.4g} {med:10.4g} {hi:10.4g} {hi / med:8.2f} {lo / med:8.3f} "
                  f"{n_floor if n_floor > 1 else 0:>6} {n_high:>5}  {' '.join(flags)}")
    print(f"\n{problems} layer/kind row(s) flagged" if problems else "\nno flags")
    return 0


if __name__ == "__main__":
    sys.exit(main())
