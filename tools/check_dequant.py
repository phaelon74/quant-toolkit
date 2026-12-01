#!/usr/bin/env python3
"""Check an FP8 -> BF16 dequantized checkpoint against its FP8 source.

Header-only: reads safetensors metadata, never tensor data, so it runs in
seconds on a 640 GB checkpoint.

Checks:
  * the output key set equals the source key set minus every *_scale_inv
  * no F8 tensor survives in the output
  * every FP8 weight became BF16 with the same shape
  * every non-FP8 tensor kept its exact dtype and shape (fp32 router weights,
    e_score_correction_bias, hc_* params, conv1d, A_log, dt_bias, ...)
  * required key prefixes are present (e.g. the MTP layer and the vision tower)

Usage:
    python tools/check_dequant.py --source /path/fp8 --output /path/bf16 \\
        --require 'model.language_model.layers.45.' --require 'model.visual.'
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from collections import Counter
from pathlib import Path


def read_headers(model_dir: Path) -> dict[str, tuple[str, list[int]]]:
    """Return {tensor_name: (dtype, shape)} for every safetensors file in a dir."""
    out: dict[str, tuple[str, list[int]]] = {}
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"No .safetensors files in {model_dir}")
    for path in files:
        with open(path, "rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(length))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if name in out:
                raise SystemExit(f"Duplicate tensor {name} in {path.name}")
            out[name] = (meta["dtype"], meta["shape"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True, help="FP8 source checkpoint dir.")
    ap.add_argument("--output", type=Path, required=True, help="Dequantized BF16 checkpoint dir.")
    ap.add_argument("--require", action="append", default=[],
                    help="Key prefix that must exist in the output. Repeatable.")
    args = ap.parse_args()

    src = read_headers(args.source)
    out = read_headers(args.output)
    problems: list[str] = []

    expected_keys = {k for k in src if not k.endswith("_scale_inv")}
    missing = sorted(expected_keys - set(out))
    extra = sorted(set(out) - expected_keys)
    if missing:
        problems.append(f"{len(missing)} source tensors missing from output, e.g. {missing[:5]}")
    if extra:
        problems.append(f"{len(extra)} unexpected tensors in output, e.g. {extra[:5]}")

    f8_left = sorted(k for k, (dt, _) in out.items() if dt.startswith("F8"))
    if f8_left:
        problems.append(f"{len(f8_left)} F8 tensors survive in output, e.g. {f8_left[:5]}")

    dequantized = 0
    for key in sorted(expected_keys & set(out)):
        src_dt, src_shape = src[key]
        out_dt, out_shape = out[key]
        if src_shape != out_shape:
            problems.append(f"shape changed for {key}: {src_shape} -> {out_shape}")
            continue
        if src_dt.startswith("F8"):
            dequantized += 1
            if out_dt != "BF16":
                problems.append(f"{key}: FP8 dequantized to {out_dt}, expected BF16")
        elif src_dt != out_dt:
            problems.append(f"dtype changed for non-FP8 tensor {key}: {src_dt} -> {out_dt}")

    for prefix in args.require:
        if not any(k.startswith(prefix) for k in out):
            problems.append(f"no output tensor starts with required prefix {prefix!r}")

    print(f"source tensors: {len(src)}  output tensors: {len(out)}  FP8 weights dequantized: {dequantized}")
    print("output dtypes: " + ", ".join(f"{dt}={n}" for dt, n in sorted(Counter(dt for dt, _ in out.values()).items())))
    if problems:
        print(f"\nFAILED with {len(problems)} problem(s):")
        for p in problems[:50]:
            print(f"  - {p}")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
