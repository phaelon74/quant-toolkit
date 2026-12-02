#!/usr/bin/env python3
"""Lossless `csf_32x2_v1` compression of NVFP4 block-scale matrices.

This is the expert-scale encoding Hyperflare (Flare/Helios) loads for
GLM-5.3-Flash: `nvidia/GLM-5.3-Flash-FP4-Local` declares its routed experts
`{"quant_algo": "NVFP4", "group_size": 16, "weight_scale_encoding": "csf_32x2_v1"}`
and replaces every `<proj>.weight_scale` with five components:

    .csf32_bases       U8   [R]         one palette base per row
    .csf32_codes       U8   [R*C/2]     4-bit offsets, block order
    .csf32_page_bases  U32  [P]         byte origins in the exception arena
    .csf32_offsets     U16  [B+P]       page-relative exception prefixes
    .csf32_exceptions  U16  [n]         (2*local_row + local_col) | byte << 8

Specification: local-inference-lab/flashinfer docs/csf-scale-blocks.md.

`_geometry`, `encode_scales` and `decode_scales` are copied from
local-inference-lab/flashinfer scripts/encode_csf.py at
f3c1130a80b52a2309a547050a4320607318bb6a (Apache-2.0, Copyright 2026 by
FlashInfer team), unchanged apart from formatting, so the bytes this
toolkit writes are the bytes that script writes for the same scales.
`validate_components` and `component_shapes` are this toolkit's own checks
of the same specification.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

ENCODING = "csf_32x2_v1"
COMPONENTS = ("bases", "codes", "page_bases", "offsets", "exceptions")
COMPONENT_DTYPES = {"bases": "U8", "codes": "U8", "page_bases": "U32", "offsets": "U16", "exceptions": "U16"}
_BITS = {"mxfp4": 1, "nvfp4": 4}


@lru_cache(maxsize=16)
def _geometry(rows, columns):
    if rows <= 0 or rows % 32 or columns <= 0:
        raise ValueError("CSF requires positive 32-row extents and positive columns")
    grid = np.arange(rows // 32 * ((columns + 1) // 2)).reshape(rows // 32, -1)
    groups = [
        grid[r : r + 4, c : c + 2].T.ravel()
        for r in range(0, grid.shape[0], 4)
        for c in range(0, grid.shape[1], 2)
    ]
    blocks = np.concatenate(groups)
    first = (blocks // grid.shape[1]) * 32 * columns + blocks % grid.shape[1] * 2
    width = np.minimum(2, columns - first % columns)
    local = np.arange(64)
    positions = first[:, None] + local // 2 * columns + local % 2
    order = positions[local % 2 < width[:, None]]
    starts = np.concatenate(([0], np.cumsum(32 * width)))
    group_offsets = np.concatenate(([0], np.cumsum([len(g) for g in groups])))
    pages = np.concatenate((group_offsets[:-1:32], group_offsets[-1:]))
    return order, starts, pages, first


def encode_scales(source, quantization):
    """Compress a logical uint8 scale matrix, choosing the best row palette."""
    if source.dtype != np.uint8 or source.ndim != 2:
        raise ValueError("Scales must be a two-dimensional uint8 array")
    bits = _BITS[quantization]
    rows, columns = source.shape
    order, starts, pages, _ = _geometry(rows, columns)
    indexed = (np.arange(rows, dtype=np.int64)[:, None] << 8) + source
    histogram = np.bincount(indexed.ravel(), minlength=rows * 256).reshape(rows, 256)
    width = 1 << bits
    cumulative = np.pad(np.cumsum(histogram, axis=1), ((0, 0), (1, 0)))
    bases = np.argmax(cumulative[:, width:] - cumulative[:, :-width], axis=1)
    delta = source.astype(np.int16) - bases[:, None]
    outside = (delta < 0) | (delta >= width)
    delta[outside] = 0
    fields = delta.ravel()[order].astype(np.uint8)
    codes = np.packbits(fields, bitorder="little") if bits == 1 else fields[::2] | (fields[1::2] << 4)
    exceptional = outside.ravel()[order]
    positions = order[exceptional]
    records = (positions // columns % 32 * 2 + positions % columns % 2).astype(np.uint16) | (
        source.ravel()[positions].astype(np.uint16) << 8
    )
    counts = np.add.reduceat(exceptional, starts[:-1], dtype=np.int64)
    prefix = np.concatenate(([0], np.cumsum(counts)))
    if records.nbytes >= 1 << 32:
        raise ValueError("CSF exception arena must be smaller than 4 GiB")
    result = dict(
        bases=bases.astype(np.uint8),
        codes=codes,
        page_bases=(2 * prefix[pages[:-1]]).astype("<u4"),
        offsets=np.concatenate(
            [prefix[a : b + 1] - prefix[a] for a, b in zip(pages[:-1], pages[1:], strict=True)]
        ).astype("<u2"),
        exceptions=records.astype("<u2"),
    )
    np.testing.assert_array_equal(decode_scales(result, source.shape, quantization), source)
    return result


def decode_scales(parts, shape, quantization):
    """Reconstruct logical scale bytes from the five checkpoint components."""
    rows, columns = shape
    order, _, pages, first = _geometry(rows, columns)
    codes = parts["codes"]
    if quantization == "mxfp4":
        fields = np.unpackbits(codes, bitorder="little")
    else:
        fields = np.stack((codes & 15, codes >> 4), axis=1).ravel()
    output = np.empty(rows * columns, dtype=np.uint8)
    output[order] = parts["bases"][order // columns] + fields
    for page, (a, b) in enumerate(zip(pages[:-1], pages[1:], strict=True)):
        offsets = parts["offsets"][a + page : b + page + 1].astype(np.int64)
        begin = int(parts["page_bases"][page]) // 2
        records = parts["exceptions"][begin : begin + offsets[-1]]
        blocks = np.repeat(first[a:b], np.diff(offsets))
        local = (records & 255).astype(np.int64)
        output[blocks + local // 2 * columns + local % 2] = records >> 8
    return output.reshape(shape)


# ---------------------------------------------------------------------------
# This toolkit's checks.
# ---------------------------------------------------------------------------

def component_shapes(rows: int, columns: int, quantization: str = "nvfp4") -> dict[str, list[int] | None]:
    """Shapes of every component; the exception count depends on the data (None)."""
    _, starts, pages, _ = _geometry(rows, columns)
    blocks, npages = len(starts) - 1, len(pages) - 1
    return {
        "bases": [rows],
        "codes": [rows * columns * _BITS[quantization] // 8],
        "page_bases": [npages],
        "offsets": [blocks + npages],
        "exceptions": None,
    }


def validate_components(parts, rows: int, columns: int, quantization: str = "nvfp4") -> np.ndarray:
    """Check every rule of the specification a loader relies on, then decode.

    Raises ValueError on the first violation; returns the decoded scale bytes.
    """
    want = component_shapes(rows, columns, quantization)
    np_dtype = {"U8": np.uint8, "U16": np.uint16, "U32": np.uint32}
    for name in COMPONENTS:
        arr = parts[name]
        if arr.dtype != np_dtype[COMPONENT_DTYPES[name]] or arr.ndim != 1:
            raise ValueError(f"{name}: expected 1-D {COMPONENT_DTYPES[name]}, got {arr.dtype} {arr.shape}")
        if want[name] is not None and list(arr.shape) != want[name]:
            raise ValueError(f"{name}: shape {list(arr.shape)} != {want[name]}")
    limit = 240 if quantization == "nvfp4" else 254
    if int(parts["bases"].max(initial=0)) > limit:
        raise ValueError(f"bases exceed {limit}")
    _, starts, pages, _ = _geometry(rows, columns)
    widths = np.diff(starts) // 32  # 1 or 2 columns per block
    counts, total = [], 0
    for page, (a, b) in enumerate(zip(pages[:-1], pages[1:], strict=True)):
        offsets = parts["offsets"][a + page : b + page + 1].astype(np.int64)
        if offsets[0] != 0 or np.any(np.diff(offsets) < 0):
            raise ValueError(f"page {page}: offsets must start at 0 and never decrease")
        if int(parts["page_bases"][page]) != 2 * total:
            raise ValueError(f"page {page}: page_bases {int(parts['page_bases'][page])} != {2 * total}")
        counts.append(np.diff(offsets))
        total += int(offsets[-1])
    if total != len(parts["exceptions"]):
        raise ValueError(f"{len(parts['exceptions'])} exception records, offsets account for {total}")
    # Records follow block order; within a block positions are sorted and unique.
    block_of = np.repeat(np.arange(len(widths)), np.concatenate(counts))
    local = parts["exceptions"].astype(np.int64) & 255
    if np.any(local // 2 >= 32) or np.any(local % 2 >= widths[block_of]):
        raise ValueError("exception position outside its block")
    if np.any(np.diff(block_of * 256 + local) <= 0):
        raise ValueError("exception positions not sorted/unique within their blocks")
    return decode_scales(parts, (rows, columns), quantization)
