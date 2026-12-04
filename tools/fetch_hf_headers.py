#!/usr/bin/env python3
"""Fetch a Hugging Face checkpoint's safetensors headers without its weights.

Each shard's header is read with two HTTP range requests (8-byte length, then
the JSON), so a 177 GB checkpoint costs a few tens of MB. Writes one line per
shard, the format tools/build_glm5_next_mixed_checkpoint.py --diff-against
and tools/check_hyperflare_glm53.py --headers read:

    {"file": "model-00001-of-00040.safetensors", "tensors": {name: [dtype, shape], ...}}

Small files named with --files (config.json, chat_template.jinja, ...) are
downloaded next to the output.

    python tools/fetch_hf_headers.py nvidia/GLM-5.3-Flash-FP4-Local \\
        --revision 76348ddb2be2e35e39ecfc00e75dc07703f4f3d5 \\
        --out glm53-ref/nvidia/headers.jsonl \\
        --files config.json chat_template.jinja model.safetensors.index.json

--stub-dir DIR also writes header-only shard files (header, no tensor data)
plus the index, so a builder --dry-run can plan against a checkpoint that is
not downloaded.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _url(repo: str, revision: str, path: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{path}"


def _get(url: str, rng: tuple[int, int] | None = None) -> bytes:
    headers = {"User-Agent": "quant-toolkit"}
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from huggingface_hub import get_token  # the token `hf auth login` stored
            token = get_token()
        except ImportError:
            pass
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if rng:
        headers["Range"] = f"bytes={rng[0]}-{rng[1]}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
        return r.read()


def fetch_header(repo: str, revision: str, path: str) -> bytes:
    """The raw 8-byte length + JSON header of one shard."""
    url = _url(repo, revision, path)
    n = struct.unpack("<Q", _get(url, (0, 7)))[0]
    return struct.pack("<Q", n) + _get(url, (8, 7 + n))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--out", type=Path, required=True, help="headers .jsonl")
    ap.add_argument("--files", nargs="*", default=[], help="small files to download next to --out")
    ap.add_argument("--stub-dir", type=Path, default=None)
    ap.add_argument("-j", "--jobs", type=int, default=8)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for name in args.files:
        (args.out.parent / name).write_bytes(_get(_url(args.repo, args.revision, name)))
        print(f"fetched {name}")
    index = json.loads(_get(_url(args.repo, args.revision, "model.safetensors.index.json")))
    shards = sorted(set(index["weight_map"].values()))
    with ThreadPoolExecutor(args.jobs) as pool:
        raw = dict(zip(shards, pool.map(lambda s: fetch_header(args.repo, args.revision, s), shards)))
    count = 0
    with open(args.out, "w") as f:
        for shard in shards:
            hdr = json.loads(raw[shard][8:])
            tensors = {k: [v["dtype"], v["shape"]] for k, v in hdr.items() if k != "__metadata__"}
            count += len(tensors)
            f.write(json.dumps({"file": shard, "tensors": tensors}) + "\n")
    if count != len(index["weight_map"]):
        print(f"WARNING: headers list {count} tensors, the index {len(index['weight_map'])}")
    if args.stub_dir:
        for shard in shards:
            p = args.stub_dir / shard
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw[shard])
        (args.stub_dir / "model.safetensors.index.json").write_text(json.dumps(index))
    print(f"{len(shards)} shards, {count} tensors -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
