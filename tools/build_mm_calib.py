#!/usr/bin/env python3
"""Build a multimodal calibration JSONL from COCO val2017 (+ optional Hub VQA).

Downloads COCO images and pairs them with varied prompts for calibration
activation diversity.

--with-captions adds an assistant turn holding one of the image's human COCO
captions, so calibration also covers answer tokens that follow image tokens,
not just the prompt.

--hf-source adds rows from a Hugging Face image-QA dataset, for content COCO
lacks (charts, documents). Format:
    DATASET:SPLIT:IMAGE_COL:QUESTION_COL:ANSWER_COL:COUNT
e.g. HuggingFaceM4/ChartQA:train:image:query:label:250
ANSWER_COL may be empty. List-valued answers use their first element.

Usage:
    python tools/build_mm_calib.py \
        --output data/multimodal/vqa_calib.jsonl \
        --image-dir data/multimodal/images \
        --count 200

    # GLM-Steam vision bucket (~980 samples):
    python tools/build_mm_calib.py \
        --output data/multimodal/glm_steam_vision_calib.jsonl \
        --image-dir data/multimodal/images --count 730 --with-captions \
        --hf-source HuggingFaceM4/ChartQA:train:image:query:label:250
"""

import argparse
import json
import os
import random
import sys
import time
import zipfile
from io import BytesIO

import requests
from PIL import Image

COCO_ANNOTATIONS_URL = (
    "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
)
COCO_IMAGE_URL = "http://images.cocodataset.org/val2017/{file_name}"

PROMPTS = [
    "Describe this image in detail.",
    "What objects can you see in this image?",
    "What is happening in this scene?",
    "Count the number of people visible in this image.",
    "What colors are dominant in this image?",
    "Describe the spatial layout of objects in this image.",
    "What is the setting or environment shown?",
    "Are there any text or signs visible? If so, what do they say?",
    "What emotions or mood does this image convey?",
    "Describe the lighting and time of day.",
    "What would happen next in this scene?",
    "Compare the foreground and background of this image.",
    "What is unusual or interesting about this image?",
    "Describe this image as if explaining it to someone who cannot see it.",
    "What category of scene is this (indoor, outdoor, urban, rural, etc.)?",
    "Write a short story inspired by this image.",
    "Write the opening paragraph of a novel set in this scene.",
    "Describe this scene from the point of view of one of the people or animals in it.",
    "List every object you can see with its approximate position, as JSON.",
    "What safety hazards, if any, are visible here?",
    "Write alt text for this image in one sentence.",
]

# Prompts whose natural answer is a caption-like description.
_CAPTION_PROMPTS = {0, 2, 13, 20}


def download_annotations(cache_dir):
    ann_path = os.path.join(cache_dir, "instances_val2017.json")
    if os.path.exists(ann_path):
        print(f"Using cached annotations: {ann_path}")
        with open(ann_path) as f:
            return json.load(f)

    print("Downloading COCO val2017 annotations...")
    resp = requests.get(COCO_ANNOTATIONS_URL, stream=True)
    resp.raise_for_status()

    buf = BytesIO()
    total = int(resp.headers.get("content-length", 0))
    downloaded = 0
    for chunk in resp.iter_content(chunk_size=8192):
        buf.write(chunk)
        downloaded += len(chunk)
        if total:
            print(f"\r  {downloaded / 1e6:.1f}/{total / 1e6:.1f} MB", end="", flush=True)
    print()

    buf.seek(0)
    with zipfile.ZipFile(buf) as zf:
        with zf.open("annotations/instances_val2017.json") as f:
            data = json.load(f)

    os.makedirs(cache_dir, exist_ok=True)
    with open(ann_path, "w") as f:
        json.dump(data, f)
    print(f"Cached annotations to {ann_path}")
    return data


def load_captions(cache_dir):
    """image_id -> [captions] from COCO captions_val2017.json (same zip)."""
    cap_path = os.path.join(cache_dir, "captions_val2017.json")
    if not os.path.exists(cap_path):
        print("Downloading COCO val2017 captions...")
        resp = requests.get(COCO_ANNOTATIONS_URL, timeout=600)
        resp.raise_for_status()
        with zipfile.ZipFile(BytesIO(resp.content)) as zf:
            with zf.open("annotations/captions_val2017.json") as f:
                data = json.load(f)
        with open(cap_path, "w") as f:
            json.dump(data, f)
    else:
        with open(cap_path) as f:
            data = json.load(f)
    caps = {}
    for a in data["annotations"]:
        caps.setdefault(a["image_id"], []).append(a["caption"].strip())
    return caps


def hf_source_records(spec, image_dir, seed):
    """Rows from a Hub image-QA dataset, saved as local JPEGs."""
    from datasets import load_dataset

    parts = spec.split(":")
    if len(parts) != 6:
        raise SystemExit(f"--hf-source needs DATASET:SPLIT:IMAGE_COL:QUESTION_COL:ANSWER_COL:COUNT, got {spec!r}")
    name, split, image_col, q_col, a_col, count = parts
    count = int(count)
    ds = _retry(lambda: load_dataset(name, split=split), f"load {name}").shuffle(seed=seed)
    sub = os.path.join(image_dir, name.replace("/", "__"))
    os.makedirs(sub, exist_ok=True)
    records = []
    for i, row in enumerate(ds):
        if len(records) >= count:
            break
        img = row.get(image_col)
        question = row.get(q_col)
        if img is None or not question:
            continue
        path = os.path.join(sub, f"{split}_{i:06d}.jpg")
        if not os.path.exists(path):
            img.convert("RGB").save(path, quality=92)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": os.path.abspath(path)},
            {"type": "text", "text": str(question)},
        ]}]
        answer = row.get(a_col) if a_col else None
        if isinstance(answer, list):
            answer = answer[0] if answer else None
        if answer not in (None, ""):
            messages.append({"role": "assistant", "content": str(answer)})
        records.append({"messages": messages})
    print(f"  {name}/{split}: {len(records)}/{count} samples")
    return records


def _retry(fn, what, attempts=3):
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:
            if attempt == attempts:
                raise
            print(f"  {what}: {e}; retry {attempt + 1}/{attempts} in {10 * attempt}s")
            time.sleep(10 * attempt)


def download_image(file_name, output_dir):
    out_path = os.path.join(output_dir, file_name)
    if os.path.exists(out_path):
        return out_path

    def fetch():
        resp = requests.get(COCO_IMAGE_URL.format(file_name=file_name), timeout=30)
        resp.raise_for_status()
        return resp.content

    data = _retry(fetch, file_name)
    # Write then rename, so an interrupted download never leaves a truncated
    # JPEG that a rerun would take as already present.
    with open(out_path + ".part", "wb") as f:
        f.write(data)
    Image.open(out_path + ".part").verify()
    os.replace(out_path + ".part", out_path)
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Build multimodal calibration JSONL from COCO val2017",
    )
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--image-dir", required=True,
                        help="Directory to store downloaded images")
    parser.add_argument("--count", type=int, default=200,
                        help="Number of images to include")
    parser.add_argument("--cache-dir", default=None,
                        help="Cache dir for annotations (default: image-dir)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--with-captions", action="store_true",
                        help="Add a COCO caption as the assistant answer for descriptive prompts.")
    parser.add_argument("--hf-source", action="append", default=[],
                        help="DATASET:SPLIT:IMAGE_COL:QUESTION_COL:ANSWER_COL:COUNT. Repeatable.")
    parser.add_argument("--require-fill", type=float, default=None,
                        help="Exit with status 2 if fewer than this fraction of the requested "
                             "samples (COCO --count plus every --hf-source COUNT) were written.")
    args = parser.parse_args()

    cache_dir = args.cache_dir or args.image_dir
    os.makedirs(args.image_dir, exist_ok=True)

    ann = download_annotations(cache_dir)
    images = ann["images"]
    captions = load_captions(cache_dir) if args.with_captions else {}

    rng = random.Random(args.seed)
    # Draw a shuffled order of the whole pool and walk it until --count images
    # are in: an image that fails to download is replaced by the next one
    # instead of shrinking the set.
    order = rng.sample(images, len(images))
    target = min(args.count, len(images))

    print(f"Downloading {target} images to {args.image_dir}...")
    records = []
    failed = 0
    for img in order:
        if len(records) >= target:
            break
        try:
            img_path = download_image(img["file_name"], args.image_dir)
            prompt_idx = len(records) % len(PROMPTS)
            prompt = PROMPTS[prompt_idx]
            record = {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image", "image": os.path.abspath(img_path)},
                        {"type": "text", "text": prompt},
                    ],
                }],
            }
            img_caps = captions.get(img["id"])
            if img_caps and prompt_idx in _CAPTION_PROMPTS:
                record["messages"].append({"role": "assistant", "content": rng.choice(img_caps)})
            records.append(record)
            if len(records) % 50 == 0:
                print(f"  {len(records)}/{target} images")
        except Exception as e:
            failed += 1
            print(f"  Replacing {img['file_name']}: {e}")
    print(f"  COCO: {len(records)}/{target} ({failed} replaced)")

    for spec in args.hf_source:
        records.extend(hf_source_records(spec, args.image_dir, args.seed))
    rng.shuffle(records)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    print(f"Wrote {len(records)} samples to {args.output}")

    wanted = args.count + sum(int(spec.split(":")[-1]) for spec in args.hf_source)
    if args.require_fill is not None and len(records) < args.require_fill * wanted:
        print(f"FAIL: {len(records)}/{wanted} samples, below {args.require_fill:.0%}")
        sys.exit(2)


if __name__ == "__main__":
    main()
