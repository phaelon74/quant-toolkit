#!/usr/bin/env python3
"""Smoke-test an OpenAI-compatible Flare server: prose, tool call, image, long context, speed.

Standard library only, so it runs with any python3. The key comes from an
environment variable (never the command line):

    export FLARE_API_KEY=$(sudo cat /media/fmodels2/containers/glm-steam/secrets/api-key)
    python3 tools/smoke_flare.py                         # all tests, long context at 32k and 128k
    python3 tools/smoke_flare.py --long 32000,500000     # other long-context sizes (0 skips)
    python3 tools/smoke_flare.py --only image --image photo.jpg

Each test prints PASS/FAIL with what it saw; prose and long context also print
time to first token (prefill) and decode speed. Sampling is left to the
server's defaults (the core only accepts temperature/top_p 0.95-1.0).
"""

import argparse
import base64
import json
import os
import random
import struct
import sys
import time
import urllib.error
import urllib.request
import zlib

FILLER = [
    "The harbour master logged the arrival of the grain barge at the usual hour.",
    "Rain moved in from the west and the market stalls were shuttered early.",
    "A committee met to discuss the repair of the old stone bridge.",
    "The library extended its hours for the winter examination season.",
    "Fishermen reported a strong catch of herring near the northern banks.",
    "The railway timetable changed to add a second evening service.",
    "Children from the village school planted a row of birch trees.",
    "A travelling choir performed in the square on Saturday afternoon.",
    "The bakery introduced a rye loaf flavoured with caraway and honey.",
    "Wind turbines on the ridge were serviced ahead of the storm season.",
]


def post(args, body, stream=False):
    req = urllib.request.Request(
        args.url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {args.key}"})
    try:
        return urllib.request.urlopen(req, timeout=args.timeout)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from None


def chat_stream(args, messages, max_tokens):
    """Stream one completion; return text, reasoning, finish reason, usage and timings."""
    body = {"model": args.model, "messages": messages, "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    first = last = None
    content, reasoning, finish, usage, deltas = [], [], None, None, 0
    try:
        resp = post(args, body, stream=True)
    except RuntimeError as e:            # a server without stream_options: count deltas instead
        if "stream_options" not in str(e):
            raise
        del body["stream_options"]
        resp = post(args, body, stream=True)
    with resp as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece:
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    deltas += 1
                content.append(d.get("content") or "")
                reasoning.append(d.get("reasoning_content") or "")
                finish = ch.get("finish_reason") or finish
    end = time.perf_counter()
    n = (usage or {}).get("completion_tokens") or deltas
    ttft = (first or end) - t0
    rate = (n - 1) / (last - first) if first and last and last > first and n > 1 else float("nan")
    return {"content": "".join(content), "reasoning": "".join(reasoning), "finish": finish, "usage": usage,
            "ttft": ttft, "rate": rate, "tokens": n, "total": end - t0}


def report(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def test_prose(args):
    r = chat_stream(args, [{"role": "user", "content":
                            "Write a short scene: a lighthouse keeper finds a letter in a bottle."}], 1500)
    words = r["content"].split()
    repeats = len(words) - len(set(zip(words, words[1:], words[2:]))) - 2 if len(words) > 3 else 0
    ok = len(words) > 50 and bool(r["reasoning"].strip())
    report("prose", ok, f"{len(words)} words, reasoning {len(r['reasoning'])} chars, finish={r['finish']}, "
           f"repeated trigrams {max(repeats, 0)}")
    print(f"        prefill {r['ttft']:.2f}s, decode {r['rate']:.1f} tok/s over {r['tokens']} tokens")
    print("        " + " ".join(words[:60]) + (" ..." if len(words) > 60 else ""))
    return ok


def test_tool(args):
    params = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather",
                                               "parameters": params}}]
    body = {"model": args.model, "max_tokens": 1500, "tools": tools,
            "messages": [{"role": "user", "content": "What is the weather in Oslo right now?"}]}
    with post(args, body) as r:
        msg = json.load(r)["choices"][0]
    calls = msg["message"].get("tool_calls") or []
    try:
        a = json.loads(calls[0]["function"]["arguments"]) if calls else {}
    except json.JSONDecodeError:
        a = None
    ok = (msg.get("finish_reason") == "tool_calls" and len(calls) == 1
          and calls[0]["function"]["name"] == "get_weather" and isinstance(a, dict)
          and "oslo" in str(a.get("city", "")).lower() and not (msg["message"].get("content") or "").strip())
    return report("tool call", ok, f"finish={msg.get('finish_reason')}, calls={[c['function'] for c in calls]}")


def png(width, height, pixel):
    """Encode an RGB image as PNG with the standard library."""
    rows = b"".join(b"\x00" + b"".join(bytes(pixel(x, y)) for x in range(width)) for y in range(height))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))


def test_image(args):
    if args.image:
        data = open(args.image, "rb").read()
        mime = "image/png" if args.image.lower().endswith(".png") else "image/jpeg"
        question, expect = "Describe this image in two sentences.", []
    else:
        # A red disc on the left, a blue square on the right, white background.
        def pixel(x, y):
            if (x - 80) ** 2 + (y - 128) ** 2 < 55 ** 2:
                return (220, 30, 30)
            if 150 <= x < 230 and 88 <= y < 168:
                return (30, 60, 220)
            return (255, 255, 255)
        data, mime = png(256, 256, pixel), "image/png"
        question = "What two shapes are in this image, and what colour is each? Answer in one sentence."
        expect = ["red", "blue", "circle|disc|disk", "square"]
    url = f"data:{mime};base64,{base64.b64encode(data).decode()}"
    msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                         {"type": "text", "text": question}]}]
    r = chat_stream(args, msgs, 2000)
    text = r["content"].lower()
    missing = [e for e in expect if not any(alt in text for alt in e.split("|"))]
    ok = bool(text.strip()) and not missing
    return report("image", ok, f"{r['content'].strip()[:300]!r}" + (f" (missing: {missing})" if missing else ""))


def test_long(args, target_tokens):
    rng = random.Random(target_tokens)
    code = f"{rng.choice(['amber', 'cobalt', 'violet', 'saffron'])}-{rng.randint(1000, 9999)}"
    needle = f"Note for the archive: the vault passphrase is {code}."
    sentences, est = [], 0
    while est < target_tokens:              # ~1.3 tokens per word for this English filler
        s = rng.choice(FILLER)
        sentences.append(s)
        est += int(len(s.split()) * 1.3) + 1
    sentences.insert(int(len(sentences) * 0.35), needle)
    prompt = (" ".join(sentences) + "\n\nWhat is the vault passphrase mentioned in the text above? "
              "Reply with the passphrase only.")
    r = chat_stream(args, [{"role": "user", "content": prompt}], 4000)
    got = r["content"].strip()
    p = (r["usage"] or {}).get("prompt_tokens", "?")
    ok = code in got
    report(f"long context ~{target_tokens // 1000}k", ok,
           f"prompt_tokens={p}, answer={got[:80]!r}, expected {code}")
    rate = p / r["ttft"] if isinstance(p, int) and r["ttft"] > 0 else float("nan")
    print(f"        prefill {r['ttft']:.1f}s ({rate:.0f} tok/s), decode {r['rate']:.1f} tok/s")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8003")
    ap.add_argument("--model", default="GLM-Steam-320B-A18B-v2")
    ap.add_argument("--key-env", default="FLARE_API_KEY", help="Environment variable holding the API key.")
    ap.add_argument("--image", help="Use this image instead of the generated shapes test.")
    ap.add_argument("--long", default="32000,128000", help="Comma list of long-context prompt sizes in tokens.")
    ap.add_argument("--only", choices=["prose", "tool", "image", "long"])
    ap.add_argument("--timeout", type=float, default=3600)
    args = ap.parse_args()
    args.key = os.environ.get(args.key_env, "")
    if not args.key:
        sys.exit(f"set {args.key_env} to the server's API key first")

    results = []
    for name, fn in (("prose", test_prose), ("tool", test_tool), ("image", test_image)):
        if args.only in (None, name):
            try:
                results.append(fn(args))
            except Exception as e:  # report and keep going
                results.append(report(name, False, f"{type(e).__name__}: {e}"))
    if args.only in (None, "long"):
        for n in (int(x) for x in args.long.split(",") if x.strip()):
            if n > 0:
                try:
                    results.append(test_long(args, n))
                except Exception as e:
                    results.append(report(f"long context ~{n // 1000}k", False, f"{type(e).__name__}: {e}"))
    print(f"\n{sum(results)}/{len(results)} passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
