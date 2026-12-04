#!/usr/bin/env python3
"""Build a calibration JSONL from a declarative YAML spec.

Reads the `calibration_set` schema used by the files in data/examples/ and emits
the {"messages": [...]} JSONL that quantize.py consumes.

Usage:
    python tools/build_calib_from_yaml.py \
        --yaml data/behemoth_r1_123b_calib.yaml \
        --output data/text/behemoth_r1_123b_calib.jsonl \
        --think-tag think

Supported per-dataset keys: dataset, subset, split, columns, formatter,
num_samples, streaming. Supported formatters: prompt_answer, sharegpt,
chat_completion, raw_text, tool_calling.

tool_calling keeps structured tool use so the target chat template renders
its own tool tokens (for GLM: <tools>, <tool_call>, <arg_key>/<arg_value>,
<|observation|>, <tool_response>). Rows are written as
{"messages": [...], "tools": [...]}, with assistant turns carrying
"tool_calls": [{"type": "function", "function": {"name", "arguments": {dict}}}]
and tool results as {"role": "tool", "content": "..."}. It understands three
source layouts: OpenAI-style messages + tools columns, Hermes ShareGPT with
<tools>/<tool_call>/<tool_response> XML, and APIGen-style ShareGPT with
function_call/observation turns plus a tools column.
"""

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import random
import re
import sys
import time

import yaml
from datasets import load_dataset

ap = argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--yaml", required=True, help="Calibration spec YAML.")
ap.add_argument("--output", required=True, help="Output JSONL path.")
ap.add_argument("--think-tag", default=None,
                help="Normalize reasoning-trace markers to this tag (e.g. 'think'). "
                     "Off by default.")
ap.add_argument("--chars-per-token", type=int, default=8,
                help="Character budget per token of max_seq_length. Samples over "
                     "budget are truncated, not dropped. 8 is deliberately "
                     "generous so a truncated sample still fills max_len.")
ap.add_argument("--min-chars", type=int, default=48,
                help="Drop samples whose total content is under this.")
ap.add_argument("--seed", type=int, default=None,
                help="Override the seed in the YAML.")
ap.add_argument("--keep-bucket", action="store_true",
                help="Write each sample's bucket label alongside its messages. "
                     "For eval sets scored by tools/kld_eval.py, which reports "
                     "divergence per bucket. Off by default: calibration JSONLs "
                     "are consumed by quantize.py and should stay minimal.")
ap.add_argument("--exclude", nargs="*", default=[],
                help="JSONL files whose samples must not reappear in the output. "
                     "Use when building a held-out eval set: a different --seed "
                     "reshuffles but can still draw the same rows, so only an "
                     "explicit exclusion makes the split actually disjoint.")
ap.add_argument("--sample-scale", type=float, default=1.0,
                help="Multiply every source's num_samples (at least 1 each), e.g. 0.05 "
                     "for a small held-out eval set drawn from the same sources.")
ap.add_argument("--retries", type=int, default=3,
                help="Attempts per source. A load or mid-stream failure (network, "
                     "rate limit) restarts that source after a backoff instead of "
                     "silently skipping it.")
ap.add_argument("--top-up", action="store_true",
                help="When a bucket ends short (a source failed, ran dry or lost "
                     "samples to filtering), draw the deficit from the same "
                     "bucket's sources that met their quota, so the bucket mix "
                     "holds. Top-up rows extend each donor's own deterministic "
                     "draw, so reruns reproduce the same set.")
ap.add_argument("--require-fill", type=float, default=None,
                help="Exit with status 2 if any bucket keeps fewer than this "
                     "fraction of its planned samples (e.g. 0.97). The files and "
                     "report are still written so the shortfall can be inspected.")
ap.add_argument("--report", default=None,
                help="Write a JSON report: per source (raw/kept/planned) and per "
                     "bucket, plus the output files and their line counts.")
args = ap.parse_args()


# ---------------------------------------------------------------------------
# Cleaning / normalization.
# ---------------------------------------------------------------------------

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Reasoning-trace markers used by the upstream CoT datasets. Rewritten to the
# tag the target model actually emits so calibration sees in-distribution text.
_THOUGHT_OPEN_RE = re.compile(
    r"<\|?\s*(?:begin_of_thought|begin_thought|thinking|thought|reasoning)\s*\|?>",
    re.IGNORECASE,
)
_THOUGHT_CLOSE_RE = re.compile(
    r"</\|?\s*(?:end_of_thought|end_thought|thinking|thought|reasoning)\s*\|?>"
    r"|<\|\s*end_of_thought\s*\|>",
    re.IGNORECASE,
)
_SOLUTION_RE = re.compile(
    r"</?\|?\s*(?:begin_of_solution|end_of_solution|solution)\s*\|?>",
    re.IGNORECASE,
)

# Behemoth's Mistral v7 template raises on anything outside these roles.
_ROLE_MAP = {
    "system": "system",
    "user": "user", "human": "user", "prompter": "user",
    "assistant": "assistant", "gpt": "assistant", "ai": "assistant",
    "model": "assistant", "chatgpt": "assistant", "bot": "assistant",
}


def clean(text) -> str:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    text = text.replace("\ufeff", "").replace("\ufffe", "")
    text = _CONTROL_RE.sub("", text)
    return text.strip()


def normalize_think(text: str, tag: str) -> str:
    text = _THOUGHT_OPEN_RE.sub(f"<{tag}>", text)
    text = _THOUGHT_CLOSE_RE.sub(f"</{tag}>", text)
    return _SOLUTION_RE.sub("", text)


def coerce_messages(raw) -> list | None:
    """Normalize any conversation-ish structure into system/user/assistant turns."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (json.JSONDecodeError, ValueError):
            return None
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return None

    out = []
    for turn in raw:
        if not isinstance(turn, dict):
            continue
        role = turn.get("role") or turn.get("from") or turn.get("speaker") or ""
        role = _ROLE_MAP.get(str(role).strip().lower())
        content = turn.get("content")
        if content is None:
            content = turn.get("value", turn.get("text", ""))
        # Multimodal-style content lists: keep the text parts.
        if isinstance(content, list):
            content = " ".join(
                p.get("text", "") if isinstance(p, dict) else str(p) for p in content
            )
        content = clean(content)
        if role and content:
            out.append({"role": role, "content": content})
    return out or None


def hub_status() -> list:
    """Describe hub auth and transfer settings, so a silent 401 is visible."""
    out = []
    try:
        from huggingface_hub import get_token, whoami
    except ImportError:
        return ["hf auth: huggingface_hub not installed"]

    if not get_token():
        out.append("hf auth: anonymous — gated sources will be skipped, and 40 "
                   "repos may hit the rate limit")
    else:
        try:
            out.append(f"hf auth: {whoami()['name']}")
        except Exception as exc:
            out.append(f"hf auth: token present but rejected ({type(exc).__name__})")

    # huggingface_hub 1.x dropped hf_transfer for Xet. HF_HUB_ENABLE_HF_TRANSFER
    # is now a no-op that only emits a DeprecationWarning.
    if os.environ.get("HF_HUB_ENABLE_HF_TRANSFER") == "1":
        out.append("transfer: HF_HUB_ENABLE_HF_TRANSFER is deprecated and ignored — "
                   "use HF_XET_HIGH_PERFORMANCE=1")

    if importlib.util.find_spec("hf_xet") is None:
        out.append("transfer: hf_xet missing — falling back to plain HTTP")
    else:
        fast = os.environ.get("HF_XET_HIGH_PERFORMANCE") == "1"
        out.append(f"transfer: xet{' (high performance)' if fast else ''}")
    return out


def message_chars(m: dict) -> int:
    n = len(m.get("content") or "")
    if m.get("tool_calls"):
        n += len(json.dumps(m["tool_calls"], ensure_ascii=False))
    return n


def truncate_messages(msgs: list, budget: int) -> list:
    """Trim message contents to a total character budget, keeping the head.

    Structured tool turns are never cut mid-way: a tool call with half its
    arguments, or a result without its call, would teach the scales a
    malformed template. Once a structured turn no longer fits, the
    conversation stops there.
    """
    out, used = [], 0
    for m in msgs:
        if used >= budget:
            break
        if m.get("tool_calls") or m.get("role") == "tool":
            size = message_chars(m)
            if used + size > budget:
                break
            out.append(dict(m))
            used += size
            continue
        content = m["content"][: budget - used]
        if content:
            out.append({**m, "content": content})
            used += len(content)
    return out


def _column_values(example, columns):
    return [example.get(c) for c in columns] if columns else []


# ---------------------------------------------------------------------------
# Formatters.
# ---------------------------------------------------------------------------

def fmt_prompt_answer(example, columns):
    vals = _column_values(example, columns)
    prompt = clean(vals[0] if vals else "")
    answer = clean(vals[1]) if len(vals) > 1 else ""
    if not prompt:
        return None
    msgs = [{"role": "user", "content": prompt}]
    if answer:
        msgs.append({"role": "assistant", "content": answer})
    return msgs


def fmt_sharegpt(example, columns):
    for col in (columns or []):
        got = coerce_messages(example.get(col))
        if got:
            return got
    for key in ("conversations", "conversation", "messages", "chat"):
        got = coerce_messages(example.get(key))
        if got:
            return got
    return None


def fmt_chat_completion(example, columns):
    # Used loosely in the example specs: sometimes a real messages list,
    # sometimes a pair of scalar columns, sometimes a list of bare strings.
    got = fmt_sharegpt(example, columns)
    if got:
        return got

    vals = _column_values(example, columns)
    if vals and isinstance(vals[0], list):
        turns = [clean(v) for v in vals[0] if clean(v)]
        if turns:
            return [
                {"role": "user" if i % 2 == 0 else "assistant", "content": t}
                for i, t in enumerate(turns)
            ]
    return fmt_prompt_answer(example, columns)


def fmt_raw_text(example, columns):
    vals = [clean(v) for v in _column_values(example, columns)]
    vals = [v for v in vals if v]
    if not vals:
        return None
    # Convention in the example specs: [text] or [content, title].
    body = max(vals, key=len)
    return [{"role": "user", "content": body}]


_TOOLS_XML_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.S)
_TOOL_CALL_XML_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_TOOL_RESP_XML_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)


def _maybe_json(value):
    """Parse JSON, or a Python literal (Hermes system prompts use dict repr)."""
    if isinstance(value, str):
        text = value.strip()
        try:
            return json.loads(text)
        except (json.JSONDecodeError, ValueError):
            pass
        if text[:1] in "[{":
            try:
                return ast.literal_eval(text)
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                pass
        return value
    return value


def _norm_tool(tool) -> dict | None:
    tool = _maybe_json(tool)
    if not isinstance(tool, dict):
        return None
    if "function" in tool and isinstance(tool["function"], dict):
        fn = tool["function"]
    else:
        fn = tool
    if not fn.get("name"):
        return None
    params = _maybe_json(fn.get("parameters", {"type": "object", "properties": {}}))
    return {"type": "function", "function": {
        "name": str(fn["name"]),
        "description": clean(fn.get("description", "")),
        "parameters": params if isinstance(params, dict) else {"type": "object", "properties": {}},
    }}


def _norm_tools(raw) -> list:
    raw = _maybe_json(raw)
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    return [t for t in (_norm_tool(x) for x in raw) if t]


def _norm_call(call) -> dict | None:
    call = _maybe_json(call)
    if not isinstance(call, dict):
        return None
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    name = fn.get("name")
    args = _maybe_json(fn.get("arguments", fn.get("parameters", {})))
    if not name or not isinstance(args, dict):
        # The GLM template iterates arguments.items(); a string would crash it.
        return None
    return {"type": "function", "function": {"name": str(name), "arguments": args}}


def _tool_content(value) -> str:
    value = _maybe_json(value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return clean(value)


def _from_openai(example) -> tuple[list, list] | None:
    raw = None
    for key in ("messages", "conversations", "conversation"):
        cand = _maybe_json(example.get(key))
        if isinstance(cand, list) and cand and isinstance(cand[0], dict) and "role" in cand[0]:
            raw = cand
            break
    if raw is None:
        return None
    tools = _norm_tools(example.get("tools") or example.get("functions") or example.get("available_tools"))
    msgs = []
    for turn in raw:
        role = str(turn.get("role", "")).lower()
        if role in ("tool", "function", "ipython"):
            msgs.append({"role": "tool", "content": _tool_content(turn.get("content"))})
            continue
        role = _ROLE_MAP.get(role)
        if role is None:
            continue
        content = turn.get("content")
        if isinstance(content, list):
            content = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
        msg = {"role": role, "content": clean(content)}
        calls = [c for c in (_norm_call(c) for c in (turn.get("tool_calls") or [])) if c]
        if role == "assistant" and calls:
            msg["tool_calls"] = calls
        if msg["content"] or msg.get("tool_calls"):
            msgs.append(msg)
    return msgs, tools


def _from_sharegpt_tools(example) -> tuple[list, list] | None:
    raw = None
    for key in ("conversations", "conversation", "messages"):
        cand = _maybe_json(example.get(key))
        if isinstance(cand, list) and cand and isinstance(cand[0], dict) and "from" in cand[0]:
            raw = cand
            break
    if raw is None:
        return None
    tools = _norm_tools(example.get("tools"))
    msgs = []
    for turn in raw:
        who = str(turn.get("from", "")).lower()
        value = turn.get("value", "")
        if who == "system":
            if not tools:
                # Hermes prompts mention an empty "<tools></tools>" in their prose
                # before the real block: take the first block that parses.
                for body in (blk.strip() for blk in _TOOLS_XML_RE.findall(value or "")):
                    if not body:
                        continue
                    parsed = _maybe_json(body)
                    if isinstance(parsed, dict):
                        parsed = [parsed]
                    elif not isinstance(parsed, list):
                        # Hermes sometimes lists one JSON object per line.
                        parsed = [_maybe_json(line) for line in body.splitlines() if line.strip()]
                    tools = _norm_tools(parsed)
                    if tools:
                        break
            text = clean(_TOOLS_XML_RE.sub("", value or ""))
            # Drop Hermes' own tool-format instructions: the target template
            # writes its own, and two competing formats are off-distribution.
            if text and "<tool_call>" not in text:
                msgs.append({"role": "system", "content": text})
        elif who in ("tool", "observation", "function_response", "ipython"):
            hits = _TOOL_RESP_XML_RE.findall(value or "")
            for body in (hits or [value]):
                msgs.append({"role": "tool", "content": _tool_content(body)})
        elif who == "function_call":
            calls = [c for c in (_norm_call(x) for x in (_maybe_json(value) if isinstance(_maybe_json(value), list) else [value])) if c]
            if calls:
                msgs.append({"role": "assistant", "content": "", "tool_calls": calls})
        else:
            role = _ROLE_MAP.get(who)
            if role is None:
                continue
            calls = []
            if role == "assistant":
                calls = [c for c in (_norm_call(b) for b in _TOOL_CALL_XML_RE.findall(value or "")) if c]
                value = _TOOL_CALL_XML_RE.sub("", value or "")
            msg = {"role": role, "content": clean(value)}
            if calls:
                msg["tool_calls"] = calls
            if msg["content"] or calls:
                msgs.append(msg)
    return msgs, tools


def fmt_tool_calling(example, columns):
    del columns  # layout is detected from the row itself
    got = _from_openai(example) or _from_sharegpt_tools(example)
    if not got:
        return None
    msgs, tools = got
    # A tool row without tools or without a single call is just chat; the
    # point of this bucket is the tool-call token path.
    if not tools or not any(m.get("tool_calls") for m in msgs):
        return None
    if not any(m["role"] == "user" for m in msgs):
        return None
    return {"messages": msgs, "tools": tools}


FORMATTERS = {
    "prompt_answer": fmt_prompt_answer,
    "sharegpt": fmt_sharegpt,
    "chat_completion": fmt_chat_completion,
    "raw_text": fmt_raw_text,
    "tool_calling": fmt_tool_calling,
}


# ---------------------------------------------------------------------------
# Collection.
# ---------------------------------------------------------------------------

def source_label(entry):
    subset = entry.get("subset")
    return entry["dataset"] + (f"[{subset}]" if subset else "") + f"/{entry.get('split', 'train')}"


def collect(entry, seed, default_len, want=None, quiet=False):
    """Draw up to ``want`` raw rows from one source, deterministically.

    The draw is a seeded shuffle, so asking again for more returns the same
    rows first: top-up takes the tail of a larger draw.
    """
    name = entry["dataset"]
    group_len = int(entry.get("max_seq_length", default_len))
    bucket = entry.get("bucket", "unlabelled")
    split = entry.get("split", "train")
    subset = entry.get("subset")
    columns = entry.get("columns") or []
    want = int(entry.get("num_samples", 0)) if want is None else want
    formatter = FORMATTERS.get(entry.get("formatter", "sharegpt"))
    label = source_label(entry)

    if want <= 0 or formatter is None:
        if formatter is None:
            print(f"  !! skip {label}: unknown formatter {entry.get('formatter')!r}")
        return []

    streaming = bool(entry.get("streaming", False))
    for attempt in range(1, args.retries + 1):
        picked = []
        try:
            ds = load_dataset(name, subset, split=split, streaming=streaming)
            if streaming:
                ds = ds.shuffle(seed=seed, buffer_size=10000)
            else:
                ds = ds.shuffle(seed=seed)
            seen = 0
            for example in ds:
                seen += 1
                # Give up on a stubborn source rather than scanning a whole shard.
                if seen > max(20000, want * 50):
                    break
                try:
                    msgs = formatter(example, columns)
                except Exception:
                    continue
                tools = None
                if isinstance(msgs, dict):
                    msgs, tools = msgs["messages"], msgs.get("tools")
                if not msgs or not any(m["role"] == "user" for m in msgs):
                    continue
                picked.append({"messages": msgs, "tools": tools, "_len": group_len,
                               "_bucket": bucket, "_source": label})
                if len(picked) >= want:
                    break
            break
        except Exception as exc:
            if attempt < args.retries:
                wait = 30 * attempt
                print(f"  !! {label}: {type(exc).__name__}: {exc}; retry {attempt + 1}/{args.retries} in {wait}s")
                time.sleep(wait)
            else:
                print(f"  !! skip {label} after {args.retries} attempts: {exc}")
                return []

    if not quiet:
        short = "" if len(picked) >= want else "   << SHORT"
        print(f"  {label}: {len(picked)}/{want} @ {group_len}{short}")
    return picked


FINGERPRINT_CHARS = 1024


def fingerprint(msgs):
    """Hash of a sample's leading text, for matching against an existing JSONL.

    Deliberately a prefix, not the whole body. Samples already written to disk
    were think-normalized and truncated to a character budget, so a full-body
    hash of a freshly drawn row would never match its own earlier copy. The
    head survives both transforms.
    """
    body = "\x00".join((m.get("content") or "").strip() for m in msgs)
    return hashlib.sha1(body[:FINGERPRINT_CHARS].encode("utf-8")).hexdigest()


def load_excluded(paths):
    seen = set()
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for raw in f:
                raw = raw.strip()
                if raw:
                    seen.add(fingerprint(json.loads(raw)["messages"]))
        print(f"  excluding {len(seen)} cumulative sample(s) after {path}")
    return seen


class Filter:
    """Per-sample cleaning shared by the first draw and top-ups."""

    def __init__(self, excluded):
        self.excluded = excluded
        self.truncated = self.dropped_short = self.dropped_dup = 0

    def __call__(self, sample):
        msgs = sample["messages"]
        if args.think_tag:
            for m in msgs:
                if m["role"] == "assistant" and m.get("content"):
                    m["content"] = normalize_think(m["content"], args.think_tag)

        if self.excluded and fingerprint(msgs) in self.excluded:
            self.dropped_dup += 1
            return None

        total = sum(message_chars(m) for m in msgs)
        if total < args.min_chars:
            self.dropped_short += 1
            return None

        # Over budget is truncated, never dropped. The tokenizer cuts at max_len
        # anyway, and dropping would discard precisely the book- and
        # script-length samples the long-form sources exist to provide.
        budget = sample["_len"] * args.chars_per_token
        if total > budget:
            msgs = truncate_messages(msgs, budget)
            self.truncated += 1
            if not any(m["role"] == "user" and m["content"] for m in msgs):
                self.dropped_short += 1
                return None
            if sample.get("tools") and not any(m.get("tool_calls") for m in msgs):
                self.dropped_short += 1
                return None

        row = {"messages": msgs}
        if sample.get("tools"):
            row["tools"] = sample["tools"]
        if args.keep_bucket:
            row["bucket"] = sample["_bucket"]
        return row


def main():
    with open(args.yaml, encoding="utf-8") as f:
        spec = yaml.safe_load(f)["calibration_set"]

    seed = args.seed if args.seed is not None else spec.get("seed", 42)
    random.seed(seed)

    entries = [e for e in spec.get("datasets", []) if int(e.get("num_samples", 0)) > 0]
    if args.sample_scale != 1.0:
        for e in entries:
            e["num_samples"] = max(1, round(int(e["num_samples"]) * args.sample_scale))
    planned = sum(int(e["num_samples"]) for e in entries)
    default_len = int(spec.get("max_seq_length", 4096))
    print(f"Spec: {args.yaml}")
    print(f"  {len(entries)} sources, {planned} samples planned, seed={seed}")
    print(f"  default max_seq_length={default_len}")
    for note in hub_status():
        print(f"  {note}")
    print()

    excluded = load_excluded(args.exclude) if args.exclude else set()
    keep = Filter(excluded)

    # Per source: raw rows drawn (for extending the draw) and rows kept.
    raw_count, kept = [], []
    for entry in entries:
        raw = collect(entry, seed, default_len)
        raw_count.append(len(raw))
        kept.append([(r, entry) for r in (keep(x) for x in raw) if r is not None])

    def bucket_of(i):
        return entries[i].get("bucket", "unlabelled")

    bucket_plan = {}
    for i, e in enumerate(entries):
        bucket_plan[bucket_of(i)] = bucket_plan.get(bucket_of(i), 0) + int(e["num_samples"])

    topped = [0] * len(entries)
    if args.top_up:
        for rnd in range(1, 4):
            deficits = {}
            for b, plan in bucket_plan.items():
                have = sum(len(kept[i]) for i in range(len(entries)) if bucket_of(i) == b)
                if have < plan:
                    deficits[b] = plan - have
            if not deficits:
                break
            print(f"\nTop-up round {rnd}: " + ", ".join(f"{b} -{d}" for b, d in deficits.items()))
            for b, deficit in deficits.items():
                # Donors: sources of this bucket that delivered their whole draw
                # (so they likely have more). Each gives in proportion to its plan.
                donors = [i for i in range(len(entries))
                          if bucket_of(i) == b and raw_count[i] >= int(entries[i]["num_samples"]) + topped[i]]
                if not donors:
                    print(f"  {b}: no source with spare rows; stays short by {deficit}")
                    continue
                weight = sum(int(entries[i]["num_samples"]) for i in donors)
                for i in donors:
                    # 10% over the proportional share covers rows the filter drops.
                    extra = -(-deficit * int(entries[i]["num_samples"]) * 11 // (weight * 10))
                    more = collect(entries[i], seed, default_len, want=raw_count[i] + extra, quiet=True)
                    tail = more[raw_count[i]:]
                    raw_count[i] = len(more)
                    topped[i] += extra
                    have = {fingerprint(r["messages"]) for r, _ in kept[i]}
                    added = 0
                    for x in tail:
                        r = keep(x)
                        if r is not None and fingerprint(r["messages"]) not in have:
                            have.add(fingerprint(r["messages"]))
                            kept[i].append((r, entries[i]))
                            added += 1
                    print(f"  {b}: +{added} from {source_label(entries[i])}")
            # Trim overshoot back to plan, newest top-up rows first.
            for b, plan in bucket_plan.items():
                idx = [i for i in range(len(entries)) if bucket_of(i) == b]
                over = sum(len(kept[i]) for i in idx) - plan
                for i in sorted(idx, key=lambda j: -topped[j]):
                    if over <= 0:
                        break
                    spare = max(0, len(kept[i]) - int(entries[i]["num_samples"]))
                    cut = min(spare, over)
                    if cut:
                        del kept[i][len(kept[i]) - cut:]
                        over -= cut

    rows = [(r, e) for per in kept for r, e in per]
    if spec.get("shuffle", True):
        random.shuffle(rows)

    groups, buckets = {}, {}
    for row, entry in rows:
        group_len = int(entry.get("max_seq_length", default_len))
        groups.setdefault(group_len, []).append(row)
        b = entry.get("bucket", "unlabelled")
        buckets[b] = buckets.get(b, 0) + 1

    total_kept = len(rows)
    print(f"\nKept {total_kept}/{planned} ({keep.truncated} truncated to budget, "
          f"{keep.dropped_short} dropped as too short"
          f"{f', {keep.dropped_dup} dropped as excluded' if args.exclude else ''}).")

    print("\nBucket mix (kept / planned):")
    short_buckets = []
    for b, plan in sorted(bucket_plan.items(), key=lambda kv: -kv[1]):
        have = buckets.get(b, 0)
        fill = have / plan if plan else 1.0
        flag = ""
        if args.require_fill is not None and fill < args.require_fill:
            flag = "   << BELOW --require-fill"
            short_buckets.append(b)
        print(f"  {b:<20} {have:>6} / {plan:<6} {100 * have / max(total_kept, 1):5.1f}% of set{flag}")

    # One file per max_seq_length: quantize.py sets max_len per [[dataset]].
    stem = re.sub(r"\.jsonl$", "", args.output)
    os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)
    files = {}
    print("\nPaste into the calibration TOML:\n")
    for group_len in sorted(groups):
        path = f"{stem}_{group_len}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for sample in groups[group_len]:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        files[path] = {"max_len": group_len, "rows": len(groups[group_len])}
        print(f"  # {len(groups[group_len])} samples")
        print(f"  [[dataset]]")
        print(f'  path = "{path.split("data/", 1)[-1]}"')
        print(f"  max_len = {group_len}\n")

    if args.report:
        report = {
            "yaml": args.yaml, "seed": seed, "planned": planned, "kept": total_kept,
            "truncated": keep.truncated, "dropped_short": keep.dropped_short,
            "dropped_excluded": keep.dropped_dup,
            "buckets": {b: {"planned": p, "kept": buckets.get(b, 0)} for b, p in bucket_plan.items()},
            "sources": [{"source": source_label(e), "bucket": e.get("bucket", "unlabelled"),
                         "planned": int(e["num_samples"]), "kept": len(kept[i]),
                         "topped_up_draw": topped[i]} for i, e in enumerate(entries)],
            "files": files,
        }
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Report: {args.report}")

    if short_buckets:
        print(f"\nFAIL: bucket(s) below {args.require_fill:.0%} of plan: {', '.join(short_buckets)}. "
              "See the SHORT / skip lines above; fix the source or lower the plan.")
        sys.exit(2)


if __name__ == "__main__":
    main()
