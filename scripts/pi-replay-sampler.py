#!/usr/bin/env python3
"""Build a real-traffic replay corpus from pi agent session logs.

Scans ~/.pi/agent/sessions/**/*.jsonl (streamed line by line, never printing or
holding a whole session) and extracts stratified (prompt, sampling, output-kind)
cases for the exact model served by xe-serve.

Each case is a *reconstructed request*: the message list that pi actually sent
right before one assistant response, together with that session's sampling
settings (from ~/.pi/agent/models.json) and thinking level (per-message
`thinkingLevel`), the recorded prompt-token count, and the kind of output the
model produced.

Stratification: context bucket (<8K, 8-32K, 32-93K, 93-200K, >200K) x output
kind (thinking-heavy, code, tool-json, prose), one case per assistant turn,
distinct sessions preferred.

Usage:
  python3 scripts/pi-replay-sampler.py --out bench/replay-cases.json
  python3 scripts/pi-replay-sampler.py --since-days 120 --dry-run
"""

import argparse
import glob
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

SESSIONS_ROOT = os.path.expanduser("~/.pi/agent/sessions")
MODELS_JSON = os.path.expanduser("~/.pi/agent/models.json")

BUCKETS = [
    ("lt8k", 0, 8_000),
    ("8-32k", 8_000, 32_000),
    ("32-93k", 32_000, 93_000),
    ("93-200k", 93_000, 200_000),
    ("gt200k", 200_000, 10**9),
]
# how many cases to take per bucket (kind spread inside the bucket)
BUCKET_QUOTA = {"lt8k": 4, "8-32k": 6, "32-93k": 12, "93-200k": 6, "gt200k": 4}
KINDS = ("thinking-heavy", "code", "tool-json", "prose")

CHARS_PER_TOKEN = 3.4  # agent traffic is code/tool-JSON dense (~3.2 ch/tok), prose 5.6


def bucket_of(tokens):
    for name, lo, hi in BUCKETS:
        if lo <= tokens < hi:
            return name
    return "gt200k"


# ------------------------------------------------------------------ text shape
def blocks_text(content, want="all"):
    """Flatten a pi content payload into plain text, tagged by block type."""
    parts = []
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    if not isinstance(content, list):
        return str(content)
    for b in content:
        if isinstance(b, str):
            parts.append(b)
            continue
        if not isinstance(b, dict):
            parts.append(str(b))
            continue
        t = b.get("type") or ""
        if t in ("text", "output_text") or "text" in b and t == "":
            txt = b.get("text") or ""
            if txt:
                parts.append(txt)
        elif t == "thinking":
            txt = b.get("thinking") or b.get("text") or ""
            if want == "all" and txt:
                parts.append(f"<thinking>\n{txt}\n</thinking>")
        elif t in ("toolCall", "tool_use", "tool_call"):
            name = b.get("name") or b.get("toolName") or "tool"
            args = b.get("input") if b.get("input") is not None else b.get("arguments")
            if not isinstance(args, str):
                try:
                    args = json.dumps(args, ensure_ascii=False)
                except (TypeError, ValueError):
                    args = str(args)
            parts.append(f"<tool_call name={name}>\n{args}\n</tool_call>")
        elif t in ("image", "image_url"):
            parts.append("[image omitted]")
        else:
            # unknown block: keep any text-ish payload
            for k in ("text", "content", "input"):
                v = b.get(k)
                if isinstance(v, str) and v:
                    parts.append(v)
    return "\n".join(parts)


def system_text(msg):
    """pi logs the system prompt as empty `content` + a `sections` dict."""
    txt = blocks_text(msg.get("content"))
    if txt.strip():
        return txt
    sec = msg.get("sections")
    if isinstance(sec, dict):
        return "\n\n".join(f"[{k}]\n{v}" for k, v in sec.items() if isinstance(v, str) and v)
    if isinstance(sec, list):
        return "\n\n".join(blocks_text(s) for s in sec)
    return ""


def classify_output(msg):
    """Output kind of one assistant message: thinking-heavy / code / tool-json / prose."""
    content = msg.get("content")
    think_chars = 0
    text_chars = 0
    has_tool = False
    code_chars = 0
    if isinstance(content, list):
        for b in content:
            if not isinstance(b, dict):
                continue
            t = b.get("type") or ""
            if t == "thinking":
                think_chars += len(b.get("thinking") or b.get("text") or "")
            elif t in ("toolCall", "tool_use", "tool_call"):
                has_tool = True
            elif t in ("text", "output_text"):
                s = b.get("text") or ""
                text_chars += len(s)
                code_chars += sum(len(m) for m in re.findall(r"```[^`]*```", s, re.S))
    elif isinstance(content, str):
        text_chars = len(content)
        code_chars = sum(len(m) for m in re.findall(r"```[^`]*```", content, re.S))
    # classify by what the model actually *emitted* this turn
    if code_chars >= 300:
        return "code"
    if has_tool and think_chars < 1500:
        return "tool-json"
    if think_chars > max(800, 2.0 * max(text_chars, 1)):
        return "thinking-heavy"
    if has_tool:
        return "tool-json"
    return "prose"


def usage_tokens(usage):
    if not isinstance(usage, dict):
        return None, None
    inp = (usage.get("input") or 0) + (usage.get("cacheRead") or 0) + (usage.get("cacheWrite") or 0)
    out = usage.get("output") or usage.get("completion") or 0
    return (int(inp) or None), (int(out) or None)


# ------------------------------------------------------------------- sampling
def load_sampling(models_json, provider_name):
    """temperature/top_p pi uses for the served model."""
    fallback = {"temperature": 0.3, "top_p": 0.9, "provider": provider_name, "source": "default"}
    try:
        with open(models_json) as f:
            cfg = json.load(f)
    except OSError:
        return fallback
    for pname, prov in (cfg.get("providers") or {}).items():
        if pname != provider_name:
            continue
        for m in prov.get("models") or []:
            sp = m.get("samplingParams") or {}
            if sp:
                return {
                    "temperature": sp.get("temperature", 0.3),
                    "top_p": sp.get("top_p", 0.9),
                    "max_tokens": m.get("maxTokens", 16384),
                    "provider": pname,
                    "model": m.get("id"),
                    "thinkingLevelMap": m.get("thinkingLevelMap") or {},
                    "source": models_json,
                }
    return fallback


def file_mtime(path):
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0


# --------------------------------------------------------------------- scanner
def scan_file(path, want_provider, want_model, since_ts, max_per_bucket=6, sep_tokens=5000):
    """Return candidate cases from one session file. Streams; keeps only a
    compact message-history buffer (oldest turns dropped past ~400K tokens).
    At most `max_per_bucket` snapshots per context bucket, kept >= sep_tokens
    apart so two cases never share a near-identical prompt."""
    hist = []          # list of (role, text) already trimmed for storage
    hist_tokens = 0
    by_bucket = defaultdict(list)
    last_ctx = 0
    try:
        fh = open(path, "r", encoding="utf-8", errors="replace")
    except OSError:
        return cands
    with fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if obj.get("type") != "message":
                continue
            msg = obj.get("message") or {}
            role = msg.get("role")
            if not role:
                continue
            text = blocks_text(msg.get("content"))
            if role == "assistant":
                prov = msg.get("provider")
                model = msg.get("model")
                inp, out = usage_tokens(msg.get("usage"))
                if (inp and (prov == want_provider or model == want_model)
                        and hist and inp >= 1200):
                    b = bucket_of(inp)
                    kept = by_bucket[b]
                    far_enough = all(abs(inp - k["ctx_tokens"]) >= sep_tokens for k in kept)
                    if far_enough and len(kept) < max_per_bucket:
                        kept.append({
                            "ctx_tokens": inp,
                            "out_tokens": out or 0,
                            "bucket": b,
                            "kind": classify_output(msg),
                            "thinking": msg.get("thinkingLevel"),
                            "messages": [{"role": r, "content": t} for r, t in hist],
                            "est_tokens": int(sum(len(t) for _, t in hist) / CHARS_PER_TOKEN),
                            "session": os.path.basename(path),
                            "provider": prov,
                            "model": model,
                            "ts": obj.get("timestamp"),
                        })
                    last_ctx = inp
                # assistant turn becomes history
                hist.append(("assistant", text))
            elif role == "system":
                hist.append(("system", system_text(msg)))
            elif role == "toolResult":
                name = msg.get("toolName") or "tool"
                hist.append(("tool", f"[{name} result]\n{text}"))
            else:
                hist.append(("user", text))
            hist_tokens += len(text) // CHARS_PER_TOKEN
            # keep the working buffer bounded: drop the oldest non-system turns
            while hist_tokens > 400_000 and len(hist) > 8:
                idx = next((i for i, (r, _) in enumerate(hist) if r != "system"), None)
                if idx is None or idx > len(hist) - 6:
                    break
                _, dropped = hist.pop(idx)
                hist_tokens -= len(dropped) // CHARS_PER_TOKEN
    return [c for b in by_bucket for c in by_bucket[b]]


def trim_case(case):
    """Drop oldest non-system history until the prompt matches the recorded size."""
    target = int(case["ctx_tokens"] * 1.1)
    msgs = case["messages"]
    while True:
        est = sum(len(m["content"]) for m in msgs) / CHARS_PER_TOKEN
        if est <= target or len(msgs) <= 2:
            break
        idx = next((i for i, m in enumerate(msgs) if m["role"] != "system"), None)
        if idx is None or idx >= len(msgs) - 1:
            break
        msgs.pop(idx)
    case["messages"] = msgs
    case["est_tokens"] = int(sum(len(m["content"]) for m in msgs) / CHARS_PER_TOKEN)
    return case


def prefix_signature(case):
    first_user = next((m["content"] for m in case["messages"] if m["role"] == "user"), "")
    return first_user[:400]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions-root", default=SESSIONS_ROOT)
    ap.add_argument("--models-json", default=MODELS_JSON)
    ap.add_argument("--provider", default="b70-qwen4")
    ap.add_argument("--model", default="qwen4-35b-a3b-xebit4.9")
    ap.add_argument("--out", default="/home/game/intel/bench/replay-cases.json")
    ap.add_argument("--since-days", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--max-files", type=int, default=0, help="0 = all")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.sessions_root, "**", "*.jsonl"), recursive=True))
    cutoff = max(file_mtime(f) for f in files) - args.since_days * 86400 if files else 0
    files = [f for f in files if file_mtime(f) >= cutoff]
    if args.max_files:
        files = files[: args.max_files]

    sampling = load_sampling(args.models_json, args.provider)
    pool = defaultdict(list)
    seen_sessions = Counter()
    scanned = 0
    for path in files:
        scanned += 1
        try:
            cands = scan_file(path, args.provider, args.model, cutoff)
        except Exception as e:  # never let one bad log kill the scan
            print(f"warn: {os.path.basename(path)}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        for c in cands:
            c = trim_case(c)
            c["sampling"] = {
                "temperature": sampling.get("temperature", 0.3),
                "top_p": sampling.get("top_p", 0.9),
            }
            pool[(c["bucket"], c["kind"])].append(c)

    # ------------------------------------------------------------- selection
    pool_all = {k: list(v) for k, v in pool.items()}
    rng = random.Random(args.seed)
    chosen = []
    per_bucket = Counter()
    kind_cycle = {b: list(KINDS) for b in BUCKET_QUOTA}
    for name, _, _ in BUCKETS:
        quota = BUCKET_QUOTA[name]
        kinds_here = [k for k in KINDS if pool[(name, k)]]
        if not kinds_here:
            continue
        rng.shuffle(kinds_here)
        # round-robin across available kinds, prefer unseen sessions
        attempts = 0
        ci = 0
        while per_bucket[name] < quota and attempts < 400:
            k = kinds_here[ci % len(kinds_here)]
            ci += 1
            attempts += 1
            avail = [c for c in pool[(name, k)] if c["session"] not in seen_sessions]
            if not avail:
                avail = pool[(name, k)]
            if not avail:
                continue
            c = avail[rng.randrange(len(avail))]
            if any(c is x for x in chosen):
                continue
            pool[(name, k)].remove(c)
            chosen.append(c)
            seen_sessions[c["session"]] += 1
            per_bucket[name] += 1

    for i, c in enumerate(chosen):
        c["id"] = f"rc-{i:03d}-{c['bucket']}-{c['kind']}"
        c["weight"] = None
    # bucket weights from the measured pi workload mix
    weights = {b: 0.0 for b in BUCKET_QUOTA}
    try:
        with open("/home/game/intel/bench/workload-profiles.json") as f:
            prof = json.load(f)
        for w in prof.get("workloads", []):
            weights[bucket_of(int(w.get("prompt_tokens") or 0))] += float(w.get("weight") or 0)
    except OSError:
        pass
    tot = sum(weights.values()) or 1.0
    weights = {k: round(v / tot, 4) for k, v in weights.items()}
    nb = Counter(c["bucket"] for c in chosen)
    for c in chosen:
        c["bucket_weight"] = weights.get(c["bucket"], 0.0)
        c["case_weight"] = round(weights.get(c["bucket"], 0.0) / max(1, nb[c["bucket"]]), 6)

    doc = {
        "schema_version": 1,
        "generated": __import__("time").strftime("%Y-%m-%dT%H:%M:%S"),
        "source": args.sessions_root,
        "provider": args.provider,
        "model": args.model,
        "sampling": sampling,
        "files_scanned": scanned,
        "bucket_weights": weights,
        "cases": chosen,
    }
    summary = {
        "cases": len(chosen),
        "by_bucket": dict(nb),
        "by_kind": dict(Counter(c["kind"] for c in chosen)),
        "est_prefill_tokens": sum(c["est_tokens"] for c in chosen),
        "truncated_ctx_tokens": sum(c["ctx_tokens"] for c in chosen),
        "est_prefill_seconds": round(sum(c["ctx_tokens"] for c in chosen) / 7400.0, 1),
    }
    summary["pool_by_cell"] = {
        f"{b}/{k}": len(v) for (b, k), v in sorted(pool_all.items()) if v
    }
    print(json.dumps(summary, indent=1))
    if args.dry_run:
        return
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=1)
    print(f"wrote {args.out} ({os.path.getsize(args.out)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
