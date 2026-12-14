#!/usr/bin/env python3
"""Needle-in-haystack quality canary for long-context KV-quant / engine changes.

Builds one haystack of a requested size (default 128K and 248K tokens), hides
N distinct random "project code" needles at fixed depth percentiles, then asks
one retrieval question per needle against the same prefix (so only the first
question pays prefill). Each answer is checked against the embedded ground
truth; the run prints and returns pass/fail per needle plus TTFT/decode.

Any engine/KV-quant variant must pass this *before* it can be recommended.

Usage:
  bench/canary.py --tokens 131072 --out bench/canary-baseline.json
  bench/canary.py --tokens 253952 --needles 5 --tag night-canary-baseline
  bench/canary.py --tokens 131072 --base http://127.0.0.1:8091 --root /tmp/tree

--base / --root only move where the canary talks and where it resolves the repo
(variant.py passes both); question and needle logic are untouched.
"""
import argparse
import json
import os
import random
import string
import sys
import time
import urllib.request

ROOT = "/srv/xe"


def _early_arg(flag, default):
    """Scan argv before the import below, so --root also moves the import path."""
    for i, a in enumerate(sys.argv):
        if a == flag and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return default


ROOT = os.path.abspath(_early_arg("--root", ROOT))
sys.path.insert(0, f"{ROOT}/bench")
from importlib.machinery import SourceFileLoader  # noqa: E402

xb = SourceFileLoader("xb", f"{ROOT}/bench/xe-bench.py").load_module()
BASE_URL = "http://127.0.0.1:8090"
MODEL = "qwen4-35b-a3b-xebit4.9"
CHARS_PER_TOKEN = 5.57  # prose filler, calibrated in xe-bench.py

FILLER = (
    "The archive room holds maintenance logs, procurement notes and field reports from "
    "the regional survey programme. Entries are numbered sequentially and cross-checked "
    "against the telemetry archive before they are filed; the clerks annotate anything "
    "unusual and route the page to the review shelf where it waits for a second reader. "
)


def make_needles(n, rng):
    out = []
    for i in range(n):
        code = "-".join(
            "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(4))
            for _ in range(2)
        )
        project = f"Project {rng.choice(['Halcyon','Meridian','Corvid','Sable','Torrent','Quill','Anvil','Pier'])}{rng.randrange(100,999)}"
        out.append({"project": project, "code": code})
    return out


def build_haystack(target_tokens, needles, rng):
    """Return text with each needle sentence inserted at a fixed depth point."""
    target_chars = int(target_tokens * CHARS_PER_TOKEN)
    n = len(needles)
    depths = [0.1, 0.3, 0.5, 0.7, 0.9][:n]
    inserts = []
    for d, nd in zip(depths, needles):
        sentence = (f"\n\nIMPORTANT ARCHIVE NOTE: the access code for {nd['project']} "
                    f"is {nd['code']}. This code must be quoted exactly when the archive "
                    f"is queried about {nd['project']}.\n\n")
        inserts.append((d, sentence))
    filler_chars = max(1000, target_chars - sum(len(s) for _, s in inserts))
    filler = (FILLER * (filler_chars // len(FILLER) + 1))[:filler_chars]
    parts = []
    prev = 0
    for d, sentence in inserts:
        cut = min(len(filler), int(d * filler_chars))
        parts.append(filler[prev:cut])
        parts.append(sentence)
        prev = cut
    parts.append(filler[prev:])
    return "".join(parts)


def ask(text, question, max_tokens=64, tag=""):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "Answer questions about the document precisely and briefly."},
            {"role": "user", "content": text + "\n\nQUESTION: " + question},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "off",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode()
    req = urllib.request.Request(BASE_URL + "/v1/chat/completions", data=data,
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    first = None
    out = []
    usage = None
    timings = None
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            s = line[5:].strip()
            if s == b"[DONE]":
                break
            try:
                obj = json.loads(s)
            except ValueError:
                continue
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                txt = d.get("content") or ""
                if txt:
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    out.append(txt)
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
    end = time.perf_counter()
    return {
        "text": "".join(out),
        "ttft_s": (first - t0) if first else None,
        "wall_s": end - t0,
        "usage": usage,
        "timings": timings,
    }


def main():
    global BASE_URL
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=131072)
    ap.add_argument("--needles", type=int, default=5)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--tag", default="canary")
    ap.add_argument("--out", default="")
    ap.add_argument("--base", default=BASE_URL,
                    help=f"engine base URL (default: {BASE_URL})")
    ap.add_argument("--root", default=ROOT,
                    help=f"repo root for imports/outputs (default: {ROOT})")
    args = ap.parse_args()

    BASE_URL = args.base.rstrip("/")
    root = os.path.abspath(args.root)

    rng = random.Random(args.seed)
    needles = make_needles(args.needles, rng)
    text = build_haystack(args.tokens, needles, rng)
    print(f"haystack: target {args.tokens} tok, {len(text)/CHARS_PER_TOKEN:.0f} est tok, "
          f"{len(text)/1e6:.2f} Mchars", flush=True)
    results = []
    probe = ask(text, "Reply with the single word OK.", max_tokens=8)
    print(f"probe: ttft={probe['ttft_s']:.1f}s reply={probe['text'][:40]!r}", flush=True)
    for i, nd in enumerate(needles):
        q = (f"What is the access code for {nd['project']}? "
             f"Reply with only the code.")
        r = ask(text, q, tag=args.tag)
        got = (r["text"] or "").strip()
        ok = nd["code"].lower() in got.lower().replace(" ", "")
        results.append({
            "project": nd["project"],
            "expected": nd["code"],
            "got": got[:120],
            "pass": ok,
            "ttft_s": r["ttft_s"],
            "wall_s": r["wall_s"],
            "out_tokens": (r["usage"] or {}).get("completion_tokens"),
            "timings": r["timings"],
        })
        print(f"[{i}] {nd['project']:<18} expect {nd['code']:<10} got {got[:40]!r:<44} "
              f"{'PASS' if ok else 'FAIL'}  ttft={r['ttft_s'] or 0:.1f}s", flush=True)
    npass = sum(1 for r in results if r["pass"])
    doc = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tag": args.tag,
        "target_tokens": args.tokens,
        "est_tokens": int(len(text) / CHARS_PER_TOKEN),
        "seed": args.seed,
        "pass": npass,
        "fail": len(results) - npass,
        "verdict": "PASS" if npass == len(results) else "FAIL",
        "needles": results,
    }
    out = args.out or f"{root}/bench/canary-{args.tag}-{args.tokens//1024}k.json"
    with open(out, "w") as f:
        json.dump(doc, f, indent=1)
    print(f"VERDICT {doc['verdict']} ({npass}/{len(results)}) -> {out}")


if __name__ == "__main__":
    main()
