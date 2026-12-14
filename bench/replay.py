#!/usr/bin/env python3
"""Replay the real-pi corpus (bench/replay-cases.json) against the live xe-serve.

For every case: rebuild the exact prompt pi sent (system + history), add a
per-case/per-rep nonce so the prefix cache cannot fake TTFT, send it with the
session's own sampling (temperature/top_p) and thinking level, and measure

  client  : TTFT, inter-token p50/p99/max
  engine  : prompt/prefill/decode tokens+seconds, MTP drafts/accepts (metrics deltas)
  GPU     : watts/temp/freq from xe sysfs over the case window

Aggregation is per output-kind and weighted by the measured pi workload mix
(`case_weight` in the corpus, derived from bench/workload-profiles.json).

Usage:
  bench/replay.py --tag night-replay-k3 --repeat 2
  bench/replay.py --tag smoke --limit 4 --max-out 64
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.request

ROOT = "/home/game/intel"
sys.path.insert(0, f"{ROOT}/bench")
from importlib.machinery import SourceFileLoader  # noqa: E402

xb = SourceFileLoader("xb", f"{ROOT}/bench/xe-bench.py").load_module()

BASE_URL = "http://127.0.0.1:8090"
MODEL = "qwen4-35b-a3b-xebit4.9"
CASES = f"{ROOT}/bench/replay-cases.json"
OUT = f"{ROOT}/bench/results-xe.jsonl"

TOOLS_JSON = f"{ROOT}/bench/replay-tools.json"
THINK_CHARS_PER_TOKEN = 4.0  # fallback estimate when usage has no reasoning_tokens


def tool_block():
    """Abridged stand-in for the `tools` array pi sends (not present in logs)."""
    try:
        with open(TOOLS_JSON) as f:
            return "[tools]\n" + json.dumps(json.load(f)["tools"], separators=(",", ":"))
    except OSError:
        return "[tools]\n[]"


TOOL_BLOCK = tool_block()

THINKING_MAP = {"off": "off", "minimal": "off", "low": "low",
                "medium": "medium", "high": "xhigh", "xhigh": "xhigh", "max": "xhigh"}


def load_cases(path, buckets=None, kinds=None, limit=None):
    with open(path) as f:
        doc = json.load(f)
    cases = doc["cases"]
    if buckets:
        cases = [c for c in cases if c["bucket"] in buckets]
    if kinds:
        cases = [c for c in cases if c["kind"] in kinds]
    if limit:
        cases = cases[:limit]
    return doc, cases


def with_nonce(case, rep, tag):
    """Copy the case messages and stamp a unique marker so the prompt is cold."""
    msgs = [dict(m) for m in case["messages"]]
    nonce = f"[replay {tag} {case['id']} rep{rep} {time.time_ns()}]"
    idx = next((i for i, m in enumerate(msgs) if role_ok(m)), None)
    if idx is None:
        msgs.insert(0, {"role": "system", "content": nonce})
    else:
        msgs[idx]["content"] = nonce + "\n" + msgs[idx]["content"]
    return [to_api(m) for m in msgs]


def role_ok(m):
    return m["role"] in ("system", "user")


def to_api(m):
    role = m["role"]
    if role == "tool":
        return {"role": "user", "content": m["content"]}
    if role not in ("system", "user", "assistant"):
        role = "user"
    content = m["content"]
    if role == "system":
        content = content + "\n\n" + TOOL_BLOCK
    return {"role": role, "content": content}


def power_windows(samples):
    """[(t, energy_uj)] -> cumulative watt samples are derived on demand."""
    return samples


def run_case(case, rep, tag, max_out, gpu):
    msgs = with_nonce(case, rep, tag)
    think = THINKING_MAP.get((case.get("thinking") or "low"), "low")
    samp = case.get("sampling") or {}
    m0 = xb.scrape_metrics(BASE_URL)
    t_start = time.time()
    res = xb.stream_chat(
        BASE_URL, MODEL, msgs, max_out,
        temperature=float(samp.get("temperature", 0.3)),
        seed=7, thinking=think,
        extra={"top_p": float(samp.get("top_p", 0.9))},
        timeout=1800,
    )
    t_end = time.time()
    m1 = xb.scrape_metrics(BASE_URL)
    d = xb.metric_delta(m0, m1)
    drafts = d.get("xe_serve_spec_drafted_tokens_total", 0.0)
    accepts = d.get("xe_serve_spec_accepted_tokens_total", 0.0)
    gen = d.get("xe_serve_generation_tokens_total", 0.0)
    pre_tok = d.get("xe_serve_prefill_tokens_total", 0.0)
    pre_s = d.get("xe_serve_prefill_seconds_total", 0.0)
    dec_s = d.get("xe_serve_decode_seconds_total", 0.0)
    tm = res.get("timings") or {}
    usage = res.get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        cached = tm.get("cache_n")
    thinking_tokens = res.get("reasoning_tokens")
    if thinking_tokens is not None:
        thinking_source = "usage"
    else:
        rchars = res.get("reasoning_chars") or 0
        thinking_tokens = int(round(rchars / THINK_CHARS_PER_TOKEN)) if rchars else 0
        thinking_source = "char_estimate" if rchars else "none"
    energy = [(s["t"], s["energy_uj"]) for s in list(gpu.samples)
              if s["energy_uj"] is not None and t_start <= s["t"] <= t_end]
    watts = None
    if len(energy) > 1 and energy[-1][0] > energy[0][0]:
        watts = (energy[-1][1] - energy[0][1]) / 1e6 / (energy[-1][0] - energy[0][0])
    rec = {
        "ok": res.get("ok", False),
        "error": res.get("error"),
        "ttft_s": res.get("ttft_s"),
        "wall_s": res.get("wall_s"),
        "itt_p50_ms": res.get("itt_p50_ms"),
        "itt_p99_ms": res.get("itt_p99_ms"),
        "itt_max_ms": res.get("itt_max_ms"),
        "out_tokens": res.get("out_tokens"),
        "output_tokens": res.get("out_tokens"),
        "thinking_tokens": thinking_tokens,
        "thinking_tokens_source": thinking_source,
        "thinking_chars": res.get("reasoning_chars"),
        "content_chars": res.get("content_chars"),
        "cache_status": tm.get("cache_status"),
        "cached_tokens": cached,
        "client_decode_tps": res.get("client_decode_tps"),
        "usage": res.get("usage"),
        "engine": {
            "gen_tokens": gen,
            "prefill_tokens": pre_tok,
            "prefill_tps": (pre_tok / pre_s) if pre_s else None,
            "decode_tps": (d.get("xe_serve_decode_tokens_total", 0) / dec_s) if dec_s else None,
            "drafts": drafts,
            "accepts": accepts,
            "accept_rate": (accepts / drafts) if drafts else None,
            "drafts_per_token": (drafts / gen) if gen else None,
            "cached_tokens": d.get("xe_serve_cached_tokens_total", 0.0),
            "failed": d.get("xe_serve_requests_failed_total", 0.0),
            "kv_exhausted": d.get("xe_serve_kv_pool_exhausted_total", 0.0),
        },
        "watts": watts,
        "spec_accept_rate": tm.get("spec_accept_rate"),
    }
    return rec


def run_batch(cases, rep, tag, max_out, gpu):
    """Send a whole batch at once (real fleet concurrency) and collect per-request rows."""
    rows = []
    m0 = xb.scrape_metrics(BASE_URL)
    t_start = time.time()
    lock = threading.Lock()

    def one(case):
        rec = run_case(case, rep, tag, max_out, gpu)
        with lock:
            rows.append({"case": case, "record": rec, "rep": rep})

    t0 = time.perf_counter()
    ths = [threading.Thread(target=one, args=(c,)) for c in cases]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = time.perf_counter() - t0
    m1 = xb.scrape_metrics(BASE_URL)
    d = xb.metric_delta(m0, m1)
    gen = d.get("xe_serve_generation_tokens_total", 0.0)
    dec_s = d.get("xe_serve_decode_seconds_total", 0.0)
    pre_tok = d.get("xe_serve_prefill_tokens_total", 0.0)
    pre_s = d.get("xe_serve_prefill_seconds_total", 0.0)
    batch = {
        "wall_s": wall,
        "n": len(rows),
        "engine_prefill_tps": (pre_tok / pre_s) if pre_s else None,
        "engine_decode_tps_aggregate": (gen / dec_s) if dec_s else None,
        "engine_decode_tps_per_stream": (gen / dec_s / len(rows)) if dec_s else None,
        "kv_exhausted": d.get("xe_serve_kv_pool_exhausted_total", 0.0),
        "failed": d.get("xe_serve_requests_failed_total", 0.0),
        "t_start": t_start,
    }
    return rows, batch


def pctl(vals, q):
    s = sorted(v for v in vals if v is not None)
    if not s:
        return None
    i = min(len(s) - 1, max(0, int(round(q / 100.0 * (len(s) - 1)))))
    return s[i]


def aggregate(records):
    """per-kind and weighted aggregates over successful cases."""
    ok = [r for r in records if r["record"]["ok"]]
    out = {"n_ok": len(ok), "n_fail": len(records) - len(ok)}
    dec = [r for r in ok if r["record"]["client_decode_tps"]]
    if not dec:
        return out
    wsum = sum(r["case"]["case_weight"] for r in dec) or 1.0
    out["weighted_decode_tps"] = sum(
        r["case"]["case_weight"] * r["record"]["client_decode_tps"] for r in dec) / wsum
    tw = [r for r in ok if r["record"]["ttft_s"]]
    if tw:
        w2 = sum(r["case"]["case_weight"] for r in tw) or 1.0
        out["weighted_ttft_s"] = sum(r["case"]["case_weight"] * r["record"]["ttft_s"] for r in tw) / w2
        out["weighted_itt_p99_ms"] = sum(
            r["case"]["case_weight"] * (r["record"]["itt_p99_ms"] or 0) for r in tw) / w2
    acc = [r for r in ok if r["record"]["engine"]["accept_rate"]]
    if acc:
        w3 = sum(r["case"]["case_weight"] for r in acc) or 1.0
        out["weighted_accept_rate"] = sum(
            r["case"]["case_weight"] * r["record"]["engine"]["accept_rate"] for r in acc) / w3
        out["weighted_drafts_per_token"] = sum(
            r["case"]["case_weight"] * (r["record"]["engine"]["drafts_per_token"] or 0) for r in acc) / w3
    w4 = [r["record"]["watts"] for r in ok if r["record"]["watts"]]
    if w4:
        out["mean_watts"] = sum(w4) / len(w4)
    for label, key in (("by_kind", "kind"), ("by_bucket", "bucket")):
        table = {}
        for grp in sorted({r["case"][key] for r in dec}):
            rows = [r for r in dec if r["case"][key] == grp]
            table[grp] = {
                "n": len(rows),
                "decode_tps": pctl([r["record"]["client_decode_tps"] for r in rows], 50),
                "ttft_s": pctl([r["record"]["ttft_s"] for r in rows], 50),
                "accept_rate": pctl([r["record"]["engine"]["accept_rate"] for r in rows], 50),
                "itt_p99_ms": pctl([r["record"]["itt_p99_ms"] for r in rows], 50),
                "drafts_per_token": pctl([r["record"]["engine"]["drafts_per_token"] for r in rows], 50),
            }
        out[label] = table
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="night-replay")
    ap.add_argument("--cases-file", default=CASES)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--max-out", type=int, default=192)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--buckets", default="")
    ap.add_argument("--kinds", default="")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    buckets = [b for b in args.buckets.split(",") if b] or None
    kinds = [k for k in args.kinds.split(",") if k] or None
    doc, cases = load_cases(args.cases_file, buckets, kinds, args.limit or None)
    print(f"replay: {len(cases)} cases x {args.repeat} reps, max_out={args.max_out}, "
          f"sampling T={doc['sampling'].get('temperature')}/p={doc['sampling'].get('top_p')}")

    gpu = xb.GpuSampler()
    gpu.start()
    all_rows = []
    batches = []
    t0 = time.time()
    C = max(1, args.concurrency)
    try:
        for rep in range(args.repeat):
            i = 0
            while i < len(cases):
                group = cases[i:i + C]
                if C == 1:
                    rec = run_case(group[0], rep, args.tag, args.max_out, gpu)
                    rows, batch = [{"case": group[0], "record": rec, "rep": rep}], None
                else:
                    rows, batch = run_batch(group, rep, args.tag, args.max_out, gpu)
                    batches.append({"rep": rep, "start": i, **batch})
                all_rows.extend(rows)
                for row in rows:
                    case, rec = row["case"], row["record"]
                    line = {
                        "ts": time.time(),
                        "tag": args.tag,
                        "class": f"replay-{case['id']}",
                        "bucket": case["bucket"],
                        "kind": case["kind"],
                        "ctx_tokens": case["ctx_tokens"],
                        "case_weight": case["case_weight"],
                        "rep": rep,
                        "concurrency": C,
                        "batch_wall_s": (batch or {}).get("wall_s"),
                        "requests": [rec],
                    }
                    with open(args.out, "a") as f:
                        f.write(json.dumps(line) + "\n")
                    e = rec["engine"]
                    print(f"[{rep}.{case['id']:<32}] ctx={case['ctx_tokens']:>6} "
                          f"ttft={rec['ttft_s'] or 0:7.2f}s dec={rec['client_decode_tps'] or 0:6.1f} "
                          f"acc={100*(e['accept_rate'] or 0):5.1f}% d/tok={e['drafts_per_token'] or 0:.2f} "
                          f"think={rec['thinking_tokens'] or 0:5d}tok "
                          f"p99={rec['itt_p99_ms'] or 0:5.1f}ms {rec['watts'] or 0:5.1f}W", flush=True)
                if batch:
                    print(f"  batch wall={batch['wall_s']:.1f}s aggregate={batch['engine_decode_tps_aggregate']:.1f} "
                          f"t/s per-stream={batch['engine_decode_tps_per_stream']:.1f}", flush=True)
                i += C
    finally:
        gpu.stop()

    # second half is steady-state; report all rows and the last rep separately
    agg = aggregate(all_rows)
    agg_next = aggregate([r for r in all_rows if r["rep"] == args.repeat - 1]) if args.repeat > 1 else None
    summary = {
        "tag": args.tag,
        "elapsed_s": round(time.time() - t0, 1),
        "all_reps": agg,
        "last_rep": agg_next,
        "concurrency": C,
        "batches": batches,
        "gpu": gpu.summary(),
    }
    sp = f"{ROOT}/bench/replay-{args.tag}.json"
    with open(sp, "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "gpu"}, indent=1)[:2500])
    print(f"summary -> {sp}")


if __name__ == "__main__":
    main()
