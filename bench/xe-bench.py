#!/usr/bin/env python3
"""Reproducible benchmark harness for xe-serve (:8090) on the Arc Pro B70.

Measures, per workload class:
  - client TTFT (time to first streamed token)
  - engine-side prefill/decode accounting from /metrics deltas
    (true prefill t/s and decode t/s, including speculative acceptance)
  - per-request decode t/s from the final usage timings block
  - GPU telemetry sampled from xe sysfs during the run

Design notes:
  * /metrics is the source of truth for engine work: prompt tokens, cached
    tokens, prefill tokens/seconds, decode tokens/seconds, spec drafted/accepted.
  * Prompt construction is deterministic; a random nonce is prepended when
    --bust-cache is used so TTFT tests are not served from the prefix cache.
  * Concurrency is real: one thread per in-flight request.
  * Results append to a JSONL file; one record per (class, repeat).

Usage:
  xe-bench.py --tag baseline --classes all --repeat 3 --out bench/results-xe.jsonl
  xe-bench.py --tag mtp2 --classes decode,conc --bust-cache
"""
import argparse
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

DEFAULT_URL = "http://127.0.0.1:8090"
DEFAULT_MODEL = "qwen4-35b-a3b-xebit4.9"
CODE_FILLER = (
    "def process_batch(items, cfg):\n"
    "    results = []\n"
    "    for it in items:\n"
    "        key = it.get('id', 0) % cfg.shards\n"
    "        if key not in results: results[key] = []\n"
    "        results[key].append({'id': it['id'], 'ok': True, 'ms': 0})\n"
    "    return results\n\n"
)
FILLER = (
    "The quick brown fox jumps over the lazy dog while the engineer measures "
    "memory bandwidth, cache hit rates and speculative acceptance on the GPU. "
)

# ---------------------------------------------------------------- GPU telemetry
class GpuSampler(threading.Thread):
    def __init__(self, period=0.25):
        super().__init__(daemon=True)
        self.period = period
        self.stop_evt = threading.Event()
        self.samples = []
        self.paths = self._discover()

    @staticmethod
    def _discover():
        p = {}
        for card in os.listdir("/sys/class/drm"):
            dev = f"/sys/class/drm/{card}/device"
            drv = os.path.realpath(dev + "/driver")
            if not drv.endswith("xe"):
                continue
            p["freq_act"] = f"{dev}/tile0/gt0/freq0/act_freq"
            hm = dev + "/hwmon"
            if os.path.isdir(hm):
                for h in os.listdir(hm):
                    base = f"{hm}/{h}"
                    for f, key in (("temp2_input", "temp_gpu"), ("temp3_input", "temp_vram"),
                                   ("power1_cap", "power_cap"), ("fan1_input", "fan"),
                                   ("energy1_input", "energy_uj")):
                        if os.path.exists(f"{base}/{f}"):
                            p[key] = f"{base}/{f}"
            p["energy"] = None
            return p
        return p

    def _read(self, key):
        path = self.paths.get(key)
        if not path:
            return None
        try:
            with open(path) as f:
                v = f.read().strip()
            return int(v)
        except Exception:
            return None

    def run(self):
        while not self.stop_evt.is_set():
            self.samples.append({
                "t": time.time(),
                "freq": self._read("freq_act"),
                "temp_gpu": self._read("temp_gpu"),
                "temp_vram": self._read("temp_vram"),
                "fan": self._read("fan"),
                "energy_uj": self._read("energy_uj"),
            })
            self.stop_evt.wait(self.period)

    def stop(self):
        self.stop_evt.set()
        self.join(timeout=2)

    def summary(self):
        def col(k):
            return [s[k] for s in self.samples if s[k] is not None]
        out = {}
        for k in ("freq", "temp_gpu", "temp_vram", "fan"):
            vals = col(k)
            if vals:
                vals_sorted = sorted(vals)
                out[k] = {
                    "min": min(vals),
                    "p50": vals_sorted[len(vals_sorted) // 2],
                    "max": max(vals),
                    "n": len(vals),
                }
        e = [s["energy_uj"] for s in self.samples if s["energy_uj"] is not None]
        t = [s["t"] for s in self.samples if s["energy_uj"] is not None]
        if len(e) > 1 and t[-1] > t[0]:
            out["power_w"] = (e[-1] - e[0]) / 1e6 / (t[-1] - t[0])
        return out


# ------------------------------------------------------------------- metrics IO
METRIC_KEYS = (
    "xe_serve_prompt_tokens_total",
    "xe_serve_cached_tokens_total",
    "xe_serve_prefill_tokens_total",
    "xe_serve_generation_tokens_total",
    "xe_serve_decode_tokens_total",
    "xe_serve_prefill_seconds_total",
    "xe_serve_decode_seconds_total",
    "xe_serve_spec_drafted_tokens_total",
    "xe_serve_spec_accepted_tokens_total",
    "xe_serve_num_requests_running",
    "xe_serve_requests_failed_total",
    "xe_serve_kv_pool_exhausted_total",
    "xe_serve_prefix_cache_hits_total",
)


def scrape_metrics(base_url, timeout=5):
    try:
        with urllib.request.urlopen(base_url + "/metrics", timeout=timeout) as r:
            text = r.read().decode("utf-8", "replace")
    except Exception as e:
        return {"error": str(e)}
    vals = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        m = re.match(r"^([a-zA-Z0-9_:]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
        if not m:
            continue
        name, labels, v = m.group(1), m.group(2) or "", m.group(3)
        if name not in METRIC_KEYS:
            continue
        key = name
        if labels:
            key += labels
        try:
            vals[key] = vals.get(key, 0.0) + float(v)
        except ValueError:
            pass
    return vals


def metric_delta(a, b):
    d = {}
    for k, v in b.items():
        if k in a and isinstance(v, (int, float)):
            d[k] = v - a[k]
    return d


# --------------------------------------------------------------- prompt builder
CHARS_PER_TOKEN = 5.57      # calibrated on prose filler against usage.prompt_tokens
CHARS_PER_TOKEN_CODE = 3.21 # code filler tokenizes denser

def build_prompt(target_tokens, tag="", kind="prose"):
    """Approximate a token count; factor calibrated empirically (filler ~5.57 chars/token)."""
    factor = CHARS_PER_TOKEN_CODE if kind == "code" else CHARS_PER_TOKEN
    target_chars = max(16, int(target_tokens * factor))
    filler = CODE_FILLER if kind == "code" else FILLER
    body = (filler * (target_chars // len(filler) + 2))[:target_chars]
    if tag:
        body = f"[{tag}]\n" + body
    return body


# ------------------------------------------------------------------ HTTP client
def stream_chat(base_url, model, messages, max_tokens, temperature=0.0,
                seed=7, thinking=None, extra=None, timeout=1800, omit_max_tokens=False):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if omit_max_tokens:
        payload.pop("max_tokens", None)
    if thinking is not None:
        if isinstance(thinking, str):
            # pi sends a thinking level; xe-serve maps it to reasoning_effort
            payload["reasoning_effort"] = thinking
        else:
            payload["chat_template_kwargs"] = {"enable_thinking": bool(thinking)}
    if extra:
        payload.update(extra)
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        base_url + "/v1/chat/completions", data=data,
        headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    first = None
    chunks = 0
    usage = None
    timings = None
    event_times = []
    reasoning_chunks = content_chunks = 0
    reasoning_chars = content_chars = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            buf = b""
            while True:
                raw = resp.readline()
                if not raw:
                    break
                buf += raw
                if not buf.endswith(b"\n"):
                    continue
                line, buf = buf.strip(), b""
                if not line.startswith(b"data:"):
                    continue
                payload_s = line[5:].strip()
                if payload_s == b"[DONE]":
                    break
                try:
                    obj = json.loads(payload_s)
                except json.JSONDecodeError:
                    continue
                ch = obj.get("choices") or []
                if ch:
                    delta = ch[0].get("delta") or {}
                    rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if rc:
                        reasoning_chunks += 1
                        reasoning_chars += len(rc)
                        txt = rc
                    else:
                        txt = delta.get("content") or ""
                        if txt:
                            content_chunks += 1
                            content_chars += len(txt)
                    if txt:
                        now = time.perf_counter()
                        if first is None:
                            first = now
                        chunks += 1
                        event_times.append(now)
                if obj.get("usage"):
                    usage = obj["usage"]
                if obj.get("timings"):
                    timings = obj["timings"]
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}",
                "wall_s": time.perf_counter() - t0}
    end = time.perf_counter()
    gaps = [(b - a) * 1000.0 for a, b in zip(event_times, event_times[1:])]
    decode_s = (end - first) if first is not None else None
    out_tokens = (usage or {}).get("completion_tokens") or chunks
    reasoning_tokens = None
    if usage:
        reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if reasoning_tokens is None:
            reasoning_tokens = usage.get("reasoning_tokens")
    return {
        "ok": True,
        "wall_s": end - t0,
        "ttft_s": (first - t0) if first is not None else None,
        "decode_window_s": decode_s,
        "out_tokens": out_tokens,
        "client_decode_tps": ((out_tokens - 1) / decode_s) if decode_s and out_tokens else None,
        "usage": usage,
        "timings": timings,
        "reasoning_tokens": reasoning_tokens,
        "reasoning_chunks": reasoning_chunks,
        "reasoning_chars": reasoning_chars,
        "content_chunks": content_chunks,
        "content_chars": content_chars,
        "first_chunk_gap_ms": gaps[0] if gaps else None,
        "itt_p50_ms": pct(gaps, 50),
        "itt_p99_ms": pct(gaps, 99),
        "itt_max_ms": max(gaps) if gaps else None,
    }


def pct(vals, p):
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def mean_sd(vals):
    """Sample mean and SD (ddof=1); SD is 0.0 for n=1, None for n=0."""
    n = len(vals)
    if not n:
        return None, None
    mean = sum(vals) / n
    if n == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    return mean, var ** 0.5


def summarize(results):
    ok = [r for r in results if r.get("ok")]
    fails = [r for r in results if not r.get("ok")]
    ttfts = [r["ttft_s"] for r in ok if r.get("ttft_s") is not None]
    walls = [r["wall_s"] for r in ok]
    ctps = [r["client_decode_tps"] for r in ok if r.get("client_decode_tps")]
    itt99 = [r["itt_p99_ms"] for r in ok if r.get("itt_p99_ms")]
    etps = [r["engine_decode_tps"] for r in ok if r.get("engine_decode_tps")]
    ptps = [r["engine_prefill_tps"] for r in ok if r.get("engine_prefill_tps")]
    return {
        "n_ok": len(ok), "n_fail": len(fails),
        "ttft_p50": pct(ttfts, 50), "ttft_p90": pct(ttfts, 90),
        # wall_p50 is the per-request wall median. Fleet/slot comparisons must
        # use record["batch_wall_s"], not this field.
        "wall_p50": pct(walls, 50), "wall_p90": pct(walls, 90),
        "wall_p50_per_request": pct(walls, 50),
        "wall_note": "wall_p50 is per-request; use batch_wall_s for fleet wall",
        "client_decode_tps_p50": pct(ctps, 50), "client_decode_tps_p90": pct(ctps, 90),
        "engine_decode_tps_p50": pct(etps, 50),
        "engine_prefill_tps_p50": pct(ptps, 50),
        "itt_p99_ms_p50": pct(itt99, 50),
        "itt_p99_ms_max": max(itt99) if itt99 else None,
        "errors": [r.get("error") for r in fails][:3],
    }


# ----------------------------------------------------------------------- driver
def load_classes(path):
    with open(path) as f:
        return json.load(f)


def run_class(cls, args, repetition):
    base = args.url
    model = args.model
    name = cls["name"]
    prompt_tokens = cls["prompt_tokens"]
    max_out = cls["max_output_tokens"]
    conc = int(cls.get("concurrency", 1))
    reps = int(cls.get("requests", conc))
    thinking = cls.get("thinking")
    extra = cls.get("extra")

    sampler = GpuSampler()
    sampler.start()
    m0 = scrape_metrics(base)
    t0 = time.perf_counter()

    # Every request gets a unique body by default, so queued requests cannot
    # hit each other's prefix cache (audit trap #2). Classes that explicitly
    # declare shared_prefix_tokens keep that prefix shared within a batch and
    # diverge only in the per-request suffix, as real agent fleets do.
    batch_nonce = f"batch-{random.getrandbits(64):016x}" if args.bust_cache else ""
    kind = cls.get("prompt_kind", "prose")
    shared = int(cls.get("shared_prefix_tokens") or 0)
    shared_text = build_prompt(shared, tag=f"{name}/{batch_nonce}", kind=kind) if shared else ""

    def one(i):
        req_nonce = f"r{i}-{random.getrandbits(64):016x}"
        if shared:
            # Realistic agent fleet: identical system/tools prefix, divergent per-request body.
            body_tokens = max(16, prompt_tokens - shared)
            uniq = build_prompt(body_tokens, tag=f"req-{i}-{req_nonce}", kind=kind)
            prompt = shared_text + "\n" + uniq
        else:
            prompt = build_prompt(prompt_tokens, tag=f"{name}/{req_nonce}", kind=kind)
        instruction = cls.get("instruction") or (
            "Reply with a detailed technical analysis of the procedure described above, "
            "in continuous prose, at least 400 words.")
        msg = [{"role": "user", "content": prompt + f"\n\nRequest id {i}. {instruction}"}]
        mt = cls.get("long_output_tokens") if (i == 0 and cls.get("long_output_tokens")) else max_out
        r = stream_chat(base, model, msg, mt, thinking=thinking, extra=extra,
                        omit_max_tokens=bool(cls.get("omit_max_tokens")))
        r["index"] = i
        return r

    with ThreadPoolExecutor(max_workers=conc) as ex:
        results = list(ex.map(one, range(reps)))
    wall = time.perf_counter() - t0
    m1 = scrape_metrics(base)
    sampler.stop()
    delta = metric_delta(m0, m1)

    prefill_s = delta.get("xe_serve_prefill_seconds_total")
    decode_s = delta.get("xe_serve_decode_seconds_total")
    prefill_tok = delta.get("xe_serve_prefill_tokens_total")
    decode_tok = delta.get("xe_serve_decode_tokens_total")
    drafted = delta.get("xe_serve_spec_drafted_tokens_total")
    accepted = delta.get("xe_serve_spec_accepted_tokens_total")
    for r in results:
        r["engine_prefill_tps"] = (prefill_tok / prefill_s) if prefill_s else None
        r["engine_decode_tps"] = (decode_tok / decode_s) if decode_s else None
        usage = r.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if cached is None:
            cached = (r.get("timings") or {}).get("cache_n")
        r["cached_tokens"] = cached
        r["cache_status"] = (r.get("timings") or {}).get("cache_status")

    # Cold classes must prove they are cold per request, not just per batch.
    # A violation marks the record contaminated but never aborts the sweep.
    cold_class = bool(args.bust_cache) or "cold" in name.lower()
    # Strict cold arms must be 0 cached / status miss. Classes that explicitly
    # declare shared_prefix_tokens are allowed to reuse exactly that prefix
    # (the class design), but not more; only body reuse is contamination.
    cold_mode = "shared_prefix" if shared else "strict"
    violations = []
    if cold_class:
        for r in results:
            if not r.get("ok"):
                continue
            cached = r.get("cached_tokens") or 0
            status = r.get("cache_status")
            if shared:
                bad = cached > shared
            else:
                bad = cached != 0 or (status is not None and status != "miss")
            if bad:
                violations.append({
                    "index": r.get("index"),
                    "cached_tokens": cached,
                    "cache_status": status,
                    "shared_prefix_limit": shared if shared else None,
                    "ttft_s": r.get("ttft_s"),
                })

    ttft_vals = [r["ttft_s"] for r in results
                 if r.get("ok") and r.get("ttft_s") is not None]
    ttft_mean, ttft_sd = mean_sd(ttft_vals)
    ttft_stats = {
        "n": len(ttft_vals),
        "mean_s": ttft_mean,
        "sd_s": ttft_sd,
        "values_s": ttft_vals,
    }

    rec = {
        "ts": time.time(),
        "tag": args.tag,
        "class": name,
        "rep": repetition,
        "concurrency": conc,
        "requests": reps,
        "prompt_tokens_target": prompt_tokens,
        "max_output_tokens": max_out,
        "bust_cache": bool(args.bust_cache),
        "cold_class": cold_class,
        "cold_assert_mode": cold_mode if cold_class else None,
        "contaminated": bool(violations),
        "cache_violations": violations,
        "batch_wall_s": wall,
        "ttft_stats": ttft_stats,
        "cold_ttft": ttft_stats if cold_class else None,
        "engine": {
            "prompt_tokens": delta.get("xe_serve_prompt_tokens_total"),
            "cached_tokens": delta.get("xe_serve_cached_tokens_total"),
            "prefill_tokens": prefill_tok,
            "decode_tokens": decode_tok,
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "spec_drafted": drafted,
            "spec_accepted": accepted,
            "spec_accept_rate": (accepted / drafted) if drafted else None,
            "prefill_tps": (prefill_tok / prefill_s) if prefill_s else None,
            "decode_tps": (decode_tok / decode_s) if decode_s else None,
            "failures": delta.get("xe_serve_requests_failed_total", 0),
            "kv_pool_exhausted": delta.get("xe_serve_kv_pool_exhausted_total", 0),
        },
        "summary": summarize(results),
        "gpu": sampler.summary(),
        "requests": results,
    }
    if violations:
        print(f"WARNING: {args.tag}/{name} rep{repetition} cold-class cache violation "
              f"({len(violations)}/{len(results)} requests): "
              f"cached={[v['cached_tokens'] for v in violations][:6]} "
              f"status={[v['cache_status'] for v in violations][:6]} "
              f"-> contaminated=true", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--classes-file", default=os.path.join(os.path.dirname(__file__), "bench-classes.json"))
    ap.add_argument("--classes", default="all", help="comma list of class names, or 'all'")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--bust-cache", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results-xe.jsonl"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    classes = load_classes(args.classes_file)
    if args.classes != "all":
        want = {c.strip() for c in args.classes.split(",") if c.strip()}
        classes = [c for c in classes if c["name"] in want]
        missing = want - {c["name"] for c in classes}
        if missing:
            sys.exit(f"unknown classes: {sorted(missing)}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    print(f"tag={args.tag} classes={[c['name'] for c in classes]} repeats={args.repeat}")
    for rep in range(args.repeat):
        for cls in classes:
            rec = run_class(cls, args, rep)
            with open(args.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            s = rec["summary"]
            e = rec["engine"]
            sd = rec["ttft_stats"]["sd_s"]
            sd_s = f"sd={round(sd, 2)}s " if sd is not None else ""
            wall_field = (f"batch_wall={round(rec['batch_wall_s'], 2)}s"
                          if rec["concurrency"] > 1 else
                          f"wall={round(rec['batch_wall_s'], 2)}s")
            line = (f"{args.tag:18s} {cls['name']:24s} rep{rep} "
                    f"ttft50={s['ttft_p50'] if s['ttft_p50'] is None else round(s['ttft_p50'], 2)}s "
                    f"{sd_s}"
                    f"pf={None if not e['prefill_tps'] else round(e['prefill_tps'], 1)}t/s "
                    f"dec={None if not e['decode_tps'] else round(e['decode_tps'], 1)}t/s "
                    f"cli={None if not s['client_decode_tps_p50'] else round(s['client_decode_tps_p50'], 1)}t/s "
                    f"acc={None if e['spec_accept_rate'] is None else round(100 * e['spec_accept_rate'], 1)}% "
                    f"tbt99={None if s['itt_p99_ms_p50'] is None else round(s['itt_p99_ms_p50'])}ms "
                    f"fail={s['n_fail']} {wall_field}")
            if rec["contaminated"]:
                line += " CONTAMINATED"
            if not args.quiet:
                print(line, flush=True)


if __name__ == "__main__":
    main()
