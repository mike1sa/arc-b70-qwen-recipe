#!/usr/bin/env python3
"""Aggregate bench/results-xe.jsonl by (tag, class) and flag harness traps.

Read-only. Never prints the raw JSONL. Usage:
    python3 scripts/xe-results-stats.py [--json] [--tag-substr night-]

Per group (tag, class), pooled over runs:
  n        result records
  req      requests across those records
  dec      client decode t/s per request (mean / p50 / p90)
  ttft     mean of the per-run TTFT p50 (seconds)
  acc      engine spec_accept_rate, weighted by spec_drafted
  tbt99    mean of the per-run p99 inter-token gap (ms)
  watts    mean GPU power (W)
  cache    max cached share of prompt over runs (1.00 = fully warm)
  wall     mean batch_wall_s (the fleet's true completion time)
  C/ctx    concurrency / prompt tokens

Flags are printed separately. A cold run (bust_cache) with cache>1% is
reported as COLD-CACHE: it is not a clean cold measurement.
"""
import argparse
import collections
import json
import re
import statistics as st

# Harness hygiene (night-evidence audit traps #7/#8):
#   * K0 tags have spec_drafted=0, so they carry no acceptance signal. They
#     are excluded from acceptance means (detected by tag/variant name k0|mtp0,
#     or by a record where spec_drafted==0).
#   * Prefill-only classes (8 output tokens, or pf-/prefill in the name) are
#     excluded from per-request decode means; their decode is not steady state.
K0_RE = re.compile(r"(?:^|[-_])k0(?:$|[-_])|mtp0")

PATH = "bench/results-xe.jsonl"


def pctl(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def fmt(x, nd=2):
    return "-" if x != x else f"{x:.{nd}f}"


def is_k0(r):
    name = f"{r.get('tag', '')} {r.get('variant', '')}".lower()
    if K0_RE.search(name):
        return True
    return not (r.get("engine", {}).get("spec_drafted") or 0)


def is_prefill_only(r):
    cls = (r.get("class") or "").lower()
    if "prefill" in cls or cls.startswith("pf-"):
        return True
    mot = r.get("max_output_tokens")
    return mot is not None and int(mot) <= 16


def normalize(r):
    """Night replay records use a different schema: requests[] with nested engine.

    Synthesize the summary/engine/gpu fields the aggregator expects so both
    harness generations can be read together.
    """
    if r.get("summary") is not None or not r.get("requests"):
        return r
    qs = [q for q in r["requests"] if q.get("ok", True)]
    if not qs:
        return r
    eng = [q.get("engine", {}) for q in qs]
    ttfts = sorted(q.get("ttft_s", 0) for q in qs)
    itts = [q.get("itt_p99_ms", 0) for q in qs]
    walls = [q.get("wall_s", 0) for q in qs]
    drafted = sum(e.get("drafts", 0) for e in eng)
    accepted = sum(e.get("accepts", 0) for e in eng)
    r["summary"] = {
        "n_ok": len(qs),
        "n_fail": len(r["requests"]) - len(qs),
        "ttft_p50": pctl(ttfts, .5),
        "wall_p50": pctl(sorted(walls), .5),
        "itt_p99_ms_p50": pctl(sorted(itts), .5),
    }
    r["engine"] = {
        "prompt_tokens": sum(q.get("usage", {}).get("prompt_tokens", 0) for q in qs),
        "cached_tokens": sum(q.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0) for q in qs),
        "prefill_tokens": sum(e.get("prefill_tokens", 0) for e in eng),
        "decode_tokens": sum(e.get("gen_tokens", 0) for e in eng),
        "prefill_tps": st.mean([e.get("prefill_tps", 0) for e in eng]),
        "decode_tps": st.mean([e.get("decode_tps", 0) for e in eng]),
        "spec_drafted": drafted,
        "spec_accepted": accepted,
        "spec_accept_rate": accepted / drafted if drafted else 0.0,
        "failures": sum(e.get("failed", 0) for e in eng),
        "kv_pool_exhausted": sum(e.get("kv_exhausted", 0) for e in eng),
    }
    gpu = r.setdefault("gpu", {})
    if "power_w" not in gpu:
        w = [q["watts"] for q in qs if q.get("watts")]
        gpu["power_w"] = st.mean(w) if w else None
    r.setdefault("prompt_tokens_target", r.get("ctx_tokens"))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--tag-substr", default="")
    args = ap.parse_args()

    groups = collections.defaultdict(list)
    total = 0
    for line in open(PATH):
        line = line.strip()
        if not line:
            continue
        r = normalize(json.loads(line))
        total += 1
        if args.tag_substr and args.tag_substr not in r.get("tag", ""):
            continue
        groups[(r.get("tag"), r.get("class"))].append(r)

    rows, flags = [], []
    for (tag, cls), rs in sorted(groups.items()):
        decs, ttfts, tbt99s, watts, walls = [], [], [], [], []
        n_req = n_fail = 0
        acc_num = acc_den = 0.0
        accs, ptargets, concs = [], set(), set()
        max_cache = 0.0
        kv_exh = 0
        excluded_acc = excluded_dec = 0
        for r in rs:
            s, e = r.get("summary", {}), r.get("engine", {})
            n_req += s.get("n_ok", len(r.get("requests", []))) + s.get("n_fail", 0)
            n_fail += s.get("n_fail", 0) + int(e.get("failures", 0) or 0)
            n_fail += sum(1 for q in r.get("requests", []) if not q.get("ok", True))
            prefill_only = is_prefill_only(r)
            for q in r.get("requests", []):
                if prefill_only:
                    if q.get("client_decode_tps"):
                        excluded_dec += 1
                elif q.get("client_decode_tps"):
                    decs.append(q["client_decode_tps"])
            if s.get("ttft_p50") is not None:
                ttfts.append(s["ttft_p50"])
            if s.get("itt_p99_ms_p50") is not None:
                tbt99s.append(s["itt_p99_ms_p50"])
            if s.get("wall_p50") is not None:
                walls.append(r.get("batch_wall_s", s["wall_p50"]))
            if e.get("spec_drafted"):
                if is_k0(r):
                    excluded_acc += 1
                else:
                    acc_num += e.get("spec_accepted", 0.0)
                    acc_den += e.get("spec_drafted", 0.0)
                    accs.append(e.get("spec_accept_rate", 0.0))
            if r.get("gpu", {}).get("power_w"):
                watts.append(r["gpu"]["power_w"])
            ptargets.add(r.get("prompt_tokens_target"))
            concs.add(r.get("concurrency"))
            kv_exh += int(e.get("kv_pool_exhausted", 0) or 0)
            frac = e.get("cached_tokens", 0) / max(e.get("prompt_tokens", 1), 1)
            max_cache = max(max_cache, frac)
            # fleet-* legitimately share ~8K of an 83K prompt (2-10% cache).
            # >15% on a "cold" run means identical prompt bodies, not a prefix.
            if r.get("bust_cache") and frac > 0.01:
                if frac > 0.15:
                    flags.append(f"COLD-CACHE {tag}/{cls}: cache={frac:.0%} on a bust_cache run "
                                 f"(ttft={s.get('ttft_p50', 0):.2f}s)")
                elif not cls.startswith("fleet"):
                    flags.append(f"COLD-CACHE-MINOR {tag}/{cls}: cache={frac:.1%} on a bust_cache "
                                 f"run (ttft={s.get('ttft_p50', 0):.2f}s)")
            if (r.get("prompt_tokens_target") or 0) >= 32768 and \
               (s.get("ttft_p50") or 99) < 1.0:
                kind = "COLD" if r.get("bust_cache") else "warm"
                flags.append(f"TTFT<1s-LONG-{kind} {tag}/{cls}: ttft_p50="
                             f"{s.get('ttft_p50'):.3f}s on {r.get('prompt_tokens_target')} tok")
        row = dict(tag=tag, cls=cls, n=len(rs), req=n_req, fail=n_fail,
                   dec_mean=st.mean(decs) if decs else float("nan"),
                   dec_p50=pctl(decs, .5), dec_p90=pctl(decs, .9),
                   ttft=st.mean(ttfts) if ttfts else float("nan"),
                   acc=acc_num / acc_den if acc_den else float("nan"),
                   acc_min=min(accs) if accs else float("nan"),
                   acc_max=max(accs) if accs else float("nan"),
                   tbt99=st.mean(tbt99s) if tbt99s else float("nan"),
                   watts=st.mean(watts) if watts else float("nan"),
                   cache=max_cache, wall=st.mean(walls) if walls else float("nan"),
                   ptok=sorted(x for x in ptargets if x is not None),
                   conc=sorted(x for x in concs if x is not None))
        rows.append(row)
        if excluded_acc:
            flags.append(f"EXCLUDED-K0 {tag}/{cls}: {excluded_acc} record(s) omitted from acceptance mean")
        if excluded_dec:
            flags.append(f"EXCLUDED-PREFILL {tag}/{cls}: {excluded_dec} request(s) omitted from decode mean")
        if n_fail:
            flags.append(f"FAIL {tag}/{cls}: {n_fail} failed requests")
        if kv_exh:
            flags.append(f"KV-POOL {tag}/{cls}: kv_pool_exhausted={kv_exh}")
        if row["acc"] == row["acc"] and (row["acc"] < 0.30 or row["acc"] > 0.995):
            flags.append(f"ACC-ANOMALY {tag}/{cls}: acc={row['acc']:.3f} "
                         f"(runs {row['acc_min']:.3f}..{row['acc_max']:.3f})")
        if len(accs) > 1 and max(accs) - min(accs) > 0.15:
            flags.append(f"ACC-SPREAD {tag}/{cls}: runs {min(accs):.3f}..{max(accs):.3f}")
        if tag and tag.startswith("night-"):
            flags.append(f"NIGHT {tag}/{cls}: overnight data present")

    if args.json:
        print(json.dumps(dict(total_records=total, groups=rows, flags=flags), indent=1))
        return

    hdr = (f"{'tag':16} {'class':20} {'n':>2} {'req':>4} {'fail':>4} "
           f"{'dec_mean':>8} {'dec_p50':>7} {'dec_p90':>7} {'ttft':>7} "
           f"{'acc':>5} {'tbt99':>7} {'watts':>5} {'cache':>5} {'wall':>7} {'ctx':>7} {'C':>3}")
    print(f"# rows={total}  groups={len(rows)}  source={PATH}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['tag'][:16]:16} {r['cls'][:20]:20} {r['n']:>2} {r['req']:>4} {r['fail']:>4} "
              f"{fmt(r['dec_mean']):>8} {fmt(r['dec_p50']):>7} {fmt(r['dec_p90']):>7} "
              f"{fmt(r['ttft'],3):>7} {fmt(r['acc'],3):>5} {fmt(r['tbt99'],1):>7} "
              f"{fmt(r['watts'],0):>5} {r['cache']*100:4.0f}% {fmt(r['wall'],1):>7} "
              f"{','.join(map(str,r['ptok']))[:7]:>7} {','.join(map(str,r['conc']))[:3]:>3}")
    print("\n## flags")
    if not flags:
        print("(none)")
    for f in flags:
        print("-", f)


if __name__ == "__main__":
    main()
