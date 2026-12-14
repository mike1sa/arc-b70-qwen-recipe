#!/usr/bin/env python3
"""Decision table for the 2026-12-14 overnight tuning, from raw records.

Pools both reps of every case, weights each request by the case_weight that the
replay sampler assigned (pi-traffic bucket weight / cases in bucket). Prints one
row per (engine, K, cell) plus the rep-level spread (min/max of the per-rep
weighted decode) as a significance sanity check.

Cells:
  C1   full corpus, concurrency 1   (all 32 cases, 5 buckets)
  C6L  long, concurrency 6          (32-93k + 93-200k, 18 cases)
  C6S  short, concurrency 6         (lt8k + 8-32k, 10 cases)

Read-only. Usage: python3 scripts/night-decision-table.py [--json]
"""
import collections
import json
import sys

PATH = "/home/game/intel/bench/results-xe.jsonl"
LONG = ("32-93k", "93-200k")
SHORT = ("lt8k", "8-32k")

# engine label -> tag prefix, per cell
ROWS = [
    # (label, C1 tags, C6L tag, C6S tag)
    ("v14-K1", ["night-replay-night-k1"], "night-c6-night-k1", "night-c6s-night-k1"),
    ("v14-K2", ["night-replay-night-k2"], "night-c6-night-k2", "night-c6s-night-k2"),
    # v14-K3 C1 has no variant.py run: tag night-replay-k3 is the transient
    # v0.14.1 --mtp-k 3 engine measured in the first night session (same nonce
    # discipline, rep 0 cold / rep 1 steady). Flagged in the report.
    ("v14-K3", ["night-replay-k3"], "night-c6-night-k3", "night-c6s-night-k3"),
    ("rc2-K1", ["night-rc2-k1"], "night-c6-rc2-k1", "night-c6s-rc2-k1"),
    ("rc2-K2", ["night-rc2-k2"], "night-c6-rc2-k2", "night-c6s-rc2-k2"),
    ("rc2-K3", ["night-rc2-k3"], "night-c6-rc2-k3", "night-c6s-rc2-k3"),
    ("rc2-K3+GDN", ["night-gdn-c1", "night-gdn-c1s"], "night-gdn-c6", "night-gdn-c6s"),
    ("rc2-K3+GDN(nobud)", ["night-nobud-c1"], None, None),
    ("rc2-K3+dsp4", None, "night-dsp4-c6", "night-dsp4-c6s"),
]

recs = [json.loads(l) for l in open(PATH) if l.strip()]
by_tag = collections.defaultdict(list)
for r in recs:
    by_tag[r.get("tag", "")].append(r)


def collect(tags, buckets=None):
    out = []
    for t in tags:
        for rec in by_tag.get(t, []):
            if buckets is not None and rec.get("bucket") not in buckets:
                continue
            out.append(rec)
    return out


def items(recs_):
    """(weight, request) for every ok request; unweighted fallback = 1."""
    for rec in recs_:
        w = rec.get("case_weight", 1.0) or 1.0
        for r in rec.get("requests", []):
            if r.get("ok"):
                yield w, r, rec


def wmean(pairs):
    tw = sum(w for w, v in pairs)
    return sum(w * v for w, v in pairs) / tw if tw else float("nan")


def summary(recs_):
    it = list(items(recs_))
    if not it:
        return None
    dec = wmean([(w, r["client_decode_tps"]) for w, r, _ in it])
    ttft = wmean([(w, r["ttft_s"]) for w, r, _ in it])
    p99 = wmean([(w, r["itt_p99_ms"]) for w, r, _ in it])
    # acceptance weighted by drafts actually submitted (0-draft records excluded)
    accd = [(w, r["engine"]["accept_rate"]) for w, r, _ in it
            if (r.get("engine", {}).get("drafts") or 0) > 0]
    acc = wmean(accd) if accd else float("nan")
    # rep-level weighted decode
    per_rep = collections.defaultdict(list)
    for w, r, rec in it:
        per_rep[rec.get("rep", 0)].append((w, r["client_decode_tps"]))
    reps = sorted(per_rep)
    rep_vals = {k: wmean(per_rep[k]) for k in reps}
    return dict(n=len(it), decode=dec, ttft=ttft, p99=p99, acc=acc,
                rep_vals=rep_vals,
                rep_lo=min(rep_vals.values()), rep_hi=max(rep_vals.values()),
                nrep=len(rep_vals))


def cell(recs_):
    return summary(recs_)


table = {}
for label, c1tags, c6l, c6s in ROWS:
    row = {}
    if c1tags:
        row["C1"] = cell(collect(c1tags))
    if c6l:
        row["C6L"] = cell(collect([c6l], LONG))
    if c6s:
        row["C6S"] = cell(collect([c6s], SHORT))
    table[label] = row

if "--json" in sys.argv:
    print(json.dumps(table, indent=1, default=float))
    sys.exit(0)

hdr = f"{'engine':21s} {'cell':5s} {'n':>4s} {'dec':>7s} {'rep-lo':>7s} {'rep-hi':>7s} " \
      f"{'spread':>7s} {'ttft':>7s} {'p99':>6s} {'acc':>6s} {'dec/rep':>13s}"
print(hdr)
print("-" * len(hdr))
for label, row in table.items():
    for c in ("C1", "C6L", "C6S"):
        s = row.get(c)
        if not s:
            print(f"{label:21s} {c:5s} {'--':>4s}   not measured")
            continue
        sp = (s["rep_hi"] - s["rep_lo"]) / s["decode"] * 100
        reps = "/".join(f"{s['rep_vals'][k]:.1f}" for k in sorted(s["rep_vals"]))
        print(f"{label:21s} {c:5s} {s['n']:4d} {s['decode']:7.1f} {s['rep_lo']:7.1f} "
              f"{s['rep_hi']:7.1f} {sp:6.1f}% {s['ttft']:7.2f} {s['p99']:6.0f} "
              f"{s['acc']*100:5.1f}% {reps:13s}")
    print()


def delta(a, b):
    sa, sb = table[a], table[b]
    out = []
    for c in ("C1", "C6L", "C6S"):
        x, y = sa.get(c), sb.get(c)
        if not x or not y:
            continue
        out.append(f"{c}: dec {100*(x['decode']/y['decode']-1):+6.1f}%  "
                   f"ttft {100*(x['ttft']/y['ttft']-1):+6.1f}%  "
                   f"p99 {100*(x['p99']/y['p99']-1):+6.1f}%")
    return out


print("DELTAS (relative to old live v14-K1)")
for label in table:
    if label == "v14-K1":
        continue
    print(f"  {label:21s} " + " | ".join(delta(label, "v14-K1")))
print()
print("K monotonicity (decode %, each cell), rc2 and v14")
for eng in ("v14", "rc2"):
    for c in ("C1", "C6L", "C6S"):
        ks = [table[f"{eng}-K{k}"][c] for k in (1, 2, 3)]
        if any(x is None for x in ks):
            print(f"  {eng} {c:4s} incomplete")
            continue
        k1, k2, k3 = ks
        order = "K3>K2>K1" if k1["decode"] < k2["decode"] < k3["decode"] else "NOT monotone"
        print(f"  {eng} {c:4s} {k1['decode']:6.1f} {k2['decode']:6.1f} {k3['decode']:6.1f}  "
              f"k2/k1 {100*(k2['decode']/k1['decode']-1):+5.1f}% k3/k2 "
              f"{100*(k3['decode']/k2['decode']-1):+5.1f}%  {order}")
print()
print("GDN bf16 delta (rc2-K3+GDN vs rc2-K3)")
for c, d in zip(("C1", "C6L", "C6S"), delta("rc2-K3+GDN", "rc2-K3")):
    print("  " + d)
