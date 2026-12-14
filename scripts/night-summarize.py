#!/usr/bin/env python3
"""Weighted per-tag summary of night-* replay records in bench/results-xe.jsonl."""
import json, collections, sys
rows = collections.defaultdict(list)
for l in open('/home/game/intel/bench/results-xe.jsonl'):
    if not l.strip():
        continue
    rec = json.loads(l)
    tag = rec.get('tag', '')
    if not tag.startswith('night-'):
        continue
    for r in rec.get('requests', []):
        if r.get('ok'):
            rows[tag].append((rec.get('case_weight', 1), r))
def wm(rs, f):
    w = sum(w for w, _ in rs)
    return sum(w * f(r) for w, r in rs) / w
tags = sys.argv[1:] or sorted(rows)
print(f"{'tag':28s} {'n':>4s} {'dec':>7s} {'ttft':>7s} {'p99':>6s} {'acc':>6s} {'think':>7s}")
for t in tags:
    rs = rows.get(t, [])
    if not rs:
        print(t, 'MISSING')
        continue
    think = wm(rs, lambda r: r.get('thinking_tokens') or 0)
    print(f"{t:28s} {len(rs):4d} {wm(rs, lambda r: r['client_decode_tps']):7.1f} "
          f"{wm(rs, lambda r: r['ttft_s']):7.2f} {wm(rs, lambda r: r['itt_p99_ms']):6.0f} "
          f"{wm(rs, lambda r: r['spec_accept_rate']):6.3f} {think:7.0f}")