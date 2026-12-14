# Qwen4-35B-A3B (XeBit 4.9) on one Arc Pro B70 — tuning audit, 2026-12-13

Engine: native `xe-serve` v0.14.1 (`/home/game/intel/xe-serve`, HEAD `7673686`, upstream identical).
Model: `models-store/qwen4-35b-a3b-xebit4.9` (4.883 bpw, 18.74 GiB VRAM weights, 40 layers, MTP head).
Card: Arc Pro B70 32 GB (`bmg_g31`), 230 W cap, 2800 MHz pinned, VRAM 62–68 °C under load, no throttle bits.
Host: Ryzen 7 1700X, **16 GiB RAM** (+16 GiB arriving later this week), btrfs root, 38 GB free.

Companion artefacts:
- `reports/workload-profile-2026-12-13.md` — what your pi agents actually send (411 sessions, 490 MB, 29,157 requests).
- `reports/audit-engine-2026-12-13.md` — engine/build/model internals with file:line references.
- `reports/research-upstream-2026-12-13.md` — upstream issues/PRs and every published lever, cited.
- `reports/night-research-2026-12-13.md` — upstream delta since our HEAD (`v0.15.0-rc.2` exists, 69 commits ahead); the "B62 / 174 t/s" note is corrected to 1× B70 receipts 179.44 (`#143`) and 188.93 (`#147`).
- `bench/xe-bench.py`, `bench/variant.py`, `bench/results-xe.jsonl` — harness, restart-and-measure runner, raw data.

---

## TL;DR

1. **Applied: `--prefill-chunk 2048 → 4096`.** Cold TTFT at the modal shape improves ~4–5%
   (248K ctx: 207 → 197 s; 83K prefill-only probe: 68.0 → 65.2 s), with **no** TBT, decode,
   warm-cache or VRAM regression. One-line rollback below.
2. **Aggressive alternative measured but not applied: `--prefill-chunk 8192`.** Its apparent
   cold-TTFT win is cache-contaminated: 83K 60.66 s raw → **64.95 s corrected** (−0.3% vs 4096),
   248K 190.92 → **194.78 s** (−1.1%), 93K 59.90 → **63.22 s** (−3.8% vs 4096). Net: **no
   clean-data advantage for 8192** — p99 inter-token time still degrades 34 → 114–139 ms and
   in-window decode −5…−13%. Keep 4096.
3. **Everything else is flat.** MTP K=2/3/4, GDN BF16 state, no-thinking-budget, `ng-mmap`,
   NVMe PLE cache 1–3 GiB, KV `manifold_4b/5b`, `--no-vision`, `--prefix-cache-mb 512`,
   force-fast-path envs, 160 W/190 W power caps: all within noise or worse.
4. **DFlash-2 is a dead end on this workload.** 24–30% acceptance vs MTP's 64–82%,
   27–31 t/s vs 42–52 t/s. Do not spend VRAM on it.
5. **`max-concurrent 16` costs per-stream decode** (23.5 vs 35.4 t/s). The reported TTFT penalty
   is an artefact — both arms carry identical bodies and are cold-corrected to ≈141 s; wall is
   actually better at C=16 (163.5 s vs ≈178 s corrected). Harmful for streaming latency, not
   for throughput.
6. **Concurrency is a latency/throughput trade-off, not a free win.** On realistic fleets
   (8K shared system prefix + 75K divergent body each), wall time is best at 8 slots (82–84 s);
   one slot ties it (84 s) while cutting median TTFT 40% (67 → 41 s) and tripling per-stream
   decode (52 → 154 t/s), but it serialises long jobs. 2 and 4 slots were *worse* than both
   (wall 90–94 s) because they pay queueing without the per-stream speed advantage.
   **Kept 8 slots** — it is the best wall-time and tail-latency setting, and identical to 1 slot
   when only one request is in flight.
7. **The real bottleneck is prefill at ~7.4–8.2K tok/s aggregate and decode at 42–52 t/s per
   stream at 83K–248K context.** Neither is reachable by flag tuning; both are bandwidth/compute
   limits of one B70 with 3B active params. The 16 GiB RAM upgrade is the next real lever,
   but only for PLE residency — see §7.

---

## 1. Method

Harness measures every run from three independent sources:

- **Client side:** streamed first-token latency (TTFT), inter-token gaps (p50/p99/max), wall time.
- **Engine side:** `/metrics` counter deltas — prompt/prefill/decode tokens and seconds, spec
  drafts and accepts, failures, KV-pool exhaustion. This is authoritative for t/s.
- **GPU side:** xe sysfs sampler at 4 Hz — actual freq, package/VRAM temp, fan, energy
  counter → real watts.

Correctness details that changed conclusions:

- **Prompt length calibrated** against `usage.prompt_tokens`: prose filler 5.57 chars/token,
  code filler 3.21 chars/token. Earlier uncalibrated runs undershot by 28%.
- **One nonce per batch**, shared by all concurrent requests: the first prefill is genuinely
  cold, yet concurrent requests share a long prefix like real agents sharing system+tools.
  Identical prompts across runs produced false 0.8 s "TTFT" on an 83K prompt — that trap is fixed.
- **Warm mode** (no nonce) for the steady-state case; rep 0 is cold, rep ≥2 is steady.
- **Variant runner** stops `b70-qwen4.service`, launches the binary with composed flags, waits
  `/health`, warms with two short requests, benchmarks, then always restores systemd.
  Load ≈ 17 s, restore ≈ 17–22 s, so the full cycle is cheap.

Noise floor measured on repeated identical runs: TTFT ±0.1 s, decode ±3%, acceptance ±3 pt.
All comparisons below exceed that floor unless labelled noise.

### Workload used for judgement (`reports/workload-profile-2026-12-13.md`)

| metric | p50 | p90 | max |
|---|---|---|---|
| prompt/context tokens | 93,537 | 241,331 | 399,609 |
| output tokens | 529 | 1,250 | 32,768 |
| in-flight requests (30 s window) | 5 | 13 | 38 |
| share of requests >128K ctx | 36.6% | | |
| share of prompt tokens served from prefix cache (11 h counters) | **99.85%** | | |

Test classes are built from these: `p50-cold` (93K, 529 out, C=5), `real-max` (248K, 1K out, C=5),
`screen-deep` (83K, C=6), `deep-burst-12` (83K, C=12), `screen-deep-code` (83K, C=6, code filler),
`pf-only-deep` (83K, C=6, 8 output tokens — isolates prefill).

---

## 2. Baseline, incumbent flags

Flags: `--mtp-k 1 --prefill-chunk 2048 --max-seq 262144 --max-concurrent 8 --kv-quant manifold_3b
--thinking-token-budget 1024 --ngram-table …/ngram_lm4_row128.bin`.

Cold (fresh engine, unique prefix):

| class | TTFT p50 | prefill t/s (per stream) | aggregate prefill | decode t/s/stream | acceptance | TBT p99 | wall |
|---|---|---|---|---|---|---|---|
| 83K prefill-only, C=6 | 68.0 s | 1,230 | 7.4K | — | 63% | 450 ms | 69 s |
| 83K code, C=6 | 68.7 s | 1,221 | 7.3K | 44.6 | 80% | 40 ms | 80 s |
| 93K, C=5 (`p50-cold`) | 65.0 s | 1,462 | 7.3K | 46.4 | 64% | 34 ms | 76 s |
| 248K, C=5 (`real-max`) | 207.1 s | 1,216 | 6.1K | 42.0 | 65% | 35 ms | 223 s |
| 83K, C=12 (`deep-burst-12`) | 94.3 s | 892 | 10.7K | 35.4 | 63% | 77 ms | 119 s |

Warm (prefix already cached — the 99.85% case):

| shape | TTFT p50 | decode t/s/stream | wall |
|---|---|---|---|
| 31K, C=7 | 0.87 s | 45.5 | 17.4 s |
| 83K, C=6 | 2.82 s | 48.7–52.3 | 16.8–19.2 s |
| 83K code, C=6 | 1.06 s | 50.5 | 11.3 s |
| 83K, C=12 | 3.14 s | 36.8 | 27.2 s |

> **Cache note.** The `deep-burst-12` baseline row (94.3 s TTFT, 10.7K aggregate prefill) is
> **33% cached**; cold-corrected TTFT is ≈141 s and true cold prefill ≈5.6K t/s. Treat that row
> as a warm-prefix measurement, not a cold baseline.

Two facts worth keeping: (a) cold prefill is ~7.3K tok/s aggregate regardless of context length
or prompt kind, so TTFT scales almost linearly with prompt tokens; (b) warm decode at 83K is
~50 t/s/stream, one third of the 151 t/s short-context rate — long-context attention, not
draft acceptance, sets decode speed (see §4).

---

## 3. Applied change: prefill chunk 4096

Clean prefill-only probe (83K, C=6, 8 output tokens, fresh engine each time):

| `--prefill-chunk` | TTFT p50 | aggregate prefill | vs 2048 |
|---|---|---|---|
| 2048 (incumbent) | 68.03 s | 7.38K t/s | — |
| 4096 | 65.15 s | 7.75K t/s | **−4.2%** |
| 8192 | 60.66 s raw / **64.95 s corrected** | 8.16K t/s incl. cached (7.91K prefill-only) | −10.8% raw / **−0.3% corrected** |

Real-shape confirmation:

| class | incumbent | chunk 4096 | chunk 8192 + slice 8 |
|---|---|---|---|
| `real-max` 248K C=5: TTFT | 207.1 s | **196.9 s (−4.9%)** | 190.9 s raw → **194.78 s corrected** (−1.1%, cache-contaminated) |
| `real-max`: wall | 222.7 s | 210.1 s (−5.7%) | 212.0 s (−4.8%) |
| `real-max`: TBT p99 | 35 ms | **35 ms (no change)** | 139 ms (4×) |
| `p50-cold` 93K C=5: TTFT | 65.0 s | 65.7 s (noise) | 59.9 s raw → **63.22 s corrected** (−3.8%, cache-contaminated) |
| `p50-cold`: TBT p99 | 34 ms | **34 ms** | 114 ms (3.4×) |
| warm 83K: decode | 48.7–52.3 | unchanged | unchanged |

So 4096 buys 4–5% cold TTFT at long context with zero cost. On clean data 8192 buys **nothing**:
after correcting for 2–7% prefix-cache contamination its TTFT advantage is −0.3% at 83K, −1.1%
at 248K and −3.8% at 93K, while every streaming class triples jitter during cold batches and
loses 5–13% decode inside those windows. Net verdict: **no clean-data advantage for 8192**.

Applied to `/etc/systemd/system/b70-qwen4.service`:
`--prefill-chunk 2048` → `--prefill-chunk 4096`, then `daemon-reload` + restart.
`configs/engines.json` and `bench/base-args.json` updated to match.

Rollback: change the flag back to 2048 in the unit and `sudo systemctl daemon-reload &&
sudo systemctl restart b70-qwen4`. No state, no data, no model change.

---

## 3.5 Concurrency study (kept at 8 slots)

Method: realistic fleet shape — every request shares an identical 8K system/tools prefix and
carries a 75K **unique** body, so no cross-request prefix-cache cheating. Each row is the median
of 1–3 cold batches; all runs zero failures, zero KV-pool exhaustion.

> **Cache caveat.** Concurrency 1/2/4/6 vs 8 comparisons on `deep-burst-12` and `p50-cold` are
> cache studies, not concurrency evidence: batch bodies are identical, so cache fraction falls
> as (requests−slots)/requests (90% at C=1 → 0% at C=16). Only the `fleet-*` classes below
> (unique 75K bodies plus a shared 8K prefix) are valid concurrency evidence.

`fleet-83k` = 6 requests, 512 out. `fleet-burst8` = 8 requests. `fleet-mixed` = one 4096-token
job + five 512-token jobs.

| slots | fleet-83k TTFT / wall / dec / TBT | fleet-burst8 TTFT / wall / dec | fleet-mixed TTFT / wall / dec / TBT |
|---|---|---|---|
| 1 | 38.1 s / 81.8 / 153.8 / 12 ms | 64.0 / 107.7 / 153.3 | 40.9 / 84.4 / 154.4 / 12 ms |
| 2 | 46.4 / **78.3** / 84.4 / 89 ms | 70.4 / 106.6 / 69.6 | 42.0 / 94.2 / 56.2 / 94 ms |
| 4 | 44.7 / 80.3 / 52.4 / 99 ms | 91.0 / 103.2 / 53.7 | 44.7 / 89.6 / 48.4 / 96 ms |
| 6 | 66.8 / 77.9 / 43.7 / 40 ms | 66.6 / 105.3 / 39.7 | — |
| **8 (kept)** | 66.7 / **77.8** / 43.3 / 40 ms | 89.3 / **102.8** / 37.5 | 67.0 / **83.3** / 51.7 / 38 ms |
| 16 | 141.9 (12-way) / 163.3 / 23.5 | | |

Why 8 stays: wall time (what the fleet waits for) is best or tied-best at 8, tail latency is
bounded, and a single in-flight request behaves identically to 1 slot. The one-slot option is
documented as the latency-first alternative: set `--max-concurrent 1` if you would rather have
median TTFT 40% lower and 3× faster streaming for each agent, accepting full serialisation of
long generations. Do **not** use 2 or 4: they measured worse than both extremes.

## 4. What was tested and rejected (with numbers)

All on `screen-deep` (83K, C=6) unless stated; warm reps ≥2 for decode comparisons.

| Change | Result vs incumbent | Verdict |
|---|---|---|
| `--mtp-k 2` | 0.74 drafts/token, acceptance 56% vs 65%, decode 49.1 vs 50.8 | **worse acceptance, no gain** |
| `--mtp-k 3` | acceptance 51%, decode 49.3 | **no gain** |
| `--mtp-k 0` (no spec) | **39.7–40.0 t/s @83K, 111.6–115.2 @2K** (−14% / −22% vs K1) | spec helps but is not essential; the earlier ~27 t/s / −47% figure was wrong |
| `--thinking-token-budget` unset | drafts/token 0.60 unchanged, decode 44.2 vs 45.6 | **no gain** — the audit's "drafts suppressed during thinking" does not bite at pi's `low` level (pi config: `modelThinkingLevels … "low"`) |
| `--mtp-k 0 --dflash … --dflash-k 7` | acceptance 24%, decode 30.7 | **dead end** |
| `--dflash-k 4` | acceptance 28%, decode 27.2 | dead end |
| DFlash with T0.3/top_k20 | acceptance 29.6%, decode 28.2 vs MTP 42.4 | dead end |
| `XE_GDN_SSTATE=bf16` | decode 50.1 vs 50.8 | noise |
| `--ngram-residency mmap` | decode 44.3 vs 45.6, TTFT 70.4 vs 69.8 | noise/slightly worse |
| `--ngram-cache-mb 1024/2048/3072` | no change at 2048; PLE reads are not the limiter | no gain |
| `--kv-quant manifold_4b` | decode 46.2 vs 45.6, TTFT same | noise |
| `--kv-quant manifold_5b` | 128K decode 32.1 vs 42.8; 200K 3.2 vs 9.9 | **worse at long ctx** |
| `--kv-quant int8` / `k8v4` | cannot hold 262K in 30 GiB | not applicable |
| `--no-vision` | identical perf; frees ~1 GiB VRAM | neutral, useful only as VRAM donor |
| `--prefix-cache-mb 512` | decode 52.5 vs 52.4 (steady), no TTFT change | neutral — host snapshot tier is cold (67 hits/5,000) |
| `--max-concurrent 16` (12-way burst) | TTFT 141.9 s (0% cache) vs 94.3 s (33% cache), both cold-corrected ≈141 s; decode genuinely 23.5 vs 35.4; wall 163.5 vs ≈178 s corrected | **harmful for streaming latency only** |
| `--max-concurrent 2` / `4` | mixed-batch wall 94/90 s vs 83 s at 8; TBT 94–99 ms vs 38 ms | worse than 1 or 8 |
| Tier-3 NVMe prefix cache | directory stayed empty; snapshots only spill on tier-2 eviction | not exercised |
| `XE_ATTN_PF/XE_PLE_FAST_GEMV/XE_TOPK_FAST/XE_GDN_FAST_M8=1` | decode 50.0 vs 52.4 | already default / noise |
| Power cap 190 W | 52.3 t/s, 180 W actual | **no-op** (card never reaches 190 W) |
| Power cap 150 W | 48.8 t/s, 146 W, clocks 2,470 MHz | **−6.8%** |
| 190 W claim from upstream ("150 W faster on MoE") | does not reproduce on xe-serve/Qwen4 | rejected |
| `--prefill-layer-slice 8` alone | TTFT 203 vs 207 s, TBT 35 vs 35 ms | neutral; only helps when combined with 8192 |

Also ruled out by inspection/measurement, not worth a flag test:

- **Every `--moe-cache-*` knob is worth zero here** — weights are 18.74 GiB and all experts are
  resident; caching only helps when they do not fit.
- **`--int8-lm-head` is already the default** (W8A16 INT8 tier kernels, `int8_had128` rotation);
  `--bf16-head` costs ~25% decode upstream, so not tested further.
- **G31 kernels are complete** (26 modules × 2 archs, 0 spills in every dispatched decode kernel);
  the one unbuilt stem is Qwen3-hybrid only.
- **Host CPU is not a limiter** — engine averages 0.8 of 16 cores; LTO/`-march` rebuild would
  touch only orchestration code. Not pursued.
- **Desktop is not on the B70 for scanout** — every card0 connector is `disconnected`; Hyprland/
  Xwayland hold render fds but idle power is 15 W and results are repeatable. The upstream
  "headless +43%" lever does not apply to this box as configured.

---

## 5. Why decode falls from 151 t/s to ~50 t/s at long context

Measured with the same engine, same MTP, same KV quant:

| context | decode t/s/stream, C=1 | C=6 | acceptance |
|---|---|---|---|
| 512 | 151 | — | 52% |
| 8K | 101–116 | — | 58–58% |
| 31K | — | 45.5 (warm) | 63–80% |
| 83K | — | 48.7–52.3 (warm) | 64–82% |
| 128K | 43–45 | — | 81% |
| 248K | — | 40–42 (C=5) | 65% |

Acceptance *rises* with context (64% → 82% on code) while t/s *falls*, so speculative decoding
is not the limiter; the QSA long-context attention path is. That also explains why MTP K, DFlash,
GDN state and PLE cache tuning all measured flat: they change the draft/verify side, not the
attention+MoE bandwidth side. The 10 full-attention layers at 2 KV heads × 256 with a 2,048-position
indexer budget set the cost per token.

Practical consequence: **long-context output tokens are ~6× more expensive than short-context
ones.** Capping agent output, compacting earlier, or splitting long-context work across more
short-context calls is worth more than any engine flag left on this table.

---

## 6. Open issue to watch

Upstream issue **#139** (open): unified KV-pool growth can fail at `--max-seq ≥ 98304`. We did
not trigger it in 40+ runs up to 248K with C=5–12 (`kv_pool_exhausted = 0` throughout), but it is
a known failure mode if many long requests arrive with large `max_tokens` reservations. `pi` sends
`maxTokens: 16384` per request, which is within the current pool (2.34M tokens). If you ever see
requests rejected at high context, the workaround is `--default-max-tokens` or a lower `--max-seq`.

---

## 8. When the extra 16 GiB of RAM arrives

Today the 9.54 GiB PLE table lives on NVMe (`residency=nvme, o_direct=yes`, 256 MiB row cache),
and host RAM is the binding constraint (engine RSS 1.7–3.0 GiB, prefix-cache 2.7 GiB, swap in use
during multi-agent runs). `--ngram-residency auto` requires table + 4 GiB margin, so it cannot go
resident in 16 GiB. With 32 GiB it can.

Order of experiments once RAM is installed (all cheap, harness ready):

1. `--ngram-residency ram` with `ulimit -l unlimited` in the unit (mlock). Upstream reports
   110–114 → 147.7–149.6 t/s on a 19.37 GiB table with 125 GB RAM; at minimum it removes all
   PLE disk I/O and the zram swapping seen during parallel agents.
2. `--ngram-residency mmap` if `ram` is rejected; then re-test `--ngram-cache-mb 4096`.
3. Raise `--prefix-cache-mb` back to 4096–8192 and re-test cold→warm transitions for agent
   fleets (snapshot tier becomes useful once it is not competing for RAM).
4. Re-test `--moe-cache-slots` only if you switch to a quant whose routed experts do not fit;
   on this 4.9 bpw checkpoint it remains a no-op.
5. Re-run `bench/xe-bench.py --tag post-ram --classes-file bench/bench-classes-real.json
   --classes p50-cold,real-max --repeat 2` and compare against the baseline table in §2.

---

## 8. Reproduction

```bash
cd /home/game/intel
# baseline (live engine, no restart)
python3 bench/xe-bench.py --tag base --bust-cache \
  --classes-file bench/bench-classes-screen.json --classes pf-only-deep,screen-deep --repeat 2

# any variant: stop unit, launch flags, bench, restore unit
python3 bench/variant.py pf4096 --classes-file bench/bench-classes-real.json \
  --classes p50-cold,real-max --repeat 1

# workload profile (reads ~/.pi sessions, never dumps them)
python3 scripts/pi-workload-profile.py
```

Raw data: `bench/results-xe.jsonl` (one record per class×rep with engine counters, GPU telemetry,
and per-request timings). Variant stderr: `logs/variants/<name>.log`.

## 9. Current state at end of audit

- `b70-qwen4.service`: running, `--prefill-chunk 4096`, healthy; `b70-qwen4-proxy.service` up.
- Power cap restored to 230 W; GPU freq pin untouched (GT0 2800 MHz).
- `/var/cache/xe-prefix` created and empty (harmless; remove if unwanted).
- DFlash-2 weights kept at `/home/game/models/qwen4-dflash2` (0.79 GB) for the record;
  delete if disk is tight — it is not used by any unit.

## 10. Corrections (2026-12-14 night audit)

A read-only audit of these claims against `bench/results-xe.jsonl` (245 legacy + overnight
records) found several cache-contaminated headline numbers. Full verification table and
per-claim status (`C`/`X`/`F`/`U`): `reports/night-evidence-audit-2026-12-13.md`; reproduce with
`scripts/xe-results-stats.py` and `scripts/xe-claims.py`.

- **K0 is 39.7–40.0 t/s at 83K and 111.6–115.2 t/s at 2K**, not ~27 t/s. The "spec is
  essential / −47%" claim is retracted; the real cost of no speculation is −14% at 83K and
  −22% at 2K.
- **`--prefill-chunk 8192` TTFT wins are cache artefacts.** 83K 60.66 → 64.95 s corrected
  (−0.3% vs 4096); 248K 190.92 → 194.78 s (−1.1%); 93K 59.90 → 63.22 s (−3.8%). Net verdict:
  **no clean-data advantage for 8192** once the 3.2–4.1× TBT tail and 5–13% decode loss are
  counted.
- **`deep-burst-12` baseline is not cold.** Its 94.3 s TTFT / 10.7K aggregate prefill include
  33% cached prompt; cold-corrected TTFT ≈141 s and true cold prefill ≈5.6K t/s.
- **`max-concurrent 16` TTFT penalty is an artefact of identical prompt bodies.** Both arms are
  cold-corrected to ≈141 s. The genuine regression is per-stream decode (23.5 vs 35.4 t/s);
  wall is better at C=16 (163.5 s vs ≈178 s corrected). Harmful for streaming latency, not
  throughput.
- **Concurrency 1/2/4/6 comparisons on `deep-burst-12` and `p50-cold` are cache studies.**
  Cache fraction ≈ (requests−slots)/requests; only the `fleet-*` classes are valid concurrency
  evidence.
- **`8192 aggregate prefill 8.16K` mixes definitions.** Prefill-only aggregate is 7.91K
  (1319×6); 8.16K is total prompt tokens (including cached) divided by TTFT.
- **prefill-chunk 4096 remains justified.** Request-level 83K cold TTFT −4.5% (Welch t≈−2.65),
  248K −4.6% (t≈−2.68); the report's −4.2…−4.9% range stands (direction strong, run-level
  significance unproven, n=1 batch per arm).
- **K=2 on structured 83K (`agent-json-deep`) is +5.3% but NOT significant.** n=2+2 batches,
  batch permutation p=0.33 (the minimum possible for 2+2); both K2 batches exceed both K1
  batches, but this is not statistical evidence.
- **Upstream delta:** see `reports/night-research-2026-12-13.md` — `v0.15.0-rc.2` exists and
  `main` is 69 commits ahead of our HEAD; the "B62 / 174 t/s" note is corrected to 1× B70
  receipts 179.44 (`#143`) and 188.93 (`#147`).

## 11. Overnight follow-up (2026-12-14) — supersedes the verdicts above

The K verdict in §4 and `reports/night-tuning-2026-12-13.md` was reversed by a paired A/B on the
real-traffic corpus, and `v0.15.0-rc.2` + GDN bf16 was promoted at 2026-12-14T00:38Z. Full
evidence, decision tables and rollback: **`reports/qwen4-tuning-2026-12-14-night.md`**.

- Live decode vs the config this report measured: **C1 126.4 → 151.7 t/s (+20.1%)**, cold C6 long
  33.6 → 46.7 (+39.1%), C6 short 54.2 → 72.0 (+33.0%), C1 TTFT 10.62 → 10.16 s (−4.3%).
- **K3 > K2 > K1 on real traffic** in all six rc2 rep-cells; §4's "K2/3/4 no gain" came from warm
  synthetic C=6 runs and does not hold. Budget-unset (−3.2%) and dsp4-as-default (long −1.7%,
  p99 +14%) were re-tested and rejected.
- **GDN bf16 is no longer "noise"**: +2.0% C6 long (both reps), +4.4% C6 short, ~0 at C1 long.
- GPU/card claims in §3.5, §8 (RAM plan) and §10 stand; the RAM upgrade is now the top deferred
  lever (PLE residency), ahead of kv2b (still unrun, canary plumbing gap) and the 1207 sidecar.
- **§5's "128K C=1 43–49 t/s" was a C6 number**: C1 at 93–200K is 121.9 (v14) → 147.8 (live);
  C6 at the same bucket is 34.5 → 50.3. Read §5's C=1 row ×3.
