# Night evidence audit — Qwen4-35B tuning report vs raw results

Date: 2026-12-13 (night pass) · Work dir: `/home/game/intel`
Scope: read-only audit of `bench/results-xe.jsonl` (245 legacy records + overnight `night-*`, 1.5 MB) against
`reports/qwen4-tuning-2026-12-13.md`. No bench run, no service/GPU/HTTP action.
Repro: `scripts/xe-results-stats.py` (per tag×class table + flags) and
`scripts/xe-claims.py` (the corrected numbers below).

**Verdict:** the tuning report is directionally sound but several headline numbers are
cache-contaminated. The applied `--prefill-chunk 4096` change is justified (≈−4.5% cold
TTFT at 83K/248K, neutral at 93K). The `8192` alternative's −10.8% TTFT is mostly a
prefix-cache artefact (corrected −0.3%). The `max-concurrent 16 is harmful` TTFT claim
is an artefact of identical prompt bodies in `deep-burst-12`; decode is genuinely slower.
K=2 beats K=1 on structured 83K by +4.8% but n=2 batches is not significant.

Status: **C** confirmed · **X** contradicted · **F** confounded/artefact · **U** unsupported
(not present in results-xe.jsonl). Numbers are engine-side unless marked client.

---

## 1. Verification table

### TL;DR and §2 baseline

| # | Claim | St | Raw evidence |
|---|---|---|---|
| 1 | 4096: 248K cold TTFT 207→197 s (−4.9%) | C | incumbent `real-max` 207.07 → pf4096 196.93 (−4.90%) |
| 2 | 4096: 83K cold TTFT 68.0→65.2 s (−4.2%) | C | 68.03 → 65.15 (−4.24%) |
| 3 | 4096: no TBT / decode / warm / VRAM regression | X/F | TBT 35.1→35.0 ms, real-max dec 42.0→47.9, but `p50-cold` dec 46.4→44.1 (−5.0%); no VRAM field in jsonl |
| 4 | 8192: 83K TTFT 68.0→60.7 (−10.8%) | F | raw 60.66 s, but 6.6% of prompt served from snapshot cache; cache-corrected 64.95 s (−0.3% vs 4096) |
| 5 | 8192: 248K TTFT 207→191 (−7.8%) | F | raw 190.92 s (pf8192-slice8), 2.0% cached; corrected 194.78 s (−1.1% vs 4096) |
| 6 | 8192: TBT p99 34→114–139 ms | C | p50-cold 33.8→114.0; real-max 35.1→139.3 |
| 7 | 8192: in-window decode −5…−13% | C | real-max 42.0→39.9 (−5.0%); p50-cold 46.4→40.5 (−12.7%); code 44.6→38.9 (−12.8%) |
| 8 | "Everything else is flat" | C/X | true for GDN/ng-mmap/PLE/KV4b/vision/pc512/fastpaths/power; not true for K2 on structured 83K (§3a) and K0 numbers (#21) |
| 9 | DFlash 24–30% acc, 27–31 t/s vs MTP 64–82%, 42–52 | C | 23.9–28.2%, 26.7–30.7 t/s; MTP 63–82%, 42–52 |
| 10 | `max-concurrent 16` harmful: TTFT 142 vs 94 s | F | 141.9 s is all-cold (cache 0%); the 94.3 s "8-slot" run had 33% cache → corrected 141.1 s. TTFT is equal, not worse |
| 11 | decode 23.5 t/s at C=16 | C | 23.3–23.5 t/s |
| 12 | fleet wall best at 8 (82–84 s); 1 slot ties (84 s) | C | fleet-mixed batch wall: 8 slots 83.3/82.2/84.5; 1 slot 84.4/83.9/87.4 |
| 13 | 1 slot TTFT 67→41 s, decode 52→154 t/s | C | 66.4–67.0→40.2–43.6 s; engine 51.0–54.7→154–156 (client 47.5→139) |
| 14 | 2/4 slots worse than both: wall 90–94 vs 83 s | C | fleet-mixed batch wall 94.2 (2), 89.6 (4), 83.3 (8), 84.4 (1); TBT 94/96 vs 38 ms |
| 15 | Bottleneck: prefill 7.4–8.2K agg, decode 42–52 t/s at 83–248K | C/F | 83K 7.3–7.9K, 248K 6.1K; 8.2K is total prompt tok/s incl. cache, not prefill-only; decode 42–52 confirmed |
| 16 | 83K prefill-only: 68.0 s / 1230 t/s / 7.4K / 63% / 450 ms / 69 s | C | all exact (68.03, 1230, 7.38K, .632, 450.1, 69.2) |
| 17 | 83K code: 68.7 / 1221 / 7.3K / 44.6 / 80% / 40 ms / 80 s | C | 68.73, 1221, 7.33K, 44.6, .804, 40.5, 79.7 |
| 18 | 93K C5: 65.0 / 1462 / 7.3K / 46.4 / 64% / 34 ms / 76 s | C | 65.03, 1462, 7.31K, 46.4, .641, 33.8, 75.9 |
| 19 | 248K C5: 207.1 / 1216 / 6.1K / 42.0 / 65% / 35 ms / 223 s | C | 207.07, 1216, 6.08K, 42.0, .646, 35.1, 222.7 |
| 20 | 83K C12: 94.3 / 892 / 10.7K / 35.4 / 63% / 77 ms / 119 s | C/F | raw values exact, but run is 33% cached; cache-corrected TTFT ≈141 s, true cold aggregate ≈5.6K prefill t/s |
| 21 | Warm 31K: 0.87 s / 45.5 / 17.4 s | C | 0.867, 45.6, 17.41 |
| 22 | Warm 83K: 2.82 s / 48.7–52.3 / 16.8–19.2 s | C | 2.82–2.96, 48.7/48.2/50.8, 17.3–20.4 |
| 23 | Warm 83K code: 1.06 s / 50.5 / 11.3 s | C | 1.061/1.062, 50.5, 11.25–11.26 |
| 24 | Warm 83K C12: 3.14 s / 36.8 / 27.2 s | C | 3.140, 36.8, 27.19 |
| 25 | Cold prefill ~7.3K regardless of ctx/kind | X | 248K is 6.1K; deep-burst raw 10.7K (cache-inflated), true cold ≈8.3K total / 5.6K prefill |
| 26 | Warm decode 83K ~50 is 1/3 of 151 | C | 48.7–52.3 vs 151.3 |

### §3 chunk table and §3.5 concurrency

| # | Claim | St | Raw evidence |
|---|---|---|---|
| 27 | 4096 aggregate prefill 7.75K | C | 1291×6 = 7.75K |
| 28 | 8192 aggregate prefill 8.16K | X | 1319×6 = 7.91K prefill-only; 8.16K is 496674/60.66 (includes 32K cached) |
| 29 | real-max wall 222.7→210.1 (4096), →212.0 (8192) | C | batch wall 222.7 / 210.1 / 212.0 |
| 30 | p50-cold 4096 TTFT 65.7 (noise) | C | 65.69 vs 65.03 |
| 31 | p50-cold 8192 TTFT 59.9 (−7.9%) | F | 5.3% cached; corrected 63.22 s (−3.8% vs 4096, −2.8% vs 2048) |
| 32 | TBT 34→114 ms at 4096/8192 on p50-cold | C | 33.8 / 33.7 / 114.0 |
| 33 | warm 83K decode unchanged at 8192 | C | pf8192-warm rep1 47.7 vs base 48.7 (within run noise) |
| 34 | fleet-83k 1/2/4/6/8 rows | C | all TTFT/wall/dec/TBT match raw within run spread |
| 35 | fleet-burst8 1/2/4/6/8 rows | C | 64.0/107.7/153.3, 70.4/106.6/69.6, 91.0/103.2/53.7, 66.6/105.3/39.7, 89.3/102.8/37.5 |
| 36 | fleet-mixed 1/2/4/8 rows | C | matches; wall must be read as `batch_wall_s`, not `summary.wall_p50` |
| 37 | zero failures, zero KV-pool exhaustion | C | 245/245 records, 0 failures, 0 exhaustion |
| 38 | fleet rows use 8K shared + 75K unique body | C | cache 2–9% = 8K prefix, consistent; deep-burst rows are not like this (#57) |

### §4 rejected changes

| # | Claim | St | Raw evidence |
|---|---|---|---|
| 39 | K=2: 0.74 drafts/token, acc 56% vs 65%, dec 49.1 vs 50.8 | C | 0.74, .561–.566, 49.1 vs 50.8 (warm reps) |
| 40 | K=3: acc 51%, dec 49.3 | C | .485/.506, 45.9/49.3 |
| 41 | K=0: ~27 t/s | X | K0 = 39.7–40.0 t/s at 83K, 111.6–115.2 at 2K; −14% / −22% vs K1, not −47% |
| 42 | no thinking budget: 0.60 drafts/token, dec 44.2 vs 45.6 | C | 0.61, 44.2 vs 45.8–46.8 |
| 43 | DFlash acc 24%, dec 30.7 | C | .238/.239, 28.6/30.7 |
| 44 | DFlash-k4 acc 28%, dec 27.2 | C | .281/.282, 25.9/27.2 |
| 45 | DFlash T0.3 acc 29.6%, dec 28.2 vs MTP 42.4 | C | .296, 28.2; sampled baseline 42.4 |
| 46 | GDN BF16 dec 50.1 vs 50.8 | C | 50.1 vs 50.8 |
| 47 | ng-mmap dec 44.3 vs 45.6, TTFT 70.4 vs 69.8 | C | 44.3, 70.39; baseline 69.0–69.2 / 45.8–46.8 |
| 48 | ng-cache 1024/2048/3072 no change | U | only `ng-cache2048` exists; 1024/3072 not in jsonl |
| 49 | manifold4b dec 46.2 vs 45.6 | C | 46.2 vs 45.8–46.8 |
| 50 | manifold5b 128K 32.1 vs 42.8; 200K 3.2 vs 9.9 | C/X | 32.66 vs 43.84; 3.18 vs 10.15 (direction confirmed, baseline values off by ~1) |
| 51 | int8/k8v4 cannot hold 262K | U | no such run in jsonl |
| 52 | no-vision identical; frees ~1 GiB | C/U | dec 38.1/36.7 vs 35.4/36.8; TBT 70/149 vs 77/74; VRAM claim not in jsonl |
| 53 | pc512 dec 52.5 vs 52.4, no TTFT change | C/F | steady dec confirmed; warm TTFT 3.85 vs 2.82 (one rep), cold not tested; "67 hits/5000" U |
| 54 | max-concurrent 2/4 wall 94/90 vs 83, TBT 94–99 vs 38 | C | 94.2/89.6 vs 83.3; 94.2/96.4 vs 37.7 |
| 55 | fastpath envs dec 50.0 vs 52.4 | C | 50.0 vs 52.4 |
| 56 | 190 W: 52.3 t/s, 180 W, no-op | C | 52.2–52.3, 180 W |
| 57 | 150 W: 48.8 t/s, 146 W, 2470 MHz | C | 48.6–48.8, 146–147 W, 2467–2483 MHz |
| 58 | slice8 alone: TTFT 203 vs 207, TBT 35 vs 35 | C | 202.96 vs 207.07, 34.6 vs 35.1 |
| 59 | tier-3 NVMe cache dir stayed empty | U | only `tier3` pf-only runs exist; no directory measurement |

### §5 context/decode story

| # | Claim | St | Raw evidence |
|---|---|---|---|
| 60 | 512:151, 8K:101–116, 31K:45.5, 83K:48.7–52.3, 128K:43–45, 248K:40–42 | C | 151.3; 103.8 (8K) / 116.7 (16K); 45.6; 48.7–52.3; 43.8; 42.0 |
| 61 | acceptance 52/58/63–80/64–82/81/65 by context | C/X | 52, 58, 63 (not 80), 64–82, 81, 65; the "80" at 31K was not measured |
| 62 | acceptance rises with context, 64%→82% on code | F | 64→82 is prose→code at fixed 83K, not a context trend; only code point is 83K (.80–.82). Within-kind partial r(log ctx, acc)=0.56 driven by json (r=.82); prose r=.41; code r=−.21 |
| 63 | 10 full-attn layers, 2 KV heads ×256, 2048 indexer | U | architectural, from audit report, not in jsonl |
| 64 | long-context output ~6× more expensive | C/U | decode ratio only ~3× (151/50); prefill-per-token ratio 6–7×; not directly measured |

**Not checkable against results-xe.jsonl (inherited):** workload p50/p90/max, 99.85%
prefix-cache hit share, 16 GiB RAM / PLE 9.54 GiB, upstream issue #139, power/clock
state after audit, VRAM usage, 67/5000 snapshot hits. These come from the workload and
audit reports, not the bench JSONL.

---

## 2. Corrected numbers for the human (do not edit the tuning report yet)

1. **Chunk 8192 TTFT gain is mostly cache.** Cold prefill-only probe:
   2048 = 68.03 s, 4096 = 65.15 s (−4.24%), 8192 = 60.66 s raw / **64.95 s corrected**
   (−0.31% vs 4096). The 8192 arm had 8192 tokens/request served from snapshot cache
   (`cache_status=snapshot`) despite `bust_cache=true`. At 248K: 190.92 raw → 194.78
   corrected (−1.1% vs 4096), not −7.8%. At 93K: 59.90 raw → 63.22 corrected (−2.8% vs
   2048), not −7.9%. At 83K code: 62.11 → 66.50 (equal to 4096's 66.60).
2. **No class is net-positive for 8192.** The only candidate (prefill-only, 8 output
   tokens) has ~0.3% corrected TTFT gain. Every streaming class pays 3.2–4.1× p99 ITT
   (33.8→114 ms, 35.1→139 ms) and loses 5–13% decode. Keep 4096.
3. **`deep-burst-12` baseline is not cold.** Its 94.3 s TTFT had 33% cached prompt;
   cold-corrected ≈141 s. This also invalidates the "C=16 harmful TTFT" comparison:
   C=16 at 0% cache = 141.9 s, C=8 corrected = 141.1 s. Per-stream decode at C=16 is
   genuinely worse (23.5 vs 35.4 t/s) and wall is better (163.5 vs corrected ≈178 s).
   Rewrite the claim as "C=16 costs 33% per-stream decode but does not hurt cold TTFT
   or wall; it is only harmful for streaming latency."
4. **Concurrency scaling on `deep-burst-12` and `p50-cold` is a cache study.**
   Cache fraction equals (requests − slots)/requests almost exactly: C=1 90%, C=2 83%,
   C=3 75%, C=4 67%, C=6 50%, C=8 33%, C=16 0%. Prompts within a batch are identical;
   only the first `slots` requests are cold. Do not quote the 1/2/4/6-slot TTFT/decode
   for those classes as concurrency evidence. `fleet-*` classes are valid (2–9% = the
   intentional 8K shared prefix).
5. **K0 is 40/112–115 t/s, not 27.** The −47% claim is unsupported; the real cost of
   no speculation is −14% at 83K and −22% at 2K.
6. **`8192 aggregate prefill 8.16K` mixes definitions.** Prefill-only aggregate is
   7.91K (1319×6); 8.16K is total prompt tokens (including cached) / TTFT.
7. **Noise floor ±0.1 s is too optimistic for cold prefill.** Request-level TTFT SD is
   1.6–2.0 s at 83K, 4.1–5.7 s at 248K, per-batch ranges 5–10 s. The ±0.1 s figure is
   valid only across identical warm reps. Every chunk/K conclusion is n=1–2 batches;
   none has a run-level CI.

---

## 3. Open questions resolved with data

### (a) Does K=2 beat K=1 on structured long context (`agent-json-deep`)?

Yes in point estimate, no in significance:

| arm | batches (engine dec t/s) | req mean ± SD (client) | acceptance | drafts/token |
|---|---|---|---|---|
| K=1 | 48.535, 48.068 | 49.44 ± 6.55 (n=12 req) | .970 | 0.506 |
| K=2 | 50.850, 50.889 | 52.09 ± 6.91 (n=12 req) | .950 | 0.561 |

Δ = **+2.57 t/s (+5.3%)** engine, +2.65 client. Batch permutation p=0.33 (minimum
possible for 2+2 is 0.33); request permutation p=0.43. Both K2 batches exceed both K1
batches, so the effect is consistent but **not statistically established**. K=2 accepts
2 pt less but drafts 11% more, hence the net gain. At 4K structured (`agent-json`) the
sign reverses: K1 141.8 vs K2 132.7 t/s (−6.4%) and acceptance collapses .81→.51.

### (b) prefill-chunk 4096 vs 2048 on cold TTFT

| class | n (req) | 2048 | 4096 | delta | request-level Welch t |
|---|---|---|---|---|---|
| pf-only-deep 83K | 6 / 6 | 67.58 ± 1.63 s | 64.53 ± 2.00 s | −4.5% | −2.65 |
| real-max 248K | 5 / 5 | 204.32 ± 5.66 s | 194.99 ± 4.06 s | −4.6% | −2.68 |
| p50-cold 93K | 5 / 5 | 64.28 ± 1.60 s | 63.97 ± 3.56 s | −0.5% | −0.16 |
| screen-deep-code 83K | 6 / 6 | 68.04 ± 1.78 s | 65.62 ± 2.44 s | −3.6% | −1.80 |

n=1 batch per arm (6/5 requests inside it). The 83K/248K gains are consistent across
all requests; p50-cold is flat. Report's "−4.2% clean probe" is supported; treat the
run-level significance as unproven but the direction as strong.

### (c) Any class where 8192 is net-positive given TBT tail?

**No, on clean data.** Best case is the prefill-only class, which has no streaming to
degrade: corrected gain 0.3% (60.66→64.95 vs 65.15). For every class with real output,
TBT p99 rises 3.2–4.1× and decode drops 5–13%; the TTFT gain (0–3%) does not compensate.
Conditional exception only if a future workload is literally prefill-dominated with
≤8 output tokens and the cache is genuinely purged — and even then the gain is ~0.

### (d) Acceptance vs context vs content kind

Cold runs (<5% cached), all tags, n / mean acceptance:

| kind | <2K | 2–16K | 16–50K | 50–100K | 100–200K | 200K+ |
|---|---|---|---|---|---|---|
| prose/base | 7/.53 | 8/.68 | 9/.70 | – | 4/.81 | 4/.50 |
| prose/agent | – | – | 7/.65 | 32/.69 | – | 4/.65 |
| code | – | 1/.79 | – | 5/.73 | – | – |
| json/verify | – | 19/.52 | – | 18/.84 | – | – |
| list | 6/1.00 | – | – | – | – | – |

The json 2–16K cell is depressed by K2/K3 over-drafting; K=1-only gives 6/.69 short vs
6/.88 at 83K. Content kind dominates: list ~1.00 > json/verify ~.84–.88 > code
~.73–.82 > prose ~.63–.74. Within-kind partial r(log ctx, acc)=0.56 overall, but it is
essentially a json effect (r=.82); prose r=.41, code r=−.21 (n=4). **Acceptance is a
content-kind property more than a context-length property.**

---

## 4. Untested but promising combinations (ranked by expected gain)

| rank | Lever | Evidence | Expected | Risk/cost |
|---|---|---|---|---|
| 1 | **K=2 on code-deep 83K** (`screen-deep-code` / real agent code) | K2 +4.8% on json-deep; code baseline acc .80–.82 (highest real regime); never tested with K2 | +3–5% decode at 83K code | one variant run; watch acceptance |
| 2 | **K=3 on short structured/list** (peak-list, extraction) | K3 peak-list 286.6 vs K1 184.3 t/s (+55%), acc .997; K2 240.4 | up to +20–55% on list-style short outputs | K3 collapses prose/json-short acc (.34–.47); needs content routing |
| 3 | **K=2 + chunk 4096 combined** at 83K/248K | K2 and 4096 were measured on different tags, never together | +5–8% decode and −4.5% TTFT together | likely additive; one variant |
| 4 | **max-concurrent 6 for 8-request bursts** | fleet-burst8: C6 TTFT 66.6 vs 89.3 s at C8, dec 39.7 vs 37.5, wall 105.3 vs 102.8 (valid: unique bodies, 1% cache) | −25% TTFT, +6% decode, +2% wall | loses 2.5 s wall; good interactive default |
| 5 | **KV manifold_4b at 248K** | 4b tested only at 83K (46.2 vs 45.8); 5b degrades long ctx badly | +1–2% decode, maybe less KV pressure | one real-max run; verify no 5b-like cliff |
| 6 | **Clean 8192 retest with cache purged** (unique body per request, `bust-cache` at position 0, fresh engine) | 8192 arms contaminated by 2–7% snapshot cache | recovers at most 0–3% TTFT; likely zero | cheap; closes the question honestly |
| 7 | **Per-content-kind K routing** (K1 for 4K json, K2 for 83K json, K3 for list) | K1 beats K2 at 4K json (141.8 vs 132.7); K2/K3 win at 83K/list | +5–50% depending class mix | needs dispatcher; highest ceiling but not an engine flag |
| 8 | **no-vision as VRAM donor + 4096** | no-vision perf neutral; frees ~1 GiB (unmeasured here) | no speed gain; enables larger KV/prefix cache | measure VRAM before claiming |
| 9 | **prefix-cache 512→1024/2048 on cold→warm fleet** | pc512 only tested steady/warm; snapshot tier cold (67/5000) | small; likely neutral under 16 GiB | needs RAM first |

Not worth retesting: power caps (150 W loses 6.8%, 190 W is a no-op), GDN BF16,
ng-mmap, fastpath envs, slice8 alone, DFlash.

---

## 5. Harness-trap checklist (for `bench/variant.py` and future reports)

1. **`bust_cache=true` does not guarantee a cold prompt.** Check per request:
   `cache_status=="miss"`, `cache_matched==0`, `cached_tokens==0`, `cache_miss_pos==0`.
   The 8192 arms show `snapshot`/8192 matches despite the flag; `tier3` runs were 100%
   cache-warm. Add a hard assertion on `engine.cached_tokens==0` for cold arms.
2. **One nonce per batch is not enough when prompt bodies are identical.** For classes
   without `shared_prefix_tokens` (`deep-burst-12`, `p50-cold`, `screen-deep` under low
   concurrency), queued requests hit cache and cache fraction ≈ (requests−slots)/requests.
   That is the entire 1/2/4/6-slot "concurrency" curve, and the C=16 comparison.
   Give every request a unique body, or report cache fraction alongside every TTFT.
3. **Use `batch_wall_s`, not `summary.wall_p50`, for fleet wall / slot comparisons.**
   The report's tables already use batch wall; the field name is the trap.
4. **TTFT <1 s on a ≥32K prompt is a cache hit**, never a fast prefill. Flag and exclude
   from cold aggregates (warm runs are fine, label them).
5. **Single-batch n=1 is not a noise-floor measurement.** Cold request-level TTFT SD is
   1.6–5.7 s; the ±0.1 s floor applies only to repeated identical warm reps. Report n
   per arm and request-level SD/range.
6. **K sweeps can collapse acceptance.** K2/K3 over-draft on short structured prompts
   (agent-json .81→.51→.44) while helping long/list prompts. Never pool K arms across
   contexts when computing acceptance.
7. **K0 has no acceptance** (`spec_drafted=0`); exclude from acceptance means, and do
   not reuse a DFlash/27 t/s number for it.
8. **prefill-only classes (8 output tokens) must not contribute decode t/s**; their
   decode is 6–9 t/s and is not a steady-state decode measurement.
9. **GPU sampler `freq.min` is often 0** (idle gaps) — use `freq.p50`; the first two
   `pow150` records have `power_w=0` (sampler gap), use `powA*` instead.
10. **Tag/class naming:** there is no plain `pf8192` real-max; the 8192 row is
    `pf8192-slice8`. `tier3` is not a tier-3 cache test. `incumbent fleet-83k` has 6
    requests, not 8; "8 slots" is the max-concurrent setting.
11. **Appending agent:** file may grow during the night. Re-read before finalising;
    `night-*` tags are handled by `scripts/xe-results-stats.py --tag-substr night-`.

---

## 6. Late pass — overnight replay data arrived

File at start: 1,533,285 bytes / 245 records (mtime 21:27:33). The appending agent started
at ~21:40; at cut-off the file was still growing. The **legacy 245-record analysis above
is unaffected**; night records use a different schema (`requests[].engine`, no top-level
summary/engine/gpu). `scripts/xe-results-stats.py` now normalizes both schemas.

At cut-off (14 records, file still growing): `tag=night-replay-k3`, C=1, short outputs (≤192 tok), 0% cache, 0 failures,
0 KV exhaustion, all `--mtp-k 3`. Aggregate by kind × context bucket:

| kind | bucket | n | decode t/s | TTFT s | acceptance | TBT p99 ms | watts |
|---|---|---|---|---|---|---|---|
| tool-json | <8K | 4 | 174.5 | 0.46 | .635 | 16.2 | 191 |
| tool-json | 32–93K | 1 | 139.5 | 5.27 | .485 | 15.9 | 164 |
| tool-json | 8–32K | 2 | 153.6 | 2.93 | .572 | 16.1 | 170 |
| thinking-heavy | 8–32K | 2 | 174.6 | 2.93 | .668 | 16.1 | 171 |
| thinking-heavy | 32–93K | 2 | 132.5 | 8.42 | .525 | 16.4 | 166 |
| code | 32–93K | 1 | 163.0 | 4.33 | .648 | 16.0 | 188 |
| prose | 8–32K | 2 | 88.9 | 0.97 | .471 | 16.8 | 200 |
| prose | 32–93K | 1 | 158.0 | 6.61 | .626 | 16.3 | 170 |

Observations: replay decode is much higher than the tuning classes (85–182 vs 42–52)
because outputs are short and context is ≤47K; TBT p99 is flat ~16 ms at C=1, so the
long-context TBT story is a concurrency/batch-interleave effect, not context alone.
Acceptance at 32–93K is lower on this replay mix (.485–.648) than on the synthetic
`screen-deep` (.63–.65), so synthetic acceptance does not transfer directly.
**No K1/K2 replay arm exists yet**, so the night data does not resolve Q(a); it is a
different harness, not a K sweep. Watch `replay-rc-005` (prose 15K, acc .386, 93 t/s)
and `replay-rc-008` (prose 9.6K, only 10 output tokens, 84.7 t/s — decode is
output-length-biased). Re-run `python3 scripts/xe-results-stats.py --tag-substr night-`
for the final set.
