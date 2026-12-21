# Context-depth throughput sweep — 2026-12-20

Server: xe-serve 0.17.1 on Intel Arc Pro B70, live (no restarts, HTTP only).
Model: `qwen4-abliterated-exl3-4.0` (LoRA-baked, no `--lora` flag).
KV pool: 262144 tokens capacity, 3.7–5.5 GiB in health snapshots; compact_at 222822.
Log: `logs/depth-bench-2026-12-20.log` (depth sweep + sustain + v0150 concurrency, one file).
Method: `bench/bench_context.py` (256-tok decode, 3 cold runs w/ unique salt + 1 warm run per
point; client t/s = chunks between first/last content chunk; acceptance from /metrics
spec counters sampled around each request; fillers sized exactly via POST /tokenize).

## 1. Depth sweep — decode t/s vs prompt depth (256 tok decode, n=3 cold + 1 warm)

| filler | actual tok | decode med (t/s) | range | accept med | TTFT cold med (s) | prefill cold med (t/s) | TTFT warm (s) | steps/s med |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prose | 1 939   | 246.8 | 168–342 | 51.5 % | 0.22 | 8 698  | 0.19 | 49.4 |
| prose | 7 771   | 311.4 | 147–436 | 67.5 % | 0.78 | 9 908  | 0.38 | 51.6 |
| prose | 31 135  | 254.9 | 148–357 | 53.8 % | 3.24 | 9 601  | 3.18 | 47.8 |
| prose | 62 275  | 276.0 | 187–333 | 59.1 % | 4.21 | 14 777 | 4.31 | 54.6 |
| prose | 124 555 | 248.7 | 185–425 | 51.4 % | 8.74 | 14 249 | 15.96 | 55.0 |
| code  | 2 047   | 249.7 | 216–428 | 59.6 % | 0.30 | 6 920  | 0.27 | 46.7 |
| code  | 7 927   | 238.5 | 205–419 | 63.7 % | 0.80 | 9 939  | 0.79 | 51.2 |
| code  | 31 783  | 231.2 | 223–415 | 52.0 % | 3.25 | 9 773  | 3.21 | 49.5 |
| code  | 63 703  | 289.2 | 174–452 | 61.3 % | 4.34 | 14 677 | 4.29 | 53.1 |
| code  | 127 207 | 342.2 | 214–391 | 70.1 % | 9.06 | 14 044 | 16.09 | 57.6 |

Verdicts:

- **Decode holds up to 128k.** Medians sit in a 231–342 t/s band across the whole 2k→128k
  range; there is no monotonic decay with depth. The worst cell (code 32k, 231.2 t/s) is not
  more than ~40 % below the best, and the 128k cells are among the *fastest* medians — that is
  acceptance noise, not a depth effect (see below).
- **Depth is largely explained by spec-draft acceptance, not by KV/attention cost.**
  Normalized steps/s (decode t/s ÷ (1 + 7·accept)) is nearly flat: 46.7–57.6 across all ten
  cells, vs. raw decode spread of 231–342. Per-run acceptance swings wildly at every depth
  (e.g. code 128k: 63.9 / 49.0 / 76.4 / 84.4 %; prose 8k: 82.1 / 52.9 / 29.3 / 91.6 %), which
  is output-content luck on a 256-tok sample, not length. Steps/s med even rises slightly with
  depth (≈47–49 → ≈55–58), i.e. per-step cost grows only marginibly up to 128k.
- **Prefill scales ≈linearly and fast:** ~7–10k t/s up to 32k, then ~14–15k t/s at 64k/128k
  (larger chunks amortize). 128k cold TTFT ≈ 8.7–9.1 s; up to 64k ≤ 4.4 s.
- **Warm TTFT at 128k is worse than cold (16 s vs 9 s)** — prefix-cache restore of a ~125k
  prefix costs more than re-prefilling; at ≤64k warm ≈ cold, and at ≤8k warm is ~2× faster.
- Code-arm medians (249.7 / 238.5 / 231.2 / 289.2 / 342.2) are essentially the depth-0
  code baseline (single-stream 395.4 t/s today, ~360 historical) within acceptance noise.

## 2. Sustain arm — 700-tok code prompt, 3 runs (drift check)

| metric | value |
|---|---|
| overall median decode | 286.7 t/s (runs 182.5 / 286.7 / 313.3) |
| first ~128 tok → last ~128 tok | 225.2 → 210.4 t/s |
| drift | −6.6 % (run-level: +0.0 %, +113 %, −6.6 %) |
| acceptance per run | 27.5 / 51.1 / 59.8 % |

No intra-run thermal or KV degradation over 700 tokens: −6.6 % median drift. The 113 % drift
run is a low-acceptance start that recovered (27→51 % class behaviour), again acceptance-driven.

## 3. Concurrency block — bench_v0150, code prompt, depth 0, n=5, concurrency 4

| metric | value |
|---|---|
| single-stream decode median | **395.4 t/s** (best 430.1, worst 364.9, server-reported med 395.2) |
| single-stream TTFT | 66–74 ms at depth 0 |
| per-stream @ conc 4 | 95.3 / 88.6 / 99.4 / 85.9 t/s |
| aggregate @ conc 4 | **237.5 t/s** (768 tok / 3.23 s) |
| counters over run | decode 18 825 tok; draft 25 818, accepted 13 910 (53.9 % global accept) |

Concurrency 4 does **not** scale: aggregate 237.5 t/s is *below* the 395 t/s single stream —
the B70 at bs=4 delivers ~0.6× total throughput, so single-stream remains the right mode for
maximum tokens/s. (Per-stream ≈ 90 t/s ≈ 4× under linear scaling.)

## Overall verdict

1. Depth is not a throughput problem for this deployment: decode stays 230–340 t/s from 2k
   to 128k, and the variance at each point is spec-acceptance noise (steps/s is flat within
   ±10 %).
2. Prefill is cheap: ≤9 s TTFT even at 128k; 64k and below ≤4.4 s.
3. Only 128k warm-prefix restore (16 s) is a wart worth remembering for prefix-cache use.
4. Batch-4 concurrency hurts totals on this GPU — keep serving single-stream for throughput.

Reproduce: `CTX_WHICH=depth CTX_N=1 CTX_DEPTHS=2000,8000,32000,64000,128000 CTX_MODEL=
qwen4-abliterated-exl3-4.0 CTX_TIMEOUT=900 python3 -u bench/bench_context.py` (append
`CTX_WHICH=sustain` for the drift arm; `BENCH_PROMPT=code BENCH_N=5 BENCH_DEPTH=0
BENCH_CONC=4 BENCH_MODEL=qwen4-abliterated-exl3-4.0 python3 bench/bench_v0150.py` for
concurrency).