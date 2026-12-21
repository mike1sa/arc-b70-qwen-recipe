# Dual-path validation — 2026-12-20

Live server: `xe-serve-qwen4.service` on Intel Arc Pro B70, v0.17.1, abliterated EXL3-4.0
+ pi-LoRA + Glimpse dflash, `--kernels /home/game/intel/kernels-lora-fused`,
`XE_NGRAM_CACHE_MB=4096`, `--dflash-k 7`, `--lora /home/game/models/pi-adapted-lora`.
Engine `/home/game/intel/xe-serve/build/xe-serve` mtime 2026-12-20 11:09:45 (patched build).
Waited for VariantBench (`reports/variant-bench-2026-12-20.md`, final unit state reached
11:18:38) before starting; no concurrent benches.

## Step 1–3: Bit-exactness of `XE_LORA_FUSED_HAD=1` vs `0`

Greedy (`temperature=0`, `max_tokens=200`), content + reasoning_content captured in
`/tmp/val-dual-P{1,2,3}.txt` (flag=1) and `/tmp/val-stock-P{1,2,3}.txt` (flag=0).
Flag=0 outputs were re-run a second time and were byte-identical to the first flag=0
run for all three prompts (server is deterministic for the stock path).

| Prompt | Result | First divergence |
|---|---|---|
| P1 merge sorted lists | **DIFF** | Last line of 200-token reasoning: "Let's include a version" vs "...handling of empty lists, and that it works with any comparable items" |
| P2 KV cache | **DIFF** | Early (~token 20): "clear, accurate technical explanation" vs "clear, technically accurate explanation"; then formatting/content diverges throughout |
| P3 reverse linked list | **DIFF** | Early (~token 30): "Key considerations in Rust:" vs "There are a few common approaches:"; different struct/code choices |

**Verdict: FAIL — not bit-exact.** `XE_LORA_FUSED_HAD=1` changes greedy output on all
3 prompts relative to `XE_LORA_FUSED_HAD=0`, starting from the first divergent token
in 2 of 3 prompts. The dual kernel is therefore still numerically different from the
stock path despite the actq8-guard / GDN-reduction fixes (or another dual-path branch
still alters the logits).

## Step 2: Dual-fixed bench (flag=1)

Command: `BENCH_PROMPT=code BENCH_N=7 BENCH_DEPTH=0 BENCH_CONC=0 python3 bench/bench_v0150.py`
(raw log `/tmp/bench-dual.log`).

| Run | Client t/s | Server t/s |
|---|---:|---:|
| 1 | 273.8 | 273.7 |
| 2 | 329.4 | 329.2 |
| 3 | 338.7 | 338.3 |
| 4 | 352.4 | 353.8 |
| 5 | 288.7 | 288.6 |
| 6 | 246.6 | 246.5 |
| 7 | 336.2 | 335.9 |

**Median 329.4 / best 352.4 / worst 246.6 t/s (client).** Server median 329.2 t/s.

Metrics delta across the bench (from `/metrics` before/after):
- aggregate decode: 1772 tok / 5.926 s = **299.0 t/s**
- accept rate: 1438 / 2230 = **64.48%**

## Step 4: Stock bench (flag=0)

Raw log `/tmp/bench-stock.log`.

| Run | Client t/s | Server t/s |
|---|---:|---:|
| 1 | 326.3 | 326.1 |
| 2 | 365.0 | 364.8 |
| 3 | 239.4 | 239.4 |
| 4 | 337.8 | 337.6 |
| 5 | 225.3 | 225.2 |
| 6 | 277.4 | 277.3 |
| 7 | 261.5 | 261.3 |

**Median 277.4 / best 365.0 / worst 225.3 t/s (client).** Server median 277.3 t/s.

Metrics delta across the bench:
- aggregate decode: 1800 tok / 6.497 s = **277.0 t/s**
- accept rate: 1436 / 2406 = **59.68%**

Comparison: dual-fixed median 329.4 >= stock median 277.4, and >= stock − 5 (272.4).
However the performance gate is moot because the bit-exactness gate failed. Note the
stock run was noisier/lower than the earlier reference 323–325 t/s (best run 365 t/s,
worst 225 t/s), so cross-run B70 variance is large.

## Step 5: Final state

- All 3 diffs identical? **NO** → flag left **0**.
- `/etc/systemd/system/xe-serve-qwen4.service`: `Environment=XE_LORA_FUSED_HAD=0`
  (dflash-k 7, kernels-lora-fused, LoRA, ngram cache 4096 unchanged).
- Service restarted, `ActiveState=active`, `/health` = `{"status":"ok"}`,
  binary is the patched 11:09:45 build.
- Synced to `/home/game/intel/systemd/xe-serve-qwen4.service` (diff identical).

## Artifacts

- `/tmp/val-dual-P{1,2,3}.txt`, `/tmp/val-stock-P{1,2,3}.txt` (+ `val-stock2-P*` reproducibility)
- `/tmp/bench-dual.log`, `/tmp/bench-stock.log`, `/tmp/m-{before,after}-{dual,stock}.txt`
- `/home/game/intel/reports/dual-validation-2026-12-20.md` (this file)
