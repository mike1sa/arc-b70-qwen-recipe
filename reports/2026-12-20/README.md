# 2026-12-20 — xe-serve v0.17.1 + abliterated EXL3 4.0 + baked pi-LoRA

Full detail for the current recipe (xe-serve v0.17.1, commit `a22781f`).
Checkpoint: `catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw` (EXL3 mul1 4.08 bpw; the 40
attention q/k/v/o projections are 6 bpw) with `harness-hub/Qwen4-35B-A3B-pi-adapted` LoRA
(r=32, alpha=64) baked offline via `scripts/merge_exl3_lora.py` (`W_target = W_old + 2.0*B@A`,
re-encoded to EXL3 mul1 6 bpw; median SNR 26.9 dB vs FP32 target). Live unit:
`configs/xe-serve-qwen4.service`.

All numbers: one B70 32 GB, 230 W cap, idle box, `bench/bench_v0150.py` code arm n=7 256-token
depth 0 client median unless stated.

| change | result |
|---|---|
| `XE_NGRAM_CACHE_MB=4096` (PLE NVMe row cache, default 256 MiB) | **+7-10% aggregate decode**; 8192 no further gain |
| runtime `--lora` active | **~16% slower** (disables fused QSA/GDN Hadamard paths): ~325 vs ~387 t/s no-LoRA |
| LoRA baked into weights, served with no `--lora` | **359.7 t/s median** (best 437.9); later n=5 code run **395.4 t/s** median (best 430.1) |
| depth sweep 2K-128K prompt | decode holds **231-342 t/s** (no decay); prefill ~7-10k t/s to 32K, ~14-15k at 64-128K; 128K cold TTFT 8.7 s |
| concurrency 4 | aggregate 237.5 t/s vs 395.4 single-stream (0.6x) |
| `--dflash-k 5` / `6` | 301.8 / 287.8 t/s vs 323.3 at k=7 -> keep **k=7** |
| `XE_DF_KV_INT8=1`, `--prefill-chunk 8192`, explicit `--exl3-prefill-dtype int8`, v0.18.0 | neutral or worse -> rejected |
| GPU power cap | driver hard-clamps at **230 W** (300/350 W writes ignored) |
| intelligence eval (49-item self-authored suite + behavior probes) | **49/49 budget-adjusted** (16/16 math, 20/20 MC, 8/8 coding, 5/5 instruction-following), 0 refusals; responses emit `reasoning_content` first -> allow >=600 tokens |

Flags: `--model /home/game/models/qwen4-abliterated-exl3-4.0 --ngram-table
/home/game/models/PLE/ngram_int8_row128.bin --ngram-residency nvme --max-concurrent 4 --kv-quant
int8 --max-seq 262144 --prefill-layer-slice 2 --prefill-chunk 4096 --dflash
.../Glimpse-Qwen4-35B-A3B --dflash-k 7` plus env `XE_GDN_SSTATE=bf16 XE_GDN_FUSED_M8=1
XE_NGRAM_CACHE_MB=4096`.

Public record: <https://www.localmaxxing.com/en/runs/cmxwiximi000xs301l6lhvrv2>.

Reports in this directory:
- `perf-tuning-2026-12-20.md` — ngram cache, LoRA cost, rejected levers
- `baked-validation.md` — baked checkpoint setup, quality diff, benchmark
- `depth-bench-2026-12-20.md` — 2K-128K throughput sweep
- `intel-eval-2026-12-20.md` — intelligence eval
- `lora-merge.md` — offline merge method + validation
- `dual-validation-2026-12-20.md` — rejected local fused-Hadamard patch
- `freeze-investigation-2026-12-20.md` — host hardware stability note

Caveat: the baked checkpoint is a fresh 6-bpw quantization of W+delta (requant noise ~4-5% RMS vs
LoRA delta ~0.1% RMS); greedy outputs matched runtime-LoRA references qualitatively.
