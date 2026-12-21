# Perf tuning — abliterated Qwen4 + pi-LoRA on B70 (2026-12-20)

Starting point: `qwen4-abliterated-exl3-4.0` + pi-LoRA, v0.17.1, idle code bench
(n=7, 256 tok) median **308.7 t/s** (base-model historical baseline: 394.7).

## Variant results (code arm, n=7, idle box, client medians)

| Variant | median t/s | best | accept rate | notes |
|---|---|---|---|---|
| LoRA, ngram-cache 256 MiB (default) | 308.7 | 381.4 | 64.3% | start |
| no LoRA, cache 256 | 334.7 | 402.2 | 53.7% | LoRA disables fused QSA/GDN paths |
| **no LoRA, cache 4096** | **387.1** | 442.7 | 61.9% | fastest |
| LoRA, cache 4096 | 324.2 | 348.2 | 68.8% | chosen base |
| LoRA, cache 4096, XE_DF_KV_INT8=1 | 316.8 | 362.0 | 69.1% | no gain, reverted |
| no LoRA, cache 8192 | 337.5 | 418.8 | 61.4% | ≈4096 on server avg (319 vs 323), wastes RAM |
| **LoRA, cache 4096 (final, confirm)** | **325.4** | 350.2 | 64.3% | +5.4% vs start |

Server aggregate decode rate (tokens/seconds, more stable than medians):
cache256 280–289 → cache4096 308–323 t/s (**+7–10%**).

## Findings
1. **`XE_NGRAM_CACHE_MB=4096`** (PLE NVMe row cache, default 256 MiB) is the big
   free win: +7–10% aggregate decode. 8192 gave nothing extra. Added to unit.
2. **LoRA costs ~5% aggregate / ~16% median** because an active LoRA disables
   fused QSA/GDN output-Hadamard, shared-expert folds and fused GDN M1/M8 fast
   paths (`src/qwen4_model.cpp:6663-6674,7272-7303,11975-11993`). It *raises*
   draft acceptance (69% vs 54–62%) but the fusion loss dominates.
   Dropping `--lora` is the single biggest remaining lever: **387 t/s**.
3. `XE_DF_KV_INT8=1` (drafter INT8 ring, `xmx-m16-open-i8kv`): neutral, reverted.
4. v0.18.0 has **zero Qwen4 decode changes** (research: `perf-research-2026-12-20.md`).
5. Keep: `--dflash-k 7` (adaptive-K on), `--prefill-chunk 4096` (8192 rejected
   upstream), `--exl3-prefill-dtype auto` (explicit int8 bypasses fast MoE path),
   `--ngram-residency nvme` (19.4 GiB table won't safely fit RAM).
6. Optional future lever (agent workloads, C>1): `--decode-steps-per-prefill 4`
   — upstream measured +45–75% per-stream at C6, ~neutral at C1.

## Applied permanently
`/etc/systemd/system/xe-serve-qwen4.service` + repo copy:
- added `Environment=XE_NGRAM_CACHE_MB=4096`
- everything else unchanged (abliterated model + pi-LoRA + Glimpse k7)
Service enabled/active, health ok.
## Round 2 (2026-12-20 late) — deeper optimization hunt
Tested via subagents (DeepSeek 1214 / MiMo), full reports in reports/:
- `variant-bench-2026-12-20.md`: --dflash-k 5 = 301.8, k6 = 287.8 (k7 = 323.3 wins).
  GPU power cap hard-clamped at 230 W by driver (240/250/300 W writes silently ignored).
- `dual-path-analysis.md` + `dual-path-fix.md` + `dual-validation-2026-12-20.md` +
  `qsa-only-validation.md`: custom patch (XE_LORA_FUSED_HAD) adding dual-output
  kernels to keep fused Hadamard paths alive with LoRA. Two real bugs found+fixed
  (prefill actq8 preemption, GDN reduction order), but greedy outputs still diverge
  from stock even QSA-only => the fused-rotation projection path is not bit-exact
  vs the stock LoRA path. REVERTED (flag 0, stock verified byte-identical).
  Local patch remains in xe-serve working tree (opt-in, off) + kernels-lora-fused/.
- Net permanent gain of the whole tuning effort: XE_NGRAM_CACHE_MB=4096 (+7-10%).
- Biggest remaining lever remains dropping --lora (~387 vs ~325 t/s median).
