# Arc Pro B70 · Qwen4-35B-A3B · xe-serve recipe book

Reproducible, measured tuning recipe for running a 35B-A3B Qwen4 MoE (EXL3 4.17 bpw since
2026-12-15; earlier rounds used XeBit 4.9) at 262K context on a **single Intel Arc Pro B70
(32 GB, BMG-G31)** with the [`xe-serve`](https://github.com/mike1sa/arc-b70-qwen-recipe) XPU engine. Every number here is from a measured A/B on
real agent traffic, not from a vendor slide.

**Headline (per-stream decode, weighted by real frequency):**

| regime | before | after | Δ |
|---|---|---|---|
| single-stream, all context lengths | 126.4 t/s | 151.7 t/s | **+20.1%** |
| 6 concurrent, 32–200K ctx | 33.6 t/s/stream | 46.7 | **+39.1%** |
| 6 concurrent, <32K ctx | 54.2 t/s/stream | 72.0 | **+33.0%** |
| TTFT (weighted) | 10.62 s | 10.16 s | **−4.3%** |
| 6-way inter-token p99 | 195 ms | 128 ms | **−34%** |
| VRAM | 30.30 / 30.30 GiB | 29.1 GiB + 0.2 GiB more KV | headroom gained |

Short-context live smoke on the production unit: 190.7 t/s (<8K), 185.5 (tool-JSON),
158.4 (thinking-heavy), 140.3 (93–200K @ C1), p99 16 ms, 62–66 °C, zero throttling.

## 2026-12-20 update — xe-serve v0.17.1 + abliterated EXL3 4.0 + baked pi-LoRA

Current production recipe (the one this repo's link points to): **xe-serve v0.17.1** (`a22781f`)
serving `catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw` (EXL3 mul1 4.08 bpw; attention
projections 6 bpw) with the `harness-hub/Qwen4-35B-A3B-pi-adapted` LoRA (r=32, alpha=64, q/k/v/o
on the 10 full-attention layers) **baked offline** into the EXL3 weights (`scripts/merge_exl3_lora.py`:
W_target = W_old + 2.0*B@A, re-encoded to EXL3 mul1 6 bpw; median SNR 26.9 dB vs FP32 target).
Live unit: [`configs/xe-serve-qwen4.service`](configs/xe-serve-qwen4.service).

Key findings (all measured on one B70 32 GB, 230 W cap, idle box, v0.17.1, `bench/bench_v0150.py`
code arm n=7 256-token depth 0 client median unless stated):

| change | result |
|---|---|
| `XE_NGRAM_CACHE_MB=4096` (PLE NVMe row cache, default 256 MiB) | **+7-10% aggregate decode**; 8192 no further gain |
| runtime `--lora` active | **~16% slower** (disables fused QSA/GDN Hadamard paths): ~325 vs ~387 t/s no-LoRA |
| LoRA baked into weights, served with no `--lora` | **359.7 t/s median** (best 437.9); later n=5 code run **395.4 t/s** median (best 430.1) |
| depth sweep 2K-128K prompt | decode holds **231-342 t/s** (no decay); prefill ~7-10k t/s to 32K, ~14-15k at 64-128K; 128K cold TTFT 8.7 s |
| concurrency 4 | aggregate 237.5 t/s vs 395.4 single-stream (sub-linear, 0.6x) |
| `--dflash-k 5` / `6` | 301.8 / 287.8 t/s vs 323.3 at k=7 -> keep **k=7** |
| `XE_DF_KV_INT8=1`, `--prefill-chunk 8192`, explicit `--exl3-prefill-dtype int8`, v0.18.0 | neutral or worse -> rejected |
| GPU power cap | driver hard-clamps at **230 W** (300/350 W writes ignored) |
| intelligence eval (self-authored 49-item suite + behavior probes) | **49/49 budget-adjusted** (16/16 math, 20/20 MC, 8/8 coding, 5/5 instruction-following), 0 refusals; responses emit `reasoning_content` first -> allow >=600 tokens |

Flags: `--model /home/game/models/qwen4-abliterated-exl3-4.0 --ngram-table
/home/game/models/PLE/ngram_int8_row128.bin --ngram-residency nvme --max-concurrent 4 --kv-quant
int8 --max-seq 262144 --prefill-layer-slice 2 --prefill-chunk 4096 --dflash
.../Glimpse-Qwen4-35B-A3B --dflash-k 7` plus env `XE_GDN_SSTATE=bf16 XE_GDN_FUSED_M8=1
XE_NGRAM_CACHE_MB=4096`. Public record:
<https://www.localmaxxing.com/en/runs/cmxwiximi000xs301l6lhvrv2>.

Reports: [`reports/2026-12-20/perf-tuning-2026-12-20.md`](reports/2026-12-20/perf-tuning-2026-12-20.md),
[`baked-validation.md`](reports/2026-12-20/baked-validation.md),
[`depth-bench-2026-12-20.md`](reports/2026-12-20/depth-bench-2026-12-20.md),
[`intel-eval-2026-12-20.md`](reports/2026-12-20/intel-eval-2026-12-20.md),
[`lora-merge.md`](reports/2026-12-20/lora-merge.md).
Caveat: the baked checkpoint is a fresh 6-bpw quantization of W+delta (requant noise ~4-5% RMS vs
LoRA delta ~0.1% RMS); greedy outputs matched runtime-LoRA references qualitatively. A local patch
to keep fused Hadamard paths with a runtime LoRA (`XE_LORA_FUSED_HAD`) was bit-exactness-tested and
**rejected** (greedy outputs diverged from stock; see `dual-validation-2026-12-20.md`).

## 2026-12-15 update — xe-serve v0.15.0 + EXL3 4.17 + Glimpse v1

Stable **v0.15.0** shipped (commit `97d89f0dea4b`, kernel pack `3a5bae0f…819ee`).
Rebuilt at the tag, moved to the **EXL3 4.17** kit (`18.90 GiB`) and the **Glimpse v1**
drafter (`--dflash-k 7`), PLE INT8 table on a non-compressed extent via
`--ngram-residency nvme`. Single stream, client post-first SSE delta, 256 out tokens,
T=1.0 / top_p 0.95 / top_k 20, KV `int8`, cold salted prompts:

| domain | rc.4 + DFlash-2 | 0.15.0 stock | **0.15.0 + Glimpse v1** |
|---|---|---|---|
| prose | 166.3 | 161.8 | **161.3** |
| code | — | 319.6 | **348.0** (n=5) · **354.0** (n=7), best 420.7 |
| math | — | 225.4 | **205.5** |
| C=4 aggregate | 237.3 | 243.8 | **248.4** |

`t/s ≈ 5.02 × accept% − 18` (R² ≈ 0.97): 290 t/s is crossed at **acceptance < 61 %**, not by
context depth (steps/s stay flat at 50–58 from 2 k to 128 k). Prose is domain-capped, so the
prose column is not a hardware ceiling. Depth's real cost is prefill: 0.2 s TTFT at 2 k,
3.3 s at 32 k, 16 s at 128 k.

This **supersedes the rc.3 + MTP-3 + dsp4 / XeBit4.9 route** (still documented below with
its original numbers, marked historical). Speed-only: `spec_parity` is unmeasured, release
gates R2/R3/R4/R8 are not met. Full write-up, tables, rejected arms and gate status:
[`reports/qwen4-v0150-glimpse-2026-12-15.md`](reports/qwen4-v0150-glimpse-2026-12-15.md).

## 2026-12-14 evening update — rc.3 + dsp4 promoted (historical — superseded 2026-12-15)

There is **no stable `v0.15.0` upstream**: only `v0.15.0-rc.1/2/3` exist and `main` is
`47007b72b91c`. We built that commit as **`v0.15.0-rc.3`** (kernel pack
`v0.15.0-rc.3`, sha256 `376343817cc6…b8797`, 87 files, static audit all-pass) and promoted it
with `--mtp-k 3`, `XE_GDN_SSTATE=bf16` and `--decode-steps-per-prefill 4`.

| regime (per stream) | rc.2 K3+GDN | rc.3 K3+GDN | rc.3 + dsp4 | dsp4 vs rc.3 |
|---|---|---|---|---|
| single stream, all contexts | 151.7 | 152.4 | **153.8** | +0.9% |
| 6 concurrent, 32–200K ctx | 46.7 | 46.2 | **81.1** | **+75%** |
| 6 concurrent, <32K ctx | 72.0 | 69.9 | **101.4** | **+45%** |
| TTFT, 6-conc long | 48.21 s | 47.98 s | 46.97 s | −2.1% |
| p99, 6-conc long | 128 ms | 132 ms | 106.8 ms | −19% |
| p99, 6-conc short | 97 ms | 94.9 ms | 67.8 ms | −29% |
| watts, 6-conc short | 196 | 196 | 188 | −4.1% |

Same caveat as below: the dsp4 C6 gains are **per-stream**, because decode is interleaved into
prefill and streams finish sooner while the cold batch stays prefill-bound. The six long-cell
batch walls total 356.8 → 344.6 s (−3.4%), i.e. aggregate batch throughput ≈+1.9%, not +75%.
dsp4 is a latency/streaming lever, not fleet capacity. K4 inverts (147.2 t/s, p99 19.8 ms), and
the GDN-bf16 ablation repeats at +1.7% (149.9 → 152.4).

**Correction story.** The previous edition listed dsp4 as rejected on a C6-long −1.7% receipt.
That receipt was invalid: `bench/variant.py`'s `compose()` silently dropped any `set` flag not
already present in `base-args.json`, so the "dsp4" arms ran plain rc.2-K3. The rerun with the
fixed harness reversed the verdict; the old numbers are void, not comparable.

---

## 1. Hardware / stack baseline

| item | value |
|---|---|
| GPU | Intel Arc Pro B70 32 GB, `bmg_g31`, 230 W cap, 2800 MHz pinned |
| CPU / RAM | Ryzen 7 1700X, 16 GiB DDR4 (btrfs root) |
| Engine | `xe-serve` v0.15.0-rc.3 (`47007b72b91c`), kernel pack `v0.15.0-rc.3` (sha256 `376343817cc6…b8797`) |
| Model | `qwen4-35b-a3b-xebit4.9` — 1,452 tensors, 4.883 bpw, PLE table 9.54 GiB streamed from NVMe |
| Sampler | `--kv-quant manifold_3b`, `--max-seq 262144`, `--max-concurrent 8` |

Build note: the kernel pack resolves relative to **`$PWD`**, not the binary path. Launch from
the worktree root or the pack is not found (`main.cpp:113-131`).

## 2. The recipe (flags that actually paid)

```ini
ExecStart=/srv/xe/xe-serve-v150/build/xe-serve serve \
  --model  /srv/models/qwen4-35b-a3b-xebit4.9 \
  --ngram-table /srv/models/Qwen4-35B-A3B-PLE/ngram_lm4_row128.bin \
  --mtp-k 3 \                         # ← biggest single lever, see §3
  --decode-steps-per-prefill 4 \      # ← rc.3: +75% long / +45% short per-stream at C6
  --prefill-chunk 4096 \              # ← 2048→4096: −4.2…−4.9% cold TTFT (Welch t≈−2.65)
  --max-seq 262144 \
  --max-concurrent 8 \
  --kv-quant manifold_3b \
  --thinking-token-budget 1024 \
  --port 8090
Environment=XE_GDN_SSTATE=bf16   # ← +1.7…+4.4% in 3/4 cells, p99 −10…−16%, frees VRAM
```

Ordered by payoff:

1. **`--mtp-k 3`** — multi-token prediction depth 3. On structured/agent output (tool JSON,
   diffs, prose-with-format) acceptance stays 65–78%, so 3 verify rows pay for themselves.
   `+20%` single-stream, `+39%` at 6-way long context.
2. **Engine `v0.15.0-rc.3`** — rc.2 added batched drafting at C>1 and faster long prefill;
   rc.3 is the current `main` build (no stable tag exists): a wash at C6, +0.5% at C1 over
   rc.2-K3+GDN (and +3.0% versus rc.2-K3 without GDN). At *equal* K=1 the engine is a wash; the win needs the deeper draft path.
3. **`--decode-steps-per-prefill 4` (dsp4)** — interleaves four decode steps into each prefill
   chunk. Neutral at C1 (+0.9%), +75% long / +45% short per-stream at C6 with lower p99 and
   watts; promoted after the harness bug that invalidated the first receipt was fixed (see the
   evening update above). It does not raise batch-wall throughput much.
4. **`XE_GDN_SSTATE=bf16`** — GatedDeltaNet recurrent state in bf16 instead of fp32.
   Shrinks state, frees VRAM for the KV pool, improves bf16-native kernels.
5. **`--prefill-chunk 4096`** — modest, consistent cold-TTFT win. 8192 showed no clean advantage.
6. **Keep `--max-concurrent 8`** — 16 raises aggregate decode but hurts per-stream streaming
   (23.5 vs 35.4 t/s at the time of measurement), which is what agent use feels.

## 3. How the K decision was actually made

The classic mistake: benchmark K on synthetic streams with repeated bodies. Prefix caching
then serves the "different" arms from cache and the numbers are garbage. Two contaminated
headline claims from an earlier round were retracted for exactly this reason (see
`reports/night-evidence-audit-2026-12-13.md`).

Correct method, as implemented in `bench/replay.py`:

- **Mine a real corpus** from the agent's own session logs (`scripts/pi-replay-sampler.py`),
  stratified by context bucket and task class, 32 cases.
- **Unique request body per case per rep**, and assert `cached_tokens == 0` / prompt-cache
  miss before recording a row.
- **Weight results by real traffic frequency**, not by case count.
- Run **2 reps**, report the rep-paired delta and the spread. Anything inside the spread is
  not a win.

Outcome on this workload:

| K | C1 full corpus | C6 long | C6 short |
|---|---|---|---|
| 1 | 126.4 | 33.6 | 54.2 |
| 2 | 142.9 | 40.6 | 67.8 |
| 3 | 144.3 → **147.9 (rc2)** | 45.1 → **46.7** | 67.3 → **72.0** |

K=3 wins in 6/6 rc.2 rep-cells. On the *older* engine it was not strictly monotone — which
is why "deep K dies at concurrency" looked true once and is false: that verdict came from a
cross-corpus comparison with a shared body cache.

## 4. Rejected levers (with the number that killed them)

| lever | result | verdict |
|---|---|---|
| `--thinking-token-budget` unset | −3.2% | rejected (raising it is worse still — it lengthens the serial window) |
| `--prefill-chunk 8192` | "−10.8% TTFT" collapsed to ~0% once cache contamination was removed | rejected |
| `--max-concurrent 16` | per-stream decode 23.5 vs 35.4 t/s | rejected |
| KV `manifold_4b` / `manifold_5b` | worse | rejected |
| `manifold_2b` | not tested — needs 2b canary coverage | deferred |
| `--no-vision` | VRAM trade not worth it at 8K image budget | rejected |
| power cap 190 W / 150 W, 2800 MHz pin held | slower / no gain | rejected |
| MTP sidecar 1207 | +0.44 GiB does not fit in 0 GiB free without violating the 262K/no-vision config | deferred |
| DFlash-2 draft model | no win over the built-in MTP path | rejected |
| `xe-vllm`/vLLM XPU path, upstream "150 W is faster", "headless +43%" | did not reproduce | ignored |

## 5. Pitfalls that will waste your night

1. **Prefix cache silently invalidates every A/B.** Assert a miss on every request.
2. **`pkill -f "xe-serve serve"` matches the harness shell** and kills your own session
   (exit 143). Use `ss -ltnp | grep 8090` to get the exact PID.
3. **`setsid … & echo $!` captures the wrapper, not the engine.** The orphan keeps answering
   `/health` while the unit's engine cannot bind. Recovery: find the listener by port,
   `kill -TERM`, wait for `[http] Shutdown complete`, then `systemctl start`.
4. **A cold 6-slot batch is prefill-bound.** Per-stream gains do not equal batch wall-time
   gains (+39% per stream = +7% on cold batch wall time here). Report both.
5. **`sysfs` link speed can report `2.5 GT/s x1` behind a PCIe switch on a perfectly healthy
   card.** Upstream receipts show the same on their hardware. Do not chase it if throughput
   matches reference numbers.
6. **A `set` flag the harness does not know is a silent no-op.** If your variant composer only
   substitutes flags already in the base argv, a new flag is dropped and the arm runs the
   baseline. Assert the launched argv (or `--dry-run`) before trusting an A/B — this is how a
   real +75% lever was first reported as a −1.7% loss.
7. **Long-context decode drop is box-specific.** Upstream is flat (±2.8%) to 256K; this box
   fell 4.3× per step at 83K until the rc.2 + K3 + GDN-bf16 combination. Check flags before
   blaming the model.

## 6. Canaries

`bench/canary.py` needle-in-haystack at 128K and 248K — 5/5 both, on the promoted candidate,
before flipping the unit. Quality gate is mandatory for any KV-quant or state-precision change.

## 7. Repo layout

```
bench/     xe-bench.py (runner) · variant.py (flag/env matrix) · replay.py (real corpus A/B)
           canary.py · variants.json · base-args.json · bench-classes*.json
scripts/   pi-replay-sampler.py (mine your own corpus) · xe-results-stats.py
           night-decision-table.py (weighted, rep-paired table) · night-summarize.py
configs/   xe-serve-qwen4.service.v0150 (0.15.0 + EXL3 4.17 + Glimpse v1, live)
           b70-qwen4.service (rc.2) · b70-qwen4.service.v150 (rc.3 + dsp4, historical)
submissions/ qwen4-35a3-xeserve-v0150-glimpse-1xb70.json (localmaxxing payload)
reports/   qwen4-v0150-glimpse-2026-12-15.md   ← current: 0.15.0 + Glimpse v1
           qwen4-tuning-2026-12-14-night.md   ← full write-up, decision tables, caveats
           night-build-v150.md                ← rc.3 build + pack/audit receipt
           qwen4-tuning-2026-12-13.md         ← first round + §10 corrections appendix
           night-evidence-audit-2026-12-13.md ← how 3 headline numbers were caught lying
           night-research-2026-12-13.md       ← upstream diff + leverage ranking
```

Not included: the replay corpus itself (mined from private session logs — regenerate it with
`scripts/pi-replay-sampler.py`), model weights, kernel packs.

## 8. Reproduce

Paths below assume the engine checkout at `/srv/xe` and model weights at `/srv/models` —
edit them to your layout. Scripts take `--root` where relevant.

```bash
# 1. build rc.3 (no stable v0.15.0 tag exists); keep rc.2 for A/B
git clone <xe-serve> xe-serve-v150 && cd xe-serve-v150 && git checkout v0.15.0-rc.3
# fetch/xor the v0.15.0-rc.3 kernel pack into kernels/ (sha256 376343817cc6…b8797, 87 files)
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j16
python3 tests/audit_static.py

# 2. mine a corpus from your own agent sessions
python3 scripts/pi-replay-sampler.py --sessions ~/.pi/agent/sessions --out bench/replay-cases.json

# 3. baseline vs candidate, weighted, cache-asserted, 2 reps
python3 bench/replay.py --tag before --variant base
python3 bench/replay.py --tag after  --variant v150-k3-dsp4
python3 scripts/night-decision-table.py

# 4. quality gate, then promote
python3 bench/canary.py --tokens 131072 --tag pre-promote-128k
python3 bench/canary.py --tokens 253952 --tag pre-promote-248k
sudo cp configs/b70-qwen4.service.v150 /etc/systemd/system/b70-qwen4.service && sudo systemctl daemon-reload
sudo systemctl restart b70-qwen4.service && curl -s localhost:8090/health
```

## 9. License

MIT for the code and docs in this repo. Numbers are from one machine; treat them as a
starting hypothesis for yours, and re-measure with `bench/replay.py` before you trust them.
