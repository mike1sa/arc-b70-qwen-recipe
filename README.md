# Arc Pro B70 · Qwen4-35B-A3B · xe-serve recipe book

## Speed at a glance

| Metric | Measured |
| --- | --- |
| Single-stream decode (median) | **360–395 tok/s** |
| Single-stream decode (best) | **437.9 tok/s** |
| At 128K prompt depth | **231–342 tok/s** |
| 128K prefill | **~9 s** |

A measured, reproducible recipe for serving **Qwen4-35B-A3B** (a 35B-parameter MoE) at
**262,144-token context** on a **single Intel Arc Pro B70 32 GB** with the native
[`xe-serve`](https://github.com/SergiioB/xe-serve) engine. Current production setup
(2026-12-20): **xe-serve v0.17.1**, abliterated EXL3 4.0 bpw checkpoint with a pi coding-agent
LoRA baked in, running **360–395 tokens/s** median (up to **437.9 tokens/s** best measured) single-stream code decode and holding 231–342 t/s
all the way to 128K prompt depth.

## Headline features

- **Fast single-card serving** — 360–395 tok/s median, up to **437.9 tok/s** best measured, code decode on one Arc Pro B70 (230 W cap),
  no context decay from 2K to 128K tokens; 128K prefill ~9 s.
- **262,144-token context** — KV cache INT8, `--max-seq 262144`, prefix cache on.
- **Glimpse speculative decoding** — `--dflash-k 7` (block size 8); the single biggest speed lever.
- **PLE NVMe row cache** — `XE_NGRAM_CACHE_MB=4096` (up from 256 MiB default): **+7–10% aggregate
  decode**, the best free performance win found.
- **pi-adapted LoRA baked into the weights** — adapter behavior with none of the ~16% runtime-LoRA
  slowdown (details below).
- **Abliterated checkpoint** — fewer refusal behaviors (details below); quality retained on our
  49-item eval (16/16 math, 20/20 knowledge MC, 8/8 coding, 5/5 instruction-following, 0 refusals).
- **Honest tuning record** — every rejected lever documented (runtime LoRA penalty, k5/k6,
  prefill-chunk 8192, int8 prefill dtype, power cap clamp at 230 W, v0.18.0 no-gain, and a
  bit-exactness-failed local kernel patch).
- **Runs as a plain systemd service** — [`configs/xe-serve-qwen4.service`](configs/xe-serve-qwen4.service).

## What the model actually is (plain English)

### "Abliterated" — an uncensored variant

Abliteration is a weight-editing trick: a refusal behavior lives in a certain direction in the
model's weights, so you mathematically project that direction out (like erasing one axis) without
retraining the whole network. The result is the same model with most of the "I can't help with
that" reflex removed. It can answer more freely and may sometimes sound different in tone.

Our checkpoint is `catonooka/Qwen4-35B-A3B-Heretic-Abliterated-EXL3-4.0bpw` — Qwen4-35B-A3B
abliterated, then compressed to EXL3 4.08 bpw (4-bit-ish) for the 32 GB card. On our graded
49-item suite it scored 100% (budget-adjusted) and produced **0 refusals** on benign probes.

### The "pi adapter" — a tiny behavioral fine-tune for the pi coding agent

The `pi adapter` (`harness-hub/Qwen4-35B-A3B-pi-adapted`) is a **LoRA**: a small add-on (only
~27 MB, 6.9M trainable parameters) that nudges the 30 GB model's behavior toward the pi coding
agent's workflows — tool-calling style, agentic reasoning, response formatting — without changing
the model's knowledge. It attaches only to the attention projections (q/k/v/o) of the 10
full-attention layers.

**Why baked in?** At serve time, a runtime LoRA forces xe-serve off its fused fast paths, costing
~16% speed (325 vs 387 t/s). We therefore merged the adapter directly into the weights offline:
`W_new = W + 2.0 · B·A`, then re-encoded to EXL3 (script:
[`scripts/merge_exl3_lora.py`](scripts/merge_exl3_lora.py)). The model now serves with no
`--lora` flag and keeps full speed. Caveat: because the merged weights are re-quantized to 6 bpw,
the adapter's tiny delta (~0.1% RMS) is partly below quantization noise (~4–5% RMS); greedy
outputs matched the runtime-LoRA references qualitatively, so treat the baked adapter as a
"behavioral flavor" rather than bit-exact.

## Current recipe (2026-12-20)

See [`reports/2026-12-20/README.md`](reports/2026-12-20/README.md) for the full 2026-12-20
benchmark tables, depth sweep, intelligence eval, merge details, and flags, and the live unit in
[`configs/xe-serve-qwen4.service`](configs/xe-serve-qwen4.service). Public benchmark record:
<https://www.localmaxxing.com/en/runs/cmxwiximi000xs301l6lhvrv2>.

Quick summary: `--model /home/game/models/qwen4-abliterated-exl3-4.0 --ngram-table
/home/game/models/PLE/ngram_int8_row128.bin --ngram-residency nvme --max-concurrent 4 --kv-quant
int8 --max-seq 262144 --prefill-layer-slice 2 --prefill-chunk 4096 --dflash
.../Glimpse-Qwen4-35B-A3B --dflash-k 7` with `XE_GDN_SSTATE=bf16 XE_GDN_FUSED_M8=1
XE_NGRAM_CACHE_MB=4096`.

## Development history

## 2026-12-15 update — xe-serve v0.15.0 + EXL3 4.17 + Glimpse v1

Stable **v0.15.0** shipped (commit `97d89f0dea4b`, kernel pack `3a5bae0fa52f925b40afb34d8e6af26b38f257ddabcde42064ac0357b42819ee`).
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
`v0.15.0-rc.3`, sha256 `376343817cc64f464aaf87c8ddb76200634bf5a8de93fb1bf34ebeded27b8797`, 87 files, static audit all-pass) and promoted it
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
| CPU / RAM | Ryzen 7 1700X, 32 GB DDR4 (31 GiB usable, btrfs root) |
| Engine | `xe-serve` v0.15.0-rc.3 (`47007b72b91c`), kernel pack `v0.15.0-rc.3` (sha256 `376343817cc64f464aaf87c8ddb76200634bf5a8de93fb1bf34ebeded27b8797`) |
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
# fetch/xor the v0.15.0-rc.3 kernel pack into kernels/ (sha256 376343817cc64f464aaf87c8ddb76200634bf5a8de93fb1bf34ebeded27b8797, 87 files)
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
