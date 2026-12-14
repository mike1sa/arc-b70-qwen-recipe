# Qwen4-35B night tuning, 2026-12-14 — real-traffic replay, v0.15.0-rc.2, promoted

Engine now live: `xe-serve` **v0.15.0-rc.2** (commit `8a4b2b40ad22`, kernel pack
`v0.15.0-rc.1` / sha256 `4bc82fc6…`) from worktree `/srv/xe/xe-serve-rc2`,
`--mtp-k 3`, `XE_GDN_SSTATE=bf16`, `--prefill-chunk 4096`, `--max-concurrent 8`,
`--kv-quant manifold_3b`, `--thinking-token-budget 1024`.
Model unchanged (`models-store/qwen4-35b-a3b-xebit4.9`), card unchanged (1× Arc Pro B70, 230 W).

Promotion window: `2026-12-14T00:36–00:40Z` (canaries 00:36, unit installed 00:38, live smoke
00:40 — file/JSON timestamps; the hand-off's "06:40Z" is the same event on another clock).
Rollback: `configs/b70-qwen4.service.v14-rollback`; promoted copy
`configs/b70-qwen4.service.rc2-promoted` (= `/etc/systemd/system/b70-qwen4.service`).

Everything below is recomputed from raw rows in `bench/results-xe.jsonl` with
`scripts/night-decision-table.py` (new, this report's source), pooling **both reps**, weighting
each request by the sampler's `case_weight`. 978 overnight + 16 post-promotion replay requests,
0 failures, 0 KV-pool exhaustion, 0 prefix-cache hits (the per-request nonce holds).

## 0. TL;DR

**Decode, per stream, real pi traffic, 32-case replay corpus, both reps pooled:**

| cell | old live v14.1-K1 | now live rc2-K3+GDN | Δ | rep-paired check |
|---|---|---|---|---|
| C1 full corpus (all 32 cases) | 126.4 | **151.7** | **+20.1%** | +19.3% / +20.8% |
| C1 <8K | 143.1 | 173.9 | +21.5% | — |
| C1 8–32K | 136.1 | 156.0 | +14.6% | — |
| C1 32–93K | 135.8 | 161.6 | +19.0% | — |
| C1 93–200K | 121.9 | 147.8 | +21.3% | — |
| C1 >200K | 96.5 | 128.5 | +33.2% | — |
| C6 long (32–200K, 6 slots) | 33.6 | **46.7** | **+39.1%** | +40.0% / +38.1% |
| C6 short (<32K, 6 slots) | 54.2 | **72.0** | **+33.0%** | +26.3% / +39.8% |

**Latency:** C1 TTFT 10.62 s → **10.16 s (−4.3%)**; C6 long TTFT 49.78 → 48.21 s (−3.2%),
ITT p99 **195 → 128 ms (−34.6%)**; C6 short p99 119 → 97 ms (−19%).
All four headline deltas (+20% C1, +39% C6 long, +33% C6 short, TTFT ≈−3%) reproduce; TTFT is
slightly better than claimed (−4.3% pooled, −4.1…−4.6% per rep at C1).

**Live smoke on the promoted unit** (`bench/replay-live-post-promote.json`, 16 cases, 1 rep,
weighted 151.1 t/s, p99 16.4 ms, 0 fails): `<8K 190.7`, `tool-json 185.5`, `thinking-heavy 158.4`,
`93–200K 140.3` t/s. Those are single-rep point readings; the pooled two-rep replay value for
<8K is 173.9 (short-context decode varies ±8% run to run), so use the table, not the smoke, to
rank builds.

**Three honest caveats.** (1) These are **per-stream** numbers: cold 6-slot batches are
prefill-bound (TTFT 48.5 s of a 53.6 s batch wall), so *aggregate* batch throughput only rises
**+7.0%** (long) / **+5.5%** (short) — agent-perceived streaming speed, not fleet capacity.
(2) C1 ITT p99 gets **worse**, 13 → 16 ms (+27%): negligible absolutely, but K3 is a
steady-state-jitter trade at C1 and a large win at C≥6. (3) Acceptance *falls* 86.7% → 72.5%
while decode rises — tokens/step 1.87 → 3.18 (+70%) — so acceptance alone is the wrong metric
for a deeper draft tree.

Promoted on §3.1–3.3 (K verdict, rc2 delta, GDN), the 5/5 canaries and a clean 120 s live smoke.
Rejected: budget-unset (−3.2%), kv2b (unrun, plumbing), 1207 sidecar (no VRAM). The first
"dsp4 rejected" verdict below is **void** — that receipt never applied the flag; see §12 for the
real dsp4 measurement and its promotion.

## 1. Method

- **Corpus**: `bench/replay-cases.json` (schema 1), 32 real pi requests sampled from 414 session
  logs by `scripts/pi-replay-sampler.py` — 4/6/12/6/4 cases in <8K, 8–32K, 32–93K, 93–200K,
  >200K; 17 thinking-heavy, 11 tool-JSON, 3 prose, 1 code; `case_weight` = bucket weight ÷ cases.
- **Harness**: `bench/replay.py` via `bench/variant.py` (stop unit → launch variant → `/health`
  → warm → replay → restore). Unique nonce per request, so `cached_tokens = 0` on every request;
  `max_out 192`; pi's own `T=0.3 / p=0.9`, `thinkingLevel low`.
- **Cells**: C1 = all 32 cases, concurrency 1; C6L = 18 long cases, 6 slots; C6S = 10 short
  cases, 6 slots. Two reps each.
- **Metrics**: client decode t/s per request, TTFT, ITT p99, acceptance weighted by drafts, and
  the **rep-level spread** (min/max of per-rep weighted decode) as the significance check. Noise
  floor: decode ±3%, TTFT ±0.1 s, acceptance ±3 pt.
- **Verification rule**: every claimed delta is also recomputed **within each rep**
  (rep0-vs-rep0, rep1-vs-rep1). A pooled delta that inverts in one rep is reported as not
  established, not as a win.

Two known weaknesses of the C6S cell: (a) 10 cases on 6 slots gives two batches, short outputs
finish early and free slots, so per-stream decode is bimodal (19–34 vs 100–172 t/s for the same
arm) and depends on batch composition — rep spread 8–19%; (b) output length varies per run,
changing contention. C6S is used **directionally**, corroborated by batch aggregate throughput
(out-tokens ÷ `batch_wall_s`, stable to ±2%) and by TTFT/p99.

## 2. Decision table (raw, both reps pooled)

`n` = ok requests, `dec` = weighted decode t/s, `lo/hi` = min/max per-rep weighted decode,
`acc` = acceptance weighted by drafts. Source: `python3 scripts/night-decision-table.py`.

| engine | cell | n | dec | rep lo | rep hi | spread | TTFT s | p99 ms | acc |
|---|---|---|---|---|---|---|---|---|---|
| v14.1 K1 (old live) | C1 | 64 | 126.4 | 125.1 | 127.6 | 2.0% | 10.62 | 13 | 86.7% |
| v14.1 K1 | C6L | 36 | 33.6 | 33.2 | 34.0 | 2.3% | 49.78 | 195 | 83.7% |
| v14.1 K1 | C6S | 20 | 54.2 | 53.6 | 54.8 | 2.1% | 6.85 | 119 | 75.8% |
| v14.1 K2 | C1 | 64 | 142.9 | 142.5 | 143.3 | 0.5% | 10.55 | 15 | 78.3% |
| v14.1 K2 | C6L | 36 | 40.6 | 39.8 | 41.5 | 4.4% | 49.58 | 160 | 77.0% |
| v14.1 K2 | C6S | 20 | 67.8 | 65.6 | 70.0 | 6.5% | 6.97 | 107 | 69.0% |
| v14.1 K3 | C1 | 64 | 144.3 | 140.6 | 148.0 | 5.1% | 10.56 | 16 | 70.1% |
| v14.1 K3 | C6L | 36 | 45.1 | 44.2 | 45.9 | 3.7% | 49.98 | 161 | 66.3% |
| v14.1 K3 | C6S | 20 | 67.3 | 66.9 | 67.7 | 1.1% | 6.87 | 104 | 59.1% |
| rc2 K1 | C1 | 64 | 124.5 | 123.4 | 125.5 | 1.7% | 10.22 | 12 | 85.3% |
| rc2 K1 | C6L | 36 | 34.2 | 33.8 | 34.5 | 2.1% | 48.56 | 190 | 84.8% |
| rc2 K1 | C6S | 20 | 55.3 | 53.9 | 56.7 | 5.2% | 6.91 | 117 | 81.5% |
| rc2 K2 | C1 | 64 | 144.1 | 141.9 | 146.3 | 3.1% | 10.21 | 15 | 79.5% |
| rc2 K2 | C6L | 36 | 41.9 | 41.3 | 42.4 | 2.4% | 48.71 | 166 | 76.5% |
| rc2 K2 | C6S | 20 | 64.2 | 62.3 | 66.2 | 6.2% | 6.96 | 113 | 66.6% |
| rc2 K3 | C1 | 64 | 147.9 | 142.6 | 153.1 | 7.1% | 10.20 | 16 | 71.2% |
| rc2 K3 | C6L | 36 | 45.8 | 45.6 | 46.0 | 0.8% | 48.47 | 142 | 68.3% |
| rc2 K3 | C6S | 20 | 69.0 | 62.5 | 75.6 | 18.9% | 6.90 | 115 | 59.9% |
| **rc2 K3+GDN** | **C1** | 64 | **151.7** | 149.3 | 154.2 | 3.2% | 10.16 | 16 | 72.5% |
| **rc2 K3+GDN** | **C6L** | 36 | **46.7** | 46.5 | 47.0 | 0.9% | 48.21 | 128 | 69.5% |
| **rc2 K3+GDN** | **C6S** | 20 | **72.0** | 69.2 | 74.9 | 8.0% | 6.73 | 97 | 61.0% |
| rc2 K3, budget unset | C1 | 64 | 143.2 | 141.0 | 145.3 | 3.0% | 10.20 | 16 | 68.9% |
| rc2 K3 + dsp4 **(VOID, §12)** | C6L | 36 | 45.0 | 44.6 | 45.4 | 1.8% | 48.65 | 162 | 70.0% |
| rc2 K3 + dsp4 **(VOID, §12)** | C6S | 20 | 74.1 | 73.6 | 74.6 | 1.4% | 6.80 | 107 | 64.9% |

Note on `v14.1 K3 / C1`: no `variant.py` run exists for that cell; the row is tag
`night-replay-k3`, the transient v0.14.1 `--mtp-k 3` engine from the first night session (same
nonce discipline). Its rep split is wider (140.6 / 148.0) — rep 0 ran while host analysis
competed for CPU. Flagged, not hidden.

Rep-paired deltas that matter (`Δ` per rep, not pooled):

| comparison | C1 | C6L | C6S |
|---|---|---|---|
| rc2 K3 vs v14 K3 | +4.2% / +3.0% | +3.2% / +0.2% | −6.6% / +11.6% |
| rc2 K2 vs v14 K2 | −0.5% / +2.6% | +4.0% / +2.0% | −5.0% / −5.3% |
| rc2 K1 vs v14 K1 | −0.1% / −0.9% | +1.9% / +1.6% | −1.6% / +5.9% |
| +GDN vs rc2 K3 | +0.1% / +0.3% (C1L) · +3.4% / +0.1% (C1S) | +2.0% / +2.1% | +10.6% / −0.8% |
| dsp4 vs rc2 K3 **(VOID, §12)** | — | −2.2% / −1.3% | +19.4% / −2.6% |
| budget unset vs rc2 K3 | +0.7% / −2.0% | — | — |

## 3. Verdicts, with the evidence that survives the rep check

### 3.1 K3 > K2 > K1 on real traffic — **accepted, on rc2 (the engine now shipping)**

Per-rep ordering, rc2: C1 125.5 < 141.9 < 142.6 (r0), 123.4 < 146.3 < 153.1 (r1);
C6L 33.8 < 41.3 < 45.6, 34.5 < 42.4 < 46.0; C6S 53.9 < 62.3 < 62.5, 56.7 < 66.2 < 75.6.
Six of six rep-cells monotone. Step sizes: K1→K2 +16…22%, K2→K3 +3% (C1) to +10% (C6L).

On v14 the order is **not** strictly monotone: C1 rep 0 has K2 142.5 > K3 140.6, C6S rep 1 has
K2 70.0 > K3 67.7 — both ~1–3%, inside the rep spread. Honest form: "on v0.14.1 K3 ≈ K2 and
never clearly better at C1/short; on rc2 K3 wins every cell", consistent with rc2's batched
multi-slot drafting (`XE_MTP_BATCH_DRAFT=1` default, exactly the C>1 plumbing v14.1 lacks).

Why the first night's "keep K=1" was wrong: it compared K3 at C=6 (26.3 t/s, 128 ms) against an
**archived** K1 C=8 number (43.3 t/s) taken on a different engine build, and it never ran the K
arms back-to-back. The paired A/B above (same corpus, same harness, same night) shows the
opposite: at cold C=6, K1 is 33.6, K2 40.6, K3 45.1 on the very same build.

### 3.2 rc2 > v14 at equal K — **accepted, with one honest exception**

- C6L (where the fleet actually runs): +1.7% (K1), +4.0/+2.0% (K2), +3.2/+0.2% (K3). Positive.
- C1: K3 +4.2/+3.0%, K2 −0.5/+2.6%, **K1 −0.1/−0.9%** — at K1 rc2 is a wash; its advantage is
  entirely the deeper-draft path plus batched drafting. C6S is noisy both ways
  (−6.6…+11.6%), so it is not used to rank builds.
- TTFT is consistently better on the prefill side (C1 −3.8%, C6L −2.5% at K1; −4.0% at K3),
  independent of K ⇒ a genuine engine delta. p99: rc2 K3 C6L 142 ms vs v14 K3 161 ms.

### 3.3 GDN bf16 — **positive on rc2-K3 in all four cells; near-zero at C1 long**

| cell | rc2 K3 | +GDN bf16 | Δ | rep-paired |
|---|---|---|---|---|
| C1 long (36 req) | 156.7 | 156.9 | +0.1% | −0.1% / +0.3% |
| C1 short (20 req) | 153.9 | 156.5 | +1.7% | +3.4% / +0.1% |
| C6 long | 45.8 | 46.7 | +2.0% | +2.0% / +2.1% |
| C6 short | 69.0 | 72.0 | +4.4% | +10.6% / −0.8% |

Direction is positive everywhere and grows with concurrency (state is per slot); C6L is the only
cell consistent in **both** reps (+2.0/+2.1%), and its ITT p99 drops 142 → 128 ms. It is free
(~480 MiB of state at C=16), so it ships regardless — but call it a **small** concurrency-side
win, not the +5.1% @65K the vendor guide advertises.

The "GDN was negative on v14-K1 short" claim in the hand-off is **not verifiable from local
data**. The only v14 GDN run in the record is `gdn-bf16-warm` (83K, C=6, warm): 48.5/48.2/49.5
t/s vs 50.8 base = −4.5%, i.e. negative at *long* warm C=6, not short. No v14 short-context GDN
run exists in `bench/results-*.jsonl` or `logs/variants/`. Treat that sentence as unproven; the
rc2 four-cell table above is the evidence that replaced it.

### 3.4 budget-unset — **rejected (−3.2%)**

`night-nobud-c1` (rc2 K3, `--thinking-token-budget` removed): 143.2 vs 147.9 = −3.2% pooled,
+0.7% / −2.0% per rep ⇒ no gain. The drafting-during-thinking hypothesis
(`budget_blocks_drafts()` gates drafts until `Phase::Closed`) does not pay on pi traffic: pi runs
`thinkingLevel low`, so the budget settles almost immediately. Keep 1024.

### 3.5 dsp4 (`--decode-steps-per-prefill 4`) — **rejected as default, valid conditional lever**

> **VOID receipt — see §12.** A harness bug in `compose()` silently dropped the flag, so the
> `night-dsp4-*` cells below are plain rc2-K3 runs. The real dsp4 A/B was rerun on rc.3 and the
> verdict reversed; the numbers in this subsection must not be cited as dsp4 evidence.

C6L −1.7% decode (45.0 vs 45.8) and **p99 162 vs 142 ms (+14%)** — worse on both axes where it
was supposed to help. C6S +7.4% (74.1 vs 69.0) with p99 107 vs 115 ms, but rep-paired
+19.4% / −2.6%: the short-context "win" is the same slot-reuse bimodality that makes C6S
unstable, and aggregate batch throughput only improves +5.2% (60.4 vs 57.4). Keep it as a
**conditional lever for a short-context, many-small-turns fleet**, gated behind its own A/B;
never as the default for long-context agent traffic.

### 3.6 kv `manifold_2b` — **untested, deferred (canary plumbing gap)**

`night-kv2b` is defined in `bench/variants.json` and was never launched. The blocker is
mechanical, not a decision: `bench/canary.py` only speaks to `http://127.0.0.1:8090`, and
`bench/variant.py` has no canary step, so a KV-quant variant's quality gate can only be run by
hand while that variant engine is up (between the replay and the unit restore). A 2-bit KV
change must never be recommended without the 5-needle gate, so it stays deferred until
`variant.py --canary` exists. Fix: ~15 lines — after `--replay` and before restore, shell out
to `canary.py` for each requested tension and fail closed on <5/5.

### 3.7 1207 MTP sidecar (`--mtp-weights qwen4_mtp_1207_xebit4.safetensors`) — **deferred**

Not local (absent from `models-store/`, needs a download), +0.44 GiB VRAM against
`30.30 / 30.30 GiB → 0 free`, so it requires `--no-vision` (−0.83 GiB ViT) or a ~0.5 GiB KV cut.
Upstream's +36–38% over serial is a *serial* comparison; our K3 already delivers +20% over K1 on
the same checkpoint head. Rank it below the RAM upgrade and below kv2b, and only run it if a
download + a vision-off fleet decision are both acceptable.

## 4. Canary results (quality gate for the promoted engine)

`bench/canary.py`: prose haystack, 5 unique codes at 10/30/50/70/90% depth, one retrieval
question per code on a shared prefix, `reasoning_effort: off`, exact-code match.

| haystack | needles | candidate (rc2 K3+GDN) | baseline (v14 K1, earlier) |
|---|---|---|---|
| 131,072 tok | 5 | **5/5 PASS** (cold TTFT 16.9 s, cached-prefix 0.57 s) | 5/5 PASS |
| 253,952 tok | 5 | **5/5 PASS** (cold 35.3 s, cached 1.26 s) | 5/5 PASS |

Both ran on the candidate engine (`logs/night/canary-engine.log`: `XE_GDN_SSTATE=bf16 active`,
`8 slots x max_seq=262144`, `kv=manifold_3b`) before the unit was installed, with no near-miss
answers. `manifold_3b` is unchanged by the promotion, so this is a regression gate — green.

## 5. Promotion and rollback

Promoted (already applied, 2026-12-14T00:38Z):

```bash
sudo install -m644 /srv/xe/configs/b70-qwen4.service.rc2-promoted \
     /etc/systemd/system/b70-qwen4.service
sudo systemctl daemon-reload && sudo systemctl restart b70-qwen4
```
Mirrors updated to match: `configs/engines.json` (binary → `xe-serve-rc2/build/xe-serve`,
`--mtp-k 3`, `env.XE_GDN_SSTATE=bf16`), `bench/base-args.json` (`--mtp-k 3`),
`bench/variant.py` `BIN` default → rc2.

Rollback (one file, no state, no model change):

```bash
sudo install -m644 /srv/xe/configs/b70-qwen4.service.v14-rollback \
     /etc/systemd/system/b70-qwen4.service
sudo systemctl daemon-reload && sudo systemctl restart b70-qwen4
curl -s http://127.0.0.1:8090/health   # expect "version":"0.14.1", vram ~24 GiB
```

Post-promotion state verified read-only: `is-active` → `active` for both units; `/health` →
`ok`, `0.15.0-rc.2`, `max_seq 262144`, vram 24.79 GiB, pool 3.72 GiB; `logs/qwen4-serve.log` →
`XE_GDN_SSTATE=bf16 active`, kv-pool 8.26 GiB, prefix-cache 2833 MiB; 100 s live replay →
16/16 ok, 151.1 t/s weighted, p99 16.4 ms.

## 6. Deferred levers, ranked

1. **Host RAM upgrade → PLE residency (biggest untested lever).** Host has 15 GiB; the 9.54 GiB
   PLE table is on NVMe (`residency=nvme, o_direct=yes, cache=256 MiB`), available RAM during the
   run was 11.1 GiB, prefix-cache budget 2.8 GiB. With 32 GiB: `--ngram-residency ram` +
   `ulimit -l unlimited` (mlock) in the unit, then `--prefix-cache-mb 4096–8192` and re-measure
   cold→warm transitions. The biggest published single-B70 gain, and it is not about MTP.
2. **kv `manifold_2b` behind the canary gate** — blocked only on `variant.py --canary` (§3.6).
   Must beat 142–148 t/s at ≥93K and hold 5/5 at 128K and 248K.
3. **1207 MTP sidecar** — needs a download and a VRAM donor (§3.7). Not before (1).
4. **dsp4 — VOID receipt, now promoted (§12).** The old conditional/rejected entry rested on a
   silent no-op flag; the real rc.3 A/B shows +75% long / +45% short per-stream at C6 and is live.
5. **compute-runtime 26.44.40734.11** (ours: 26.35.39758) — 0–3% expected, matches both 1× B70
   receipts upstream. Driver swap needs a reboot: cheap, low risk, low payoff.
6. **C16 re-test.** The old "16 slots = −33% per-stream" verdict came from v14.1, which has no
   batched drafting; rc2 ships `XE_MTP_BATCH_DRAFT=1` (+13.9% at C=4 upstream) and 16 slots × K3
   is exactly its target regime. Re-run before repeating the conclusion.

Not worth re-running (settled, for the record): `--prefill-chunk 8192`, power caps 150/190 W,
`--ngram-cache-mb` ≥1024, `--kv-quant manifold_4b/5b`, DFlash-2, `--prefix-cache-mb 512`,
fast-path `XE_*` envs, `--no-vision` for performance (VRAM donor only).

## 7. Resolving the old §5 "43–49 t/s at 128K" mislabel

`reports/qwen4-tuning-2026-12-13.md` §5 listed "128K, C=1, 43–45 t/s", which contradicted both
its own §3.5 (153.8 t/s at 83K, one slot) and the first night's 147.6 t/s at 93–200K. It is now
settled by measuring the same bucket in both regimes on one engine:

| 93–200K bucket | v14.1 K1 | rc2 K3+GDN |
|---|---|---|
| C1 (one stream) | 121.9 | **147.8** |
| C6 (6 slots, cold) | 34.5 | **50.3** |

So the 43–49 t/s band is a **C6-class per-stream** number (today's 50.3 and the warm 83K C6
synthetic 48.7–52.3 match it), mislabelled as C1. **C1 at 93–200K on the current engine is
140–160 t/s.** §5's table should be read with its C=1 row shifted by ~3×; the qualitative
conclusion (6× per-token cost at long context) is unaffected, only its magnitude.

## 8. Harness and ops lessons (write these into the next run's brief)

1. **Worker subagents are bwrap-sandboxed** (`PI_SANDBOXED=1`, unshared PID ns, `no_new_privs`,
   `/etc` read-only, no sudo). A sandboxed child can measure, aggregate and document, but
   **cannot** stop/start a unit — every privileged `variant.py` run must be executed by the
   parent session. Two of the night sessions burned their entire budget on this; the hand-off
   brief should say it before the agent rediscovers it.
2. **`pkill -f` self-match hazard.** `pkill -f "xe-serve serve"` matches the shell/variant
   command line that *contains* that string, so it kills the harness (and the tool call) along
   with the engine. Use `ss -ltnp | grep 8090` → exact PID, or `pgrep -x xe-serve`, or the
   bracket trick (`pkill -f "[x]e-serve"`).
3. **`setsid … & echo $!` gives the setsid wrapper's PID, not the engine's.** Capture the
   listener instead (`ss -ltnp`), or `setsid --fork` + `pgrep -n -x xe-serve`, and verify with
   `/health`'s `version` field before benching anything.
4. **Orphan-engine recovery** (a run killed between stop and restore leaves an unmanaged engine
   holding the card while `is-active` says inactive): `ss -ltnp | grep 8090` →
   `kill -TERM <exact pid>` → wait for `[http] Shutdown complete` → `systemctl start
   b70-qwen4` → `curl /health`. Never `pkill -f` (lesson 2). ~40 s, no reboot, no unit surgery.
5. **Canary plumbing is a real gap**: `canary.py` targets whatever is on `:8090` and
   `variant.py` has no canary hook, so no KV/quality-sensitive variant can be gated
   automatically. This is what blocked kv2b. Add `--canary` to `variant.py`.
6. **C6-short decode is not a trustworthy metric** on a 10-case/6-slot cell (bimodal slot
   reuse, 8–19% rep spread): report batch aggregate throughput and TTFT/p99 for short cells.
7. **A pooled delta is not evidence.** Every claim here that mattered was re-derived per rep;
   two "wins" in this dataset (dsp4 short, GDN short) invert in one rep and are labelled so.

## 9. Reproduction

```bash
cd /srv/xe
# decision table (this report's every number)
python3 scripts/night-decision-table.py            # add --json for machine form
# one arm end-to-end (parent session, needs sudo)
python3 bench/variant.py rc2-k3-gdn --replay night-gdn-c1    --replay-repeat 2
python3 bench/variant.py rc2-k3-gdn --replay night-gdn-c6    --replay-repeat 2 --concurrency 6 --replay-buckets 32-93k,93-200k
python3 bench/variant.py rc2-k3-gdn --replay night-gdn-c6s   --replay-repeat 2 --concurrency 6 --replay-buckets lt8k,8-32k
# quality gate (must run while the candidate engine is up)
python3 bench/canary.py --tokens 131072 --tag cand-128k && \
  python3 bench/canary.py --tokens 253952 --tag cand-248k
```

Artifacts: `bench/results-xe.jsonl` (tags `night-*`), `bench/replay-night-*.json`,
`bench/canary-night-canary-cand-{128k,248k}.json`, `bench/replay-live-post-promote.json`,
`logs/night/{p3..p8}-*.log`, `logs/night/{tuner,hardening}.md`,
`scripts/night-decision-table.py`, `configs/b70-qwen4.service.{rc2-promoted,v14-rollback}`.

## 12. Addendum 2026-12-14 evening: rc.3 + real dsp4

### 12.1 Harness bug: last night's dsp4 arms were silent no-ops

`bench/variant.py`'s `compose()` only replaced a `set` value when the flag already existed in
`bench/base-args.json`; a `set` key naming a **new** engine flag was dropped without warning.
Last night's base args did not carry `--decode-steps-per-prefill`, so the `night-dsp4-c6` and
`night-dsp4-c6s` runs launched plain **rc2-K3**. Their rows (45.0 / 74.1 t/s) are ordinary
rc2-K3 variance, not dsp4 receipts — §3.5, the §2 dsp4 rows and the §6.4 ranking are **VOID**.
The same bug made pc512/ng-cache*/slice*/moe-auto/tier3 arms no-ops; those levers were already
rejected or irrelevant, so no other published claim changes.

Fixed in `compose()`: after substitution, every `--flag` in `set` that is still absent from the
composed list is appended (flag + value). New runs log the exact argv, so a dry-run
(`variant.py <name> --dry-run`) now shows the flag.

### 12.2 rc.3 build facts (no stable v0.15.0 exists)

Upstream has not published `v0.15.0`: only `v0.15.0-rc.1/2/3` tags and releases exist, and
`main` is `47007b72b91c`. Built that commit as **`v0.15.0-rc.3`**:

| item | value |
|---|---|
| commit | `47007b72b91c` (published 2026-12-14T10:14Z, prerelease) |
| kernel pack | `v0.15.0-rc.3`, sha256 `376343817cc64f464aaf87c8ddb76200634bf5a8de93fb1bf34ebeded27b8797`, 87 files (29 stems × spv + 2 bins) |
| binary | `/srv/xe/xe-serve-v150/build/xe-serve` (`0.15.0-rc.3`, commit and pack SHA in banner) |
| static audit | `tests/audit_static.py` → ALL PASS (15 pass, 1 known warning, 0 fail) |

Full build log and verification: `reports/night-build-v150.md`. The binary self-reports rc.3;
relabelling it would require editing `src/version.hpp`/`install.sh` and would fail the audit's
version-parity gate, so it was left honest.

### 12.3 New decision table (rc.3, 2 reps, cache-asserted, 0 failures)

Source: `python3 scripts/replay-summary.py <tag>` on `bench/results-xe.jsonl`; `dec` is weighted
per-stream decode, `n` requests. rc2 controls are the same corpus from last night.

| engine | cell | n | dec t/s | TTFT s | p99 ms | acc | W |
|---|---|---|---|---|---|---|---|
| v150 K1 | C1 | 64 | 130.1 | 10.22 | 12.6 | 86.9% | 195 |
| v150 K2 | C1 | 64 | 148.0 | 10.07 | 14.7 | 78.1% | 200 |
| **v150 K3** | **C1** | 64 | **152.4** | 10.15 | 16.2 | 70.5% | 200 |
| v150 K4 | C1 | 64 | 147.2 | 10.05 | 19.8 | 68.4% | 199 |
| v150 K3 fp32 (GDN off) | C1 | 64 | 149.9 | 10.12 | 16.2 | 71.5% | 199 |
| **v150 K3** | **C6L** | 36 | **46.2** | 47.98 | 132.0 | 70.3% | 202 |
| **v150 K3** | **C6S** | 20 | **69.9** | 6.67 | 94.9 | 57.5% | 196 |
| **v150 K3 + dsp4** | **C1** | 64 | **153.8** | 10.07 | 16.0 | 70.7% | 201 |
| **v150 K3 + dsp4** | **C6L** | 36 | **81.1** | 46.97 | 106.8 | 65.9% | 201 |
| **v150 K3 + dsp4** | **C6S** | 20 | **101.4** | 6.48 | 67.8 | 61.1% | 188 |
| rc2 K3+GDN (control) | C1 | 64 | 151.7¹ | 10.16 | 16 | 72.5% | — |
| rc2 K3+GDN (control) | C6L | 36 | 46.7 | 48.21 | 127.6 | 69.5% | 203 |
| rc2 K3+GDN (control) | C6S | 20 | 72.0 | 6.73 | 96.5 | 61.0% | 196 |
| rc2 K3+GDN long subset | C1 | 44 | 149.9 | 13.39 | 16.2 | 77.8% | 203 |
| rc2 K3+GDN short subset | C1 | 20 | 156.5 | 1.92 | 16.4 | 59.0% | 194 |
| **live after promote** | C1 smoke | 16 | **156.4** | 3.84² | 16.4 | 59.7% | 181 |

¹ combined headline from §2 (long 149.9 + short 156.5, traffic-weighted).
² warm/prefix-cached smoke mix, not a cold-prefill cell; shown only to confirm the live unit.

### 12.4 Verdicts

- **K3 remains the peak on rc.3**: 130.1 → 148.0 → 152.4; **K4 inverts** (147.2, −3.4%) and
  makes C1 p99 worse (19.8 vs 16.2 ms), so the tree is past its useful depth. rc.3 K3+GDN C1 is
  +0.5% over rc2 K3+GDN (151.7) and +3.0% over rc2 K3 without GDN (147.9). At C6 rc.3 is a wash: 46.2 vs 46.7 (−1.1%) long, 69.9 vs 72.0
  (−2.9%, inside the known C6S bimodal spread) short.
- **GDN bf16 repeats**: 152.4 vs 149.9 fp32 = **+1.7%**, same small positive as rc2's +1.7…+4.4%.
- **dsp4 verdict REVERSED** (was "conditional/rejected-unevidenced", now **PROMOTED**):
  - C1 153.8 vs 152.4 = **+0.9%** (neutral), p99 16.0 vs 16.2 ms.
  - C6L 81.1 vs **46.2 same-engine control** = **+75%** (vs rc2 46.7 = +74%); p99
    132.0 → 106.8 ms (−19%), TTFT 47.98 → 46.97 s.
  - C6S 101.4 vs 69.9 = **+45%**; p99 94.9 → 67.8 ms (−29%), TTFT 6.67 → 6.48 s,
    watts 196 → 188.
  - Honest scope: these are **per-stream** completions. dsp4 interleaves decode into prefill,
    so streams finish sooner while the cold batch wall is still prefill-bound: the six C6L
    batch walls total 356.8 → 344.6 s (−3.4%), i.e. aggregate batch throughput ≈+1.9%
    (out-tokens/wall), not +75%. Report the per-stream win; do not extrapolate fleet capacity.
    C6S aggregate is bimodal (out-length dependent) and is not used to rank.
- **Canary gate**: 5/5 needles at 128K and 5/5 at 248K on the dsp4 candidate
  (`bench/canary-v150-cand-{128k,248k}.json`), zero near-misses.

### 12.5 Promotion and rollback

Promoted 2026-12-14 evening: rc.3 binary + `--mtp-k 3` + `XE_GDN_SSTATE=bf16` +
`--decode-steps-per-prefill 4`, with unchanged `--prefill-chunk 4096`, `--kv-quant
manifold_3b`, `--thinking-token-budget 1024`, `--max-seq 262144`, `--max-concurrent 8` and
vision on. `/health` reports `0.15.0-rc.3`. Post-promote smoke tag `live-post-dsp4`: 16/16,
156.4 t/s weighted, p99 16.4 ms, 181 W.

Rollback is one file (the previous rc.2 promotion): `configs/b70-qwen4.service.rc2-promoted`;
the rc.3 unit is `configs/b70-qwen4.service.v150`.

```bash
sudo install -m644 /srv/xe/configs/b70-qwen4.service.v150 \
     /etc/systemd/system/b70-qwen4.service
sudo systemctl daemon-reload && sudo systemctl restart b70-qwen4
curl -s http://127.0.0.1:8090/health      # expect "version":"0.15.0-rc.3"
```

### 12.6 What changes in the old rankings

- §3.5 / §6.4 dsp4: void → promoted (§12.4). The §2 rows labelled "rc2 K3 + dsp4" were rc2-K3
  votes, not dsp4.
- §3.1 K ordering: still K3 > K2 > K1, now with a measured K4 inversion on both throughput and
  C1 p99.
- §3.3 GDN: unchanged direction and magnitude; now reproduced on rc.3.
- KV2b still deferred (canary hook now exists in `variant.py --canary`, but no 2b run yet);
  1207 sidecar still deferred on VRAM.
