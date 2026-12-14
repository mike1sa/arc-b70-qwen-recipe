# Night research 2026-12-13/14 — xe-serve upstream delta, 174 t/s receipt, long-ctx decode

Read-only. GPU, systemd and :8090 untouched; `git` only inspected (refs/objects). Local HEAD confirmed `7673686f5c70` (`.git/refs/heads/main`).

## Verdict

Upstream **is** ahead now: `main` = `f4e31eee14d6` (2026-12-13 19:16Z), **69 commits** ahead of our `7673686`, and `v0.15.0-rc.1` (18:17Z) → `v0.15.0-rc.2` (`8a4b2b4`, 19:10Z) were tagged **after** our HEAD. The 12-13 delta is not tuning trivia: it adds native EXL3, a new 87-file kernel pack, **+22.6% 256K prefill** on XeBit4.9, **C=16/32 +10.3%/+12.7%**, and a 1× B70 short-code row of **125.41 serial / 233.17 MTP-K2 / 272.69 DFlash-7**. The "174 t/s" figure is **not** a B62 (no such card exists); it is a v0.14.0 1× B70 MTP-K2 row, and the fully-specified community receipts are **179.44** (`#143`) and **188.93** (`#147`). Our 83K cliff (151→~50 t/s while acceptance rises) has **no upstream equivalent**: published B70/B60 serial curves lose only 8–12% from 0K to 256K, so our long-context decode is ~2.5–3× below the published curve — a box-specific fault, not a known engine limit.

## 1. The "174 t/s" reproduction receipt

**No Intel Arc Pro B62 exists** in the Pro B-series (B50/B60/B65/B70 only, per Intel's own product table). Three distinct 174.x numbers exist; only two are real receipts:

| # | Where | Number | Hardware / config |
|---|---|---|---|
| A | `docs/BENCHMARKS.md` §7 + README picker (author, `v0.14.0`) | `174.9` MTP-K2 (`174.1` in README) | 1× B70, XeBit4.9, model-card sampling, `--mtp-k 2`, bf16 KV |
| B | `#132` `@maxious` (`v0.14.1`) | `174.89` MTP-K2 **at 32K** | **2× B60** `--tp 2`, XeBit6.1, INT8 KV; 0K is 209.13 |
| C | `#143` `@dtarkent2-sys` | **179.44** MTP-K2 | 1× B70, XeBit4.9, v0.14.1 — **this is the reproducible one** |

"B62" in the original note is almost certainly "2× B60" (row B) or a mis-transcription of row A. The exact recipe behind the 179.44 (closest to 174) is:

| Field | Value (verbatim from `#143`) |
|---|---|
| Build | xe-serve `0.14.1`, commit `7673686`, kernel pack `v0.14.0` |
| Model / quant | `Qwen4-35B-A3B-XeBit4.9`, 4.91 bpw, 18.28 GiB weights (18.74 with MTP), 20.69 GiB on disk |
| Draft | **checkpoint-native MTP**, `--mtp-k 2` (no `--mtp-weights` sidecar, no DFlash) |
| Sampling | model-card: `T=1.0, top_p=0.95, top_k=20, seed=42`, penalties default, thinking per model default |
| PLE | `--ngram-residency nvme --ngram-table ./ngram_int8_row128.bin` (19.37 GiB INT8 table, **not** LM4) |
| Prefill chunk | not passed → parser default `0` = auto (2048) |
| KV | bf16 (S1/S2 rows); scratch 433.6 MiB |
| Prompt | `xe_release_bench.py --profile quick`: 73-token prompt, 159 generated tokens, single SSE client |
| Decode metric | `(completion_tokens−1) / (end_stream − first_streamed_token)` |
| Result | 131.80 serial → **179.44** @ **1.99 tok/step** (+36.1%) |
| Env | none — `#143` states stock CLI, zero `XE_*` overrides |
| Host | Ryzen 9 5900XT, 46 GiB RAM, Ubuntu 26.04, kernel 7.3.0-1007-oem, `intel-opencl-icd 26.44.40734.11`, libze 1.34.0, PCIe Gen4 x16 (sysfs misreports 2.5 GT/s x1 — artifact) |

Second independent receipt `#147` (`@sbblol`, same day, 30.30 GiB card, 125.6 GiB RAM, Fedora 45): **135.16 serial → 188.93 MTP-K2, 2.15 tok/step**, 10,755.6 prefill, INT8 KV decode 129.23, k8v4 123.33, INT8+bf16-S-state 131.51. Same sampling; `--max-seq 131072`. Spread between the two B70s: serial 131.8 vs 135.2 (+2.6%), MTP 179.4 vs 188.9 (+5.3%) — board/silicon variance, not config.

## 2. Commits since 2026-12-13 (69 commits, `7673686`…`f4e31ee`)

| Hash | One-line effect | Area |
|---|---|---|
| `8bfb1bc` | QSA Wave 2: INT8 SLM scale ring, QKV i8 v2, coalesced indexer score — **prefill only** | QSA |
| `8d30412` | QSA Wave 3: zero-stall INT8 QSA prefill K/V load pipeline — **prefill only** | QSA |
| `a37d565` | Merge `t3/v015-bucket2-community-pack`: EXL3 zero-bias i8×u8 DPAS MoE prefill, 0 B spill on `bmg_g21`/`bmg_g31`, −50% DPAS in EXL3 decode | G31 kernels |
| `34d00a7` | L2-strip dense prefill extended to Gemma-4/Llama; EXL3 prefill chunk → 2048 | prefill |
| `704801c` | Qwen4: auto-disable embedded EXL3 MTP; EXL3 3.65/3.17 card receipts | EXL3 |
| `bb77626` | Docs/skills rewrite; kernel pack SHA `4bc82fc6…`, 87 files, 29 modules | docs |
| `b385dc5` / `8a4b2b4` | `v0.15.0-rc.1` / `rc.2` release prep | release |
| `c6c4444` | MTP lookahead check before prefix reuse (PR #120) — correctness for warm turns, no decode claim | MTP |
| `4a5241f` | Bound CPU MTP sampling to produced draft logits (PR #129) — fewer wasted top-64 ops | MTP |
| `382905d` | Tier-1 live-slot reuse above C>8 (PR #113): live hits 0%→89–100%, prefill −15…−44% | prefix/slots |
| `1258b35` | DFlash chaining from actual block size (PR #123) | DFlash |
| `5792202` | Surface Level-Zero virtual-memory refusal detail — `#139` **still open** | KV pool |
| `200da4f` / `e6e015b` | census packed-MTP sidecar; Unicode number tokenizer — no perf | misc |
| `f4e31ee` / `35e87e8` | Merge #138 (ZFS PLE note) and #120/#113/#141/#129/#116/#118/#123/#122 | merge |

**Not touched** (searched every commit message in the delta): no `USWC` commit, no KV-manifold-format commit, no GDN/QSA *decode* kernel change, no MTP draft-depth change beyond the two correctness PRs. The QSA work is explicitly prefill-side; the only decode-side wins are EXL3 (not our format) and the C>8 slot reuse. Adaptive-depth MTP is declared *"stays tracked for v0.15.1"*.

## 3. Long-context decode collapse — what upstream actually reports

Upstream's own depth curves do **not** collapse:

| Source | 0K | 32K | 128K | 256K | Δ 0K→256K |
|---|---|---|---|---|---|
| `#132` 2×B60 XeBit6.1 serial | 137.52 | 127.62 | 124.81 | 121.23 | **−11.8%** |
| `#132` same, MTP-K2 | 209.13 | 174.89 | 194.86 | 194.43 | −7.0% |
| `#143` 1×B70 serial | 131.80 (73 tok) | — | — | 126.0 @9.5K | ≈ −4% |
| v0.15.0 1×B70 XeBit4.9 | 120.49 (4K) | 120.87 | — | 117.18 | **−2.8%** |

Ours: 151.3 short → 116.7 @16K → **43.8 @128K** (prior audit), ~50 @83K tonight. Upstream is flat; we lose ~65%. Since only 10 of 40 layers carry KV and QSA reads ≈2,048 positions/query regardless of depth, a 4× per-step cost at 83K cannot be attention alone.

**Arithmetic that localises it.** Short: 151 t/s at ~1.95 tok/step ⇒ **12.9 ms/step**. At 83K at 50 t/s with 82–97% acceptance (~2.8 tok/step) ⇒ **~56 ms/step**, i.e. **4.3× the per-step cost**. Published B70 step cost grows ~1.1× over 256K.

**Documented precedent and fix branch — but not for Qwen4.** PR `#97` (`@Danmoreng`, open) is the only upstream artefact that shows this shape: Qwen3.5-4B on 1× B70 at 180 W, v0.14.1 decode `86.0` (32K) → `64.0` (65K) → `42.5` (131K) → `27.3` (261,888), and a `q35_long` paired-head shared-KV path that recovers it to `105.2 / 95.4 / 59.4 / 43.7` (+22.4 … +42.7%) while costing −7.9…−21.6% on 256-token prompts. Its own statement of the mechanism: the shared-KV path *"starts at the 64-split bucket (position 32,768)"*, i.e. a depth-dependent kernel switch. It is Qwen3.5-specific, rebased on v0.14.1, **not merged**, and does not apply to Qwen4.

Maintainer position on Qwen4 long context: none published beyond the flat curves above and `#106` (B65, 1M `k8v4`, decode 78.2 at 1,048,320 tokens). No maintainer explanation exists for a 3× collapse at 83K; `#139` (KV `zeVirtualMemMap` refusal ≥96K) is open with diagnostics only.

## 4. `XE_*` levers present in source/docs (not all exposed as flags)

Documented table (`docs/CLI-REFERENCE.md`, v0.15.0) — the ones with a decode/acceptance path:

| Env | Effect | Default | Note |
|---|---|---|---|
| `XE_GDN_SSTATE=bf16` | recurrent state 60→30 MiB/slot | fp32 | +5.1% decode @65K (v0.13.1 notes); frees 480 MiB at C=16 |
| `XE_MTP_BATCH_DRAFT` | batched multi-slot MTP drafting | **1** (new) | +13.9% at C=4; no C=1 effect |
| `XE_DFLASH_BATCH_PROPOSE` | batched multi-slot DFlash propose | **1** (new) | +11.5–15.7% C=4..8 |
| `XE_ADAPTIVE_K_U` | price verify rows by measured expert locality | off | needs `block_size ≥ 9`; C=1 only |
| `XE_DF_KV_INT8` | INT8 drafter KV ring | off | frees drafter VRAM |
| `XE_DFLASH_DEFER_CTX` | deferred-context drafting | off | long-ctx drafting |
| `XE_PREFILL_LAYER_SLICE` | same as `--prefill-layer-slice` | `0` | TBT only |
| `XE_NO_GRAPH` / `XE_DFLASH_NO_GRAPH` | disable graph replay | graphs on | regression, not a lever |

**Undocumented / rollback-only** (changelog only, *"A/B, rollback or diagnostics controls"*, not in CLI-REFERENCE): `XE_QSA_G12_SINGLE_PASS`, `XE_QSA_IDX_SCORE_NB4`, `XE_NO_MOE_FUSED_GU`, `XE_GDN_CONV_WY_FUSE`, `XE_DFLASH_HEAD_INPLACE`, `XE_DFLASH_COMMIT_TO_STOP`, `XE_DFLASH_ADAPTIVE_K`, `XE_G4DF_COMPACT_V`, `XE_NO_MALLOC_TRIM`. All are 180B-G12/dense-drafter/allocator specific; **none raises Qwen4 acceptance**. Two are worth knowing: `XE_NO_MALLOC_TRIM=1` disables a `malloc_trim(0)` added in v0.14.1 for the 26 GiB-RSS leak (#105) — only set it when profiling; `XE_DFLASH_HEAD_INPLACE=1` saves 0 B VRAM but +4.5% on the suffix cascade (2026-12-10 receipt).

Caveat for tonight: our binary is `v0.14.1`, so `XE_MTP_BATCH_DRAFT`, `XE_DFLASH_BATCH_PROPOSE`, `XE_EXL3*` and the QSA rollbacks **do not exist locally**. `XE_GDN_SSTATE`, `XE_ADAPTIVE_K_U`, `XE_NO_GRAPH`, `XE_PREFILL_LAYER_SLICE` do.

## 5. Intel driver / firmware, Dec 2026

- **Compute Runtime 26.44.40734.8**, published 2026-11-26, pairs with **IGC v2.43.9**, gmmlib 22.10.2, L0 loader 1.34.0; Battlemage = **Production**, OpenCL 3.0 (3.1 was reverted). Release notes list perf work for Crescent Island/Nova Lake only — **no Battlemage decode note**. `#143` runs a `26.44.40734.11` rebuild (same series).
- Our box: `26.35.39758` (IGC 2.40-class). Bump is 26.35 → 26.44 within one minor series; expectation low (0–3%), but it is the exact runtime two independent 1× B70 receipts used.
- **IGC 2.27–2.30 miscompile warning** (XeStrata release notes, 2026-12-05/10): affects Arc B-series on Ubuntu 26.04/Debian 13 defaults, *"cost of up to 10% in the decode of short prompts"*; fixed IGC is 2.41+ (Fedora 45). Our 2.40 is outside the stated window — do **not** chase this.
- Windows driver **32.0.101.9261 WHQL** (2026-12-10) and an OpenCL "B70 up to 3.9×" claim are **Windows-only**; no Linux `xe` kernel or firmware perf note for B70 in December. Phoronix's Linux-7.4 Battlemage item is Cloudflare-blocked and unverified — do not act on it.

## 6. Ranked levers for tonight's tuner

Ordered by expected effect on *our* symptoms (83K decode, then short decode). No lever requires touching the GPU config or the unit from this session.

| # | Change | Expected | Risk / cost |
|---|---|---|---|
| 1 | Drop `--thinking-token-budget 1024` (or 4096) | **+20–40%** on thinking traffic: drafts fire on 0.511 tok/token today, i.e. ~49% of decode runs serial (`main.cpp:225-226` blocks drafts until settled) | reasoning length unbounded; total tokens/request up |
| 2 | **Diagnostic first:** `--max-concurrent 1` at 83K | Isolates verify-batch amplification. At C=8, `decode_batch = min(16, C·(k+1)) = 16`; if the verify row count tracks `max_concurrent` rather than active slots, 83K pays 8–16 rows/step. A flat 83K number at C=1 proves it | one restart; loses 7 slots |
| 3 | `--mtp-k 2` **with** `--mtp-weights qwen4_mtp_1207_xebit4.safetensors` at 8K/32K/83K | v0.15.0 1×B70 short-code is 125.41 serial → **233.17 MTP-K2**; our 0.14.1 K=2 test (−7.8% @16K) used the checkpoint head | ~0.44 GiB VRAM (may not fit: 30.29/30.30 used) |
| 4 | `XE_GDN_SSTATE=bf16` | +5.1% decode @65K, frees 480 MiB at C=16 | exact at 4 depths per vendor; re-check needle |
| 5 | Build **`v0.15.0-rc.2`** (`8a4b2b4`) + 87-file pack `4bc82fc6…` | MTP-K2 233 vs 175 (+33%); 256K prefill +22.6%, 4K +3.7%; C=16/32 +10.3/+12.7%; XeBit4.9 "zero regression" | pre-release; full rebuild + new pack; `spillMemSize==0` gate; EXL3 pulls a 17.19 GiB download you don't need |
| 6 | `--ngram-residency mmap` (LM4 already in use) | +0–5% decode if kernel page cache beats the 256 MiB direct-mapped cache | page-cache pressure vs 2.71 GiB prefix cache |
| 7 | `--kv-quant bf16` **as an 83K A/B only** | Tells you whether 3-bit manifold dequant is the 83K tax; `#143` says INT8 costs 4.4% at 9.5K and k8v4 8.2% | loses ~5.1× KV capacity — test, don't ship |
| 8 | `--prefill-layer-slice 8` | p99 TBT ~450 ms → ≤15 ms under concurrency | TBT only, no decode; rejects `--pp/--tp` |
| 9 | `--decode-steps-per-prefill 4` | fewer prefill stalls per user token at C=8 | queued request TTFT ~4× worse |
| 10 | Compute-runtime 26.44.40734.11 (IGC 2.43.9) | 0–3%; matches both 1× B70 receipts | driver swap needs a reboot/reload — **out of scope tonight** |
| — | Do **not**: any `--moe-*` (all 256 experts resident), `--bf16-head`/`--bf16-hc`, `--force-spirv`, `--pp`/`--tp`, DFlash-2 (needs ~1 GiB free), `--ngram-residency ram` (needs 13.5 of 15.5 GiB) | 0 or negative | — |

**The 83K finding to act on:** our per-step cost is 4.3× the short-prompt cost while upstream's is 1.1× over 256K. Rank 2 (C=1 at 83K) is the cheapest experiment that separates "engine pays per slot" from "KV/attention cost grows"; rank 3 then decides whether to spend the VRAM on the 1207 head.

## 7. Evidence ledger

| Claim | Source | Verified how |
|---|---|---|
| `main` = `f4e31ee`, 69 commits ahead of `7673686` | `api.github.com/repos/SergiioB/xe-serve/compare/7673686...main` | fetched JSON: `ahead_by: 69`, `status: ahead` |
| `v0.15.0-rc.1` published 2026-12-13T18:17:55Z; rc.2 tag | release API + `commits/main.atom` | fetched |
| Kernel pack v0.15.0 = 87 files, SHA `4bc82fc6…` | CHANGELOG `[0.15.0]`, AGENT-UPGRADE-v0.15.0 | fetched |
| XeBit4.9 v0.15.0: 4K 12,101.2 (+3.7%), 256K 9,017.3 (+22.6%), serial 125.41 / MTP-K2 233.17 / DFlash-7 272.69, C=16 568.21, C=32 604.34 | `docs/BENCHMARKS.md` §2, CHANGELOG | fetched, same-build `a37d565` |
| 179.44 MTP-K2, 131.80 serial, full flag/sampling set | issue `#143` | fetched body + JSON receipt |
| 188.93 / 135.16, 2.15 tok/step | issue `#147` | fetched JSON receipt |
| 2×B60 serial −11.8% 0K→256K; MTP 174.89 @32K | issue `#132` | fetched |
| Qwen3.5-4B collapse 86.0→27.3 and `q35_long` recovery; 64-split bucket at 32,768 | PR `#97` | fetched body incl. tables |
| Batched drafting defaults `XE_MTP_BATCH_DRAFT=1` (+13.9% C=4), adaptive-depth MTP "v0.15.1" | CHANGELOG `[0.15.0]` Added | fetched |
| `XE_*` table + "other variables are A/B, rollback" | `docs/CLI-REFERENCE.md` v0.15.0 | fetched |
| CR 26.44.40734.8 → IGC 2.43.9, Battlemage Production | `api.github.com/repos/intel/compute-runtime/releases` | fetched body |
| IGC 2.27–2.30 miscompile, up to 10% short decode | XeStrata release notes (search result) | snippet only — **unverified full page** |
| No B62 product | Intel B-series spec table (search result) | B50/B60/B65/B70 only |

## 8. Dead ends / blocks

- `phoronix.com/news/Intel-CPU-Binds-ULLS-Migration` → Cloudflare challenge; Linux-7.4 Battlemage claim **unverified**, excluded from levers.
- `api.github.com/repos/intel/compute-runtime/releases/tags/26.35.39758.21` → 133-byte error body (tag not published as a release); IGC pairing for *our* 26.35 build is inferred, not confirmed.
- Full 69-commit message scan is not text-searchable through the 1.36 MB compare payload; the `USWC`/`manifold` negatives come from searching the `commits?since=2026-12-13` payload and the CHANGELOG, and merge commits (`35e87e8`, `a37d565`) hide PR titles such as #120/#129.
- PR `#97` is Qwen3.5-4B only; no Qwen4 equivalent branch exists, and `#139` (KV `zeVirtualMemMap` ≥96K) remains open with diagnostics only.
- Local `rg 'XE_' src/ include/` could not be executed (no shell in this session); §4 is therefore docs+changelog-derived and explicitly flags which variables are v0.15.0-only. A `rg -o 'XE_[A-Z0-9_]+' src/ include/ | sort -u` on the box remains the one gap worth closing before trusting a rollback var name.
