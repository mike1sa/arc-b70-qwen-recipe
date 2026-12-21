# Baking pi-adapted LoRA into the abliterated Qwen4 EXL3 checkpoint

Date: 2026-12-20
Verdict: **FEASIBLE — implemented in place**. All 40 full-attention projections
(10 layers x q/k/v/o) were dequantized, merged with the LoRA delta, and re-encoded
to native EXL3 mul1 at the original 6 bpw (bits2=12). No `--lora` is needed to load
the baked model; propagation is done by the normal EXL3 fast path.

## Model / files
- Merged model (in place): `/home/game/intel/models-store/qwen4-abliterated-exl3-4.0`
  (symlink `/home/game/models/qwen4-abliterated-exl3-4.0`)
- LoRA source: `/home/game/models/pi-adapted-lora` (r=32, alpha=64, scale 2.0)
- Original tensor backup (120 tensors = 40 x trellis/suh/svh, 205 MiB):
  `/home/game/intel/backup/lora-merge-20261220/`
  - `manifest.json` (shard, offset, nbytes, orig/new sha256)
  - `*.orig` raw original payloads
  - `restore.py` — restores all 120 tensors byte-exactly in place
- Validation data: `/home/game/intel/reports/lora-merge-validation.json`
- Merge script: `/home/game/intel/scripts/merge_exl3_lora.py`
- Log: `/home/game/intel/logs/lora-merge-20261220.log`
- Fixed tensor layout: only payload bytes of `trellis`/`suh`/`svh` were overwritten;
  shapes, dtypes, offsets, headers, `mul1` scalar (`0x83DCD12D`) and
  `quantization_config.json` are unchanged.

## Research findings
- `exllamav3` from PyPI cannot be built/used here: the package ships no prebuilt
  extension and requires the CUDA toolkit + gcc to build the JIT extension; there is
  no CPU-only fallback for the quantization/merge path. No CPU-feasible exllamav3
  LoRA-merge utility was found.
- No pre-merged EXL3 variant of `harness-hub/Qwen4-35B-A3B-pi-adapted` was found
  (HF has the merged BF16 base and a GGUF; no abliterated+pi-adapted EXL3).
- Instead, xe-serve already contains an exact pure-NumPy port of the EXL3 mul1 codec
  (`xe-serve/tools/quantize_glm5_mtp_exl3.py`, pinned to `src/qwen4_exl3.hpp` and
  `kernels/qwen4_exl3.cl`). It supports bits2=12 (6 bpw) and all 16x16-trellis geometry
  needed here, so no exllamav3 dependency was required.

## Method
For each of the 40 projections:
1. Decode original EXL3 mul1 tensors: `W_old[N,K] = decode(trellis,suh,svh)` at bits2=12.
   (Attention q/k/v/o are **6 bpw** in this checkpoint — bits_per_weight=6, not 4 bpw;
   `bits=4.08` is the model-wide average.)
2. `W_target = W_old + 2.0 * (B @ A)` (PEFT alpha/r = 64/32 = 2.0, FP32).
3. Re-encode `W_target` to EXL3 mul1 with the same trellis geometry, mul1 codebook
   (`0x83DCD12D`), and Hadamard-128 incoherence transform.
   - Encoder: `tools/quantize_glm5_mtp_exl3.py` functions plus a faster but equivalent
     free-start beam DP (deduplicates the 65536-state seed frontier; exact same state
     contract), `beam=16`, `rounds=0`, `seam_beam=64`, tile chunk 128, seed 0.
   - `suh`/`svh` emitted as sign vectors (fp16) with per-tensor std folded into `svh`;
     engine decode contract `W(k,n)=suh[k]*(H128 T H128)[k,n]*svh[n]` accepts any
     values (same convention as the GLM-5 MTP sidecar quantizer).
   - Timing: plane `rounds=0` vs `rounds=1` cost only ~0.03 dB SNR at 6 bpw; `beam=16`
     gave ~27.4-27.8 dB on synthetic matrices vs ~26.5 at beam 8. Full run 4 workers:
     1296 s (~22 min).
4. Stage all new tensors, validate, then back up originals and patch shards in place
   (with automatic restore on any apply error).

## Crash / partial-patch check before the successful rerun
The earlier 12-worker run was killed by the host hard crash at 14:24 (2/40 done).
Before rerunning, verified:
- Shard sizes and mtimes unchanged from model install (09:26-09:29); no patch had run
  (the script only patches after all 40 projections validate; staging only had 2
  completed staged tensors).
- Re-hashed a previously-captured projection (`layers.3.self_attn.v_proj`
  trellis/suh/svh) against pre-run hashes: all MATCH.
- Staging directory was wiped before the successful run.

## Validation results
Metric: diff of `decode(new trellis/suh/svh)` vs `decode(original) + 2.0*B@A` (FP32),
per projection.

| Projection | n | SNR dB min / median / max | median mean|err| | worst max|err| | delta RMS / weight RMS |
|---|---|---|---|---|---|
| q_proj | 10 | 24.60 / 25.94 / 26.60 | 0.000958 | 0.0719 | 0.133-0.156% |
| k_proj | 10 | 25.92 / 26.82 / 27.27 | 0.000897 | 0.0337 | 0.132-0.144% |
| v_proj | 10 | 26.82 / 27.64 / 27.80 | 0.001102 | 0.0375 | 0.079-0.139% |
| o_proj | 10 | 24.09 / 26.92 / 27.35 | 0.001084 | 0.0754 | 0.074-0.109% |
| **All 40** | 40 | **24.09 / 26.86 / 27.80** | 0.000856-0.001801 | **0.0754** | 0.074-0.156% |

Worst projection by SNR: `layers.31.self_attn.o_proj` (24.09 dB).

Independent checks after patching:
- **Engine C++ reference decoder** (`xe-serve/src/qwen4_exl3.hpp`,
  `exl3_unpack_matrix_bf16`) compiled and run on patched shard tensors for
  layers 3 k_proj, 3 v_proj, 39 k_proj:
  - C++ SNR vs Python SNR: 26.27/26.27, 27.69/27.68, 25.92/25.92 dB (match).
  - C++ vs Python decode: mean abs 2.2-2.7e-5, max 0.0017-0.0027 (BF16 output rounding).
- All 120 patched tensor payloads re-read from the shards match staged sha256
  (0 mismatches).
- `xe-serve inspect <model> --json` exits 0: `quant_method exl3`, `format_version 1.6.9`,
  `tier EXL3-4.08`, 31759 EXL3 tensors, 19.42 GiB.
- Production service `/health` still `ok` on `qwen4-abliterated-exl3-4.0` (service not
  restarted; it is still serving its in-memory pre-patch weights + runtime LoRA path).

## Accuracy expectation / caveat (important)
- The LoRA delta is tiny in weight space: 0.07-0.16% RMS of the attention weight RMS
  (`delta_rel_rms`), max abs delta ~3e-4.
- The EXL3 mul1 6-bpw codebook granularity produces requantization error of
  ~4-5% RMS (mean abs ~0.0009-0.0018 vs weight RMS ~0.028). The requant noise RMS is
  30-83x the LoRA delta RMS.
- Consequence: the baked checkpoint is effectively a **fresh 6-bpw quantization of
  `W_base_quantized + delta`**. Its weight error vs the current runtime-effective
  weights (`W_quantized + delta`) is 24-28 dB (same order as one EXL3 6-bpw pass);
  the tiny systematic LoRA component is largely below the codebook resolution and
  cannot be represented more accurately at 6 bpw (the codebook cannot perturb an
  element by 0.1%; changing any symbol moves a value by several percent).
- Expected behavior: comparable to re-quantizing the abliterated model at 6 bpw; the
  pi-adapted LoRA's behavioral effect may be muted relative to exact runtime LoRA.
  A GPU-side quality comparison against the current `--lora` serving path is
  recommended before switching production; no GPU benchmark was run here per
  instructions.

## How to serve without `--lora`
Edit `ExecStart` in `/etc/systemd/system/xe-serve-qwen4.service` to drop
`--lora /home/game/models/pi-adapted-lora --lora-scale 1.0` (keep `--model ...` and
other flags), then `sudo systemctl daemon-reload && sudo systemctl restart
xe-serve-qwen4.service` (NOT done here). To revert the weights first:
`python3 /home/game/intel/backup/lora-merge-20261220/restore.py`.
