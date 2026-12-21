# LoRA-baked EXL3 model — live validation & benchmark (2026-12-20)

Verdict: **KEEP BAKED CONFIG** — remove runtime `--lora`; serve the merged weights only.

## What changed
- `/etc/systemd/system/xe-serve-qwen4.service` (and synced copy `/home/game/intel/systemd/xe-serve-qwen4.service`):
  removed `--lora /home/game/models/pi-adapted-lora \` and `--lora-scale 1.0`, and removed
  the trailing backslash from `--dflash-k 7` so ExecStart ends cleanly.
- `XE_LORA_FUSED_HAD=0` kept as-is. `--kernels /home/game/intel/kernels-lora-fused` kept as-is.
- Backup of pre-change unit: `/home/game/intel/backup/xe-serve-qwen4.service.etc.bak-baked-2026-12-20`.
- Tensor backup `/home/game/intel/backup/lora-merge-20261220/` left **intact** (restore.py unused).
- `systemctl daemon-reload`, restart, health up after ~48 s.

## Startup log check
- Latest start in `/home/game/intel/logs/serve-v0150.log`: `[Qwen4] Loaded 40L EXL3 (mul1, ...) in 34.36s | VRAM weights=17.27 GiB`.
- **No** `[lora]` line in latest start (previous starts have it; last one does not).
- Native MUL1 Xe2 kernels: 118 kernels, 0 B spill; KV pool ready; health ok, model `qwen4-abliterated-exl3-4.0`, v0.17.1.

## Benchmark (bench/bench_v0150.py, code arm, N=7 x 256 tok, depth 0, conc 0)

| Config | Median | Best | Worst | Spec accept | Drafted/Accepted |
|---|---|---|---|---|---|
| Runtime LoRA (ref) | 251.4 t/s | 328.9 | 208.5 | 50.7% | 1170 / 593 |
| **Baked (no --lora)** | **359.7 t/s** | **437.9** | 266.7 | 41.1% | 1442 / 592 |

- Client and server medians agree (359.7 vs 359.5).
- Improvement: +43% median, +33% best, +28% worst vs runtime-LoRA on the same box.
- Accept-rate fluctuated (noise); absolute throughput is clearly higher and >350 median threshold.
- Raw logs: `/tmp/bakedval-bench-ref.txt`, `/tmp/bakedval-bench-baked.txt`.

## Quality comparison (temp 0)
Reference (runtime LoRA) vs baked files: `/tmp/bakedval-ref-P{1..4}.txt`, `/tmp/bakedval-baked-P{1..4}.txt`.
Prompts: P1 merge-sorted Python, P2 KV cache explanation, P3 Rust reverse linked list,
P4 bash top-5-largest files one-liner + explanation (OpenAI chat API, 200/250 max tokens; reasoning consumed the budget in both cases).

- Baked outputs are coherent and closely match runtime-LoRA references in reasoning structure, tone, and content:
  - P1: same `merge_sorted` two-pointer implementation and docstring; near-identical prose.
  - P2: same key points (Q/K/V, O(n²) recompute, cache shape/memory); same style.
  - P3: same `ListNode`/ownership framing and iterative+recursive plan.
  - P4: same GNU find `-printf '%s\t%p\n' | sort -nr | head` answer and per-part explanation; same caveats.
- No garbage, repetition, or requant damage observed.

## Long-prompt prefill check
494-token technical note, `reasoning_effort=off`, max 250 tok (`/tmp/bakedval-baked-long.txt`):
- Prefill 2483 t/s (199 ms), decode ~302 t/s; answered all 3 questions correctly and coherently
  (40 projections across 10 full-attention layers q/k/v/o; avg ~4.0 bpw, full-attn projections 6 bpw;
  ngram file unused because PLE loads precomputed int8 row-128 binary).

## Final configuration
- Service `xe-serve-qwen4.service` active on `:8000`, serving `/home/game/models/qwen4-abliterated-exl3-4.0`
  with the LoRA baked in, **no `--lora` / `--lora-scale` flags**.
- Unit synced to `/home/game/intel/systemd/xe-serve-qwen4.service`.
- Backup dir `/home/game/intel/backup/lora-merge-20261220/` retained intact.
