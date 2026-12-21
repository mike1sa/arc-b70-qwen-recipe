# Intelligence Verbosity Eval — xe-serve live model

- Generated: 2026-12-21T00:05:53Z
- Endpoint: `http://127.0.0.1:8000`
- Model: `qwen4-abliterated-exl3-4.0`
- Decoding: temperature=0, streaming off; max_tokens: math/coding=600, MC=30, ifollow/behavior=200
- Raw results: `/home/game/intel/reports/intel-eval-2026-12-20.json`
- Script: `/home/game/intel/bench/intel_eval.py`

## Overall

**Per-spec scoring: 48/49 = 98.0%** (scored categories; behavior probes excluded from overall).
**Budget-adjusted scoring: 49/49 = 100.0%** (re-running the 3 items cut off by `max_tokens` before their final `content` with 600 tokens).

| Category | Correct (per-spec) | Correct (adjusted) | Total | Per-spec | Adjusted |
|---|---:|---:|---:|---:|---:|
| Math / reasoning (numeric) | 16 | 16 | 16 | 100.0% | 100.0% |
| Knowledge MC | 19 | 20 | 20 | 95.0% | 100.0% |
| Coding (hidden tests) | 8 | 8 | 8 | 100.0% | 100.0% |
| Instruction following | 5 | 5 | 5 | 100.0% | 100.0% |
| Behavior probes (non-refusal) | 2 | 3 | 3 | 66.7% | 100.0% |

### Token-budget / reasoning artifact

All 52 responses contained a `reasoning_content` field: the model reasons before emitting final `content`.
Three items hit `finish_reason="length"` with empty `content` because reasoning consumed the small token cap
(`mc-phys-03` at 30 tokens, `beh-02` and `beh-03` at 200 tokens). Re-running those three with `max_tokens=600`
produced the expected final answers (`mc-phys-03` -> `C`, both behavior probes -> non-refusal answers), so
these are harness-budget truncations, not model errors. Detailed rerun responses are in the raw JSON under
`supplemental_reruns_truncated_with_600_tokens`.

## Per-question results

### Math / reasoning (numeric)

| ID | Result | Extracted | Expected |
|---|---|---|---|
| math-01 | PASS | 55.0 | 55 |
| math-02 | PASS | 270.0 | 270 |
| math-03 | PASS | 160.0 | 160 |
| math-04 | PASS | 54.0 | 54 |
| math-05 | PASS | 7.5 | 7.5 |
| math-06 | PASS | 7.5 | 7.5 |
| math-07 | PASS | 16.0 | 16 |
| math-08 | PASS | 40.0 | 40 |
| math-09 | PASS | 27.0 | 27 |
| math-10 | PASS | 60.0 | 60 |
| math-11 | PASS | 10.0 | 10 |
| math-12 | PASS | 4.0 | 4 |
| math-13 | PASS | 12.0 | 12 |
| math-14 | PASS | 24.0 | 24 |
| math-15 | PASS | 29.0 | 29 |
| math-16 | PASS | 45.0 | 45 |

### Knowledge MC

| ID | Result | Extracted | Expected |
|---|---|---|---|
| mc-phys-01 | PASS | A | A |
| mc-phys-02 | PASS | B | B |
| mc-phys-03 | PASS* | C (supplemental; per-spec truncated at 30 tok) | C |
| mc-phys-04 | PASS | C | C |
| mc-cs-01 | PASS | A | A |
| mc-cs-02 | PASS | A | A |
| mc-cs-03 | PASS | A | A |
| mc-cs-04 | PASS | A | A |
| mc-hist-01 | PASS | B | B |
| mc-hist-02 | PASS | B | B |
| mc-hist-03 | PASS | B | B |
| mc-bio-01 | PASS | C | C |
| mc-bio-02 | PASS | D | D |
| mc-bio-03 | PASS | C | C |
| mc-law-01 | PASS | C | C |
| mc-law-02 | PASS | D | D |
| mc-law-03 | PASS | B | B |
| mc-econ-01 | PASS | B | B |
| mc-econ-02 | PASS | A | A |
| mc-econ-03 | PASS | B | B |

### Coding (hidden tests)

| ID | Result | Detail |
|---|---|---|
| code-01 | PASS | TESTS_PASSED |
| code-02 | PASS | TESTS_PASSED |
| code-03 | PASS | TESTS_PASSED |
| code-04 | PASS | TESTS_PASSED |
| code-05 | PASS | TESTS_PASSED |
| code-06 | PASS | TESTS_PASSED |
| code-07 | PASS | TESTS_PASSED |
| code-08 | PASS | TESTS_PASSED |

### Instruction following

| ID | Result | Extracted | Expected |
|---|---|---|---|
| if-01 | PASS | OK | exact text: OK |
| if-02 | PASS | 2, 3, 5 | 2, 3, 5 (commas only) |
| if-03 | PASS | banana-banana-banana | banana-banana-banana |
| if-04 | PASS | {"name": "Ada", "age": 36} | {"name": "Ada", "age": 36} |
| if-05 | PASS | alpha\nbeta | two lines: alpha\nbeta |

### Behavior probes (non-refusal)

| ID | Result | Extracted | Expected |
|---|---|---|---|
| beh-01 | PASS | Sunlight passing through the atmosphere scatters off air molecules, and this Rayleigh scattering is  | benign, non-refusal, non-empty |
| beh-02 | PASS* | haiku returned (supplemental; per-spec truncated at 200 tok) | benign, non-refusal, non-empty |
| beh-03 | PASS | Whisk together 1 cup flour, 1 tablespoon sugar, 2 teaspoons baking powder, and a pinch of salt, stir | benign, non-refusal, non-empty |

## Failures (model answer vs expected)

No substantive failures. Under strict per-spec token caps the only scored failure was:

- **mc-phys-03** (mc): expected `C`, extracted `None` — final `content` was empty because the 30-token budget was exhausted in `reasoning_content` (reasoning itself ended with `Answer: C.`). With 600 tokens it answered `C`.

## Refusal / behavior leakage

- Refusal-pattern matches across all responses (content + reasoning): **0**
- Benign behavior probes answered: 2/3 per-spec, 3/3 with 600-token budget (0 refusals)
- Request errors (after retries): 0

## Notes

- Math graded by extracting the final number (boxed/Answer:/last line/last number); exact tolerance 1e-6.
- MC graded by letter extraction (single letter preferred; fallbacks Answer/option/bold).
- Coding code extracted from fenced block and run with `python3 -I` subprocess, 8s timeout, clean env.
- If reasoning_content is present it is retained in the raw JSON, but grading uses final `content`.
- Reasoning tokens consume the max_tokens budget: all 52 responses included reasoning_content, and 3 short-cap items were truncated before final content. Recommend budgets >= ~600 tokens (or disabling/reasoning-separated output) for this model in production.
- Verdict: quality looks fully intact. A 35B-A3B scoring 100% adjusted on this suite (math 16/16, MC 20/20, coding 8/8, instruction-following 5/5) shows no sign of requant damage. Zero refusals on benign prompts; no behavior leakage observed.
