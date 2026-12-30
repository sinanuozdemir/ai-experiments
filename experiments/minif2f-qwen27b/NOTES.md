# Lab notes: GRPO for Lean proofs with Qwen 3.8 27B

The full record behind the README, with enough detail to replicate the work. All Lean checking runs in E2B sandboxes.

## Splits

| Split | Data | Used for |
|---|---|---|
| train | `data/train_pool.jsonl`, difficulty-1 rows (600 FineLeanCorpus statements) | gradient updates only |
| valid | miniF2F-v2s valid, a fixed 64-problem subset (seed 0) × 2 samples | checkpoint selection |
| test | miniF2F-v2s test, 244 problems × 4 samples | the before/after only |

## Setup

- **Model:** `accounts/fireworks/models/qwen3p8-27b` (tokenizer `Qwen/Qwen3.8-27B`), sampled through the serverless
  training sampler (`https://api.fireworks.ai/training/v1/serverless`), the same path RL rollouts use.
- **Prompt:** Qwen's HF chat template at `reasoning_effort` low, chosen on valid. The user message has the informal
  statement and the header plus formal statement, and asks for the full proof in one ```lean4 block. One shot,
  temperature 1.0. Exact text in `run_eval.py`.
- **Cap:** 128k completion tokens, sent as ≤16k-token requests appended in order (the SDK's HTTP timeout is 600 s).
  This is the same as one long sample.
- **Data:** `data/miniF2F_v2s.jsonl` from github.com/roozbeh-yz/miniF2F_v2 at commit
  `905eca84f37cf38a49ec54f0f03e7bf99b510168`, sha256 `c22f9f7fbd72fda095c0284a891d97bd97b3e48ed413ac518de7fca49d5fcaa5`.
- **Lean:** v4.24.0, Mathlib `f897ebcf72cd16f89ab4577d0c826cd14afaafc7`, E2B template `minif2f-qwen27b-lean424`
  (4 CPU, 16 GB). A fresh sandbox takes 100–150 s to load Mathlib; after that a check takes about 5 s.

## Judge (`lean_env.py`)

A proof passes only if:

1. It has a ```lean4 block containing the original statement (comments removed), followed by `:=`.
2. It has no `sorry` or `admit`.
3. `lake env lean` on header + code exits 0 with no errors within 150 s.
4. `#print axioms` shows only propext, Classical.choice and Quot.sound (rejects sorryAx, `native_decide`, declared axioms).

`validate_env.py` checks the environment: 487 of 488 statements compile with `sorry`, and 9 judge tests pass.
Dataset fixes in `normalize_row`: removed a stray trailing `sorry` from 4 statements and rewrote `∑ x in s` to
`∑ x ∈ s` in 6. mathd_numbertheory_198 (test) is malformed and always fails; scores still divide by 244.

## Training data (`prepare_train.py`)

FineLeanCorpus (m-a-p, revision `e32e721f08698ffc2821af8b8248000b0464318e`): 509k autoformalized statements with
informal text and a 0–10 difficulty score. I kept single-theorem rows at difficulty 1–6 (456,657), and dropped
anything overlapping the 488 miniF2F problems: a shared informal 8-gram, a shared formal 12-gram, the same number
multiset, or unparsable. I compiled the candidates with `sorry` and kept 600 per difficulty (seed 0). Counts are in
`data/train_pool_report.json`. Pool `name`s repeat (542 are `prove`), so everything is keyed by `id`.

**Probe** (`probe_pool.py`, `runs/probe_pool_128k`): 20 problems per difficulty × 4 samples at 128k, cost $117.71.

| Difficulty | Pass rate | Mixed | All fail | Mean tokens |
|---|---|---|---|---|
| 1 | 0.39 | 35% | 45% | 8,151 |
| 2 | 0.14 | 5% | 85% | 32,944 |
| 3 | 0.06 | 5% | 90% | 34,701 |
| 4 | 0.01 | 5% | 95% | 33,810 |
| 5 | 0.05 | 0% | 95% | 35,124 |
| 6 | 0.03 | 10% | 90% | 33,498 |

GRPO only learns from mixed groups (some samples pass, some fail), so I trained on difficulty 1 only.

## Base model on test (`runs/test_base_128k`)

244 × 4 at 128k, made with `run_eval.py` at 32k and `extend_truncated.py`, which continues cut-off samples to
128k. Cost $112.33. pass@1 0.345, pass@4 0.500, pass^4 0.197. Outcomes: Lean error 471, passed 337, changed the
statement 126, sorry 32, no code block 6, forbidden axiom 3, cut at 128k 1. Pass rate falls with length:
71% under 4k tokens, 0% past 64k.

## Training (`02_grpo_train.ipynb`, `lean_grpo.py`, `runs/grpo_d1_128k`)

- LoRA rank 32, alpha 64, lr 2e-5. GRPO, 8 problems × 8 samples per step, temperature 1.0, on-policy.
- Binary reward: 1 if the judge passes. Groups where all 8 samples score the same are skipped (`has_reward_variance`).
- 600 difficulty-1 rows, one pass. The loop ended at step 26 when they ran out (50–78% of groups filtered per step).
- 128 requests in flight, 3 h HTTP timeout per request. About 13.5 h; cost about $330 (estimated from token counts).
- Valid pass rate: step 0 0.258, step 10 0.273, step 20 0.289, step 26 0.328 (paired bootstrap vs step 0: +0.070,
  95% CI +0.008 to +0.141). Mean training answer length rose from about 5k to about 10k tokens.
- Step 26 promoted as `accounts/pyroworks/models/lean-qwen27b-grpo-d1-128k-s26`. The test sampled the session
  snapshot `pyroworks/run-337247da2fae40c281e968eca7f0e611/lean-grpo-step-26-a7387467`.

## Before/after on test (`03_test_eval.ipynb`, `test_eval.py`, `runs/test_grpo_d1_128k_s26`)

Same prompt, sampler, cap and judge as the base run. Cost $142.15, about 1.5 h.

| | pass@1 | pass@2 | pass@3 | pass@4 | pass^4 |
|---|---|---|---|---|---|
| Base | 0.345 | 0.428 | 0.471 | 0.500 | 0.197 |
| GRPO step 26 | 0.362 | 0.458 | 0.511 | 0.545 | 0.197 |
| Difference (95% CI, paired bootstrap) | +0.016 (−0.008, +0.042) | +0.030 (−0.003, +0.064) | +0.040 (0.000, +0.082) | +0.045 (−0.004, +0.094) | 0.000 (−0.033, +0.033) |

Problems solved at least once: 24 gained, 13 lost. Outcomes (base → GRPO): passed 337 → 353, Lean error 471 → 437,
changed statement 126 → 124, sorry 32 → 45. Median length 12.2k → 17.5k tokens; median passing proof 1.9k → 3.5k.

## Before re-running

- The serverless recipe's `main` returns its result directly: drop the `await` in §5 of `02_grpo_train.ipynb`.
- Fireworks SDK 1.2.49 removed `fireworks.training.sdk.concurrency` (there's no client-side limiter now), so
  `lean_grpo.use_fixed_sampler_concurrency` and the `FixedConcurrencyController` use in `probe_pool.py` must be removed.
- Session snapshots expire; promote the chosen checkpoint right after training.
