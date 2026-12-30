# GRPO for Lean proofs: Qwen 3.8 27B on miniF2F

If you're not familiar with Lean, it is a programming language for math proofs that a computer checks: a proof
either compiles or it doesn't. A stupidly simple example:

```lean
-- Statement: if x = 2 (call that fact h), then x + 1 = 3.
theorem add_one (x : ℕ) (h : x = 2) : x + 1 = 3 := by
  -- Proof: rw means "rewrite". rw [h] rewrites x as 2 using h, then Lean checks 2 + 1 = 3 itself.
  rw [h]
```

Before `:= by` is the statement, after it the proof. The model gets the statement and writes the proof.

Can reinforcement learning make Qwen 3.8 27B better at this? I trained a LoRA with GRPO on Fireworks
serverless and tested it on miniF2F-v2s (244 problems × 4 samples, 128k token cap, every proof checked by Lean).

![Before and after on test](figures/before_after.png)

| | pass@1 | pass@4 | pass^4 |
|---|---|---|---|
| Base | 0.345 | 0.500 | 0.197 |
| GRPO | 0.362 | 0.545 | 0.197 |

**Result:** a borderline gain in breadth (pass@4 +4.5 points, p ≈ 0.04) and no gain in reliability (pass^4
unchanged), with answers about 40% longer at the median.

**Training:** 26 steps on 600 easy FineLeanCorpus theorems, 8 problems × 8 samples per step, reward 1 if Lean
verifies the proof. The checkpoint was picked on miniF2F valid.

![Training curves](figures/training_curves.png)

Further work to improve these pass rates is possible. The signal is directional, but optimistic.
