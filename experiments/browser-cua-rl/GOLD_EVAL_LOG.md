# MiniWoB computer use: every number so far (2026-10-21)

Student: Muse Glimmer 30B (LoRA rank 64, serverless training). Teacher: Kimi K3.
All RL arms use the same recipe: 20 planned steps x 6 tasks x 8 rollouts (seeds 0-7), the same
10 training tasks, LR 1e-5, importance-sampling loss, temperature 1.0, step cap 20.
"Reward" below is the RL training solve rate: the share of that step's 48 rollouts that solved
the task (MiniWoB reward is success). "Kept" = task groups whose 8 rollouts did not all score the
same; only those give RL anything to learn from.

## 1. Gold eval (the verdict): 30 tasks x seeds 8-15 = 240 episodes

One episode = ~0.4 points of pass@1; differences under ~6-8 points are noise.

| Policy | pass@1 | pass@8 | pass^8 | Never solved | Always solved | Steps per solve |
|---|---|---|---|---|---|---|
| Base Glimmer | 10.8% (26/240) | 26.7% | 0% | 22 | 0 | 4.0 |
| Distilled, sibling run | 53.8% (129/240) | 90.0% | 20.0% | 3 | 6 | 4.9 |
| Distilled, matched (RL's actual start) | 49.2% (118/240) | 83.3% | 20.0% | 5 | 6 | 5.8 |
| Distill -> RL (20 steps) | 54.2% (130/240) | 80.0% | 16.7% | 6 | 5 | 5.0 |
| RL only (17 steps) | 11.3% (27/240) | 30.0% | 0% | 21 | 0 | 3.8 |
| Distill -> RL, big budget (all 30 tasks, LR 5e-5, 20 steps) | 34.6% (83/240) | 76.7% | 6.7% | 7 | 2 | 4.5 |
| K3 teacher | 77.5% (186/240) | 96.7% | 56.7% | 1 | | |

The two distillation runs used the same data and recipe and land 4.6 points apart: that is the
run-to-run noise floor for "train it again".

### Stage changes so far (95% range from resampling the 30 tasks)

| Stage | pass@1 | pass@8 | pass^8 | Read |
|---|---|---|---|---|
| Distill (base -> matched distilled) | +38.3 [+25.0, +50.8] | +56.7 [+36.7, +76.7] | +20.0 [+6.7, +36.7] | real gain on every metric |
| RL after distill (matched -> distill->RL) | +5.0 [-0.4, +10.4] | -3.3 [-10.0, 0.0] | -3.3 [-10.0, 0.0] | can't tell from noise; smaller than the gap between two distill runs |
| Big RL after distill (matched distilled -> big) | -14.6 [-25.0, -5.0] | -6.7 [-26.7, +10.0] | -13.3 [-26.7, -3.3] | real drop: the bigger RL made the model worse |
| RL from base (base -> RL only) | +0.4 (one more episode) | +3.3 (one more task) | 0 | no change: RL alone did nothing |

Of path A's +43.3 pass@1, distillation contributed ~88% and RL ~12%.

### Trained tasks vs the rest (pass@1)

| Policy | 10 RL-trained tasks | Other 20 tasks |
|---|---|---|
| Base | 18.8% | 6.9% |
| Distilled (matched) | 47.5% | 50.0% |
| Distill -> RL | 57.5% (+10.0) | 52.5% (+2.5) |
| K3 | 85.0% | 73.8% |

RL after distill gained mostly on the tasks it practised; distillation gained broadly.

The first base attempt (1/240) was a sampler outage (every model call failed from task 5 on).
Archived as `gold_eval_results/sampler_outage_glimmer_base.*`; do not use.

## 2. Distillation (in `glimmer_rl_from_distill_gold.ipynb`)

411 K3 trajectories turned into datums; 3 epochs x 52 batches, LR 1e-4.

| Epoch | Last-batch loss | Time |
|---|---|---|
| 0 | 0.878 | 31.8 min |
| 1 | 0.742 | 29.1 min |
| 2 | 0.622 | 35.4 min |

Durable checkpoint: `<account>/<run>/glimmer-distill-warmstart-266793`.

## 3. RL runs: reward and in-training check, step by step

In-training check = 6 tasks x 8 held-out seeds = 48 episodes (~2 points per episode), all 6 are
RL training tasks (different seeds), so it is easier than the gold eval and favours RL.

### Distill -> RL (gold run, session run-bc02237d)

| Step | Reward | Kept | Datums | Check pass@1 |
|---|---|---|---|---|
| 0 | 0.646 | 5/6 | 231 | 0.688 |
| 1 | 0.583 | 5/6 | 247 | |
| 2 | 0.479 | 4/6 | 194 | |
| 3 | 0.750 | 4/6 | 296 | |
| 4 | 0.375 | 4/6 | 207 | 0.562 |
| 5 | 0.625 | 5/6 | 237 | |
| 6 | 0.458 | 5/6 | 341 | |
| 7 | 0.521 | 4/6 | 177 | |
| 8 | 0.667 | 5/6 | 348 | 0.625 |
| 9 | 0.375 | 4/6 | 225 | |
| 10 | 0.708 | 4/6 | 136 | |
| 11 | 0.625 | 5/6 | 323 | |
| 12 | 0.521 | 6/6 | 303 | 0.729 |
| 13 | 0.812 | 4/6 | 270 | |
| 14 | 0.583 | 6/6 | 304 | |
| 15 | 0.771 | 4/6 | 132 | |
| 16 | 0.583 | 5/6 | 232 | 0.625 |
| 17 | 0.542 | 4/6 | 153 | |
| 18 | 0.812 | 4/6 | 214 | |
| 19 | 0.542 | 5/6 | 244 | 0.750 |

Mean reward: steps 0-9 0.548, steps 10-19 0.650. Check per task, step 0 -> final:
grid-coordinate 62->88%, identify-shape 75->75%, enter-date 88->100%, click-checkboxes-large
62->75%, count-shape 25->12%, focus-text-2 100->100%; mean 69 -> 75%.

### RL only, from base (session run-d01b4e71, stopped after 17 of 20 steps)

| Step | Reward | Kept | Datums | Check pass@1 |
|---|---|---|---|---|
| 0 | 0.312 | 4/6 | 224 | 0.354 |
| 1 | 0.062 | 3/6 | 346 | |
| 2 | 0.250 | 3/6 | 69 | |
| 3 | 0.167 | 3/6 | 227 | |
| 4 | 0.167 | 3/6 | 165 | 0.292 |
| 5 | 0.312 | 3/6 | 87 | |
| 6 | 0.021 | 1/6 | 116 | |
| 7 | 0.229 | 3/6 | 92 | |
| 8 | 0.104 | 2/6 | 156 | 0.250 |
| 9 | 0.146 | 3/6 | 166 | |
| 10 | 0.292 | 4/6 | 248 | |
| 11 | 0.021 | 1/6 | 107 | |
| 12 | 0.208 | 3/6 | 103 | 0.375 |
| 13 | 0.104 | 3/6 | 258 | |
| 14 | 0.188 | 3/6 | 160 | |
| 15 | 0.229 | 4/6 | 219 | |
| 16 | 0.021 | 1/6 | 108 | 0.292 |

Mean reward: steps 0-8 0.180, steps 9-16 0.151. Check per task, step 0 -> step 16:
grid-coordinate 12->12%, identify-shape 100->88%, enter-date 0->0%, click-checkboxes-large 0->0%,
count-shape 25->12%, focus-text-2 75->62%; mean 35 -> 29%.
Checkpoint (decision: this arm is final at 17 steps): `<account>/<run>/glimrl-base-step17`.

### Original distill -> RL (first run, from `glimmer-distill-warmstart-v2`, now expired)

Reward by step: 0.542, 0.458, 0.458, 0.625, 0.375, 0.646, 0.438, 0.500, 0.688, 0.542, 0.729,
0.521, 0.417, 0.667, 0.521, 0.708, 0.562, 0.562, 0.792, 0.583. Check pass@1 at steps 0/4/8/12/16/19:
0.604, 0.604, 0.583, 0.625, 0.667, 0.646. Check mean step 0 -> final 60 -> 65%.

## 4. Reading so far

- Distillation is the whole story: +38 points of pass@1 on the gold eval, real on every metric,
  and spread across trained and untrained tasks.
- RL after distillation adds about +5 points, mostly on its own 10 training tasks, and slightly
  lowers the all-8-tries consistency. Not distinguishable from rerunning distillation.
- RL from base had under a third of the reward to learn from (0.17 vs 0.60 mean) and often only
  1-3 usable task groups per step; its in-training check did not rise. Gold result pending.

## 5. Bigger-budget RL after distill (2026-10-22/23, serverless, session run-f5922e4b then run-849db37c)

Same 20 steps x 6 tasks x 8, but all 30 gold tasks (seeds 0-7) and LR 5e-5 (5x). Stopped once by a local
Chromium crash after step 4 and resumed from the step-4 save (optimizer state may have reset on resume).
Final checkpoint `<account>/<run>/glimrl-big-distill-step20`.

Gold: 34.6% pass@1 (down 14.6 from its 49.2% start, a real drop), all-8 consistency 20% -> 6.7%.
13 tasks fell by 2+/8 (click-collapsible -7, enter-date -6, click-checkboxes-large -4, use-spinner -4);
only 3 rose (identify-shape +3, grid-coordinate +2, count-shape +2). The drop was small on the 6 tasks the
in-training check watches (gold 56.2% -> 50.0%) and large on the other 24 (47.4% -> 30.7%), so that check
barely registered it while the model got worse overall.
Read: at 5x LR with no anchor to the starting model, RL overwrote distilled behaviour faster than it learned.
