# Wordle benchmark: 15 open models on Fireworks serverless

Which open model plays Wordle best, and what does a win cost? I ran 15 Fireworks serverless models on the same
300 held-out secret words, one game per word, through TextArena's Wordle (6 guesses, two invalid moves in a row
lose). Each move is a fresh, stateless call: low reasoning effort, temperature 0.6, up to 32k output tokens.

<p>
  <img src="figures/win_vs_turns_all.png" alt="All 15 models: win rate vs turns, cost, and model size" width="49%">
  <img src="figures/win_vs_turns.png" alt="Models under 500B total params: win rate vs turns, cost, and model size" width="49%">
</p>

Left: all models. Right: models under 500B total params.

Kimi K3.2 Flash is highlighted only because I ran this benchmark when it first came out.

| Model | Params | Win rate | Turns per game | $ per 1k games |
|---|---|---|---|---|
| deepseek-v4p1-flash-1214 | 755B | 99.0% | 3.70 | 3.47 |
| ember-1 | 2.78T | 98.0% | 3.84 | 26.31 |
| kimi-k3p2-flash | 335B | 96.7% | 3.88 | 2.87 |
| nemotron-3p5-super-vl | 122B | 91.0% | 4.09 | 12.07 |
| glm-5p3-flash | 320B | 72.7% | 5.02 | 5.05 |
| inkling-2-mini | 26B | 53.3% | 4.25 | 16.92 |
| solver (reference) | | 99.0% | 3.73 | |

All 15 models are in [results/benchmark.csv](results/benchmark.csv).

**Result:** Kimi K3.2 Flash (335B) wins 96.7% of games for $2.87 per 1,000, the cheapest model above 90%.
DeepSeek V4.1 Flash ties the solver at 99%. Ember-1 and Kimi K3.1 Pro (2.78T each) win no more often and cost 7 to 8 times as much.

Several models lose by running out of tokens, not by guessing wrong: almost every loss for hy4-flash, minimax-m3
and inkling-2-mini ends that way. Hy4.1 Flash hits the 32k cap in 81% of its games (19% wins; it has no published
price, so it is left off the scatter).

![How games end](figures/guesses.png)

Difficulty tiers come from how many guesses a pool-aware solver needs per word. The top models lose mostly on hard
words (Kimi K3.2 Flash: 100% on medium, 92% on hard). The weakest ones lose about evenly across tiers.

![Win rate by difficulty](figures/by_difficulty.png)

**Run it:** [01_benchmark.ipynb](01_benchmark.ipynb) plays every game (about $65 at the prices read on
2026-12-30) and draws these charts. [02_replay.ipynb](02_replay.ipynb) replays a game move by move.

The pool is 1,246 common 5-letter words with names removed, split train 850 / val 96 / test 300. One game per
word puts each win rate within roughly ±2 to 5 points (95% CI). The solver knows the pool; the models do not.
