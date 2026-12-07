# Pixel computer use on MiniWoB++: import before you consolidate

Teach **Muse Glimmer 30B** to operate web pages from screenshots alone, by distilling **Kimi K3** (import) and
then running GRPO (consolidate). The same RL step is also run straight from the base model, so the two recipes
can be compared head to head. Every number below comes from one fixed gold eval; run-by-run detail is in
[`GOLD_EVAL_LOG.md`](GOLD_EVAL_LOG.md) and per-task results are in [`gold_eval_results/`](gold_eval_results).

**Is this you?** Your base model almost never succeeds at the task, so RL has nothing to reinforce: every
group of attempts fails the same way and gets the same reward. You have access to a stronger model that does
succeed, and you want a small, cheap model to do the same job.

## The idea

1. **Import.** Run K3 on MiniWoB tasks (seeds 0-5), keep only solved episodes, and SFT Glimmer on the
   `(goal, screenshot) -> action` pairs. Targets are action strings only, not K3's reasoning.
2. **Consolidate.** GRPO on Glimmer's own rollouts (seeds 0-7), reward 1 if the task's built-in checker passes.
3. **Score on held-out seeds.** The gold eval is 30 tasks x seeds 8-15 x 8 tries = 240 episodes per model,
   defined once in [`gold_eval.py`](gold_eval.py). Pixels only: a 498 x 321 screenshot in, one of
   `click(x, y)`, `type("text")`, `scroll(dy)`, `stop()` out, up to 20 actions.

## Results

| Model | pass@1 | pass@8 (solved at least once) | pass^8 (solved all 8) |
|---|---|---|---|
| Base Glimmer | 10.8% | 26.7% | 0% |
| RL only (from base) | 11.3% | 30.0% | 0% |
| Import (distilled) | 49.2% | 83.3% | 20.0% |
| **Import -> RL** | **54.2%** | 80.0% | 16.7% |
| Import -> aggressive RL (all 30 tasks, 5x LR) | 34.6% | 76.7% | 6.7% |
| Kimi K3 (teacher) | 77.5% | 96.7% | 56.7% |

![Gold eval pass curves](figures/gold_curves_base_distill_rl.png)

- **Import -> RL beats RL only by 42.9 points** of pass@1 (95% range +30.8 to +54.2, paired bootstrap over
  tasks). Almost all of it is the import: distillation alone is +38.3 over base.
- **The same RL was worth more after import, on the 10 tasks it trained on:** +10.0 points, versus -1.3 from
  base. After import the RL reward averaged 60%; from base it averaged 17%, and all-fail groups carry no signal.
- **RL's gains stayed local.** +2.5 points (noise) on the 20 tasks it never saw.
- **RL did not improve reliability.** pass^8 went 20.0% -> 16.7%; this is the largest gap left to K3.
- **Pushing RL harder undid the import.** 49.2% -> 34.6%, with 13 tasks losing 2+ solves. The 6-task
  in-training check missed it, so judge RL on the full gold eval.

![What each stage added](figures/gold_stage_bars.png)

## Setup

- **Student:** `accounts/fireworks/models/muse-glimmer-30b`, LoRA rank 64, serverless training, renderer
  `muse_glimmer` (reasoning low), temperature 1.0, 2,048 tokens per action.
- **Teacher:** `accounts/fireworks/models/kimi-k3`, chat completions, reasoning low.
- **Import:** 535 pairs from 34 tasks (28 of the 30 gold tasks), capped at 20 per task (411 examples).
  Adam LR 1e-4, batch 8, 3 epochs.
- **RL:** GRPO with importance-sampling loss, 20 steps of 6 tasks x 8 rollouts, mixed-outcome groups only.
  Gentle: 10 fixed tasks, LR 1e-5. Aggressive: all 30 tasks, LR 5e-5.

## Data

The import set is not shipped. [`00_harvest_k3_traces.ipynb`](00_harvest_k3_traces.ipynb) regenerates it with
the original settings (K3 reasoning low, 1,024-token cap, temperature 1.0, 15-action cap), writing
`distill_data/`. A new harvest will differ slightly in size and content.

## Run

```bash
# inside this folder
git clone https://github.com/fw-ai/cookbook && git -C cookbook checkout 09bbe117
pip install -e ./cookbook/training "fireworks-ai[training]==1.2.27" openai pillow matplotlib tqdm
pip install browsergym-miniwob   # pulls browsergym-core and playwright
playwright install chromium
git clone https://github.com/Farama-Foundation/miniwob-plusplus
export FIREWORKS_API_KEY=...   # serverless training on muse-glimmer-30b, inference on kimi-k3
```

The training and eval notebooks import the `muse_glimmer` renderer and the image-aware datum builders from
the [Fireworks cookbook](https://github.com/fw-ai/cookbook)'s `training/` package. They look for it in
`COOKBOOK_DIR`, then `./cookbook`, then `~/cookbook`. Keep the pins: the published runs used cookbook commit
`09bbe117` with `fireworks-ai` 1.2.27. Later cookbooks replaced the `tinker` types these notebooks build
(and that `sdk_compat.py` converts), so a newer checkout fails at import.

| Step | Notebook | Produces | Roughly |
|---|---|---|---|
| 0 | [`00_harvest_k3_traces.ipynb`](00_harvest_k3_traces.ipynb) | import data in `distill_data/` | 2 h |
| 1 | [`gold_eval_baselines.ipynb`](gold_eval_baselines.ipynb) | K3 gold | 1.5 h |
| 2 | [`glimmer_rl_from_base.ipynb`](glimmer_rl_from_base.ipynb) | base gold, then RL only and its gold | 8-9 h |
| 3 | [`glimmer_rl_from_distill_gold.ipynb`](glimmer_rl_from_distill_gold.ipynb) | import, then gentle RL and its gold; prints the import state | 8-9 h |
| 4 | [`gold_eval_distilled_matched.ipynb`](gold_eval_distilled_matched.ipynb) | gold for the import weights; set `DISTILLED_STATE_PATH` from step 3 | 1.5 h |
| 5 | [`glimmer_rl_big_from_distill.ipynb`](glimmer_rl_big_from_distill.ipynb) | aggressive RL and its gold; set `RESUME_STATE_PATH` from step 3 | 9-10 h |
| 6 | [`gold_eval_stages.ipynb`](gold_eval_stages.ipynb), [`gold_eval_compare.ipynb`](gold_eval_compare.ipynb) | analysis and charts (no API key needed) | seconds |

Your results go to `my_results/`, never over the published `gold_eval_results/`. Serverless Glimmer allows one
training session per account, so the Glimmer notebooks run one at a time. Interrupted gold evals resume from
the last finished task.

## Cost

Steps 0-5 are roughly 30 hours of serverless training and inference. Every gold eval is 240 multi-turn
episodes; the RL notebooks also run a small in-training check every few steps.

## Caveats

- One run per arm. Two identical distillation runs landed 4.6 points apart (53.8% vs 49.2%), about the size
  of the post-import RL gain. The 53.8% run predates checkpoint stamping, so treat that figure as indicative.
- The published RL-only arm stopped at 17 of 20 steps; the notebook runs all 20.
- Glimmer had a 2,048-token cap per action and K3 had 12,000, so the Glimmer-vs-K3 gap may be somewhat
  overstated. Glimmer-vs-Glimmer comparisons use the same cap.
- Everything samples at temperature 1.0, so reruns will not match to the decimal.
