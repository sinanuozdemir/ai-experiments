# Gesture drawing: distilling Kimi K3.1 Pro into Inkling 2 Small

A shorter reproduction of [A Sketchy Teacher](https://madpanch.com/work/gesture-drawing/) by Madhavan Panchangam ([@madpanch](https://x.com/madpanch)), covering its distillation (SFT) stage only. Credit for the idea, the task and the charcoal-tool setup is his. A small model draws a charcoal gesture figure by writing code, one line per stroke, on a 100 × 100 grid. Claude Sonnet 5.6 scores each drawing from 1 to 10 on anatomy, pose match, gesture and whether it looks human-made. A drawing passes at threshold t if all four scores are at least t; code that doesn't compile fails.

After supervised fine-tuning on 422 judged Kimi K3.1 Pro drawings, Inkling 2 Small passes the ≥ 5 bar on 52% of single drawings, up from 28% for the base model at its best setting, and it writes no reasoning tokens.

## Result

Test set: 24 poses × 16 drawings per model, run once after every choice was made on 12 separate validation poses.

| Inkling 2 Small | compiled | missing a body part | reasoning tokens | ≥ 4 pass@1 | **≥ 5 pass@1** | ≥ 5 pass@16 | ≥ 6 pass@1 |
|---|---|---|---|---|---|---|---|
| base, reasoning effort `low` | 90% | 36% | ~40 | 0.53 | 0.09 | 0.46 | 0.01 |
| base, reasoning effort `none` | 96% | 30% | 3,292 | 0.64 | 0.28 | 0.71 | 0.03 |
| **+ SFT** | **97%** | **12%** | **0** | **0.80** | **0.52** | **0.92** | **0.20** |

Paired by pose, SFT minus the stronger base setting: +0.16 at ≥ 4 (90% CI +0.08 to +0.24), +0.24 at ≥ 5 (+0.15 to +0.33), +0.17 at ≥ 6 (+0.11 to +0.23). At ≥ 5, SFT is better on 19 of 24 poses and worse on 3.

![pass@k and pass^k on the test set](figures/pass_curves_test_compare_gesture-small-kimi-t5-v1.png)

A validation pose with a large gap, hand-picked (the lowest-scoring base drawing and the highest-scoring SFT and Kimi drawings for that pose). Averaged over all drawings of this pose, the gap is smaller: base 4.4 / 7.0 / 5.1 / 5.2, SFT 5.9 / 8.0 / 6.7 / 6.4, Kimi 6.0 / 8.5 / 6.8 / 5.8.

![base vs SFT vs teacher drawing the same pose, stroke by stroke](figures/before_after_val-female-03.gif)

## Method

1. **Harness.** [charcoal.py](charcoal.py) parses a fenced code block with `ast` (nothing is executed) and renders 8 tools (pencil, charcoal point, line, edge and side, smudge, eraser) plus `joint()` anchors. [judge.py](judge.py) holds the Sonnet 5.6 rubric. [poses.py](poses.py) has the 12 validation and 24 test poses; [train_prompts.py](train_prompts.py) has 300 disjoint training prompts.
2. **Teacher.** Picked on validation: Kimi K3.1 Pro passed ≥ 5 at pass@1 0.83, GLM 5.4 and DeepSeek V4.1 Flash 0.23 each.
3. **Data.** Kimi drew each training prompt twice (600 drawings). The 422 with all four scores ≥ 5 were kept and mirrored left to right: 802 training rows, plus 42 held-out rows from 4 actions never trained on.
4. **SFT.** LoRA rank 32, 4 epochs, batch 32, learning rate 1e-4, on Fireworks serverless training. The targets are code only, trained without reasoning. Held-out loss fell from 0.495 to 0.337 and was flat over the last epoch.

![training loss](figures/loss_gesture-small-kimi-t5-v1.png)

On base Inkling 2 Small, `reasoning_effort="none"` does not turn reasoning off: it produces ~3,500 hidden reasoning tokens per drawing, against ~40 at `"low"`. That makes it the better base setting. The fine-tuned model writes 0 at either setting.

Differences from the original post, which publishes no code, prompts, rubric or poses: the teacher is an LLM instead of FLUX.2 Klein plus a tracer; the student is Inkling 2 Small, because Inkling 2 Mini can't be fine-tuned on Fireworks; the rubric and poses are ours; and the RL stages (GRPO, ReST) are not done yet.

## Run it

```bash
pip install "fireworks-ai==1.2.44" anthropic httpx numpy pillow matplotlib transformers \
  "fireworks-training-cookbook @ git+https://github.com/fw-ai-external/cookbook.git@516959518960a19db485fd8f55931db244317f5c#subdirectory=training"
```

Set `FIREWORKS_API_KEY`, `FIREWORKS_ACCOUNT_ID` and `ANTHROPIC_API_KEY` in the repo-root `.env`. Then run the notebooks in order:

| notebook | does | judge cost |
|---|---|---|
| [baseline_small.ipynb](baseline_small.ipynb) | base Inkling 2 Small on validation and test | ~$5 |
| [teacher_data.ipynb](teacher_data.ipynb) | Kimi draws the 300 training prompts; filter, mirror, export | ~$6 |
| [sft.ipynb](sft.ipynb) | train the LoRA, serve it, compare on validation | ~$1 |
| [test_compare.ipynb](test_compare.ipynb) | the one test-set run, with the paired comparison | ~$8 |

The teacher comparison ran from the command line, once per candidate (12 validation poses × 4 drawings, about $0.50 each):

```bash
python baseline.py --split val --model accounts/fireworks/models/kimi-k3p1-pro --effort medium --run-id val-teacher-kimi-k3p1-pro
```

The judge costs about $0.01 per drawing. Training runs on the free tier. Every run resumes where it stopped. [build_report.py](build_report.py) turns the runs into a browsable HTML report with a gallery and stroke-by-stroke replays.

The judge is a single model scoring with our own rubric, and the test set has 24 poses. Both bound how far these numbers transfer to human judgment or to other poses.
