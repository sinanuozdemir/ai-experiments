# Effort reducer: teaching a reasoning model to think less

A reasoning model often gets the answer right and then keeps thinking: it restates the prompt,
re-checks an answer it already has, and narrates its decision to stop. Every one of those hidden
tokens is billed and adds latency. This experiment makes a model's **default** behavior cheaper
without adding a flag callers have to remember.

The method is self-distillation. The model solves calibration tasks, compresses its own correct
reasoning traces, and is fine-tuned with LoRA SFT on the compressed versions on the Fireworks
serverless training path. No frontier model supervises it.

Two notebooks run the same pipeline on two models:

| Notebook | Model | Serving |
|---|---|---|
| [`effort_reducer_muse.ipynb`](effort_reducer_muse.ipynb) | Muse Glimmer 30B | Base and tuned both need dedicated deployments (Muse is not on serverless inference) |
| [`effort_reducer_glm53flash.ipynb`](effort_reducer_glm53flash.ipynb) | GLM 5.3 Flash | Base is serverless; the tuned LoRA gets a dedicated deployment only if serverless returns 404 |

Both share [`effort_harness.py`](effort_harness.py): manifests, graders, judges, sampling, and
the paired bootstrap.

## Results

![Default effort, tuned vs base, Muse Glimmer and GLM 5.3 Flash](figures/default_to_default.png)

*Both models were **trained only on DUMB500 (trivial math and chat) and GSM8K** prompts. Every
bar here is measured on benchmarks that never appeared in training: **held-out AIME 2024 and
HumanEval** (excluded as whole families) and **MuSR murder mysteries** (a long-narrative
reasoning benchmark that shares nothing with the training data). Left: percent fewer reasoning
tokens at default effort. Right: accuracy change, with the −2 point preservation margin dashed.
Error bars are 95% paired-bootstrap intervals; both models use the same 70-prompt held-out set.
Regenerate with `python make_default_figure.py`.*

**Read the default-to-default rows.** A win that only shows up at `reasoning_effort="low"` needs
every caller to set a flag; a win at default effort is just how the model behaves now.


### GLM 5.3 Flash (this run)

300 training prompts, 2 solves and 2 compressions each, 177 accepted examples balanced to 176,
LoRA rank 32, learning rate 5e-5, 3 epochs (36 optimizer steps, about 13 minutes of serverless
training). Held-out eval: 70 prompts (30 AIME 2024, 40 HumanEval) × 8 samples per arm.

| Slice (default → default) | Fewer reasoning tokens | Accuracy change | Verdict |
|---|---|---|---|
| Held-out, all | 33.5% (22.0 to 45.5) | +0.3 pts (−2.3 to +3.0) | inconclusive |
| AIME 2024 | 25.2% (13.2 to 39.0) | −0.5 pts (−6.2 to +5.4) | inconclusive |
| HumanEval | 66.6% (54.5 to 76.8) | +0.9 pts (−0.6 to +2.5) | pass |
| MuSR murder mysteries (250 tasks, never trained on) | 67.5% (63.5 to 71.4) | −0.6 pts (−3.7 to +2.5) | inconclusive |

Every reasoning-token cut is real: the low end of each interval is above zero. Accuracy
preservation within 2 points is **not established** on held-out, AIME, or MuSR, because those
intervals all reach past −2. HumanEval is the one default slice that clears the margin.

At **max** effort (`reasoning_effort="max"`, SII's standard setting):

| Slice (max → max) | Fewer reasoning tokens | Accuracy change | Verdict |
|---|---|---|---|
| Held-out, all | 32.3% (22.5 to 43.2) | +1.2 pts (−0.9 to +3.6) | pass |
| AIME 2024 | 23.7% (12.4 to 35.0) | +2.0 pts (−2.5 to +7.1) | inconclusive |
| HumanEval | 66.2% (58.5 to 74.5) | +0.6 pts (0.0 to +1.9) | pass |

Max effort is the stronger setting for this model: held-out accuracy stays within the margin
while reasoning drops by a third.

**Caveat: do not pair the tuned GLM with `reasoning_effort="low"` on hard math.** Low-to-low
AIME accuracy drops 18.5 points (−27.5 to −8.8), a clear regression. On held-out it drops 6.8
points (−12.0 to −1.4). Ignore the low-to-low reasoning-cut percentage on HumanEval: base GLM
writes almost no reasoning at low effort there, so the percentage divides by nearly zero and its
interval is meaningless.

The GLM notebook skips the effort sweep and the pass curves; the max-effort rows above cover the
higher-effort question.

### Muse Glimmer 30B

730 training prompts, 4 solves and 4 compressions each, 647 accepted examples balanced to 334,
LoRA rank 32, learning rate 1e-5, 2 epochs (42 steps). Same held-out eval as GLM: 70 prompts
(30 AIME 2024, 40 HumanEval) × 8 samples per arm. The training traces were generated while the
base model was served from a dev-account deployment; every eval arm ran on production.

| Slice (default → default) | Fewer reasoning tokens | Accuracy change | Verdict |
|---|---|---|---|
| Held-out, all | 21.9% (11.6 to 31.8) | −1.6 pts (−5.0 to +2.1) | inconclusive |
| AIME 2024 | 19.2% (7.2 to 30.9) | −5.0 pts (−11.7 to +1.7) | inconclusive |
| HumanEval | 39.0% (17.6 to 52.2) | +1.0 pts (−1.9 to +5.3) | pass |
| MuSR murder mysteries (250 tasks, never trained on) | 68.2% (66.8 to 69.7) | +8.7 pts (+5.1 to +12.3) | pass |

| Slice (max → max) | Fewer reasoning tokens | Accuracy change | Verdict |
|---|---|---|---|
| Held-out, all | 35.2% (28.0 to 41.6) | +0.1 pts (−2.5 to +2.5) | inconclusive |
| AIME 2024 | 34.7% (26.4 to 41.8) | −1.3 pts (−6.7 to +3.8) | inconclusive |
| HumanEval | 38.5% (33.6 to 44.0) | +1.0 pts (0.0 to +2.8) | pass |

MuSR is the strongest result: on a benchmark nothing in training resembles, the tuned model
uses about two-thirds fewer reasoning tokens and gets 8.7 points more accurate. AIME at default
effort leans negative and is the case to watch. The same low-effort caveat applies as for GLM:
low-to-low AIME accuracy drops 10.9 points (−17.5 to −4.6).

## How the pipeline works

1. **Solve.** The base model answers each calibration prompt (DUMB500 math and chat, GSM8K)
   several times. The shortest correct answer becomes the source trace.
2. **Compress.** The same model rewrites that trace under strict rules: keep the method, step
   order, terse scratchpad voice, and every load-bearing step; remove only dead ends,
   repetition, restated prompts, and redundant checks.
3. **Filter.** A rewrite is kept only if the answer is still correct, no prompt or schema labels
   leaked, it is at least 25% shorter, and a judge (Kimi K3) confirms the reasoning path was
   preserved. The judge is smoke-tested on known-answer cases before it is used.
4. **Train.** LoRA SFT on the kept rewrites, paired with the original prompts. The run promotes
   its final checkpoint so it outlives the serverless session.
5. **Evaluate.** Base vs tuned at matched effort on held-out AIME 2024 and HumanEval (excluded
   from training as whole families) and on MuSR, which shares nothing with training. Every
   comparison is paired by prompt and bootstrapped 2,000 times.

## Running it

Put `FIREWORKS_API_KEY` in the repo's root `.env` (or one in this folder), open a notebook from
this folder, and run it top to bottom. Each run takes hours: most of it is sampling the base model
for training traces and then 8 samples per held-out prompt for every arm.

The first cell installs the [Fireworks cookbook](https://github.com/fw-ai/cookbook)'s `training/`
package, which supplies the renderers, tokenizers and the serverless SFT recipe. It uses the
checkout in `COOKBOOK_DIR` if you set one, and otherwise clones the cookbook into `./cookbook`.
Both notebooks were checked against cookbook `5169595`.

Each notebook writes its own artifact folders (`*_v2/` for Muse, `*_glm53f/` for GLM), and the
export cell deletes any deployment the run created. Only the small report files listed in
`.gitignore` are committed. Rerunning a notebook overwrites its committed reports. After a run,
`python make_default_figure.py` redraws the figure with every model that has reports.

The GLM numbers above come from the run whose per-step loss is in
`sft_artifacts_glm53f/run/progress.jsonl`. The Muse run predates that logging change, so it only has
`sft_artifacts_v2/run/metrics.jsonl`.
