# Effort reducer: Muse Glimmer 30B and GLM 5.3 Flash

Both tuned models used fewer reasoning tokens at default effort on held-out AIME 2024 and HumanEval. Neither established that accuracy stayed within 2 percentage points of its base model on the combined set.

![Reasoning-token savings and accuracy changes at default effort](figures/default_to_default.png)

## Default effort

| Model | Benchmark | Fewer reasoning tokens (95% CI) | Accuracy change, points (95% CI) | Accuracy verdict |
|---|---|---:|---:|---|
| Muse Glimmer 30B | AIME 2024 + HumanEval | 21.9% (11.6 to 31.8) | −1.6 (−5.0 to +2.1) | Inconclusive |
| GLM 5.3 Flash | AIME 2024 + HumanEval | 33.5% (22.0 to 45.5) | +0.3 (−2.3 to +3.0) | Inconclusive |
| Muse Glimmer 30B | MuSR murder mysteries | 68.2% (66.8 to 69.7) | +8.7 (+5.1 to +12.3) | Pass |
| GLM 5.3 Flash | MuSR murder mysteries | 67.5% (63.5 to 71.4) | −0.6 (−3.7 to +2.5) | Inconclusive |

On HumanEval alone, both models passed the accuracy threshold at default effort: Muse used 39.0% fewer reasoning tokens and GLM used 66.6% fewer. AIME 2024 alone was inconclusive for both.

An accuracy verdict of **Pass** means the lower bound of the 95% confidence interval is at least −2 points. **Inconclusive** means the interval crosses that cutoff. It does not refer to the token savings.

## Max and low effort

- **Max effort, AIME 2024 + HumanEval:** GLM used 32.3% fewer reasoning tokens and passed (+1.2 accuracy points, 95% CI −0.9 to +3.6). Muse used 35.2% fewer and was inconclusive (+0.1 points, −2.5 to +2.5).
- **Low effort, AIME 2024:** Accuracy regressed for both models: −10.9 points for Muse (95% CI −17.5 to −4.6) and −18.5 for GLM (−27.5 to −8.8).

Notebooks and full results: [Muse notebook](effort_reducer_muse.ipynb) ([held-out report](eval_artifacts_v2/report.json), [MuSR report](eval_artifacts_v2/musr_murder_report.json)) and [GLM notebook](effort_reducer_glm53flash.ipynb) ([held-out report](eval_artifacts_glm53f/report.json), [MuSR report](eval_artifacts_glm53f/musr_murder_report.json)).
