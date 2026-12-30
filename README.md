# Sinan's AI Exepriment & Workshop Repo

A single place for the random (brilliant) ideas that come to me on AI/ML stuff. The goal is for each one to be a runnable notebook so anyone can reproduce or just see the pathway + results.

## Setup

Each experiment reads API keys from a `.env` file at the repo root:

```bash
cp .env.example .env   # then fill in your keys
pip install -r requirements.txt
```

`FIREWORKS_API_KEY` is almost always required. Others I'll call out in the notebook.

## Experiments

| Experiment name | Question it answers | Experiment folder | Preview |
|---|---|---|---|
| Wordle benchmark | Which open model on Fireworks serverless plays Wordle best, and what does a win cost? | [experiments/wordle-gym](experiments/wordle-gym/) | <a href="experiments/wordle-gym/"><img src="experiments/wordle-gym/figures/preview.png" width="320"></a> |
| GRPO for Lean proofs on miniF2F | Can reinforcement learning on easy auto-formalized theorems make Qwen 3.8 27B write more Lean proofs that verify? | [experiments/minif2f-qwen27b](experiments/minif2f-qwen27b/) | <a href="experiments/minif2f-qwen27b/"><img src="experiments/minif2f-qwen27b/figures/preview.png" width="320"></a> |
| Gesture drawing (shorter repro of [A Sketchy Teacher](https://madpanch.com/work/gesture-drawing/)) | Can distilling Kimi K3.1 Pro's code-drawn charcoal figures teach Inkling 2 Small to draw better gesture figures? | [experiments/gesture-drawing](experiments/gesture-drawing/) | <a href="experiments/gesture-drawing/"><img src="experiments/gesture-drawing/figures/before_after_val-female-03.gif" width="320"></a> |
| Text-to-SQL SMI quickstart | Does a GLM LoRA write executable SQL better than a prompted base model? | [experiments/text2sql-smi](experiments/text2sql-smi/) | <a href="experiments/text2sql-smi/"><img src="experiments/text2sql-smi/results.png" width="320"></a> |
| Fireworks SMI public adapters | What do the Caveman, E-vasion, and Taste LoRAs change about GLM 5.3 Flash's answers? | [experiments/smi-public-adapters](experiments/smi-public-adapters/) | <a href="experiments/smi-public-adapters/"><img src="experiments/smi-public-adapters/figures/taste_hero_comparison.png" width="320"></a> |
| Effort reducer: Muse Glimmer 30B and GLM 5.3 Flash | Does fine-tuning a model on its own compressed reasoning traces cut default-effort thinking tokens without costing accuracy? | [experiments/effort-reducer](experiments/effort-reducer/) | <a href="experiments/effort-reducer/"><img src="experiments/effort-reducer/figures/default_to_default.png" width="320"></a> |
| Pixel computer use on MiniWoB++ | Does distilling Kimi K3 into Muse Glimmer 30B before RL beat RL alone at operating web pages from screenshots? | [experiments/browser-cua-rl](experiments/browser-cua-rl/) | <a href="experiments/browser-cua-rl/"><img src="experiments/browser-cua-rl/figures/browser-cua-rl.gif" width="320"></a> |
| Conversation compaction for a coding agent | Which model should summarize a coding agent's history on SWE-bench, and is Ultra-fast serving worth 4x the price per token? | [experiments/compaction-swe](experiments/compaction-swe/) | <a href="experiments/compaction-swe/"><img src="experiments/compaction-swe/figures/chains_regular_vs_ultrafast.png" width="320"></a> |
| Engineering drawings → JSON | Do prompting and fine-tuning get a small open vision model past frontier models at extracting structured data from engineering drawings? | [experiments/eng-drawings-extraction](experiments/eng-drawings-extraction/) | <a href="experiments/eng-drawings-extraction/"><img src="experiments/eng-drawings-extraction/figures/leaderboard.png" width="320"></a> |
| FloorPlanCAD symbol counting | Can a small open vision model, fine-tuned, read real CAD floor plans as well as frontier models? (And what if the Hugging Face labels are scrambled?) | [experiments/floorplancad-symbol-counting](experiments/floorplancad-symbol-counting/) | <a href="experiments/floorplancad-symbol-counting/"><img src="experiments/floorplancad-symbol-counting/figures/leaderboard.png" width="320"></a> |
| Meta hackathon: Muse open models | Does Muse Spark Open beat DeepSeek on short-answer text, does more reasoning effort help, and can a fine-tuned Muse Glimmer route prompts? | [experiments/meta-hackathon-muse](experiments/meta-hackathon-muse/) | <a href="experiments/meta-hackathon-muse/"><img src="experiments/meta-hackathon-muse/demo_pass_by_type.png" width="320"></a> |
| Difficulty router as LangChain middleware | Does routing easy tasks to a cheap model and hard ones to a strong model cut cost per successful task without losing accuracy? | [experiments/difficulty-router-langchain](experiments/difficulty-router-langchain/) | <a href="experiments/difficulty-router-langchain/"><img src="experiments/difficulty-router-langchain/fig_headline_routing.png" width="320"></a> |
| Scion: Jev-style decision classifiers | Can small fine-tuned open models match Jev/Tev as calibrated decision engines on the Decision Index? | [experiments/scion](experiments/scion/) | <a href="experiments/scion/"><img src="experiments/scion/figures/board_with_scion_unofficial.png" width="320"></a> |
| Reasoning effort on UiPad vision QA | Does cranking up a model's reasoning effort actually improve accuracy? | [experiments/reasoning-effort-uipad](experiments/reasoning-effort-uipad/) | <a href="experiments/reasoning-effort-uipad/"><img src="experiments/reasoning-effort-uipad/figures/efficiency_frontier.png" width="320"></a> |

Always more to come.
