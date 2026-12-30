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

| Experiment name | Question it answers | Experiment folder |
|---|---|---|
| Reasoning effort on UiPad vision QA | Does cranking up a model's reasoning effort actually improve accuracy? | [experiments/reasoning-effort-uipad](experiments/reasoning-effort-uipad/) |
| Scion: Jev-style decision classifiers | Can small fine-tuned open models match Jev/Tev as calibrated decision engines on the Decision Index? | [experiments/scion](experiments/scion/) |
| Difficulty router as LangChain middleware | Does routing easy tasks to a cheap model and hard ones to a strong model cut cost per successful task without losing accuracy? | [experiments/difficulty-router-langchain](experiments/difficulty-router-langchain/) |
| FloorPlanCAD symbol counting | Can a small open vision model, fine-tuned, read real CAD floor plans as well as frontier models? (And what if the Hugging Face labels are scrambled?) | [experiments/floorplancad-symbol-counting](experiments/floorplancad-symbol-counting/) |
| Engineering drawings → JSON | Do prompting and fine-tuning get a small open vision model past frontier models at extracting structured data from engineering drawings? | [experiments/eng-drawings-extraction](experiments/eng-drawings-extraction/) |
| Meta hackathon: Muse open models | Does Muse Spark Open beat DeepSeek on short-answer text, does more reasoning effort help, and can a fine-tuned Muse Glimmer route prompts? | [experiments/meta-hackathon-muse](experiments/meta-hackathon-muse/) |
| Conversation compaction for a coding agent | Which model should summarize a coding agent's history on SWE-bench, and is Ultra-fast serving worth 4x the price per token? | [experiments/compaction-swe](experiments/compaction-swe/) |
| Pixel computer use on MiniWoB++ | Does distilling Kimi K3 into Muse Glimmer 30B before RL beat RL alone at operating web pages from screenshots? | [experiments/browser-cua-rl](experiments/browser-cua-rl/) |
| Effort reducer: Muse Glimmer 30B and GLM 5.3 Flash | Does fine-tuning a model on its own compressed reasoning traces cut default-effort thinking tokens without costing accuracy? | [experiments/effort-reducer](experiments/effort-reducer/) |
| Fireworks SMI public adapters | What do the Caveman, E-vasion, and Taste LoRAs change about GLM 5.3 Flash's answers? | [experiments/smi-public-adapters](experiments/smi-public-adapters/) |
| Text-to-SQL SMI quickstart | Does a GLM LoRA write executable SQL better than a prompted base model? | [experiments/text2sql-smi](experiments/text2sql-smi/) |
| Gesture drawing (shorter repro of [A Sketchy Teacher](https://madpanch.com/work/gesture-drawing/)) | Can distilling Kimi K3.1 Pro's code-drawn charcoal figures teach Inkling 2 Small to draw better gesture figures? | [experiments/gesture-drawing](experiments/gesture-drawing/) |
| GRPO for Lean proofs on miniF2F | Can reinforcement learning on easy auto-formalized theorems make Qwen 3.8 27B write more Lean proofs that verify? | [experiments/minif2f-qwen27b](experiments/minif2f-qwen27b/) |

Always more to come.
