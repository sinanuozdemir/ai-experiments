# Text-to-SQL SMI quickstart

Fine-tune a rank-16 LoRA on GLM 5.3 Flash to write SQLite from a table schema and a question, serve it on [Specialized Model Inference (SMI)](https://docs.fireworks.ai/serverless/specialized-model-inference/overview), then optionally use that LoRA as a tool for smaller agents.

**Core path (SMI quickstart):** run [`text2sql_smi.ipynb`](text2sql_smi.ipynb) top to bottom.  
**Optional path:** small agents ± tool → cost Pareto → large eval (N=2000) → tiny on-demand agent (Qwen 0.6B).

Needs `FIREWORKS_API_KEY`, `FIREWORKS_ACCOUNT_ID`, and SMI access. Free-tier GLM training allows one active run; if the slot is busy, the train cell waits and retries.

---

## Motivation

A fine-tuned model has to beat a careful prompted base, not a weak one-liner. Text-to-SQL fits because answers are checkable: a query either returns the same rows as gold on a seeded SQLite checker, or it does not.

## Task

```text
Schema:
CREATE TABLE table_name_18 (owner VARCHAR, name___format VARCHAR)

Question: Which Owner has a Name / Format of 105.3 kool fm - hot adult contemporary?

Gold: SELECT owner FROM table_name_18 WHERE name___format = "105.3 kool fm - hot adult contemporary"
```

The model sees the schema and the question. It does not see table rows.

## Data

[`b-mc2/sql-create-context`](https://huggingface.co/datasets/b-mc2/sql-create-context) (CC BY 4.0; credit b-mc2 / WikiSQL / Spider). After filtering to gold queries that execute and shuffling with seed 7: **3** few-shot examples, **800** train rows, **100** held-out rows. This experiment does not redistribute the dump.

## Notebooks

| Order | Notebook | What it does | Cost / time (full uncached) |
|---|---|---|---|
| 1 | [`text2sql_smi.ipynb`](text2sql_smi.ipynb) | Train `text2sql-smi`, load on SMI, score base / prompted / LoRA | ~$0.35 · ~30–45 min |
| 2 | [`text2sql_agent_baseline.ipynb`](text2sql_agent_baseline.ipynb) | Four small models, no tool | ~$0.20 · 8–20 min |
| 3 | [`text2sql_agent.ipynb`](text2sql_agent.ipynb) | Same four, without tool and with `text_to_sql` → LoRA | ~$0.40 · 15–40 min |
| 4 | [`text2sql_cost_pareto.ipynb`](text2sql_cost_pareto.ipynb) | Cost per attempt vs execution match | ~$0.04 GLM measure · seconds to plot |
| 5 | [`text2sql_qwen06_agent.ipynb`](text2sql_qwen06_agent.ipynb) | Optional: Qwen3 0.6B on-demand Minimal + tool | ~$3–5 H200 · tear down when done |
| 6 | [`text2sql_large_eval.ipynb`](text2sql_large_eval.ipynb) | Optional: prompted GLM vs LoRA on **2000** fresh rows | ~$0.70 expected · 30–90 min |

Helpers sit next to each notebook (`text2sql_smi.py`, `text2sql_agent.py`, …). Artifacts land under `runs/` (gitignored). Charts (`results.png`, `agent_results.png`, `cost_pareto.png`, …) are committed.

Start the kernel in this folder or at the repo root.

---

## Core results (`text2sql_smi.ipynb`)

Base model: `accounts/fireworks/models/glm-5p3-flash`. Training: free-tier serverless SFT, LoRA rank 16, 2 epochs, max seq 2048, adapter id `text2sql-smi`.

| Arm | Execution match | Normalized exact match |
|---|---:|---:|
| Base, short prompt | 70% | 70% |
| Prompted base (detailed + 3 shots) | 76% | 73% |
| LoRA, short prompt | 91% | 79% |
| LoRA, detailed prompt | 92% | 78% |

![Execution match and exact match for base, prompted base, and both LoRA prompts](results.png)

Win condition in the notebook: LoRA beats prompted base by more than 3 execution points. Here: **+16** (92% vs 76%).

Primary score is execution match on seeded in-memory SQLite (schemas only; values taken from the question / gold). Supporting score is normalized exact string match.

---

## Agents with the LoRA as a tool

OpenAI-style tool `text_to_sql(schema, question)` → host calls the SMI LoRA → returns SQL → agent echoes it. Serverless agents use `tool_choice=auto`. See the message-level walkthrough in the chat canvas if you have it open; the wire loop is `run_one` in [`text2sql_agent.py`](text2sql_agent.py).

On the same 100 held-out rows:

| Model | Without tool | With tool |
|---|---:|---:|
| HY4 Flash | 68% | 92% |
| Inkling 2 Mini | 63% | 92% |
| Inkling 2 Small | 66% | 92% |
| Nemotron 3.5 Lightning | 61% | 91% |

![Agent execution match with and without the LoRA tool](agent_results.png)

---

## Cost vs success

[`text2sql_cost_pareto.ipynb`](text2sql_cost_pareto.ipynb) plots $/attempt (log x) vs execution match. **Usage is as reported** — no borrowed / estimated cache hits on LoRA or tool shares (SMI often reports `cached_tokens=0` on the adapter). Serverless arms use Standard token rates. Qwen uses H200 cost for the busy agent-run wall clock only.

![Cost per attempt vs execution match](cost_pareto.png)

Frontier from the committed chart: prompted GLM → GLM LoRA (as reported) → HY4 + tool.

---

## Optional: large eval (N=2000)

[`text2sql_large_eval.ipynb`](text2sql_large_eval.ipynb) rebuilds the same seed-7 executable-row order, skips the original 903 (shots+train+heldout), and scores prompted GLM vs the SMI LoRA on the next **2000** rows. No training. Helpers: [`text2sql_large_eval.py`](text2sql_large_eval.py).

| Arm | Execution match | Exact match | $/attempt (as reported) |
|---|---:|---:|---:|
| GLM prompted | 76.9% | 68.0% | $0.000030 |
| GLM LoRA (SMI) | 90.0% | 77.4% | $0.000050 |

Gap **+13.1** execution points — the win holds past the original 100-row held-out set.

![Large eval chart pack: accuracy, cost, N=100 vs N=2000, cumulative](large_eval_results.png)

![Execution match on N=100 vs N=2000](large_eval_n100_vs_nbig.png)

![Cumulative execution match over 2000 examples](large_eval_cumulative.png)

## Optional: Qwen3 0.6B on-demand

[`text2sql_qwen06_agent.ipynb`](text2sql_qwen06_agent.ipynb) proves a non-serverless tiny model can call the same SMI tool (`tool_choice=required`). **Always run the teardown cell** — H200 bills while the deployment exists.

![Qwen 0.6B with and without the tool](qwen06_agent_results.png)

---

## Caveats

- Execution is on seeded SQLite tables, not the original WikiSQL / Spider DBs.
- Cost Pareto LoRA (~90% exec in that notebook) uses the tool-style detailed prompt and as-reported tokens; the core SMI table above is the four-arm held-out score from `text2sql_smi.ipynb`.
- Qwen $/attempt is GPU occupancy while busy, not per-token serverless pricing.
