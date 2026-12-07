# Conversation compaction for a coding agent: which summarizer, and is Ultra-fast worth it?

A coding agent (GLM 5.3 Flash) fixes real GitHub issues from SWE-bench Verified inside E2B sandboxes.
When its conversation passes 10k tokens, a second model summarizes the history so the agent can keep
going. This experiment changes only that summarizer and its prompt, then measures whether the agent
still fixes the bug, how long it takes, and what it costs. The repo's own tests decide pass or fail;
no model grades the summaries.

![Regular vs Ultra-fast serving in chained sessions](figures/chains_regular_vs_ultrafast.png)

Same summarizer model, served two ways: Ultra-fast compacts about 4x faster, solves just as many tasks,
and costs 2.4-4.3x more over a session.

## Setup

**Always the same:**
- The agent: `glm-5p3-flash` ($0.15 / $0.50 per 1M input / output tokens).
- Its tools: `bash` and a file-edit tool.
- When compaction fires: at 10k tokens, keeping the last 10 messages.

**What changes:** each run pairs one summarizer model with one summary prompt. That pairing is called an
**arm** below. These rows are not separate experiments; they are the options being compared.

The summarizer models (the model that writes the summary):

| Summarizer | Why it is here | Price per 1M tokens (input / output) |
|---|---|---|
| `glm-5p3-flash` | The agent summarizing itself; the reference arm | $0.15 / $0.50 |
| `muse-spark-open` | A larger model | $1.25 / $4.25 |
| `deepseek-v4p1-flash` | A cheap, fast model | $0.30 / $1.20 |
| `deepseek-v4p1-flash-1017` | The speed pair, regular serving | $0.30 / $1.20 |
| `routers/deepseek-v4p1-flash-1017-ultrafast` | The speed pair: the same model on Ultra-fast serving | $1.20 / $4.80 |

The summary prompts (the instructions the summarizer gets):

| Prompt | What it is |
|---|---|
| LangChain | The built-in `SummarizationMiddleware` prompt; short summaries |
| Terminus-2 | A handoff note for whoever continues the task; long summaries (about 7k tokens) |
| Terminus-2 + guard | The same prompt, plus a **regrowth guard**: after compacting, wait for 5k tokens of new history before compacting again |

There are two experiments, each a set of arms:

| Experiment | Tasks | Arms compared | Graded runs |
|---|---|---|---|
| Single tasks | 30 SWE-bench Verified tasks ("15 min - 1 hour" and "1-4 hours"), one conversation each | all 5 summarizers x all 3 prompts (15 arms), each run on all 30 tasks | 450 |
| Chained sessions | 6 chains of 5 same-repo tasks (3 django, 3 sympy), one conversation carried across all 5 | only the speed pair (regular vs Ultra-fast DeepSeek 1017) x 2 prompts (LangChain, Terminus-2 + guard): 4 arms, each run on all 6 chains | 120 |

Every task is screened first by running its gold patch in the same sandbox; a task whose own fix fails
there (for example, one that needs live internet) is dropped. Prices are from the
[Fireworks serverless pricing page](https://docs.fireworks.ai/serverless/pricing); costs are computed from
logged token counts, not a billing export.

## Results

Single tasks:

| Summarizer | Prompt | Tasks solved | Median seconds per summary | $ per task |
|---|---|---|---|---|
| GLM 5.3 Flash (reference) | LangChain | 43% | 17.7 | $0.03 |
| GLM 5.3 Flash | Terminus + guard | 57% | 89.5 | $0.04 |
| Muse Spark Open | LangChain | 87% | 17.8 | $0.15 |
| Muse Spark Open | Terminus + guard | 80% | 23.8 | $0.11 |
| DeepSeek V4.1 Flash | LangChain | 90% | 11.9 | $0.08 |
| DeepSeek V4.1 Flash | Terminus + guard | 83% | 29.9 | $0.07 |
| DeepSeek V4.1 Flash 1017 | LangChain | 87% | 10.4 | $0.07 |
| DeepSeek V4.1 Flash 1017 | Terminus + guard | 90% | 17.2 | $0.06 |
| DeepSeek 1017, Ultra-fast | LangChain | 87% | 2.6 | $0.17 |
| DeepSeek 1017, Ultra-fast | Terminus + guard | 87% | 4.8 | $0.15 |

Chained sessions (6 chains, 30 graded steps per arm):

| Arm | Tasks solved | Total time | Time compacting | Median summary | Cost |
|---|---|---|---|---|---|
| regular + LangChain | 27/30 | 212 min | 88 min | 14.0 s | $3.56 |
| Ultra-fast + LangChain | 28/30 | 156 min | 27 min | 3.5 s | $15.48 |
| regular + Terminus + guard | 26/30 | 171 min | 65 min | 36.5 s | $2.70 |
| Ultra-fast + Terminus + guard | 27/29 | 132 min | 12 min | 6.5 s | $6.40 |

What this shows:

- **GLM 5.3 Flash is a poor summarizer here.** On 17 of 30 tasks it spent its whole output budget
  reasoning and returned an empty summary, which ends the task. Every other summarizer solved 77-90%.
- **The other summarizers are too close to rank on 30 tasks.** A real gap smaller than about 20 points
  would not show up at this size.
- **Terminus-2's prompt needs the regrowth guard.** Without it, a 7k-token summary left the history over
  the 10k trigger, so it compacted again the next turn: up to 84 times on one task.
- **Ultra-fast compacts about 4x faster with no drop in solving.** The speed only matters when
  compaction happens a lot. Single tasks compacted 2-6 times, so total time barely moved. In chained
  sessions compaction was 30-40% of regular serving's time, and Ultra-fast finished first in 11 of 12 chains.
- **Ultra-fast's extra cost is almost all summary output tokens.** Terminus + guard compacts about a quarter
  as often as LangChain's prompt, so it buys the speed for 2.4x the regular bill instead of 4.3x.

**If you are choosing one setup:** DeepSeek V4.1 Flash 1017 with the Terminus prompt and the regrowth
guard. Switch it to Ultra-fast when the agent runs long sessions and waiting matters more than the bill.

![Per step in a chain](figures/chains_by_step.png)

What these numbers can and cannot support:

- One attempt per task, so the tasks-solved column only detects big gaps. Speed and cost are measured on
  every compaction and are much tighter.
- Total minutes per task varies a lot with the task, so the notebook also reports seconds per agent turn.
  Agent thinking and tool time drift between runs hours apart even with the same agent model, so only the
  compaction part of the time is a clean Ultra-fast effect.
- One Ultra-fast + Terminus chain step crashed with an agent error and counts as a failure.

## Run it

1. `FIREWORKS_API_KEY` and `E2B_API_KEY` in the repo-root `.env`.
2. `pip install -r requirements.txt` in this folder, and install Harbor: `uv tool install 'harbor[e2b]==0.21.0'`.
3. Open `compaction_swe.ipynb` and run it top to bottom. **Pick and screen the tasks** is the first cell that
   spends money (a few cents of sandbox time). The two run cells are the expensive ones:
   - **Single tasks:** about $69 at the prices above (450 runs, 10 sandboxes at a time).
   - **Chained sessions:** about $28 over roughly 12 hours, one step at a time.

   Both resume: finished trials are kept and only missing ones run.

Raw Harbor runs (`jobs/`, `jobs_chains/`, about 600 MB), downloaded tasks (`tasks/`) and collected results
(`runs/`) are gitignored. The saved notebook outputs hold every number and figure above.

## Files

| File | What it does |
|---|---|
| `compaction_swe.ipynb` | Main notebook: screens tasks, runs every arm and chain, statistics, all charts |
| `swe_compaction.py` | Task selection, Harbor commands, resumable runs, chains, result collection, statistical tests, prices |
| `agent/agent.py` | The LangChain coding agent (`bash` + `str_replace` tools) with logged, instrumented compaction |
| `agent/prompts.py` | The LangChain and Terminus-2 summary prompts |
| `agent/langgraph.json` | Harbor's entry point for the agent and its in-sandbox dependencies |
| `figures/` | The two README charts |
