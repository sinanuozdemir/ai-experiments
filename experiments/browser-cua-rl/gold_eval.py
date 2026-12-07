"""Gold-truth eval for the MiniWoB study: 30 tasks x held-out seeds 8-15.

Every policy (base Glimmer, K3, distilled, RL only, distill then RL) is scored
through `run_gold_eval`, so the task list, seeds, step cap, bookkeeping, and
metrics are identical across all five numbers. Each notebook supplies only an
`episode_fn(task, seeds)` that plays the given seeds of one task with its own
policy and returns one result per seed.

Seeds 0-7 are excluded on purpose: distillation trained on seeds 0-5 and both
RL arms roll out on seeds 0-7.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Sequence

from tqdm.auto import tqdm

GOLD_TASKS = [
    "book-flight", "choose-date", "choose-date-easy", "choose-list", "click-checkboxes-large",
    "click-checkboxes-soft", "click-checkboxes-transfer", "click-collapsible", "click-collapsible-2",
    "click-color", "click-menu", "click-pie", "click-shades", "click-shape", "click-tab-2",
    "click-tab-2-hard", "count-shape", "email-inbox", "email-inbox-forward-nl", "enter-date",
    "enter-text-dynamic", "enter-time", "find-midpoint", "focus-text-2", "grid-coordinate",
    "identify-shape", "login-user", "social-media", "use-autocomplete", "use-spinner",
]
GOLD_SEEDS = list(range(8, 16))
GOLD_STEP_CAP = 20
GOLD_TEMPERATURE = 1.0
RESULTS_DIR = Path(__file__).parent / "gold_eval_results"   # the published results (read-only)
MY_RESULTS_DIR = Path(__file__).parent / "my_results"       # where the notebooks write your runs

EpisodeFn = Callable[[str, Sequence[int]], list[dict]]


def run_gold_eval(
    policy: str,
    episode_fn: EpisodeFn,
    *,
    checkpoint: str,
    results_dir: Path = RESULTS_DIR,
) -> dict:
    """Play every gold task, resuming from tasks already saved, and write `<policy>.json`.

    `episode_fn(task, seeds)` must return one dict per seed, in seed order, with
    `solved` (bool) and `steps` (int), and may report `sampler_failures` (failed
    model calls during the task). Any failure stops the eval before the task is
    saved. Rows are appended per task, so a crash or a kernel restart loses at
    most the task in progress.

    `checkpoint` names the exact weights being scored (a sampler snapshot path or
    a model id). Saved rows from any other checkpoint are never reused: resuming
    across checkpoints would silently mix two models into one number.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    progress_path = results_dir / f"{policy}.progress.jsonl"
    done = {}
    if progress_path.exists():
        for line in progress_path.read_text().splitlines():
            row = json.loads(line)
            if row.get("checkpoint") != checkpoint:
                raise ValueError(
                    f"{progress_path.name} holds results from checkpoint {row.get('checkpoint')!r}, "
                    f"not {checkpoint!r}. Score these weights under a new policy name, or delete "
                    f"that file if the old results are no longer wanted."
                )
            done[row["task"]] = row

    bar = tqdm(GOLD_TASKS, desc=f"gold eval: {policy}", unit="task")
    solved_so_far = sum(sum(r["solved"]) for r in done.values())
    episodes_so_far = sum(len(r["solved"]) for r in done.values())
    for task in bar:
        if task not in done:
            results = episode_fn(task, GOLD_SEEDS)
            if len(results) != len(GOLD_SEEDS):
                raise ValueError(f"{task}: expected {len(GOLD_SEEDS)} results, got {len(results)}")
            failures = max(int(r.get("sampler_failures", 0)) for r in results)
            if failures:
                raise RuntimeError(
                    f"{task}: {failures} sampler call(s) failed, so some episodes ended without the "
                    f"model acting. Not saved: a failed call is not an unsolved task. Fix the sampler "
                    f"or session and re-run; this task is replayed on resume."
                )
            row = {
                "task": task,
                "checkpoint": checkpoint,
                "seeds": GOLD_SEEDS,
                "solved": [bool(r["solved"]) for r in results],
                "steps": [int(r["steps"]) for r in results],
            }
            with progress_path.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            done[task] = row
            solved_so_far += sum(row["solved"])
            episodes_so_far += len(row["solved"])
        bar.set_postfix(pass1=f"{solved_so_far / max(episodes_so_far, 1):.1%}",
                        task=task, solved=f"{sum(done[task]['solved'])}/{len(GOLD_SEEDS)}")

    result = {
        "policy": policy,
        "checkpoint": checkpoint,
        "tasks": GOLD_TASKS,
        "seeds": GOLD_SEEDS,
        "step_cap": GOLD_STEP_CAP,
        "temperature": GOLD_TEMPERATURE,
        "per_task": {task: done[task] for task in GOLD_TASKS},
    }
    result["summary"] = summarize(result)
    (results_dir / f"{policy}.json").write_text(json.dumps(result, indent=2) + "\n")
    print_summary(result)
    return result


def pass_at_k(n: int, c: int, k: int) -> float:
    """Probability that at least one of k draws (without replacement) from n succeeds."""
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_all_k(n: int, c: int, k: int) -> float:
    """Probability that all k draws (without replacement) from n succeed."""
    return 0.0 if c < k else math.comb(c, k) / math.comb(n, k)


def solves_per_task(result: dict) -> dict[str, int]:
    return {task: sum(row["solved"]) for task, row in result["per_task"].items()}


def summarize(result: dict) -> dict:
    """Task-macro pass curves plus the numbers the comparison table reports."""
    n = len(result["seeds"])
    counts = solves_per_task(result)
    tasks = list(counts)
    curves = {
        k: {
            "pass_at_k": sum(pass_at_k(n, counts[t], k) for t in tasks) / len(tasks),
            "pass_all_k": sum(pass_all_k(n, counts[t], k) for t in tasks) / len(tasks),
        }
        for k in range(1, n + 1)
    }
    solved_steps = [
        steps
        for row in result["per_task"].values()
        for solved, steps in zip(row["solved"], row["steps"])
        if solved
    ]
    return {
        "episodes": n * len(tasks),
        "solved": sum(counts.values()),
        "pass_at_1": curves[1]["pass_at_k"],
        f"pass_at_{n}": curves[n]["pass_at_k"],
        f"pass_all_{n}": curves[n]["pass_all_k"],
        "tasks_at_zero": sum(c == 0 for c in counts.values()),
        "tasks_at_full": sum(c == n for c in counts.values()),
        "steps_per_solve": sum(solved_steps) / len(solved_steps) if solved_steps else None,
        "curves": curves,
    }


def print_summary(result: dict) -> None:
    s = result["summary"]
    n = len(result["seeds"])
    steps = "n/a" if s["steps_per_solve"] is None else f"{s['steps_per_solve']:.1f}"
    print(
        f"{result['policy']}: pass@1 {s['pass_at_1']:.1%} ({s['solved']}/{s['episodes']}) | "
        f"pass@{n} {s[f'pass_at_{n}']:.1%} | pass^{n} {s[f'pass_all_{n}']:.1%} | "
        f"tasks at 0/{n}: {s['tasks_at_zero']} | at {n}/{n}: {s['tasks_at_full']} | steps per solve {steps}"
    )


def load_results(results_dir: Path = RESULTS_DIR) -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text()) for p in sorted(results_dir.glob("*.json"))}
