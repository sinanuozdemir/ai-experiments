"""Stage-by-stage comparison of the two training paths on the gold eval.

Path A: base -> distill (SFT) -> RL.     Path B: base -> RL only.
Every number comes from the 240-episode gold eval files in gold_eval_results/.
Uncertainty uses a paired bootstrap over the 30 tasks: both policies are
re-scored on the same resampled task set, so task difficulty cancels out.
"""

from __future__ import annotations

import random

import gold_eval

STAGES = {
    "base": "glimmer_base",
    "sft": "glimmer_distilled_matched",
    "sft_rl": "glimmer_distill_rl",
    "rl_only": "glimmer_rl_only",
}
BIG = {  # bigger-budget pair: all 30 tasks, LR 5e-5; shown once their gold results exist
    "sft_ded": "glimmer_distilled_ded",  # only exists if the dedicated big run had to re-distill
    "sft_rl_big": "glimmer_distill_rl_big",
    "rl_only_big": "glimmer_rl_only_big",
}
LABELS = {
    "base": "Base Glimmer",
    "sft": "Distilled (SFT)",
    "sft_rl": "Distill -> RL (20 steps)",
    "rl_only": "RL only (17 steps)",
    "sft_ded": "Distilled (re-run on dedicated)",
    "sft_rl_big": "Distill -> RL, big budget",
    "rl_only_big": "RL only, big budget",
}
STEP_DELTAS = [
    ("Distill stage", "base", "sft"),
    ("RL stage, after distill", "sft", "sft_rl"),
    ("RL stage, from base", "base", "rl_only"),
    ("Whole path: distill -> RL", "base", "sft_rl"),
    ("Big RL stage, after distill", "sft", "sft_rl_big"),
    ("Big RL stage, from base", "base", "rl_only_big"),
]
TRAIN_TASKS = [
    "grid-coordinate", "enter-date", "click-checkboxes-large", "focus-text-2", "count-shape",
    "identify-shape", "click-shades", "click-collapsible-2", "use-spinner", "click-tab-2-hard",
]
N = len(gold_eval.GOLD_SEEDS)


def load() -> dict[str, dict[str, int]]:
    """{stage: {task: solves out of 8}} for every stage whose result file exists."""
    results = gold_eval.load_results()
    return {s: gold_eval.solves_per_task(results[p]) for s, p in {**STAGES, **BIG}.items() if p in results}


def metrics(solves: dict[str, int], tasks: list[str] | None = None) -> dict[str, float]:
    tasks = tasks or list(solves)
    c = [solves[t] for t in tasks]
    return {
        "pass@1": sum(c) / (N * len(c)),
        "pass@8": sum(gold_eval.pass_at_k(N, x, N) for x in c) / len(c),
        "pass^8": sum(gold_eval.pass_all_k(N, x, N) for x in c) / len(c),
        "tasks never solved": sum(x == 0 for x in c),
        "tasks always solved": sum(x == N for x in c),
    }


def bootstrap_delta(a: dict[str, int], b: dict[str, int], metric: str = "pass@1",
                    iters: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Change in `metric` from a to b, with a 95% interval from resampling tasks."""
    tasks = sorted(a)
    rng = random.Random(seed)
    point = metrics(b)[metric] - metrics(a)[metric]
    draws = []
    for _ in range(iters):
        sample = [rng.choice(tasks) for _ in tasks]
        sa = {f"{t}#{i}": a[t] for i, t in enumerate(sample)}
        sb = {f"{t}#{i}": b[t] for i, t in enumerate(sample)}
        draws.append(metrics(sb)[metric] - metrics(sa)[metric])
    draws.sort()
    return point, draws[int(0.025 * iters)], draws[int(0.975 * iters)]


def verdict(lo: float, hi: float) -> str:
    if lo > 0:
        return "real gain"
    if hi < 0:
        return "real drop"
    return "can't tell from noise"


def stage_table(solves: dict[str, dict[str, int]]) -> list[dict]:
    rows = []
    for name, a, b in STEP_DELTAS:
        if b == "sft_rl_big" and "sft_ded" in solves:
            a = "sft_ded"  # big RL started from a re-distilled model, not the serverless one
        if a not in solves or b not in solves:
            continue
        row = {"stage": name}
        for m in ("pass@1", "pass@8", "pass^8"):
            pt, lo, hi = bootstrap_delta(solves[a], solves[b], m)
            row[m] = (pt, lo, hi)
        row["verdict (pass@1)"] = verdict(*row["pass@1"][1:])
        rows.append(row)
    return rows


def per_task_changes(a: dict[str, int], b: dict[str, int]) -> dict[str, list[tuple[str, int]]]:
    """Tasks that moved by 2+ solves out of 8 (1 solve is within coin-flip noise)."""
    moved = {"up": [], "down": []}
    for t in sorted(a):
        d = b[t] - a[t]
        if d >= 2:
            moved["up"].append((t, d))
        elif d <= -2:
            moved["down"].append((t, d))
    return moved
