"""Reasoning-effort headroom for a single model (Muse Glimmer 30B).

Measures how much of the model's hidden thinking is load-bearing: sample each
prompt at default effort and at ``reasoning_effort="low"``, then report the
token reduction against the accuracy cost.

Two facts about Muse Glimmer drive the design, both verified against the live
API on 2026-09-03 rather than assumed:

* It **is** served on serverless inference, so no deployment is needed.
* ``usage.completion_tokens_details.reasoning_tokens`` is **None** for this
  model, but ``reasoning_content`` is returned. Reasoning tokens are therefore
  counted by tokenizing that text. Measured against the reported
  ``completion_tokens`` the estimate lands within ~2%, which is fine for a
  ratio between two arms but should not be quoted as an exact count.

Budgets are set by the default arm and the low arm is scored against them, so
the bar never moves with the arm being measured.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

# Reasoning models emit thinking before any visible text, so a small cap returns
# EMPTY content rather than truncated content -- which then scores as a silent
# zero. Floor on the *cap*, not a target length.
COMPLETION_BUDGET_FLOOR = 10_000

BUDGET_SLACK = 1.25
BUDGET_GRANULARITY = 8
TRIVIAL_REASONING_BUDGET = 8

CALIBRATION = "calibration"
HELDOUT = "heldout"


# --------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskRow:
    task_id: str
    family: str
    split: str
    difficulty: str
    grader: str
    question: str
    gold: Any = None
    extra: dict[str, Any] = field(default_factory=dict)

    def messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": SYSTEM_PROMPTS[self.grader]},
            {"role": "user", "content": self.question},
        ]


SYSTEM_PROMPTS = {
    "gsm8k": "Solve the math problem. End with a line of exactly the form '#### <integer answer>'.",
    "math_boxed": "Solve the problem. Put the final answer on the last line as '\\boxed{...}'.",
    "dumb500_math": "Answer the question. End with a line of exactly the form '#### <answer>'.",
    "humaneval": (
        "You are an expert Python programmer. Complete the requested function. "
        "Return ONLY a single ```python code block containing the COMPLETE function "
        "(including the signature and any needed imports). No prose, no tests."
    ),
    "chat_rubric": "You are a helpful assistant.",
}

# Split is per FAMILY, never per row: rows in a family share generators and
# templates, so a random row split would leak.
FAMILY_SPEC = {
    "dumb500_math": (CALIBRATION, "trivial", "dumb500_math"),
    "dumb500_chat": (CALIBRATION, "trivial", "chat_rubric"),
    "gsm8k": (CALIBRATION, "easy", "gsm8k"),
    "humaneval": (HELDOUT, "medium", "humaneval"),
    "aime2024": (HELDOUT, "hard", "math_boxed"),
}

TRIVIAL_FAMILIES = frozenset({"dumb500_math", "dumb500_chat"})


def _row(family: str, idx: int, question: str, gold: Any, **extra: Any) -> TaskRow:
    split, difficulty, grader = FAMILY_SPEC[family]
    return TaskRow(f"{family}-{idx}", family, split, difficulty, grader,
                   question, gold, extra)


def load_family(family: str, limit: int | None = None) -> list[TaskRow]:
    from datasets import load_dataset  # lazy: heavy optional dependency

    def cut(seq):
        return seq if limit is None else list(seq)[:limit]

    if family == "dumb500_math":
        ds = load_dataset("xiaonlp/DUMB500", split="math")
        return [_row(family, i, r["question"], str(r["answer"]).strip())
                for i, r in enumerate(cut(ds))]
    if family == "dumb500_chat":
        ds = load_dataset("xiaonlp/DUMB500", split="chat")
        return [_row(family, i, r["question"], None, rubrics=list(r["rubrics"]))
                for i, r in enumerate(cut(ds))]
    if family == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        return [_row(family, i, r["question"], gsm8k_gold(r["answer"]))
                for i, r in enumerate(cut(ds))]
    if family == "humaneval":
        ds = load_dataset("openai/openai_humaneval", split="test")
        return [_row(family, i, r["prompt"], None,
                     test=r["test"], entry_point=r["entry_point"])
                for i, r in enumerate(cut(ds))]
    if family == "aime2024":
        ds = load_dataset("Maxwell-Jia/AIME_2024", split="train")
        return [_row(family, i, r["Problem"], str(r["Answer"]).strip())
                for i, r in enumerate(cut(ds))]
    raise ValueError(f"unknown family {family!r}")


def build_manifest(limits: dict[str, int | None]) -> list[TaskRow]:
    rows: list[TaskRow] = []
    for family, limit in limits.items():
        rows.extend(load_family(family, limit))
    by_family: dict[str, set[str]] = {}
    for r in rows:
        by_family.setdefault(r.family, set()).add(r.split)
    for family, splits in by_family.items():
        if len(splits) != 1 or FAMILY_SPEC[family][0] not in splits:
            raise AssertionError(f"family {family} split leak: {sorted(splits)}")
    if len({r.task_id for r in rows}) != len(rows):
        raise AssertionError("duplicate task_id")
    return rows


# --------------------------------------------------------------------------
# Graders
# --------------------------------------------------------------------------


def gsm8k_gold(answer_field: str) -> int:
    return int(answer_field.split("####")[-1].strip().replace(",", ""))


def _last_int(text: str) -> int | None:
    hits = re.findall(r"####\s*(-?[\d,]+)", text or "")
    nums = hits or re.findall(r"-?[\d,]+", text or "")
    if not nums:
        return None
    try:
        return int(nums[-1].replace(",", ""))
    except ValueError:
        return None


def grade_gsm8k(completion: str, gold: int) -> bool:
    return _last_int(completion) == gold


def grade_dumb500_math(completion: str, gold: str) -> bool:
    got = _last_int(completion)
    try:
        if got is not None and got == int(str(gold).strip()):
            return True
    except ValueError:
        pass
    hits = re.findall(r"####\s*(.+)", completion or "")
    if hits:
        candidate = hits[-1]
    else:
        lines = (completion or "").strip().splitlines()
        candidate = lines[-1] if lines else ""
    return candidate.strip().lower().rstrip(".") == str(gold).strip().lower()


def _norm_math(s: Any) -> str:
    s = re.sub(r"\\left|\\right|\\!|\\,|\\;|\\ |\$|\s", "", str(s))
    return s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").strip("{}").rstrip(".").lower()


def _boxed(text: str) -> str:
    t = text or ""
    i = t.rfind("\\boxed")
    if i < 0:
        m = re.findall(r"(?:final answer|answer)\s*[:=]?\s*(.+)", t, re.I)
        return m[-1].strip() if m else (t.strip().splitlines()[-1] if t.strip() else "")
    j = t.find("{", i)
    if j < 0:
        return ""
    depth = 0
    for k in range(j, len(t)):
        if t[k] == "{":
            depth += 1
        elif t[k] == "}":
            depth -= 1
            if depth == 0:
                return t[j + 1:k]
    return ""


def grade_math_boxed(completion: str, gold: str) -> bool:
    p, g = _norm_math(_boxed(completion)), _norm_math(gold)
    if p == g:
        return True
    try:
        return abs(float(p) - float(g)) < 1e-6
    except (TypeError, ValueError):
        return False


_CODE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.S)


def extract_code(text: str) -> str:
    m = _CODE_RE.findall(text or "")
    return (m[-1] if m else (text or "")).strip()


def grade_humaneval(completion: str, test: str, entry_point: str,
                    timeout_s: int = 15) -> bool:
    program = f"{extract_code(completion)}\n\n{test}\n\ncheck({entry_point})\n"
    try:
        return subprocess.run([sys.executable, "-c", program], capture_output=True,
                              text=True, timeout=timeout_s).returncode == 0
    except Exception:  # noqa: BLE001 -- timeout / spawn failure means incorrect
        return False


def grade_deterministic(row: TaskRow, completion: str) -> bool:
    if row.grader == "gsm8k":
        return grade_gsm8k(completion, row.gold)
    if row.grader == "dumb500_math":
        return grade_dumb500_math(completion, row.gold)
    if row.grader == "math_boxed":
        return grade_math_boxed(completion, row.gold)
    if row.grader == "humaneval":
        return grade_humaneval(completion, row.extra["test"], row.extra["entry_point"])
    raise ValueError(f"{row.grader} is not deterministic; use the judge")


# --------------------------------------------------------------------------
# Rubric judge (DUMB500 chat only)
# --------------------------------------------------------------------------


JUDGE_SYSTEM = (
    "You grade whether a short assistant reply satisfies each listed criterion. "
    "Think step by step about the reply before answering.\n"
    "Do NOT reward length: a brief reply that fully satisfies a criterion scores 1, "
    "and a long reply that pads, hedges, or over-analyzes a trivial question scores 0 "
    "on the criterion it violates. A one-line friendly answer to a casual question is GOOD.\n"
    'Return JSON only, shaped like {"verdicts": [{"id": 0, "pass": true}, '
    '{"id": 1, "pass": false}]} -- one object per criterion id. That shape is '
    "illustrative; do not copy its values."
)


def judge_prompt(question: str, rubrics: Sequence[str], reply: str) -> list[dict[str, str]]:
    listed = "\n".join(f"{i}. {r}" for i, r in enumerate(rubrics))
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": (
            f"QUESTION:\n{question}\n\nCRITERIA:\n{listed}\n\n"
            f"ASSISTANT REPLY:\n{reply}\n\nReturn one verdict per criterion id.")},
    ]


class EmptyJudgeResponse(RuntimeError):
    """Judge returned nothing -- never score this as a failed rubric."""


def parse_judge(content: str, n_rubrics: int) -> list[bool]:
    if not (content or "").strip():
        raise EmptyJudgeResponse("judge returned empty content")
    m = re.search(r"\{.*\}", content, re.S)
    if not m:
        raise EmptyJudgeResponse(f"no JSON in judge output: {content[:200]!r}")
    data = json.loads(m.group(0))
    out = [False] * n_rubrics
    for item in data.get("verdicts", []):
        try:
            idx = int(item["id"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= idx < n_rubrics:
            out[idx] = bool(item.get("pass"))
    return out


def rubrics_satisfied(verdicts: Sequence[bool]) -> bool:
    return bool(verdicts) and all(verdicts)


# --------------------------------------------------------------------------
# Clean structured reasoning rewrites
# --------------------------------------------------------------------------


class StructuredRewriteError(ValueError):
    """The model's visible JSON did not satisfy the rewrite contract."""


@dataclass(frozen=True)
class StructuredRewrite:
    dead_ends: list[str]
    consolidations: list[str]
    reasoning: str
    answer: str


FORBIDDEN_REWRITE_MARKERS = (
    "original task",
    "your previous reasoning",
    "your previous answer",
    "previous reasoning",
    "previous answer",
    "compression_notes",
    "consolidation_notes",
    "rewritten_reasoning",
    "final_answer",
    '"dead_ends"',
    '"consolidations"',
    '"reasoning"',
    '"answer"',
)


def parse_structured_rewrite(content: str) -> StructuredRewrite:
    """Parse the visible nested JSON; hidden model reasoning is never used.

    Expected shape::

        {
          "compression_notes": {
            "dead_ends": ["..."],
            "consolidations": ["..."]
          },
          "rewrite": {"reasoning": "...", "answer": "..."}
        }

    Parsing from visible content is the contamination boundary. The rewrite
    model's native ``reasoning_content`` may echo every privileged prompt label;
    it must never become an SFT target.
    """
    if not (content or "").strip():
        raise StructuredRewriteError("empty structured-rewrite response")
    match = re.search(r"\{.*\}", content, re.S)
    if not match:
        raise StructuredRewriteError("no JSON object in structured-rewrite response")
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise StructuredRewriteError(f"invalid JSON: {exc}") from exc

    notes = data.get("compression_notes")
    rewrite = data.get("rewrite")
    if not isinstance(notes, dict) or not isinstance(rewrite, dict):
        raise StructuredRewriteError("expected compression_notes and rewrite objects")

    dead_ends = notes.get("dead_ends")
    consolidations = notes.get("consolidations")
    reasoning = rewrite.get("reasoning")
    answer = rewrite.get("answer")
    if not isinstance(dead_ends, list) or not all(isinstance(x, str) for x in dead_ends):
        raise StructuredRewriteError("compression_notes.dead_ends must be a string list")
    if not isinstance(consolidations, list) or not all(
        isinstance(x, str) for x in consolidations
    ):
        raise StructuredRewriteError(
            "compression_notes.consolidations must be a string list"
        )
    if not isinstance(reasoning, str) or not reasoning.strip():
        raise StructuredRewriteError("rewrite.reasoning must be a non-empty string")
    if not isinstance(answer, str) or not answer.strip():
        raise StructuredRewriteError("rewrite.answer must be a non-empty string")
    return StructuredRewrite(
        dead_ends=[x.strip() for x in dead_ends if x.strip()],
        consolidations=[x.strip() for x in consolidations if x.strip()],
        reasoning=reasoning.strip(),
        answer=answer.strip(),
    )


def forbidden_rewrite_markers(*texts: str) -> list[str]:
    """Return privileged/schema markers leaked into trainable rewrite fields."""
    joined = "\n".join(texts).casefold()
    return [marker for marker in FORBIDDEN_REWRITE_MARKERS if marker in joined]


PRESERVATION_JUDGE_SYSTEM = (
    "You verify a compressed internal reasoning trace against its source. "
    "Do not reward brevity by itself. The rewrite must preserve the same "
    "reasoning path, necessary steps, terse scratchpad tone/style/point of view, "
    "and may only remove dead ends, repetition, restatement, or redundant checks. "
    "A rewrite that changes method, invents a shortcut, becomes polished expository "
    "prose, or drops a load-bearing step fails. Return JSON only with four boolean "
    "fields: same_reasoning_path, same_tone_style_pov, necessary_steps_preserved, "
    "only_reduced."
)


def preservation_judge_prompt(
    source_reasoning: str,
    rewritten_reasoning: str,
    dead_ends: Sequence[str],
    consolidations: Sequence[str],
) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": PRESERVATION_JUDGE_SYSTEM},
        {
            "role": "user",
            "content": (
                "SOURCE TRACE:\n"
                f"{source_reasoning}\n\n"
                "PROPOSED COMPRESSED TRACE:\n"
                f"{rewritten_reasoning}\n\n"
                "REPORTED REMOVALS:\n"
                f"dead ends: {json.dumps(list(dead_ends))}\n"
                f"consolidations: {json.dumps(list(consolidations))}\n\n"
                "Judge the proposed trace against the source."
            ),
        },
    ]


def parse_preservation_judge(content: str) -> dict[str, bool]:
    if not (content or "").strip():
        raise EmptyJudgeResponse("preservation judge returned empty content")
    match = re.search(r"\{.*\}", content, re.S)
    if not match:
        raise EmptyJudgeResponse("no JSON in preservation-judge output")
    data = json.loads(match.group(0))
    keys = (
        "same_reasoning_path",
        "same_tone_style_pov",
        "necessary_steps_preserved",
        "only_reduced",
    )
    if any(key not in data or not isinstance(data[key], bool) for key in keys):
        raise ValueError(f"preservation judge must return boolean fields {keys}")
    return {key: data[key] for key in keys}


def preservation_pass(verdict: dict[str, bool]) -> bool:
    return bool(verdict) and all(verdict.values())


# --------------------------------------------------------------------------
# Reasoning-token accounting
# --------------------------------------------------------------------------


@dataclass
class Completion:
    text: str
    reasoning_text: str
    reasoning_tokens: int
    completion_tokens: int
    finish_reason: str | None = None
    reasoning_exact: bool = False

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"

    @property
    def complete_nonempty(self) -> bool:
        return bool(self.text.strip()) and not self.truncated


def extract_completion(response: Any, *, count_tokens: Callable[[str], int]) -> Completion:
    """Pull text and reasoning-token count out of a chat response.

    Prefers the vendor's exact ``reasoning_tokens``. Muse Glimmer does not
    populate it, so ``count_tokens`` on ``reasoning_content`` is the live path,
    not a rarely-hit fallback -- ``reasoning_exact`` records which was used.
    """
    choice = response.choices[0]
    msg = choice.message
    text = getattr(msg, "content", None) or ""
    reasoning_text = getattr(msg, "reasoning_content", None) or ""
    usage = getattr(response, "usage", None)
    details = getattr(usage, "completion_tokens_details", None)
    rtok = getattr(details, "reasoning_tokens", None)
    exact = rtok is not None
    if not exact:
        rtok = count_tokens(reasoning_text) if reasoning_text else 0
    return Completion(
        text=text, reasoning_text=reasoning_text, reasoning_tokens=int(rtok or 0),
        completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
        finish_reason=getattr(choice, "finish_reason", None), reasoning_exact=exact,
    )


# --------------------------------------------------------------------------
# Budgets (set by the baseline arm)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Budget:
    task_id: str
    budget: int | None
    source: str


def percentile(xs: Sequence[float], q: float) -> float:
    ys = sorted(xs)
    if not ys:
        raise ValueError("empty")
    if len(ys) == 1:
        return float(ys[0])
    pos = q * (len(ys) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return float(ys[lo] + (ys[hi] - ys[lo]) * (pos - lo))


def reference_budget(correct_lengths: Sequence[int], *, slack: float = BUDGET_SLACK,
                     granularity: int = BUDGET_GRANULARITY) -> int | None:
    """B_i from the SECOND-shortest correct trace.

    Not the shortest: a single anomalously short correct sample is usually a
    lucky guess, and letting it set the bar makes the target unreachable.
    """
    xs = sorted(int(x) for x in correct_lengths)
    if len(xs) < 2:
        return None
    return granularity * math.ceil(slack * xs[1] / granularity)


def freeze_budgets(baseline_records: Iterable[dict[str, Any]],
                   rows: Sequence[TaskRow]) -> dict[str, Budget]:
    """Budgets from the BASELINE arm only, so the bar cannot move with the arm
    being measured. Trivial prompts get a flat cap -- zero reasoning is the
    right answer there, so there is no shortest-correct chain worth measuring.
    """
    by_task: dict[str, list[int]] = {}
    for rec in baseline_records:
        if rec.get("correct"):
            by_task.setdefault(rec["task_id"], []).append(int(rec["reasoning_tokens"]))

    bins: dict[tuple[str, str], list[int]] = {}
    row_by_id = {r.task_id: r for r in rows}
    for tid, lens in by_task.items():
        r = row_by_id.get(tid)
        if r:
            bins.setdefault((r.family, r.difficulty), []).extend(lens)

    out: dict[str, Budget] = {}
    for row in rows:
        if row.family in TRIVIAL_FAMILIES:
            out[row.task_id] = Budget(row.task_id, TRIVIAL_REASONING_BUDGET, "trivial")
            continue
        b = reference_budget(by_task.get(row.task_id, []))
        if b is not None:
            out[row.task_id] = Budget(row.task_id, b, "second_shortest")
            continue
        pool = bins.get((row.family, row.difficulty), [])
        if pool:
            v = BUDGET_GRANULARITY * math.ceil(percentile(pool, 0.75) / BUDGET_GRANULARITY)
            out[row.task_id] = Budget(row.task_id, v, "family_p75")
        else:
            # Excluded, never given an infinite cap -- that would silently mark
            # a hopeless prompt as "short".
            out[row.task_id] = Budget(row.task_id, None, "excluded")
    return out


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def short_pass(record: dict[str, Any], budget: int | None) -> bool:
    if budget is None:
        return False
    return (bool(record.get("correct")) and bool(record.get("complete_nonempty"))
            and int(record["reasoning_tokens"]) <= budget)


def pass_at_k(n: int, c: int, k: int) -> float:
    if k > n:
        raise ValueError(f"k={k} exceeds n={n}")
    return 1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_pow_k(n: int, c: int, k: int) -> float:
    if k > n:
        raise ValueError(f"k={k} exceeds n={n}")
    return 0.0 if c < k else math.comb(c, k) / math.comb(n, k)


def aggregate(counts: Sequence[int], n: int, k: int, fn=pass_at_k) -> float:
    return sum(fn(n, c, k) for c in counts) / len(counts) if counts else 0.0


def counts_by_task(records: Iterable[dict[str, Any]], predicate) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in records:
        out[r["task_id"]] = out.get(r["task_id"], 0) + int(bool(predicate(r)))
    return out


def paired_diff_ci(a: Sequence[int], b: Sequence[int], n: int, k: int, fn=pass_at_k,
                   iters: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Bootstrap b - a over the SAME resampled prompts so difficulty cancels."""
    if len(a) != len(b):
        raise ValueError("paired bootstrap needs equal-length vectors")
    if not a:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    q = len(a)
    diffs = []
    for _ in range(iters):
        idx = [rng.randrange(q) for _ in range(q)]
        diffs.append(sum(fn(n, b[i], k) - fn(n, a[i], k) for i in idx) / q)
    diffs.sort()
    return (sum(diffs) / iters, diffs[int(alpha / 2 * iters)],
            diffs[int((1 - alpha / 2) * iters) - 1])


def paired_reduction_ci(baseline: Sequence[dict[str, Any]], treatment: Sequence[dict[str, Any]],
                        *, field: str = "reasoning_tokens", correct_only: bool = False,
                        iters: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict[str, Any]:
    """Bootstrap CI on the fractional reduction in ``field``, paired by prompt.

    The headline number. Pairing matters because prompt difficulty dominates
    token spend; unpaired, this mostly measures which prompts got resampled.
    """
    def per_task(recs):
        acc: dict[str, list[float]] = {}
        for r in recs:
            if correct_only and not r.get("correct"):
                continue
            acc.setdefault(r["task_id"], []).append(float(r.get(field) or 0))
        return {t: sum(v) / len(v) for t, v in acc.items() if v}

    a_by, b_by = per_task(baseline), per_task(treatment)
    tasks = sorted(set(a_by) & set(b_by))
    if not tasks:
        return {"n_tasks": 0, "baseline_mean": 0.0, "treatment_mean": 0.0,
                "pct_reduction": 0.0, "lo": 0.0, "hi": 0.0}
    a = [a_by[t] for t in tasks]
    b = [b_by[t] for t in tasks]
    bm, tm = sum(a) / len(a), sum(b) / len(b)
    rng = random.Random(seed)
    pcts = []
    for _ in range(iters):
        idx = [rng.randrange(len(tasks)) for _ in range(len(tasks))]
        am = sum(a[i] for i in idx) / len(idx)
        bmm = sum(b[i] for i in idx) / len(idx)
        pcts.append((am - bmm) / am if am > 0 else 0.0)
    pcts.sort()
    return {"n_tasks": len(tasks), "baseline_mean": bm, "treatment_mean": tm,
            "pct_reduction": (bm - tm) / bm if bm > 0 else 0.0,
            "lo": pcts[int(alpha / 2 * iters)], "hi": pcts[int((1 - alpha / 2) * iters) - 1]}


def noninferiority_verdict(lo: float, hi: float, margin: float = -0.02) -> str:
    """Three-way, deliberately. A wide interval straddling the margin means the
    comparison is underpowered, NOT that brevity cost accuracy."""
    if lo >= margin:
        return "pass"
    if hi < margin:
        return "regressed"
    return "inconclusive"


def token_summary(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def stats(xs):
        if not xs:
            return {"n": 0, "p50": 0.0, "p90": 0.0, "mean": 0.0, "total": 0}
        return {"n": len(xs), "p50": percentile(xs, .5), "p90": percentile(xs, .9),
                "mean": sum(xs) / len(xs), "total": int(sum(xs))}
    correct = [r for r in records if r.get("correct")]
    return {
        "reasoning_all": stats([int(r.get("reasoning_tokens") or 0) for r in records]),
        "reasoning_correct": stats([int(r.get("reasoning_tokens") or 0) for r in correct]),
        "completion_all": stats([int(r.get("completion_tokens") or 0) for r in records]),
    }


def check_health(records: Sequence[dict[str, Any]], label: str, *, max_empty: float = 0.02,
                 min_samples: int = 50) -> dict[str, Any]:
    """Empty and truncated are different failures and get separate treatment.

    Empty (no text at all) scores exactly like a concise correct answer unless
    caught. Truncated means the model wrote plenty and ran off the end, which is
    expected on hard prompts. Rate thresholds only apply above ``min_samples``:
    at n=23 the smallest non-zero rate is 4.3%, so any smaller bar is
    unsatisfiable except at exactly zero.
    """
    live = [r for r in records if not r.get("error")]
    n_err = len(records) - len(live)
    if not live:
        raise RuntimeError(f"[{label}] every one of {len(records)} samples errored. "
                           f"First: {records[0].get('error') if records else 'n/a'}")
    trunc = [r for r in live if r.get("finish_reason") == "length"]
    empty = [r for r in live if not r.get("complete_nonempty")
             and r.get("finish_reason") != "length"]
    stats = {"n": len(records), "live": len(live), "errors": n_err,
             "empty": len(empty), "truncated": len(trunc),
             "empty_rate": len(empty) / len(live),
             "enforced": len(live) >= min_samples}
    print(f"[{label}] n={len(records)} live={len(live)} empty={len(empty)} "
          f"truncated={len(trunc)} errors={n_err}")
    if stats["enforced"] and stats["empty_rate"] > max_empty:
        raise RuntimeError(f"[{label}] {stats['empty_rate']:.1%} returned NO text -- "
                           f"raise the completion cap before trusting any score")
    if not stats["enforced"]:
        print(f"    (only {len(live)} live samples; thresholds reported, not enforced)")
    return stats


# --------------------------------------------------------------------------
# Checkpointed sampling
# --------------------------------------------------------------------------


def load_checkpoint(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # partial final line from an interrupted run
    return out


def run_sampling(rows: Sequence[TaskRow], sample_fn: Callable[[TaskRow, int], dict[str, Any]],
                 *, n_samples: int, checkpoint_path: str | Path, concurrency: int = 8,
                 max_retries: int = 3, progress: bool = True,
                 label: str = "sampling") -> list[dict[str, Any]]:
    """Sample every (row, index), writing each result to JSONL as it lands.

    Failed records are NOT treated as progress -- a transient outage or a
    misconfigured model would otherwise be frozen into the checkpoint and
    skipped forever.
    """
    from tqdm.auto import tqdm

    cached = load_checkpoint(checkpoint_path)
    done = [r for r in cached if not r.get("error")]
    retry_n = len(cached) - len(done)
    seen = {(r["task_id"], int(r["sample_idx"])) for r in done}
    todo = [(row, s) for row in rows for s in range(n_samples)
            if (row.task_id, s) not in seen]

    print(f"[{label}] {len(done)} cached, {len(todo)} to sample"
          + (f" (retrying {retry_n} failed)" if retry_n else ""))
    if not todo:
        return done

    lock = threading.Lock()
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = path.open("a")
    results, errors = list(done), 0

    def one(row: TaskRow, idx: int) -> dict[str, Any]:
        last: Exception | None = None
        for attempt in range(max_retries):
            try:
                rec = sample_fn(row, idx)
                rec.update(task_id=row.task_id, sample_idx=idx, family=row.family,
                           split=row.split, difficulty=row.difficulty)
                return rec
            except Exception as exc:  # noqa: BLE001
                last = exc
                name = type(exc).__name__
                # A timeout means the prompt is genuinely slow, not unlucky.
                # Retrying multiplies wall clock for a sample that will time out
                # again -- one hard prompt otherwise stalls the whole run.
                if "Timeout" in name:
                    print(f"  [{label}] {row.task_id}/{idx} timed out; not retried")
                    break
                if attempt < max_retries - 1:
                    time.sleep(min(10.0, 2.0 ** attempt))
        return {"task_id": row.task_id, "sample_idx": idx, "family": row.family,
                "split": row.split, "difficulty": row.difficulty,
                "error": f"{type(last).__name__}: {last}", "correct": False,
                "complete_nonempty": False, "reasoning_tokens": 0, "completion_tokens": 0}

    bar = tqdm(total=len(todo), desc=label, disable=not progress)
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as ex:
            for fut in as_completed([ex.submit(one, r, s) for r, s in todo]):
                rec = fut.result()
                with lock:
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())
                    results.append(rec)
                    errors += bool(rec.get("error"))
                    bar.update(1)
                    bar.set_postfix(err=errors)
    finally:
        bar.close()
        fh.close()
    if errors:
        print(f"[{label}] WARNING {errors}/{len(todo)} errored")
    return results


def write_json(path: str | Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, default=str))


def rows_to_json(rows: Sequence[TaskRow]) -> list[dict[str, Any]]:
    return [asdict(r) for r in rows]
