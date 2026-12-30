"""Build the RL training pool from FineLeanCorpus, disjoint from miniF2F valid and test.

Source: m-a-p/FineLeanCorpus @ e32e721f08698ffc2821af8b8248000b0464318e, train parquet
(sha256 5081305b...). 509,358 autoformalized statements, each with an informal statement,
a difficulty score 0-10, a source and Lean code ending in `:= by sorry`.

Steps (counts are written to data/train_pool_report.json):
1. Keep rows with exactly one `theorem`, difficulty 1-6 (miniF2F ranges from easy MATH
   problems to IMO; 7+ is mostly out of reach for the base model, and 0 is trivial).
2. Decontaminate against all 488 miniF2F-v2s problems (valid and test), dropping a row if
   - its informal statement shares any word 8-gram with a miniF2F informal statement, or
   - its formal statement shares any token 12-gram with a miniF2F formal statement, or
   - its informal statement contains the same multiset of numbers (at least 3 numbers) as a
     miniF2F informal statement.
3. Stratified sample: N_PER_DIFFICULTY rows per difficulty level, seed 0.
4. Compile each statement with `sorry` on the experiment's E2B Lean environment (Lean
   v4.24.0, Mathlib f897ebcf) and keep only those that compile.

Output: data/train_pool.jsonl with the same fields run_eval.py uses
(name, split="train", informal statement, formal_statement, header, plus id, difficulty, source).
"""

from __future__ import annotations

import collections
import concurrent.futures as cf
import json
import random
import re
import sys
from pathlib import Path

import dotenv
import pandas as pd

HERE = Path(__file__).resolve().parent
dotenv.load_dotenv(HERE.parent.parent / ".env")
import lean_env  # noqa: E402

RAW = HERE / "data" / "raw" / "FineLeanCorpus_train.parquet"
OUT = HERE / "data" / "train_pool.jsonl"
REPORT = HERE / "data" / "train_pool_report.json"
N_PER_DIFFICULTY = 600
DIFFICULTIES = [1, 2, 3, 4, 5, 6]
SEED = 0


def words(s: str) -> list[str]:
    s = re.sub(r"\\[a-zA-Z]+", " ", s.lower())  # drop LaTeX commands
    return re.findall(r"[a-z]+|\d+", s)


def lean_tokens(s: str) -> list[str]:
    s = re.sub(r"theorem\s+\S+", "theorem", s)  # names differ across datasets
    return re.findall(r"[A-Za-z_][A-Za-z_0-9.']*|\d+|[^\sA-Za-z_0-9]", s)


def ngrams(toks, n):
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def numbers(s: str):
    return tuple(sorted(re.findall(r"\d+(?:\.\d+)?", s)))


def split_lean(code: str):
    """-> (header, formal_statement ending in ':= by', theorem name) or None."""
    m = re.search(r"^theorem\s+([^\s(:{\[]+)", code, re.M)
    if not m:
        return None
    header, stmt = code[: m.start()], code[m.start():].rstrip()
    stmt = re.sub(r"\s*sorry\s*$", "", stmt).rstrip()
    if not stmt.endswith(":= by"):
        return None
    return header.rstrip() + "\n\n", stmt, m.group(1)


def main():
    rep = {}
    df = pd.read_parquet(RAW, columns=["id", "statement", "lean_code", "difficulty", "source"])
    df["difficulty"] = pd.to_numeric(df["difficulty"], errors="coerce")
    rep["corpus_rows"] = len(df)
    df = df[df.lean_code.str.count(r"\btheorem\b|\blemma\b") == 1]
    df = df[df.difficulty.isin(DIFFICULTIES)]
    rep["single_theorem_difficulty_1_6"] = len(df)

    mini = [json.loads(l) for l in open(HERE / "data" / "miniF2F_v2s.jsonl")]
    inf8, frm12, nums = set(), set(), set()
    for r in mini:
        inf8 |= ngrams(words(r["informal statement"]), 8)
        frm12 |= ngrams(lean_tokens(r["formal_statement"]), 12)
        ns = numbers(r["informal statement"])
        if len(ns) >= 3:
            nums.add(ns)

    reasons = collections.Counter()

    def contaminated(row) -> bool:
        if ngrams(words(row.statement), 8) & inf8:
            reasons["informal_8gram"] += 1
            return True
        if ngrams(lean_tokens(row.lean_code), 12) & frm12:
            reasons["formal_12gram"] += 1
            return True
        ns = numbers(row.statement)
        if len(ns) >= 3 and ns in nums:
            reasons["same_numbers"] += 1
            return True
        return False

    # Walk a seeded shuffle per difficulty and keep clean rows until there are enough (only the
    # rows the sample needs are scanned; drop counts below are over the scanned rows).
    picked = []
    for d in DIFFICULTIES:
        sub = df[df.difficulty == d].sample(frac=1.0, random_state=SEED)
        got = 0
        for row in sub.itertuples():
            if got >= N_PER_DIFFICULTY * 1.3:  # oversample; some fail to compile
                break
            if contaminated(row):
                continue
            sp = split_lean(row.lean_code)
            if sp is None:
                reasons["unparsable"] += 1
                continue
            header, stmt, name = sp
            picked.append({"name": name, "split": "train", "id": str(row.id), "difficulty": int(d),
                           "source": row.source, "informal statement": row.statement,
                           "formal_statement": stmt, "header": header})
            got += 1
    rep["decontam_drops_while_sampling"] = dict(reasons)
    rep["candidates"] = len(picked)
    print(json.dumps(rep), flush=True)

    # exact-duplicate guard against miniF2F statements by normalized formal text
    mini_norm = {lean_env.statement_core(lean_env.normalize_row(r)["formal_statement"]).split(":", 1)[-1] for r in mini}
    picked = [p for p in picked if lean_env.statement_core(p["formal_statement"]).split(":", 1)[-1] not in mini_norm]

    pool = lean_env.LeanPool(n_boxes=8, per_box=3, timeout_s=3 * 3600)
    try:
        def compiles(p):
            code, out, _ = pool.run_lean(p["header"] + p["formal_statement"] + "\n  sorry\n")
            return code == 0 and ": error" not in out and "declaration uses 'sorry'" in out

        with cf.ThreadPoolExecutor(pool.capacity) as ex:
            ok = list(ex.map(compiles, picked))
    finally:
        pool.close()
    kept = [p for p, o in zip(picked, ok) if o]
    rep["compile_ok"] = len(kept)
    rep["compile_fail"] = len(picked) - len(kept)

    final = []
    for d in DIFFICULTIES:
        final += [p for p in kept if p["difficulty"] == d][:N_PER_DIFFICULTY]
    random.Random(SEED).shuffle(final)
    with open(OUT, "w") as f:
        for p in final:
            f.write(json.dumps(p) + "\n")
    rep["train_pool"] = len(final)
    rep["by_difficulty"] = dict(collections.Counter(p["difficulty"] for p in final))
    rep["by_source"] = dict(collections.Counter(p["source"] for p in final))
    REPORT.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    sys.exit(main())
