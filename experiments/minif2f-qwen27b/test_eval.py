"""Before/after on miniF2F-v2s test: sample a trained checkpoint exactly like the 128k base run, then compare.

Same prompt (run_eval.build_prompt_ids, effort low), same sampler path (training API, prompt tokens in),
same 128k cap (sent in requests of <= 16k tokens, appended autoregressively; equivalent to one long sample,
see probe_pool.sample_chunked), same Lean judge, same record format as runs/test_base_128k/samples.jsonl.
Resumable: finished (name, sample_idx) pairs are skipped.
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import json
import random
import threading
import time
from math import comb
from pathlib import Path

import run_eval  # loads .env
from run_eval import HERE, IM_END, PRICE_PREFILL, PRICE_SAMPLE, TOKENIZER_MODEL

import lean_env
from probe_pool import sample_chunked


def snapshot_path(run_dir: Path, step: int) -> str:
    """Sampler snapshot path '<account>/<run_id>/<name>' for a training step, from train.log."""
    for line in open(Path(run_dir) / "train.log"):
        if "[sampler model]" in line and f"-step-{step}-" in line:
            return line.strip().split("/checkpoints/", 1)[1]
    raise RuntimeError(f"no sampler snapshot for step {step} in {run_dir}/train.log")


def make_sampler(model_path: str | None):
    import os

    from fireworks.training.sdk import FiretitanServiceClient
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER_MODEL)
    svc = FiretitanServiceClient(api_key=os.environ["FIREWORKS_API_KEY"],
                                 base_url="https://api.fireworks.ai/training/v1/serverless")
    s = (svc.create_sampling_client(model_path=model_path, tokenizer=tok) if model_path
         else svc.create_sampling_client(base_model=run_eval.BASE_MODEL, tokenizer=tok))
    return s, tok


def load(path: Path) -> list[dict]:
    path = Path(path)
    return [json.loads(l) for l in open(path)] if path.exists() else []


def run_samples(sampler, tok, pool, rows, out_path: Path, *, k=4, cap=131_072, chunk=16_384,
                temperature=1.0, workers=128, progress=None, label="") -> dict:
    """Sample k per problem, judge each, append records to out_path. Returns run stats."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {(d["name"], d["sample_idx"]) for d in load(out_path) if d["check"]["passed"] is not None}
    jobs = [(r, i) for r in rows for i in range(k) if (r["name"], i) not in done]
    random.Random(1).shuffle(jobs)  # long and short problems mixed, so the progress rate is honest
    lock = threading.Lock()
    st = {"n": 0, "pass": 0, "trunc": 0, "usd": 0.0, "tokens": 0, "failed": 0, "t0": time.time()}
    bar = progress(total=len(jobs), desc=label or out_path.parent.name) if progress and jobs else None

    def one(job):
        row, idx = job
        ids = run_eval.build_prompt_ids(tok, row, "low")
        t0 = time.time()
        toks, ended, cost = sample_chunked(sampler, ids, cap, chunk, temperature)
        text = tok.decode(toks, skip_special_tokens=True)
        code = lean_env.extract_code(text)
        chk = pool.check(row, code)
        rec = {"name": row["name"], "split": row["split"], "sample_idx": idx, "effort": "low",
               "prompt_tokens": len(ids), "completion_tokens": len(toks), "truncated": not ended,
               "stop_reason": "stop" if ended else "length", "sample_s": round(time.time() - t0, 1),
               "cost_usd": cost, "text": text, "code": code, "check": chk}
        with lock:
            with open(out_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            st["n"] += 1; st["pass"] += bool(chk["passed"]); st["trunc"] += not ended
            st["usd"] += cost; st["tokens"] += len(toks)
            if bar:
                bar.set_postfix(pass_rate=f"{st['pass'] / st['n']:.3f}", usd=f"{st['usd']:.0f}",
                                avg_tok=f"{st['tokens'] / st['n']:.0f}", refresh=False)
                bar.update(1)

    with cf.ThreadPoolExecutor(workers) as ex:
        for f in cf.as_completed([ex.submit(one, j) for j in jobs]):
            if f.exception():
                st["failed"] += 1
                print("JOB FAILED:", repr(f.exception())[:300], flush=True)
    if bar:
        bar.close()
    st["minutes"] = round((time.time() - st.pop("t0")) / 60, 1)
    return st


# ---------------------------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------------------------
def by_problem(samples, k=4) -> dict[str, list[bool]]:
    by = collections.defaultdict(list)
    for s in sorted(samples, key=lambda s: s["sample_idx"]):
        if s["sample_idx"] < k:
            by[s["name"]].append(bool(s["check"]["passed"]))
    return dict(by)


def curves(by: dict[str, list[bool]]):
    n = min(len(v) for v in by.values())
    ks = list(range(1, n + 1))
    at = [sum(1 - comb(len(v) - sum(v), k) / comb(len(v), k) for v in by.values()) / len(by) for k in ks]
    pw = [sum(comb(sum(v), k) / comb(len(v), k) for v in by.values()) / len(by) for k in ks]
    return ks, at, pw


def paired_bootstrap(base: dict, new: dict, k: int, n_boot=10_000, seed=0) -> dict:
    """pass@k difference (new - base) over the same problems, resampling problems."""
    names = sorted(set(base) & set(new))

    def pak(v):
        return 1 - comb(len(v) - sum(v), k) / comb(len(v), k)

    d = [pak(new[n]) - pak(base[n]) for n in names]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n_boot))
    return {"k": k, "diff": sum(d) / len(d), "ci95": (boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]),
            "p_le_0": sum(b <= 0 for b in boots) / n_boot, "n_problems": len(names)}


def plot_before_after(base: dict, new: dict, labels=("base", "GRPO step 26"), title="", save=None):
    """One chart: color per model, solid pass@k (filled), dashed pass^k (hollow), end labels, legend outside."""
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ends = []
    for i, (by, lab) in enumerate([(base, labels[0]), (new, labels[1])]):
        col = cmap(0.15 + 0.6 * i)
        ks, at, pw = curves(by)
        ax.plot(ks, at, "-o", color=col, lw=2, ms=6, label=f"{lab}  pass@k")
        ax.plot(ks, pw, "--o", color=col, lw=2, ms=6, mfc="white", label=f"{lab}  pass^k")
        ends += [at[-1], pw[-1]]
    placed = []
    for y in sorted(ends):
        ly = max(y, placed[-1] + 0.03) if placed else y
        placed.append(ly)
        ax.annotate(f"{y:.3f}", (ks[-1], y), xytext=(ks[-1] + 0.08, ly), textcoords="data", va="center", fontsize=8)
    ax.set_xticks(ks)
    ax.set_xlabel("k (samples per problem)")
    ax.set_ylabel(f"rate (fraction of {len(base)} problems)")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title(title, fontsize=9.5)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.08, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=150)
    return fig


def outcomes(samples) -> collections.Counter:
    def reason(s):
        if s["check"]["passed"]:
            return "passed"
        if s.get("truncated") and s["stop_reason"] != "stop":
            return "cut at cap"
        return s["check"].get("reason", "?")
    return collections.Counter(reason(s) for s in samples)
