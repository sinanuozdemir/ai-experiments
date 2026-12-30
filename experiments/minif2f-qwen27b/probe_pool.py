"""Probe the training pool at the 128k cap: which difficulties give GRPO usable groups?

A GRPO group is usable only if some samples pass and some fail. At the 16k cap, difficulty
2-6 problems were cut off 70-100% of the time, so their pass rates were unknown. This samples
N problems per difficulty x K samples at the full cap (chunked requests, same prompt and
effort as eval/training), judges them in E2B, and reports per difficulty: pass rate, share of
problems with mixed outcomes, and length. Resumes from <out>/samples.jsonl.

  python probe_pool.py --per-diff 20 --k 4 --out runs/probe_pool_128k
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import os
import random
import statistics
import threading
import time

import run_eval  # loads .env
from run_eval import BASE_MODEL, HERE, IM_END, PRICE_PREFILL, PRICE_SAMPLE, TOKENIZER_MODEL

from fireworks.training.sdk import FiretitanServiceClient, types  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

import lean_env  # noqa: E402


def sample_chunked(sampler, ids, cap, chunk, temperature):
    """One autoregressive sample up to `cap` tokens, sent as requests of <= `chunk` tokens
    (the SDK's HTTP timeout is 600 s). Returns (tokens, ended, cost_usd)."""
    toks, ended, cost = [], False, 0.0
    while len(toks) < cap and not ended:
        params = types.SamplingParams(max_tokens=min(chunk, cap - len(toks)), temperature=temperature,
                                      stop=[IM_END])
        for attempt in range(5):
            try:
                res = sampler.sample(prompt=types.ModelInput.from_ints(ids + toks), num_samples=1,
                                     sampling_params=params)
                res = res.result() if hasattr(res, "result") else res
                break
            except Exception as e:
                if attempt == 4:
                    raise
                print(f"retry: {e!r}"[:300], flush=True)
                time.sleep(15 * (attempt + 1))
        seq = res.sequences[0]
        new = list(seq.tokens)
        ended = bool(new) and (new[-1] == IM_END or str(getattr(seq, "stop_reason", "")) == "stop")
        cost += ((len(ids) + len(toks)) * PRICE_PREFILL + len(new) * PRICE_SAMPLE) / 1e6
        toks += new
        if not new:
            break
    return toks, ended, cost


def report(path):
    S = [json.loads(l) for l in open(path)]
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for s in S:
        by[s["difficulty"]][s["id"]].append(s)
    print(f"{'diff':>4} {'probs':>5} {'pass':>6} {'mixed':>6} {'all0':>5} {'all1':>5} {'cut':>5} {'med_tok':>8}")
    out = {}
    for d in sorted(by):
        probs = by[d].values()
        ss = [s for v in probs for s in v]
        p = [[bool(s["check"]["passed"]) for s in v] for v in probs]
        row = {"problems": len(p), "pass_rate": sum(map(sum, p)) / len(ss),
               "mixed": sum(any(v) and not all(v) for v in p) / len(p),
               "all_fail": sum(not any(v) for v in p) / len(p), "all_pass": sum(all(v) for v in p) / len(p),
               "cut": sum(s["truncated"] for s in ss) / len(ss),
               "median_tokens": statistics.median(s["completion_tokens"] for s in ss)}
        out[d] = row
        print(f"{d:>4} {row['problems']:>5} {row['pass_rate']:>6.2f} {row['mixed']:>6.2f} {row['all_fail']:>5.2f} "
              f"{row['all_pass']:>5.2f} {row['cut']:>5.2f} {row['median_tokens']:>8.0f}")
    print(f"total ${sum(s['cost_usd'] for s in S):.2f}, {len(S)} samples")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="data/train_pool.jsonl")
    ap.add_argument("--per-diff", type=int, default=20)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--cap", type=int, default=131072)
    ap.add_argument("--chunk", type=int, default=16384)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=160)
    ap.add_argument("--concurrency", type=int, default=128, help="sampler requests in flight")
    ap.add_argument("--boxes", type=int, default=8)
    ap.add_argument("--per-box", type=int, default=3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()

    out = HERE / a.out
    sp = out / "samples.jsonl"
    if a.report_only:
        (out / "probe_report.json").write_text(json.dumps(report(sp), indent=1))
        return
    out.mkdir(parents=True, exist_ok=True)

    pool = [json.loads(l) for l in open(HERE / a.pool)]
    rng = random.Random(a.seed)
    picked = []
    for d in sorted({r["difficulty"] for r in pool}):
        rows = [r for r in pool if r["difficulty"] == d]
        picked += rng.sample(rows, min(a.per_diff, len(rows)))
    (out / "config.json").write_text(json.dumps(vars(a) | {
        "base_model": BASE_MODEL, "tokenizer": TOKENIZER_MODEL, "prompt": run_eval.PROMPT,
        "mathlib": lean_env.MATHLIB_REV, "lean": lean_env.LEAN_TOOLCHAIN,
        "problems": [r["id"] for r in picked]}, indent=1))

    done = set()
    if sp.exists():
        done = {(d["id"], d["sample_idx"]) for d in map(json.loads, open(sp)) if d["check"]["passed"] is not None}
    # Key by pool id: theorem names repeat across problems (542 are named `prove`).
    jobs = [(r, i) for r in picked for i in range(a.k) if (r["id"], i) not in done]
    random.Random(a.seed).shuffle(jobs)  # all difficulties progress together
    print(f"{len(picked)} problems x {a.k} = {len(picked) * a.k} samples; {len(jobs)} to do", flush=True)

    tok = AutoTokenizer.from_pretrained(TOKENIZER_MODEL)
    service = FiretitanServiceClient(api_key=os.environ["FIREWORKS_API_KEY"],
                                     base_url="https://api.fireworks.ai/training/v1/serverless")
    # The default AdaptiveConcurrencyController starts at 8 in flight and grows only every 32
    # completions; with 30-min samples it stays near 8. Use a fixed window instead.
    from fireworks.training.sdk.concurrency import FixedConcurrencyController
    sampler = service.create_sampling_client(base_model=BASE_MODEL, tokenizer=tok,
                                             concurrency_controller=FixedConcurrencyController(a.concurrency))
    lean = lean_env.LeanPool(n_boxes=a.boxes, per_box=a.per_box, timeout_s=6 * 3600)
    lock = threading.Lock()
    st = {"n": 0, "pass": 0, "cut": 0, "usd": 0.0, "t0": time.time()}

    def one(job):
        row, idx = job
        ids = run_eval.build_prompt_ids(tok, row, a.effort)
        t0 = time.time()
        toks, ended, cost = sample_chunked(sampler, ids, a.cap, a.chunk, a.temperature)
        text = tok.decode(toks, skip_special_tokens=True)
        code = lean_env.extract_code(text)
        chk = lean.check(row, code)
        rec = {"id": row["id"], "name": row["name"], "difficulty": row["difficulty"], "source": row.get("source"),
               "sample_idx": idx, "prompt_tokens": len(ids), "completion_tokens": len(toks),
               "truncated": not ended, "sample_s": round(time.time() - t0, 1), "cost_usd": cost,
               "text": text, "code": code, "check": chk}
        with lock:
            with open(sp, "a") as f:
                f.write(json.dumps(rec) + "\n")
            st["n"] += 1
            st["pass"] += bool(chk["passed"])
            st["cut"] += not ended
            st["usd"] += cost
            if st["n"] % 20 == 0 or st["n"] == len(jobs):
                print(f"[{st['n']}/{len(jobs)}] pass {st['pass']} cut {st['cut']} ${st['usd']:.2f} "
                      f"{(time.time() - st['t0']) / 60:.1f}min", flush=True)

    try:
        with cf.ThreadPoolExecutor(a.workers) as ex:
            for f in cf.as_completed([ex.submit(one, j) for j in jobs]):
                if f.exception():
                    print("JOB FAILED:", repr(f.exception())[:500], flush=True)
    finally:
        lean.close()
        try:
            sampler.close()
        except Exception:
            pass
    (out / "probe_report.json").write_text(json.dumps(report(sp), indent=1))


if __name__ == "__main__":
    main()
