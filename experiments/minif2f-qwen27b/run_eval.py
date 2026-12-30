"""Sample whole proofs from Qwen 3.8 27B (serverless training sampler) and check them in E2B.

One-shot: the model sees the informal + formal statement once and writes a complete
Lean 4 proof; no feedback, no retries. Every sample and check is appended to
<out>/samples.jsonl, so a crashed run resumes where it stopped.

  python run_eval.py --split valid --limit 20 --k 1 --effort medium --out runs/pilot_medium
  python run_eval.py --split test --k 4 --effort <chosen on valid> --out runs/test_base
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import threading
import time
from pathlib import Path

import dotenv

HERE = Path(__file__).resolve().parent
dotenv.load_dotenv(HERE.parent.parent / ".env")

from fireworks.training.sdk import FiretitanServiceClient, types  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

import lean_env  # noqa: E402

BASE_MODEL = "accounts/fireworks/models/qwen3p8-27b"
TOKENIZER_MODEL = "Qwen/Qwen3.8-27B"
DATA = HERE / "data" / "miniF2F_v2s.jsonl"  # roozbeh-yz/miniF2F_v2 @ 905eca84, sha256 c22f9f7f...
IM_END = 248046
# Serverless training sampler rates, USD per 1M tokens (docs, 2026-12-28)
PRICE_PREFILL, PRICE_SAMPLE = 1.86, 5.595

PROMPT = """Prove the following theorem in Lean 4 with Mathlib.

Informal statement:
{informal}

```lean4
{header}{formal_statement}
  sorry
```

Replace `sorry` with a complete proof. Keep the theorem statement exactly as given. \
End your answer with the full Lean 4 code (imports, the theorem and its proof) in a single ```lean4 code block."""


def load_split(split: str) -> list[dict]:
    rows = [json.loads(l) for l in open(DATA)]
    return [lean_env.normalize_row(r) for r in rows if r["split"] == split]


def build_prompt_ids(tok, row: dict, effort: str) -> list[int]:
    msg = PROMPT.format(informal=row["informal statement"], header=row["header"],
                        formal_statement=row["formal_statement"])
    # The HF chat template is the reference; the cookbook `qwen3_8` renderer matches it byte-for-byte
    # at the default effort (checked 2026-12-28). Effort "medium" means no system line.
    text = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False,
                                   add_generation_prompt=True, reasoning_effort=effort)
    return tok.encode(text, add_special_tokens=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["valid", "test"])
    ap.add_argument("--limit", type=int, default=None, help="first N problems after a seeded shuffle")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "xhigh"])
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=32, help="concurrent sampler requests")
    ap.add_argument("--boxes", type=int, default=6)
    ap.add_argument("--per-box", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-path", default=None,
                    help="sampler checkpoint <account>/<run-id>/<name> from training; default = base model")
    a = ap.parse_args()

    out = HERE / a.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = vars(a) | {"base_model": BASE_MODEL, "tokenizer": TOKENIZER_MODEL, "data": str(DATA.name),
                     "mathlib": lean_env.MATHLIB_REV, "lean": lean_env.LEAN_TOOLCHAIN, "prompt": PROMPT}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    rows = load_split(a.split)
    if a.limit:
        random.Random(0).shuffle(rows)
        rows = rows[: a.limit]
    done = set()
    sp = out / "samples.jsonl"
    if sp.exists():
        for l in open(sp):
            d = json.loads(l)
            if d["check"]["passed"] is not None:
                done.add((d["name"], d["sample_idx"]))
    jobs = [(r, i) for r in rows for i in range(a.k) if (r["name"], i) not in done]
    print(f"{len(rows)} problems x {a.k} = {len(rows) * a.k} samples; {len(jobs)} to do", flush=True)
    if not jobs:
        return

    tok = AutoTokenizer.from_pretrained(TOKENIZER_MODEL)
    service = FiretitanServiceClient(api_key=os.environ["FIREWORKS_API_KEY"],
                                     base_url="https://api.fireworks.ai/training/v1/serverless")
    sampler = (service.create_sampling_client(model_path=a.model_path, tokenizer=tok) if a.model_path
               else service.create_sampling_client(base_model=BASE_MODEL, tokenizer=tok))
    pool = lean_env.LeanPool(n_boxes=a.boxes, per_box=a.per_box, timeout_s=6 * 3600)
    params = types.SamplingParams(max_tokens=a.max_tokens, temperature=a.temperature, stop=[IM_END])

    lock = threading.Lock()
    stats = {"n": 0, "pass": 0, "trunc": 0, "usd": 0.0, "tokens": 0, "t0": time.time()}

    def one(job):
        row, idx = job
        ids = build_prompt_ids(tok, row, a.effort)
        for attempt in range(5):
            try:
                t0 = time.time()
                res = sampler.sample(prompt=types.ModelInput.from_ints(ids), num_samples=1, sampling_params=params)
                res = res.result() if hasattr(res, "result") else res
                break
            except Exception as e:
                if attempt == 4:
                    raise
                print(f"sample retry {row['name']}#{idx}: {e!r}"[:300], flush=True)
                time.sleep(10 * (attempt + 1))
        seq = res.sequences[0]
        toks = list(seq.tokens)
        truncated = len(toks) >= a.max_tokens or (toks and toks[-1] != IM_END and str(getattr(seq, "stop_reason", "")) == "length")
        text = tok.decode(toks, skip_special_tokens=True)
        code = lean_env.extract_code(text)
        chk = pool.check(row, code)
        cost = (len(ids) * PRICE_PREFILL + len(toks) * PRICE_SAMPLE) / 1e6
        rec = {"name": row["name"], "split": a.split, "sample_idx": idx, "effort": a.effort,
               "prompt_tokens": len(ids), "completion_tokens": len(toks), "truncated": bool(truncated),
               "stop_reason": str(getattr(seq, "stop_reason", "")), "sample_s": round(time.time() - t0, 1),
               "cost_usd": cost, "text": text, "code": code, "check": chk}
        with lock:
            with open(sp, "a") as f:
                f.write(json.dumps(rec) + "\n")
            stats["n"] += 1
            stats["pass"] += bool(chk["passed"])
            stats["trunc"] += bool(truncated)
            stats["usd"] += cost
            stats["tokens"] += len(toks)
            n = stats["n"]
            if n % 10 == 0 or n == len(jobs):
                el = time.time() - stats["t0"]
                print(f"[{n}/{len(jobs)}] pass {stats['pass'] / n:.3f} trunc {stats['trunc'] / n:.3f} "
                      f"avg_tok {stats['tokens'] / n:.0f} ${stats['usd']:.2f} {el / 60:.1f}min", flush=True)

    try:
        with cf.ThreadPoolExecutor(a.workers) as ex:
            for f in cf.as_completed([ex.submit(one, j) for j in jobs]):
                if f.exception():
                    print("JOB FAILED:", repr(f.exception())[:500], flush=True)
    finally:
        pool.close()
        try:
            sampler.close()
        except Exception:
            pass
    print("DONE", json.dumps({k: v for k, v in stats.items() if k != "t0"}), flush=True)


if __name__ == "__main__":
    main()
