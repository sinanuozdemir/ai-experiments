"""Raise a finished run's token cap by continuing only its cut-off samples.

Sampling is autoregressive, so feeding back prompt + the cut-off completion and sampling
more (same model, same temperature) gives exactly the distribution of a run sampled at
the higher cap from the start. Samples that finished under the old cap are copied as-is.
The output dir holds all samples, so dashboard.py / pass_curves.py work on it directly.

  python extend_truncated.py --src runs/<32k run> --out runs/test_base_128k --cap 131072
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import threading
import time
from pathlib import Path

import run_eval  # loads .env, defines prompt building and prices
from run_eval import BASE_MODEL, HERE, IM_END, PRICE_PREFILL, PRICE_SAMPLE, TOKENIZER_MODEL

from fireworks.training.sdk import FiretitanServiceClient, types  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

import lean_env  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=131072, help="new total completion-token cap")
    ap.add_argument("--chunk", type=int, default=16384, help="max tokens per request")
    ap.add_argument("--workers", type=int, default=160)
    ap.add_argument("--boxes", type=int, default=6)
    ap.add_argument("--per-box", type=int, default=3)
    a = ap.parse_args()

    src, out = HERE / a.src, HERE / a.out
    out.mkdir(parents=True, exist_ok=True)
    scfg = json.loads((src / "config.json").read_text())
    cfg = scfg | {"max_tokens": a.cap, "extended_from": a.src, "extended_from_cap": scfg["max_tokens"],
                  "method": "continue cut-off samples from their prefix; finished samples copied"}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    S = [json.loads(l) for l in open(src / "samples.jsonl")]
    sp = out / "samples.jsonl"
    have = set()
    if sp.exists():
        have = {(d["name"], d["sample_idx"]) for d in map(json.loads, open(sp)) if d["check"]["passed"] is not None}
    else:  # copy finished samples once
        with open(sp, "w") as f:
            for s in S:
                if not s["truncated"]:
                    f.write(json.dumps(s | {"extended": False}) + "\n")
        have = {(s["name"], s["sample_idx"]) for s in S if not s["truncated"]}
    jobs = [s for s in S if s["truncated"] and (s["name"], s["sample_idx"]) not in have]
    print(f"{len(S)} samples; {sum(s['truncated'] for s in S)} cut off at {scfg['max_tokens']}; "
          f"{len(jobs)} to extend to {a.cap}", flush=True)
    if not jobs:
        return

    rows = {r["name"]: r for r in run_eval.load_split(scfg["split"])}
    tok = AutoTokenizer.from_pretrained(TOKENIZER_MODEL)
    service = FiretitanServiceClient(api_key=os.environ["FIREWORKS_API_KEY"],
                                     base_url="https://api.fireworks.ai/training/v1/serverless")
    sampler = service.create_sampling_client(base_model=BASE_MODEL, tokenizer=tok)
    pool = lean_env.LeanPool(n_boxes=a.boxes, per_box=a.per_box, timeout_s=6 * 3600)

    lock = threading.Lock()
    st = {"n": 0, "pass": 0, "trunc": 0, "early": 0, "usd": 0.0, "extra": 0, "t0": time.time()}

    def one(s):
        row = rows[s["name"]]
        p_ids = run_eval.build_prompt_ids(tok, row, scfg["effort"])
        chunk_cost = [0.0]
        prefix = tok.encode(s["text"], add_special_tokens=False)
        budget = a.cap - len(prefix)
        # Generate in chunks: the SDK's HTTP timeout is 600 s, and a single 90k-token request runs
        # longer than that. Appending chunk after chunk is the same autoregressive sample.
        toks, stop, t0, ended = [], "", time.time(), False
        while len(toks) < budget and not ended:
            n = min(a.chunk, budget - len(toks))
            params = types.SamplingParams(max_tokens=n, temperature=scfg["temperature"], stop=[IM_END])
            for attempt in range(5):
                try:
                    res = sampler.sample(prompt=types.ModelInput.from_ints(p_ids + prefix + toks),
                                         num_samples=1, sampling_params=params)
                    res = res.result() if hasattr(res, "result") else res
                    break
                except Exception as e:
                    if attempt == 4:
                        raise
                    print(f"retry {s['name']}#{s['sample_idx']}: {e!r}"[:300], flush=True)
                    time.sleep(15 * (attempt + 1))
            seq = res.sequences[0]
            new = list(seq.tokens)
            stop = str(getattr(seq, "stop_reason", ""))
            ended = bool(new) and (new[-1] == IM_END or stop == "stop")
            chunk_cost[0] += ((len(p_ids) + len(prefix) + len(toks)) * PRICE_PREFILL + len(new) * PRICE_SAMPLE) / 1e6
            toks += new
            if not new:
                break
        total = len(prefix) + len(toks)
        truncated = not ended
        early = truncated and total < a.cap - 16  # stopped short of our cap without ending: server limit
        text = s["text"] + tok.decode(toks, skip_special_tokens=True)
        code = lean_env.extract_code(text)
        chk = pool.check(row, code)
        cost = chunk_cost[0]
        rec = s | {"completion_tokens": total, "truncated": truncated, "stop_reason": stop,
                   "sample_s": round(s["sample_s"] + time.time() - t0, 1), "cost_usd": s["cost_usd"] + cost,
                   "text": text, "code": code, "check": chk, "extended": True,
                   "extra_tokens": len(toks), "extend_cost_usd": cost, "stopped_early": early,
                   "old_check": s["check"]}
        with lock:
            with open(sp, "a") as f:
                f.write(json.dumps(rec) + "\n")
            st["n"] += 1
            st["pass"] += bool(chk["passed"])
            st["trunc"] += truncated
            st["early"] += early
            st["usd"] += cost
            st["extra"] += len(toks)
            n = st["n"]
            print(f"[{n}/{len(jobs)}] {s['name']}#{s['sample_idx']} total {total} "
                  f"{'PASS' if chk['passed'] else chk.get('reason')} {'CUT' if truncated else ''}"
                  f"{' EARLY-STOP' if early else ''} | pass {st['pass']} cut {st['trunc']} "
                  f"${st['usd']:.2f} {(time.time() - st['t0']) / 60:.1f}min", flush=True)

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
    print("DONE", json.dumps({k: v for k, v in st.items() if k != "t0"}), flush=True)


if __name__ == "__main__":
    main()
