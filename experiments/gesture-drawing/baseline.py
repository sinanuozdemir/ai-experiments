"""Baseline eval: a model draws each pose with the charcoal library; we check
whether the code compiles on the first try (the post's metric) and judge it.

    python baseline.py --split val --samples 4
    python baseline.py --split test --samples 4 --model accounts/fireworks/models/inkling-2-mini

Writes runs/<run-id>/{samples/<pose>/<k>.{txt,png,json}, results.jsonl, summary.json, contact.png}.
One shot, no revision turn: the post's "ran on the first try" is single-shot.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image, ImageDraw

import charcoal
import judge
from poses import SPLITS

ROOT = Path(__file__).resolve().parent
FIREWORKS_URL = "https://api.fireworks.ai/inference/v1/chat/completions"

SYSTEM_PROMPT = f"""You are a figure-drawing artist making a quick charcoal gesture drawing of a single human figure.
You draw by writing code that calls a drawing library, one line per stroke.

{charcoal.LANGUAGE_DOC}

Work like a gesture artist:
1. Map the skeleton first: place joint() anchors for head, neck, shoulders, elbows, wrists, pelvis/hips, knees and
   ankles on the grid so the proportions and balance are right (a standing adult is about 7.5 heads tall).
2. Find the line of action and block in the big shadow masses with charcoal_side.
3. Trace the contours with charcoal_point / charcoal_line, lighter on the side facing the light.
4. Add a few dark accents with charcoal_edge, soften with smudge, lift highlights with eraser.
Keep it loose and economical; capture the movement, not every detail. The figure should fill most of the canvas."""


def load_env() -> None:
    env = ROOT.parents[1] / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


async def draw(client: httpx.AsyncClient, args, pose: str) -> dict:
    body = {
        "model": args.model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": f"Pose: {pose}"}],
        "max_completion_tokens": args.max_tokens,
        "temperature": args.temperature,
        "reasoning_effort": args.effort,
    }
    for attempt in range(6):
        try:
            r = await client.post(FIREWORKS_URL, json=body, timeout=900,
                                  headers={"Authorization": f"Bearer {os.environ['FIREWORKS_API_KEY']}"})
            if r.status_code in (429, 500, 502, 503, 504):
                raise httpx.HTTPStatusError(r.text[:200], request=r.request, response=r)
            r.raise_for_status()
            j = r.json()
            ch = j["choices"][0]
            return {"text": ch["message"].get("content") or "", "finish_reason": ch.get("finish_reason"),
                    "usage": j.get("usage", {})}
        except (httpx.HTTPStatusError, httpx.TransportError) as e:
            if isinstance(e, httpx.HTTPStatusError) and e.response.status_code not in (429, 500, 502, 503, 504):
                raise
            await asyncio.sleep(2 * 2**attempt)
    raise RuntimeError("policy call failed after retries")


async def one(client, args, sem, out_dir: Path, pose_id: str, pose: str, k: int) -> dict:
    done = out_dir / "samples" / pose_id / f"{k}.json"
    if done.exists():  # resume: keep finished samples
        rec = json.loads(done.read_text())
        if "judge_error" not in rec:
            return rec
    async with sem:
        gen = await draw(client, args, pose)
    prog = charcoal.parse(gen["text"])
    rec = {"pose_id": pose_id, "sample": k, "compiled": prog.ok, "error": prog.error,
           "n_strokes": len(prog.strokes), "n_joints": len(prog.joints), "clamped": prog.clamped,
           "finish_reason": gen["finish_reason"],
           "completion_tokens": gen["usage"].get("completion_tokens"),
           "reasoning_tokens": (gen["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens")}
    d = out_dir / "samples" / pose_id
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{k}.txt").write_text(gen["text"])
    if prog.ok:
        png = charcoal.render(prog)
        (d / f"{k}.png").write_bytes(png)
        try:
            rec["judge"] = await judge.judge(png, pose)
        except Exception as e:  # judge failure: keep the sample, drop it from judged means
            rec["judge_error"] = repr(e)[:300]
    (d / f"{k}.json").write_text(json.dumps(rec, indent=2))
    if not getattr(args, "verbose", True):
        return rec
    tag = "ok " if prog.ok else "ERR"
    js = rec.get("judge", {})
    print(f"{tag} {pose_id}#{k} strokes={rec['n_strokes']:>3} "
          + (" ".join(f"{c}={js[c]}" for c in judge.CRITERIA) if js else (prog.error or rec.get("judge_error", ""))[:90]),
          flush=True)
    return rec


def summarize(recs: list[dict]) -> dict:
    n = len(recs)
    ok = [r for r in recs if r["compiled"]]
    judged = [r for r in ok if "judge" in r]
    poses = sorted({r["pose_id"] for r in recs})
    first = {p: next(r for r in recs if r["pose_id"] == p and r["sample"] == 0)["compiled"] for p in poses}
    s = {
        "n_samples": n,
        "compile_rate": len(ok) / n if n else 0.0,
        "poses_compiled_first_sample": f"{sum(first.values())}/{len(poses)}",
        "n_judged": len(judged),
        "truncated": sum(r["finish_reason"] == "length" for r in recs),
        "mean_completion_tokens": statistics.mean([r["completion_tokens"] or 0 for r in recs]) if recs else 0,
        "mean_reasoning_tokens": (statistics.mean([r["reasoning_tokens"] for r in recs if r.get("reasoning_tokens") is not None])
                                  if any(r.get("reasoning_tokens") is not None for r in recs) else None),
        "error_kinds": {},
    }
    for r in recs:
        if not r["compiled"]:
            kind = (r["error"] or "?").split(":")[-1].strip()[:60] if r["error"] else "?"
            kind = kind if not r["error"].startswith("line") else r["error"].split(": ", 1)[-1][:60]
            s["error_kinds"][kind] = s["error_kinds"].get(kind, 0) + 1
    # Uncompiled drawings score 1 on every criterion ("no readable figure"), so the
    # all-samples means reflect compile failures; judged-only means isolate drawing quality.
    for c in judge.CRITERIA:
        vals = [r["judge"][c] for r in judged]
        s[f"{c}_judged_mean"] = statistics.mean(vals) if vals else None
        s[f"{c}_all_mean"] = (sum(vals) + (n - len(ok))) / (len(judged) + n - len(ok)) if n else None
    s["figure_present_rate"] = (sum(r["judge"]["figure_present"] for r in judged) / len(judged)) if judged else None
    s["missing_parts_rate"] = (sum(bool(r["judge"]["missing_parts"]) for r in judged) / len(judged)) if judged else None
    return s


def contact_sheet(out_dir: Path, recs: list[dict], poses: dict[str, str], cell: int = 200) -> None:
    pose_ids = list(poses)
    k = max(r["sample"] for r in recs) + 1
    sheet = Image.new("RGB", (cell * k + 110, cell * len(pose_ids)), "white")
    d = ImageDraw.Draw(sheet)
    for i, p in enumerate(pose_ids):
        d.text((4, i * cell + cell // 2), p, fill="black")
        for j in range(k):
            f = out_dir / "samples" / p / f"{j}.png"
            x, y = 110 + j * cell, i * cell
            if f.exists():
                sheet.paste(Image.open(f).resize((cell - 4, cell - 4)), (x + 2, y + 2))
            else:
                d.rectangle((x + 2, y + 2, x + cell - 2, y + cell - 2), outline="red")
                d.text((x + 10, y + cell // 2), "did not compile", fill="red")
    sheet.save(out_dir / "contact.png")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=list(SPLITS), default="val")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--model", default="accounts/fireworks/models/inkling-2-mini")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0, help="only the first N poses (smoke test)")
    ap.add_argument("--run-id", default=None)
    args = ap.parse_args()
    load_env()

    poses = dict(list(SPLITS[args.split].items())[: args.limit or None])
    run_id = args.run_id or f"{args.split}-{args.model.split('/')[-1]}-{args.effort}-{time.strftime('%m%d-%H%M')}"
    out_dir = ROOT / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({**vars(args), "judge_model": judge.JUDGE_MODEL,
                                                     "system_prompt": SYSTEM_PROMPT}, indent=2))
    sem = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient() as client:
        recs = await asyncio.gather(*(one(client, args, sem, out_dir, p, desc, k)
                                      for p, desc in poses.items() for k in range(args.samples)))
    with open(out_dir / "results.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    s = summarize(recs)
    (out_dir / "summary.json").write_text(json.dumps(s, indent=2))
    contact_sheet(out_dir, recs, poses)
    print(json.dumps(s, indent=2))
    print(f"-> {out_dir}")


if __name__ == "__main__":
    asyncio.run(main())
