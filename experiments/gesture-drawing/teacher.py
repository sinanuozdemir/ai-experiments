"""Teacher data: sample a strong model on TRAIN prompts, judge, filter, mirror, export SFT.

Used by teacher_data.ipynb. The drawing call, parser, renderer and judge are
the same ones the eval uses (baseline.py, charcoal.py, judge.py), so the SFT
targets are exactly the format the student is evaluated on.
"""
from __future__ import annotations

import asyncio
import json
import random
import re
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import httpx
from PIL import Image

import baseline
import charcoal
from judge import CRITERIA

ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------- sampling

async def run_prompts(prompts: dict[str, str], *, run_id: str, model: str, samples: int, effort: str = "medium",
                      concurrency: int = 16, max_tokens: int = 16000, temperature: float = 1.0) -> list[dict]:
    """Draw + judge every (prompt, sample); resumable; tqdm progress. Returns records."""
    from tqdm.auto import tqdm

    baseline.load_env()
    out_dir = ROOT / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(model=model, effort=effort, max_tokens=max_tokens, temperature=temperature, verbose=False)
    (out_dir / "config.json").write_text(json.dumps({**vars(args), "samples": samples, "n_prompts": len(prompts),
                                                     "system_prompt": baseline.SYSTEM_PROMPT}, indent=2))
    sem = asyncio.Semaphore(concurrency)
    jobs = [(p, desc, k) for p, desc in prompts.items() for k in range(samples)]
    recs: list[dict] = []
    bar = tqdm(total=len(jobs), desc=run_id)
    async with httpx.AsyncClient() as client:
        async def go(p, desc, k):
            try:
                r = await baseline.one(client, args, sem, out_dir, p, desc, k)
            except Exception as e:  # a failed API call: record it, keep going
                r = {"pose_id": p, "sample": k, "compiled": False, "error": f"api: {e!r}"[:300],
                     "n_strokes": 0, "n_joints": 0, "clamped": 0, "finish_reason": None, "completion_tokens": None}
            recs.append(r)
            ok = sum(x["compiled"] for x in recs)
            bar.set_postfix(compiled=f"{ok}/{len(recs)}")
            bar.update()
        await asyncio.gather(*(go(*j) for j in jobs))
    bar.close()
    recs.sort(key=lambda r: (r["pose_id"], r["sample"]))
    with open(out_dir / "results.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(baseline.summarize(recs), indent=2))
    return recs


def load(run_id: str) -> list[dict]:
    return [json.loads(l) for l in (ROOT / "runs" / run_id / "results.jsonl").read_text().splitlines()]


# ---------------------------------------------------------------- filtering

def passes(rec: dict, threshold: int) -> bool:
    j = rec.get("judge")
    return bool(rec["compiled"] and j and all(j[c] >= threshold for c in CRITERIA))


def png_path(run_id: str, rec: dict) -> Path:
    return ROOT / "runs" / run_id / "samples" / rec["pose_id"] / f"{rec['sample']}.png"


def text_path(run_id: str, rec: dict) -> Path:
    return ROOT / "runs" / run_id / "samples" / rec["pose_id"] / f"{rec['sample']}.txt"


# ---------------------------------------------------------------- mirroring

_SIDE = {"left": "right", "right": "left", "l": "r", "r": "l", "lt": "rt", "rt": "lt"}


def _swap_token(tok: str) -> str:
    low = tok.lower()
    if low not in _SIDE:
        return tok
    new = _SIDE[low]
    return new.upper() if tok.isupper() else new.capitalize() if tok[0].isupper() else new


def flip_name(name: str) -> str:
    return "".join(_swap_token(t) for t in re.split(r"([_\-\s]+)", name))


def flip_text(text: str) -> str:
    return re.sub(r"\b(left|right|Left|Right)\b", lambda m: _swap_token(m.group(1)), text)


def _n(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.1f}".rstrip("0").rstrip(".")


def to_code(prog: charcoal.Program) -> str:
    """Canonical source for a parsed program (comments dropped, numbers tidied)."""
    lines = [f'joint("{name}", {_n(x)}, {_n(y)})' for name, (x, y) in prog.joints.items()]
    for s in prog.strokes:
        pts = ", ".join(f"{_n(x)}, {_n(y)}" for x, y in s.points)
        lines.append(f"{s.tool}({pts}, pressure={_n(s.pressure)})")
    return "\n".join(lines)


def mirror(prog: charcoal.Program) -> charcoal.Program:
    g = charcoal.GRID
    return charcoal.Program(
        True,
        [charcoal.Stroke(s.tool, [(g - x, y) for x, y in s.points], s.pressure) for s in prog.strokes],
        {flip_name(n): (g - x, y) for n, (x, y) in prog.joints.items()},
    )


# ---------------------------------------------------------------- export

def example(pose_text: str, code: str) -> dict:
    return {"messages": [
        {"role": "system", "content": baseline.SYSTEM_PROMPT},
        {"role": "user", "content": f"Pose: {pose_text}"},
        {"role": "assistant", "content": f"```python\n{code}\n```"},
    ]}


def build_sft(run_id: str, prompts: dict[str, str], threshold: int, *, flip: bool = True,
              eval_frac: float = 0.05, seed: int = 0, out_name: str | None = None) -> dict:
    """Keep passing drawings, add mirrored copies, split by action, write jsonl."""
    recs = [r for r in load(run_id) if passes(r, threshold)]
    actions = sorted({r["pose_id"].rsplit("-", 1)[0] for r in recs})  # train-012-f0 -> train-012
    rng = random.Random(seed)
    eval_actions = set(rng.sample(actions, max(1, round(len(actions) * eval_frac))))
    rows = {"train": [], "eval": []}
    for r in recs:
        prog = charcoal.parse(text_path(run_id, r).read_text())
        assert prog.ok, (r["pose_id"], prog.error)
        text = prompts[r["pose_id"]]
        split = "eval" if r["pose_id"].rsplit("-", 1)[0] in eval_actions else "train"
        rows[split].append(example(text, to_code(prog)))
        if flip:
            rows[split].append(example(flip_text(text), to_code(mirror(prog))))
    for v in rows.values():
        rng.shuffle(v)
    name = out_name or f"sft-{run_id}-t{threshold}{'-flip' if flip else ''}"
    out = ROOT / "data" / name
    out.mkdir(parents=True, exist_ok=True)
    for split, v in rows.items():
        with open(out / f"{split}.jsonl", "w") as f:
            for ex in v:
                f.write(json.dumps(ex) + "\n")
    meta = {"run_id": run_id, "threshold": threshold, "flip": flip, "kept_drawings": len(recs),
            "train_examples": len(rows["train"]), "eval_examples": len(rows["eval"]),
            "eval_actions": sorted(eval_actions), "dir": str(out)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


# ---------------------------------------------------------------- display helpers

def grid(items: list[tuple[bytes | Path, str]], cols: int = 4, size: float = 3.2):
    """Show (image, caption) pairs inline in a matplotlib grid."""
    import matplotlib.pyplot as plt

    rows = max(1, -(-len(items) // cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * size, rows * (size + 0.5)))
    for ax in getattr(axes, "flat", [axes]):
        ax.axis("off")
    for ax, (img, cap) in zip(getattr(axes, "flat", [axes]), items):
        im = Image.open(img if isinstance(img, Path) else BytesIO(img))
        ax.imshow(im)
        ax.set_title(cap, fontsize=8, wrap=True)
    fig.tight_layout()
    plt.show()


def caption(rec: dict, prompts: dict[str, str] | None = None, width: int = 48) -> str:
    j = rec.get("judge")
    s = " ".join(f"{c[:3]}={j[c]}" for c in CRITERIA) if j else (rec.get("error") or "")[:width]
    head = rec["pose_id"] + f" #{rec['sample']}"
    return f"{head}\n{s}"
