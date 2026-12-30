"""Build the shareable report page: pass curves + drawing gallery.

    python build_report.py            # -> runs/report/{index.html, data.json, img/<run>/<pose>.webp}

Each pose's samples are packed side by side into one WebP strip (the publish
tool takes at most 256 files), and the page shows one cell per card with
background-position.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from io import BytesIO

from PIL import Image

import charcoal

from judge import CRITERIA
from poses import SPLITS
from train_prompts import TRAIN

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs" / "report"
CELL = 360

# Runs that don't exist yet (or have no pass_curves.json) are skipped, so the
# page can be rebuilt at any point in the experiment.
GALLERY_RUNS = [
    ("val-teacher-kimi-k3p1-pro", "Kimi K3.1 Pro", "val"),
    ("val-sft-gesture-small-kimi-t5-v1", "Inkling 2 Small + SFT (effort none, no reasoning)", "val"),
    ("val-sft-gesture-small-kimi-t5-v1-low", "Inkling 2 Small + SFT (effort low)", "val"),
    ("val-base-small-none", "Inkling 2 Small (base, effort none: long hidden reasoning)", "val"),
    ("val-teacher-glm-5p4", "GLM 5.4", "val"),
    ("val-teacher-deepseek-v4p1-flash", "DeepSeek V4.1 Flash", "val"),
    ("val-base-small", "Inkling 2 Small (base)", "val"),
    ("val-base-mini", "Inkling 2 Mini (base)", "val"),
    ("test-base-small-k16", "Inkling 2 Small (base)", "test"),
    ("test-base-mini", "Inkling 2 Mini (base)", "test"),
]
# Test-set curves, 16 samples per pose: one chart per model + a comparison chart.
TEST_CURVE_RUNS = [("test-base-small-k16", "Inkling 2 Small (base)"), ("test-base-mini-k16", "Inkling 2 Mini (base)")]
TEACHER_CURVE_RUNS = [r for r in GALLERY_RUNS if r[0].startswith("val-teacher")]

# Before vs. after SFT on validation (runs missing so far are skipped).
ADAPTER_ID = "gesture-small-kimi-t5-v1"
SFT_RUN = f"val-sft-{ADAPTER_ID}"
SFT_CURVE_RUNS = [
    ("val-base-small", "Inkling 2 Small base, effort low (~40 reasoning tokens)"),
    ("val-base-small-none", "Inkling 2 Small base, effort none (~3.5k reasoning tokens)"),
    (SFT_RUN, "Inkling 2 Small + SFT (0 reasoning tokens)"),
    (f"{SFT_RUN}-low", "Inkling 2 Small + SFT, effort low"),
    ("val-teacher-kimi-k3p1-pro", "Kimi K3.1 Pro (teacher)"),
]
SFT_LOG = ROOT / "runs" / f"sft-{ADAPTER_ID}" / "metrics.jsonl"

# The SFT data: Kimi on the 300 TRAIN prompts, 2 drawings each, kept if all four scores >= KEEP_T.
TEACHER_DATA_RUN, SFT_DATA, KEEP_T = "train-teacher-kimi", "data/sft-train-teacher-kimi-t5-flip", 5
TRAIN_GALLERY_N = 60  # random prompts shown in the gallery (file cap: one strip per prompt)


# Stroke-by-stroke replay of one drawing (run, pose, sample).
REPLAY = ("val-teacher-kimi-k3p1-pro", "val-male-04", 1, "Kimi K3.1 Pro")
REPLAY_CELL, REPLAY_COLS = 400, 10


def replay(run: str, pose: str, k: int, label: str, idx: int = 0) -> dict:
    """Render the drawing after each stroke into one sprite sheet; list every call in source order."""
    import ast

    d = ROOT / "runs" / run / "samples" / pose
    text = (d / f"{k}.txt").read_text()
    rec = json.loads((d / f"{k}.json").read_text())
    prog = charcoal.parse(text)
    assert prog.ok, prog.error
    src = charcoal.extract_code(text)
    lines = src.splitlines()
    steps, si = [], 0
    for stmt in ast.parse(src).body:
        call = stmt.value
        line = " ".join(lines[stmt.lineno - 1:stmt.end_lineno]).strip()
        if call.func.id == charcoal.JOINT:
            name = call.args[0].value
            steps.append({"code": line, "joint": name, "xy": list(prog.joints[name])})
        else:
            st = prog.strokes[si]
            steps.append({"code": line, "frame": si, "tool": st.tool, "pts": [list(p) for p in st.points]})
            si += 1
    n = len(prog.strokes)
    rows = -(-n // REPLAY_COLS)
    sheet = Image.new("RGB", (REPLAY_COLS * REPLAY_CELL, rows * REPLAY_CELL))
    for i in range(n):
        part = charcoal.Program(True, prog.strokes[: i + 1], prog.joints)
        im = Image.open(BytesIO(charcoal.render(part))).convert("RGB").resize((REPLAY_CELL, REPLAY_CELL))
        sheet.paste(im, ((i % REPLAY_COLS) * REPLAY_CELL, (i // REPLAY_COLS) * REPLAY_CELL))
    img = f"img/replay-{idx}.webp"
    sheet.save(OUT / img, format="WEBP", quality=80)
    return {"label": label, "run": run, "pose": pose, "sample": k, "desc": ALL_POSES.get(pose, ""),
            "scores": [rec["judge"][c] for c in CRITERIA], "note": rec["judge"]["note"],
            "frames": n, "cols": REPLAY_COLS, "rows": rows, "img": img, "steps": steps}


def best_sample(run: str, pose: str | None = None) -> tuple[str, int] | None:
    """Highest total judge score (pose if given, else any pose) among compiled drawings."""
    recs = [json.loads(l) for l in (ROOT / "runs" / run / "results.jsonl").read_text().splitlines()]
    recs = [r for r in recs if r["compiled"] and r.get("judge") and (pose is None or r["pose_id"] == pose)]
    if not recs:
        return None
    r = max(recs, key=lambda r: (sum(r["judge"][c] for c in CRITERIA), -r["sample"]))
    return r["pose_id"], r["sample"]


def sft_loss() -> dict | None:
    """Loss chart (dark, matches the page) from the cookbook metrics ledger."""
    if not SFT_LOG.exists():
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [json.loads(l) for l in SFT_LOG.read_text().splitlines() if l.strip()]
    tr = [(r["train/step"], r["train/ce_loss"]) for r in rows if "train/ce_loss" in r]
    ev = [(r["step"], r["eval/loss"]) for r in rows if "eval/loss" in r]
    if not tr:
        return None
    xs, ys = zip(*tr)
    mean = [sum(ys[max(0, i - 4):i + 1]) / len(ys[max(0, i - 4):i + 1]) for i in range(len(ys))]
    bg, fg, mut = "#1a0f1f", "#f3e9f0", "#b8a9c4"
    fig, ax = plt.subplots(figsize=(11, 3.8), facecolor=bg)
    ax.set_facecolor(bg)
    ax.plot(xs, ys, color="#8f7aa8", lw=1, alpha=0.7, label="training loss, per step")
    ax.plot(xs, mean, color="#d9c9e6", lw=2.2, label="training loss, 5-step mean")
    if ev:
        ex, ey = zip(*ev)
        ax.plot(ex, ey, "o-", color="#ff8fa3", lw=2, ms=6, label="held-out loss (42 rows, 4 unseen actions)")
        for x, y in ev:
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(5, 6), fontsize=9, color="#ff8fa3")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#4a3a52")
    ax.tick_params(colors=mut, labelsize=9)
    ax.set_xlabel("training step", color=mut, fontsize=10)
    ax.set_ylabel("loss per token", color=mut, fontsize=10)
    ax.grid(color="#3a2a42", lw=0.6)
    ax.legend(frameon=False, labelcolor=fg, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "img" / "sft_loss.png", dpi=150, facecolor=bg)
    plt.close(fig)
    return {"img": "img/sft_loss.png", "steps": xs[-1], "first": ys[0], "last": ys[-1],
            "eval": [{"step": x, "loss": y} for x, y in ev]}


def ready(run: str) -> bool:
    d = ROOT / "runs" / run
    return (d / "results.jsonl").exists() and (d / "pass_curves.json").exists()
ALL_POSES = {k: v for split in SPLITS.values() for k, v in split.items()} | TRAIN


def keeps(j: dict | None, t: int = KEEP_T) -> bool:
    return bool(j) and all(j[c] >= t for c in CRITERIA)


def strip(run: str, pose: str, n: int) -> str | None:
    cells = []
    for k in range(n):
        f = ROOT / "runs" / run / "samples" / pose / f"{k}.png"
        cells.append(Image.open(f).convert("RGB").resize((CELL, CELL)) if f.exists() else None)
    if not any(cells):
        return None
    im = Image.new("RGB", (CELL * n, CELL), (242, 237, 226))
    for k, c in enumerate(cells):
        if c:
            im.paste(c, (k * CELL, 0))
    rel = f"img/{run}/{pose}.webp"
    (OUT / rel).parent.mkdir(parents=True, exist_ok=True)
    im.save(OUT / rel, format="WEBP", quality=80)
    return rel


def run_block(run: str, label: str, split: str, only: set[str] | None = None) -> dict:
    d = ROOT / "runs" / run
    recs = [json.loads(l) for l in (d / "results.jsonl").read_text().splitlines()]
    if only is not None:
        recs = [r for r in recs if r["pose_id"] in only]
    s = json.loads((d / "summary.json").read_text())
    n = max(r["sample"] for r in recs) + 1
    poses: dict[str, list] = {}
    for r in sorted(recs, key=lambda r: (r["pose_id"], r["sample"])):
        code = (d / "samples" / r["pose_id"] / f"{r['sample']}.txt").read_text()
        j = r.get("judge") or {}
        poses.setdefault(r["pose_id"], []).append({
            "k": r["sample"], "ok": r["compiled"], "err": r["error"], "strokes": r["n_strokes"],
            "tok": r.get("completion_tokens"), "code": code,
            "s": [j[c] for c in CRITERIA] if j else None,
            "note": j.get("note"), "miss": j.get("missing_parts") or [],
            "keep": r["compiled"] and keeps(j),
        })
    return {
        "id": run, "label": label, "split": split, "n": n,
        "summary": {"compile": s["compile_rate"], "missing": s["missing_parts_rate"],
                    **{c: s[f"{c}_judged_mean"] for c in CRITERIA}},
        "poses": [{"id": p, "desc": ALL_POSES.get(p, ""), "img": strip(run, p, n), "samples": rs}
                  for p, rs in poses.items()],
    }


def curves(run: str) -> dict:
    c = json.loads((ROOT / "runs" / run / "pass_curves.json").read_text())
    return {"run": run, "n_poses": c["n_poses"], "n": c["samples_per_pose"],
            "at": c["curves"]["all"], "pow": c["pow_curves"]["all"]}


def teacher_data() -> dict | None:
    d = ROOT / "runs" / TEACHER_DATA_RUN
    meta_f = ROOT / SFT_DATA / "meta.json"
    if not ((d / "results.jsonl").exists() and meta_f.exists()):
        return None
    recs = [json.loads(l) for l in (d / "results.jsonl").read_text().splitlines()]
    s = json.loads((d / "summary.json").read_text())
    meta = json.loads(meta_f.read_text())
    prompts = sorted({r["pose_id"] for r in recs})
    th = []
    for t in range(3, 9):
        kept = [r for r in recs if r["compiled"] and keeps(r.get("judge"), t)]
        th.append({"t": t, "kept": len(kept), "prompts": len({r["pose_id"] for r in kept})})
    return {"run": TEACHER_DATA_RUN, "n_prompts": len(prompts), "n": len(recs), "samples": len(recs) // len(prompts),
            "keep_t": KEEP_T, "compile": s["compile_rate"], "missing": s["missing_parts_rate"],
            "tokens": s["mean_completion_tokens"], "means": {c: s[f"{c}_judged_mean"] for c in CRITERIA},
            "thresholds": th, "train_rows": meta["train_examples"], "eval_rows": meta["eval_examples"],
            "kept": meta["kept_drawings"], "eval_actions": len(meta.get("eval_actions", []))}


def replays() -> list[dict]:
    out = [replay(*REPLAY, idx=0)]
    if ready(SFT_RUN):
        pick = best_sample(SFT_RUN, REPLAY[1]) or best_sample(SFT_RUN)
        if pick:
            out.append(replay(SFT_RUN, pick[0], pick[1], "Inkling 2 Small + SFT", idx=1))
    return out


BEFORE_AFTER = ("val-female-03", ("val-base-small-none", 2, "Before: Inkling 2 Small, base"),
                (SFT_RUN, 6, "After: Inkling 2 Small + SFT"),
                ("val-teacher-kimi-k3p1-pro", 0, "Teacher: Kimi K3.1 Pro"))


def before_after() -> dict | None:
    """Same pose, base vs SFT, both replayed stroke by stroke; per-pose averages keep the pick honest."""
    pose, *sides = BEFORE_AFTER
    if not all(ready(r) for r, _, _ in sides):
        return None
    out = {"pose": pose, "desc": ALL_POSES.get(pose, ""), "sides": []}
    for i, (run, k, label) in enumerate(sides):
        rec = replay(run, pose, k, label, idx=10 + i)
        recs = [json.loads(l) for l in (ROOT / "runs" / run / "results.jsonl").read_text().splitlines()]
        recs = [r for r in recs if r["pose_id"] == pose]
        judged = [r for r in recs if r["compiled"] and r.get("judge")]
        rec["pose_avg"] = [round(sum(r["judge"][c] for r in judged) / len(judged), 1) for c in CRITERIA] if judged else None
        rec["pose_n"] = len(recs)
        out["sides"].append(rec)
    return out


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    (OUT / "img").mkdir()
    data = {
        "replays": replays(),
        "before_after": before_after(),
        "sft_curves": [{"label": lab, **curves(r)} for r, lab in SFT_CURVE_RUNS if ready(r)],
        "sft_loss": sft_loss(),
        "criteria": list(CRITERIA),
        "test_curves": [{"label": lab, **curves(r)} for r, lab in TEST_CURVE_RUNS if ready(r)],
        "teacher_curves": [{"label": lab, **curves(r)} for r, lab, _ in TEACHER_CURVE_RUNS if ready(r)],
        "runs": [run_block(*r) for r in GALLERY_RUNS if ready(r[0])],
        "teacher_data": teacher_data(),
    }
    if data["teacher_data"]:
        import random
        ids = sorted({json.loads(l)["pose_id"] for l in (ROOT / "runs" / TEACHER_DATA_RUN / "results.jsonl").read_text().splitlines()})
        pick = set(random.Random(0).sample(ids, min(TRAIN_GALLERY_N, len(ids))))
        data["runs"].insert(0, run_block(TEACHER_DATA_RUN, f"Kimi K3.1 Pro, teacher data ({len(pick)} of {len(ids)} prompts)", "train", pick))
    print("charts:", [c["label"] for c in data["test_curves"]], "| gallery:", [r["id"] for r in data["runs"]])
    (OUT / "data.json").write_text(json.dumps(data, separators=(",", ":")))
    shutil.copy(ROOT / "report_template.html", OUT / "index.html")
    files = sorted(p.relative_to(OUT).as_posix() for p in OUT.rglob("*") if p.is_file())
    print(f"{len(files)} files, {sum((OUT / f).stat().st_size for f in files) / 1e6:.1f} MB -> {OUT}")


if __name__ == "__main__":
    main()
