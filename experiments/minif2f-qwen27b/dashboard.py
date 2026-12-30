"""Live dashboard for a run: reads <run>/samples.jsonl, writes <run>/dashboard.png.

  python dashboard.py runs/test_base_128k            # once
  python dashboard.py runs/test_base_128k --watch 60 # refresh every 60 s until the run's DONE line
"""

import argparse
import collections
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def wilson(p, n, z=1.96):
    if n == 0:
        return 0, 0
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def render(run: Path):
    cfg = json.loads((run / "config.json").read_text())
    rs = [json.loads(l) for l in open(run / "samples.jsonl")]
    rs = [r for r in rs if r["check"]["passed"] is not None]
    total = (244 if cfg.get("limit") is None else cfg["limit"]) * cfg["k"]
    n = len(rs)
    if n == 0:
        return
    passed = [bool(r["check"]["passed"]) for r in rs]

    fig = plt.figure(figsize=(13, 8.2), dpi=110, facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.45, wspace=0.32)
    usd = sum(r["cost_usd"] for r in rs)
    fig.suptitle(f"Qwen 3.8 27B · miniF2F-v2s {cfg['split']} · effort {cfg['effort']} · {cfg['max_tokens'] // 1024}k cap"
                 f"      {n}/{total} samples ({n / total:.0%}) · ${usd:.2f} · updated {time.strftime('%H:%M')}",
                 x=0.03, ha="left", fontsize=12, color=INK, fontweight="bold")

    # 1. running pass rate with 95% Wilson band
    ax = fig.add_subplot(gs[0, :2])
    xs, ys, lo, hi = [], [], [], []
    c = 0
    for i, p in enumerate(passed, 1):
        c += p
        xs.append(i)
        ys.append(c / i)
        a, b = wilson(c / i, i)
        lo.append(a)
        hi.append(b)
    ax.fill_between(xs, lo, hi, color=BLUE, alpha=0.15, lw=0)
    ax.plot(xs, ys, color=BLUE, lw=2)
    ax.annotate(f"{ys[-1]:.3f}", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=10, color=INK, fontweight="bold")
    ax.set_xlim(0, total)
    ax.set_ylim(0, max(0.6, max(hi) + 0.05))
    ax.set_title("Pass rate per sample, in completion order (band = 95% CI)", loc="left", fontsize=10, color=INK)
    ax.set_xlabel("samples finished", fontsize=9, color=INK2)
    ax.text(0.99, 0.04, "short (often easy) samples finish first, so early values run high",
            transform=ax.transAxes, ha="right", fontsize=8, color=INK2)
    style(ax)

    # 2. headline numbers over problems with all k samples done
    ax = fig.add_subplot(gs[0, 2])
    ax.axis("off")
    by = collections.defaultdict(list)
    for r in rs:
        by[r["name"]].append(bool(r["check"]["passed"]))
    k = cfg["k"]
    full = {nm: v for nm, v in by.items() if len(v) >= k}
    lines = [("problems complete", f"{len(full)}/{total // k}")]
    if full:
        p1 = sum(pass_at_k(len(v), sum(v), 1) for v in full.values()) / len(full)
        pk = sum(pass_at_k(len(v), sum(v), k) for v in full.values()) / len(full)
        pall = sum(all(v[:k]) for v in full.values()) / len(full)
        lines += [("pass@1", f"{p1:.3f}"), (f"pass@{k}", f"{pk:.3f}"), (f"pass^{k}", f"{pall:.3f}")]
    lines += [("truncated", f"{sum(r['truncated'] for r in rs) / n:.1%}"),
              ("avg tokens", f"{sum(r['completion_tokens'] for r in rs) / n / 1000:.1f}k")]
    ax.set_title("Over completed problems", loc="left", fontsize=10, color=INK)
    for i, (lab, val) in enumerate(lines):
        y = 0.88 - i * 0.15
        ax.text(0.02, y, lab, fontsize=10, color=INK2, transform=ax.transAxes, va="center")
        ax.text(0.98, y, val, fontsize=15 if lab.startswith("pass") else 12, color=INK, ha="right",
                fontweight="bold", transform=ax.transAxes, va="center")

    # 3. outcome breakdown
    ax = fig.add_subplot(gs[1, :2])
    reasons = collections.Counter(r["check"]["reason"].split(":")[0] for r in rs)
    labels = {"ok": "passed", "lean_error": "Lean error", "statement_changed": "changed the statement",
              "no_code_block": "no code block (mostly truncated)", "timeout": "Lean timeout (150 s)",
              "sorry": "sorry / admit", "bad_axioms": "forbidden axiom (native_decide etc.)",
              "axioms_unverified": "axioms unverified"}
    items = reasons.most_common()[::-1]
    names = [labels.get(k_, k_) for k_, _ in items]
    vals = [v for _, v in items]
    colors = [BLUE if k_ == "ok" else "#9c9c9c" for k_, _ in items]
    bars = ax.barh(names, vals, color=colors, height=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_width() + max(vals) * 0.01, b.get_y() + b.get_height() / 2, f"{v}  ({v / n:.0%})",
                va="center", fontsize=9, color=INK)
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_title("Outcome of each sample", loc="left", fontsize=10, color=INK)
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=0.8)

    # 4. completion length: passed vs failed
    ax = fig.add_subplot(gs[1, 2])
    cap = cfg["max_tokens"]
    bins = [i * cap / 16 for i in range(17)]
    ax.hist([[r["completion_tokens"] for r in rs if r["check"]["passed"]],
             [r["completion_tokens"] for r in rs if not r["check"]["passed"]]],
            bins=bins, color=[BLUE, ORANGE], label=["passed", "failed"], rwidth=0.9, stacked=True,
            edgecolor="white", linewidth=1)
    ax.set_ylabel("samples", fontsize=9, color=INK2)
    ax.set_xticks([0, cap / 4, cap / 2, 3 * cap / 4, cap], ["0", f"{cap // 4000}k", f"{cap // 2000}k",
                                                         f"{3 * cap // 4000}k", f"{cap // 1000}k cap"])
    ax.set_title("Completion length", loc="left", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=9)
    style(ax)

    out = run / "dashboard.png"
    tmp = run / ".dashboard.tmp.png"
    fig.savefig(tmp, bbox_inches="tight", facecolor="white")
    tmp.replace(out)
    plt.close(fig)
    return n, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--watch", type=int, default=0)
    a = ap.parse_args()
    run = HERE / a.run
    while True:
        res = render(run)
        if not a.watch:
            break
        if res and res[0] >= res[1]:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
