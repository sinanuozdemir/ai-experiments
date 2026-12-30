"""Pass@k curves over judge thresholds.

A drawing passes at threshold t on a criterion if its Sonnet score >= t.
"all" requires every criterion >= t. Uncompiled (or unjudged) drawings fail.
pass@k per pose uses the unbiased estimator 1 - C(n-c, k) / C(n, k), then is
averaged over poses.

    python pass_curves.py runs/val-base-mini runs/test-base-mini
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

from judge import CRITERIA

METRICS = (*CRITERIA, "all", "mean")


def passes(rec: dict, metric: str, t: int) -> bool:
    j = rec.get("judge")
    if not rec["compiled"] or not j:
        return False
    if metric == "all":
        return all(j[c] >= t for c in CRITERIA)
    if metric == "mean":
        return sum(j[c] for c in CRITERIA) / len(CRITERIA) >= t
    return j[metric] >= t


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def pass_pow_k(n: int, c: int, k: int) -> float:
    """pass^k: probability that k samples drawn without replacement all pass."""
    return comb(c, k) / comb(n, k) if c >= k else 0.0


def curves(run: Path) -> dict:
    recs = [json.loads(l) for l in (run / "results.jsonl").read_text().splitlines()]
    by_pose: dict[str, list[dict]] = {}
    for r in recs:
        by_pose.setdefault(r["pose_id"], []).append(r)
    n = min(len(v) for v in by_pose.values())
    out: dict = {"run": run.name, "n_poses": len(by_pose), "samples_per_pose": n, "curves": {}, "pow_curves": {}}
    for m in METRICS:
        out["curves"][m] = {}
        out["pow_curves"][m] = {}
        for k in range(1, n + 1):
            row = []
            for t in range(1, 11):
                vals = [pass_at_k(len(rs), sum(passes(r, m, t) for r in rs), k) for rs in by_pose.values()]
                row.append(sum(vals) / len(vals))
            out["curves"][m][k] = row
            out["pow_curves"][m][k] = [
                sum(pass_pow_k(len(rs), sum(passes(r, m, t) for r in rs), k) for rs in by_pose.values()) / len(by_pose)
                for t in range(1, 11)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--plot", type=Path, default=Path("figures/pass_curves_base.png"))
    args = ap.parse_args()
    for run in args.runs:
        c = curves(run)
        (run / "pass_curves.json").write_text(json.dumps(c, indent=2))
        print(f"\n== {c['run']}  ({c['n_poses']} poses x {c['samples_per_pose']})")
        print("pass@1 by threshold t (score >= t)")
        print(f"{'metric':<12}" + "".join(f"{t:>6}" for t in range(1, 11)))
        for m in METRICS:
            print(f"{m:<12}" + "".join(f"{v:>6.2f}" for v in c["curves"][m][1]))
        print("\n'all' criteria >= t, pass@k")
        for k, row in c["curves"]["all"].items():
            print(f"{'k=' + str(k):<12}" + "".join(f"{v:>6.2f}" for v in row))
    plot(args.runs, args.plot)
    plot_k(args.runs[0], "all", args.plot.with_name(args.plot.stem + "_by_k.png"))




def plot(runs: list[Path], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = [json.loads((r / "pass_curves.json").read_text()) for r in runs]
    colors = {"anatomy": "#2a78b5", "pose_match": "#e07a1f", "gesture": "#2f9e5b",
              "human_made": "#8e5cc2", "all": "#1d1c1a"}
    ts = list(range(1, 11))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    for d, style in zip(data, ["-", "--"]):
        for m, col in colors.items():
            ax.plot(ts, d["curves"][m]["1"], style, color=col, lw=2.2 if m == "all" else 1.6,
                    label=m.replace("_", " ") + (" (all ≥ t)" if m == "all" else "") if style == "-" else None)
    ax.set_title(f"pass@1 vs threshold  (solid {data[0]['run']}, dashed {data[1]['run'] if len(data) > 1 else ''})", fontsize=10)
    ax2 = axes[1]
    d = data[0]
    for k, alpha in zip(["1", "2", "3", "4"], [1.0, 0.75, 0.55, 0.38]):
        ax2.plot(ts, d["curves"]["all"][k], "-o", ms=3, color="#1d1c1a", alpha=alpha, label=f"pass@{k}")
    ax2.set_title(f"all four criteria ≥ t, pass@k ({d['run']})", fontsize=10)
    for a in axes:
        a.set_xticks(ts); a.set_xlabel("threshold t (Sonnet score ≥ t)"); a.set_ylim(-0.02, 1.02)
        a.set_ylabel("fraction of poses passing"); a.grid(alpha=0.25); a.legend(fontsize=8, frameon=False)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"-> {out}")


def plot_k(run: Path, metric: str, out: Path, thresholds=(3, 4, 5, 6)) -> None:
    """x = k, y = rate; solid pass@k and dashed pass^k, one color per threshold."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = json.loads((run / "pass_curves.json").read_text())
    ks = sorted(int(k) for k in d["curves"][metric])
    fig, ax = plt.subplots(figsize=(9.5, 5))
    cmap = plt.get_cmap("viridis")
    for i, t in enumerate(thresholds):
        col = cmap(i / max(1, len(thresholds) - 1) * 0.9)
        at = [d["curves"][metric][str(k)][t - 1] for k in ks]
        pw = [d["pow_curves"][metric][str(k)][t - 1] for k in ks]
        ax.plot(ks, at, "-o", color=col, lw=2, ms=4, label=f"≥ {t}  pass@k")
        ax.plot(ks, pw, "--o", color=col, lw=2, ms=4, mfc="white", label=f"≥ {t}  pass^k")
        for y in (at[-1], pw[-1]):
            ax.annotate(f"{y:.2f}", (ks[-1], y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set_xticks(ks)
    ax.set_xlabel("k (samples per pose)")
    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel("rate (fraction of poses)")
    what = "all four criteria" if metric == "all" else metric.replace("_", " ")
    ax.set_title(f"{d['run']}: {what} ≥ threshold. Solid pass@k (any of k passes), dashed pass^k (all k pass)",
                 fontsize=9.5)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.06, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"-> {out}")


if __name__ == "__main__":
    main()


def plot_models(runs: list[tuple[Path, str]], out: Path, thresholds=(4, 5), metric: str = "all") -> None:
    """Compare models: one panel per threshold, one color per model; solid pass@k, dashed pass^k."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = ["#c2185b", "#2a78b5", "#e07a1f", "#2f9e5b", "#8e5cc2", "#777777"]
    fig, axes = plt.subplots(1, len(thresholds), figsize=(6.2 * len(thresholds) + 2.6, 4.8), sharey=True, squeeze=False)
    for (run, label), col in zip(runs, cols):
        d = json.loads((run / "pass_curves.json").read_text())
        ks = sorted(int(k) for k in d["curves"][metric])
        for ax, t in zip(axes[0], thresholds):
            at = [d["curves"][metric][str(k)][t - 1] for k in ks]
            pw = [d["pow_curves"][metric][str(k)][t - 1] for k in ks]
            ax.plot(ks, at, "-o", color=col, lw=2, ms=3.5, label=f"{label} pass@k")
            ax.plot(ks, pw, "--o", color=col, lw=2, ms=3.5, mfc="white", label=f"{label} pass^k")
            for y in (at[-1], pw[-1]):
                ax.annotate(f"{y:.2f}", (ks[-1], y), xytext=(6, 0), textcoords="offset points", va="center",
                            fontsize=8, color=col)
    what = "all four criteria" if metric == "all" else metric.replace("_", " ")
    for ax, t in zip(axes[0], thresholds):
        ax.set_title(f"{what} ≥ {t}. Solid pass@k, dashed pass^k", fontsize=9.5)
        ax.set_xlabel("k (samples per pose)")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("rate (fraction of poses)")
    axes[0][-1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.08, 1.0))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"-> {out}")
