"""Pass curves for a run: x = k, y = fraction of problems.

Solid pass@k (any of k samples passes), dashed pass^k (all k pass), one color per
token cap. A shorter cap is applied after the fact: a sample longer than the cap
counts as a fail. Usage: python pass_curves.py runs/test_base_128k --caps 131072
"""
import argparse
import json
from collections import defaultdict
from math import comb
from pathlib import Path


def curves(samples, cap):
    by = defaultdict(list)
    for s in samples:
        ok = bool(s["check"]["passed"]) and s["completion_tokens"] <= cap
        by[s["name"]].append(ok)
    n = min(len(v) for v in by.values())
    ks = list(range(1, n + 1))
    at, pw = [], []
    for k in ks:
        a = p = 0.0
        for v in by.values():
            nn, c = len(v), sum(v)
            a += 1 - comb(nn - c, k) / comb(nn, k)
            p += comb(c, k) / comb(nn, k)
        at.append(a / len(by))
        pw.append(p / len(by))
    return ks, at, pw, len(by)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--caps", type=int, nargs="+", default=[32768, 16384, 8192])
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    samples = [json.loads(l) for l in open(args.run / "samples.jsonl")]
    cfg = json.loads((args.run / "config.json").read_text())
    fig, ax = plt.subplots(figsize=(9.5, 5))
    cmap = plt.get_cmap("viridis")
    out, ends = {}, []
    for i, cap in enumerate(args.caps):
        col = cmap(i / max(1, len(args.caps) - 1) * 0.9)
        ks, at, pw, n_items = curves(samples, cap)
        out[cap] = {"k": ks, "pass_at_k": at, "pass_pow_k": pw}
        lab = f"{cap // 1024}k cap"
        ax.plot(ks, at, "-o", color=col, lw=2, ms=5, label=f"{lab}  pass@k")
        ax.plot(ks, pw, "--o", color=col, lw=2, ms=5, mfc="white", label=f"{lab}  pass^k")
        ends.extend([at[-1], pw[-1]])
    placed = []  # spread end labels so close values don't overlap
    for y in sorted(ends):
        ly = max(y, placed[-1] + 0.03) if placed else y
        placed.append(ly)
        ax.annotate(f"{y:.2f}", (ks[-1], y), xytext=(ks[-1] + 0.08, ly), textcoords="data",
                    va="center", fontsize=8)
    ax.set_xticks(ks)
    ax.set_xlabel("k (samples per problem)")
    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel(f"rate (fraction of {n_items} problems)")
    ax.set_title(f"Qwen 3.8 27B base, miniF2F-v2s {cfg.get('split', 'test')}, effort {cfg.get('effort', 'low')}: "
                 f"{max(args.caps) // 1024}k token cap, pass = Lean proof verified.\n"
                 f"Solid pass@k (any of k passes), dashed pass^k (all k pass)."
                 + (" Shorter caps applied after the fact." if len(args.caps) > 1 else ""), fontsize=9.5)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.06, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.run / "pass_curves.png", dpi=150)
    (args.run / "pass_curves.json").write_text(json.dumps(out, indent=1))
    for cap, d in out.items():
        print(cap, "pass@k", [round(x, 3) for x in d["pass_at_k"]], "pass^k", [round(x, 3) for x in d["pass_pow_k"]])


if __name__ == "__main__":
    main()
