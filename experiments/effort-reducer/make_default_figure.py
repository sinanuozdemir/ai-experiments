"""Draw the README's default-to-default comparison from the committed report JSONs.

Offline and free: reads eval_artifacts_v2/ (Muse Glimmer), eval_artifacts_glm53f/ (GLM 5.3 Flash)
and eval_artifacts_inkling2s/ (Inkling 2 Small), skipping any model whose reports are not there yet,
and writes figures/default_to_default.png.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
MODELS = [("Muse Glimmer 30B", "eval_artifacts_v2", "#3274a1"),
          ("GLM 5.3 Flash", "eval_artifacts_glm53f", "#e1812c"),
          ("Inkling 2 Small", "eval_artifacts_inkling2s", "#3a923a")]
SLICES = [("Held-out\n(AIME 2024 + HumanEval)", "report.json"),
          ("MuSR murder mysteries", "musr_murder_report.json")]


def default_row(path):
    rows = json.loads(path.read_text())["results"]
    return next(r for r in rows if r["reference"] == "base-default"
                and r["candidate"] == "tuned-default" and r.get("family", "heldout") == "heldout")


SLICES_FILES = [report for _, report in SLICES]
MODELS = [m for m in MODELS if all((ROOT / m[1] / f).exists() for f in SLICES_FILES)]

fig, (ax_cut, ax_acc) = plt.subplots(1, 2, figsize=(12, 4.6))
width = 0.8 / len(MODELS)
for m, (label, folder, color) in enumerate(MODELS):
    cuts, cut_err, accs, acc_err = [], [[], []], [], [[], []]
    for _, report in SLICES:
        r = default_row(ROOT / folder / report)
        red = r["reduction"]
        cuts.append(100 * red["pct_reduction"])
        cut_err[0].append(100 * (red["pct_reduction"] - red["lo"]))
        cut_err[1].append(100 * (red["hi"] - red["pct_reduction"]))
        accs.append(100 * r["accuracy_delta"])
        acc_err[0].append(100 * (r["accuracy_delta"] - r["accuracy_lo"]))
        acc_err[1].append(100 * (r["accuracy_hi"] - r["accuracy_delta"]))
    x = [i + (m - (len(MODELS) - 1) / 2) * width for i in range(len(SLICES))]
    bars = ax_cut.bar(x, cuts, width, yerr=cut_err, capsize=5, color=color, label=label)
    ax_cut.bar_label(bars, labels=[f"{v:.1f}%" for v in cuts], padding=14, fontsize=9)
    bars = ax_acc.bar(x, accs, width, yerr=acc_err, capsize=5, color=color, label=label)
    ax_acc.bar_label(bars, labels=[f"{v:+.1f}" for v in accs], padding=14, fontsize=9)

for ax in (ax_cut, ax_acc):
    ax.set_xticks(range(len(SLICES)), [s for s, _ in SLICES])
    ax.axhline(0, color="black", linewidth=1)
    ax.grid(axis="y", alpha=0.25)
ax_cut.set_title("Reasoning tokens saved (higher is cheaper)")
ax_cut.set_ylabel("fewer reasoning tokens (%)")
ax_cut.set_ylim(0, 85)
ax_cut.legend(loc="upper left")
ax_acc.axhline(-2, color="#c03d3e", linestyle="--")
ax_acc.text(1.62, -2.35, "−2 pt margin", color="#c03d3e", ha="right", va="top", fontsize=9)
ax_acc.set_title("Accuracy change (tuned minus base)")
ax_acc.set_ylabel("percentage points")
ax_acc.set_ylim(-7, 15)
fig.suptitle("Default effort, tuned vs base, on benchmarks never used for training (95% paired bootstrap CI)")
fig.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True)
fig.savefig(ROOT / "figures" / "default_to_default.png", dpi=160, bbox_inches="tight")
print("wrote figures/default_to_default.png")
