"""Charts and the results table for the Wordle benchmark. Reads bench_32k/logs, writes figures/ and results/.

    import figures as F
    games = F.load_games()                     # one row per game, every model, the 300 test words
    F.results_table(games)                     # also writes results/benchmark.csv
    F.win_vs_turns_cost(games)                 # figures/win_vs_turns.png
    F.guesses(games); F.openers(games)         # figures/guesses.png, figures/openers_bars.png
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import wordle_gym as W

HERE = Path(__file__).parent
OUT_DIR = HERE / "bench_32k"   # every game played from scratch at a 32k-token cap per move
FIG_DIR, RES_DIR = HERE / "figures", HERE / "results"

# Total parameters (MoE models: all experts), from each model's card
PARAMS = {"inkling-2-mini": "26B", "nemotron-lightning-3p5-30b-a3b": "32B", "nemotron-3p5-super-vl": "122B",
          "hy4-flash": "220B", "hy4p1-flash": "220B", "glm-5p3-flash": "320B", "minimax-m3": "428B",
          "kimi-k3p2-flash": "335B", "minimax-m3p1-flash": "428B", "inkling-2-small": "594B", "glm-5p4": "754B",
          "deepseek-v4p1-flash-1214": "755B", "minimax-m4": "2.75T", "kimi-k3p1-pro": "2.78T", "ember-1": "2.78T",
          "solver": "reference", "random": "reference"}
SMALL = ["inkling-2-mini", "nemotron-lightning-3p5-30b-a3b", "nemotron-3p5-super-vl", "hy4-flash", "hy4p1-flash",
         "glm-5p3-flash", "kimi-k3p2-flash", "minimax-m3", "minimax-m3p1-flash"]   # under 500B total params: the models on the small-model scatter
# Off the scatters (kept in the table and the other charts): most of its games end after two moves cut off at the
# 32k-token cap, so its "turns per game" measures forfeits, not efficient play
OFF_SCATTER = ["hy4p1-flash"]
HL = "kimi-k3p2-flash"   # highlighted on the scatter: bold label, bigger outlined dot
BLUE, GREY = "#257de0", "#9a9a9a"


def _capped(rec):
    """Moves that used the whole per-move token budget (the reply was cut off, usually mid-thought)."""
    cap = (rec.get("llm_kw") or {}).get("max_tokens", W.DEFAULT_MAX_TOKENS)
    return [(m.get("completion_tokens") or 0) >= cap for m in rec.get("moves", [])] if rec["player"] not in ("random", "solver") else []


def load_games(players=None, out_dir=OUT_DIR):
    """One row per finished game on the test words: outcome, turns, tokens, cost range, how it ended."""
    players = players or list(PARAMS)
    rows = []
    for p in players:
        for w in W.common_splits()["test"]:
            path = W.word_path(out_dir, p, w)
            if not W._finished(path):
                continue
            r = json.loads(path.read_text())
            capped = _capped(r)
            cost = W.game_cost(r) or (float("nan"), float("nan"))
            if r["won"]:
                end = str(r["guesses"])
            elif capped and capped[-1]:
                end = "lost: out of tokens"
            elif r.get("lost_on_invalid"):
                end = "lost: invalid move"
            else:
                end = "lost: 6 wrong guesses"
            valid = [m["guess"] for m in r["moves"] if m.get("valid")]
            rows.append({"player": p, "secret": w, "won": r["won"], "guesses": r["guesses"],
                         "turns": r["guesses"] + r["invalid"], "invalid": r["invalid"], "capped": sum(capped),
                         "cap": (r.get("llm_kw") or {}).get("max_tokens", W.DEFAULT_MAX_TOKENS),
                         "out_tokens": r.get("completion_tokens", 0), "in_tokens": r.get("prompt_tokens", 0),
                         "lo": cost[0], "hi": cost[1], "end": end,
                         "opener": (valid[0] if valid else "none").upper(),
                         "second": valid[1].upper() if len(valid) > 1 else None})
    return pd.DataFrame(rows)


def results_table(games, save=True):
    """Per model: win rate with 95% CI, turns, capped moves, output tokens, and cost per 1,000 games. Cost uses each
    request's token counts as the API reported them, cached prompt tokens at the cached price."""
    rows = []
    for p, g in games.groupby("player"):
        lo, hi = W.wilson(int(g.won.sum()), len(g))
        rows.append({"model": p, "params": PARAMS.get(p, "?"), "games": len(g), "win_rate": g.won.mean(),
                     "ci_lo": lo, "ci_hi": hi, "turns_per_game": g.turns.mean(),
                     "guesses_when_won": g[g.won].guesses.mean(), "capped_moves_per_game": g.capped.mean(),
                     "out_tokens_per_game": g.out_tokens.mean(),
                     "usd_per_1k_games": g.hi.mean() * 1000})
    t = pd.DataFrame(rows).sort_values(["win_rate", "turns_per_game"], ascending=[False, True]).reset_index(drop=True)
    if save:
        RES_DIR.mkdir(exist_ok=True)
        t.round(4).to_csv(RES_DIR / "benchmark.csv", index=False)
    return t


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color="#eee", lw=.8)
    ax.set_axisbelow(True)


def _pareto(ax, xs, ys, color="#f47230"):
    """Lower x and higher win rate are both better: keep points no other point beats on both; join with straight lines."""
    front, best = [], -1
    for x, y in sorted(zip(xs, ys)):
        if y > best:
            front.append((x, y))
            best = y
    ax.plot([x for x, _ in front], [y for _, y in front], color=color, lw=1.4, ls="--", zorder=1,
            label="Pareto \u201cFrontier\u201d")
    ax.legend(frameon=False, loc="lower right", fontsize=8)


BIG = "#8a5cc2"   # models of 500B and up, when shown


def win_vs_turns_cost(games, path=FIG_DIR / "win_vs_turns.png", all_models=False):
    """Left: win rate vs turns per game. Right: win rate vs cost per 1,000 games. Solver for reference.
    Default: models under 500B. all_models=True adds the big ones (purple) and writes figures/win_vs_turns_all.png."""
    if all_models and path == FIG_DIR / "win_vs_turns.png":
        path = FIG_DIR / "win_vs_turns_all.png"
    keep = [p for p in (SMALL if not all_models else [p for p in PARAMS if p != "random"]) if p not in OFF_SCATTER]
    keep += ["solver"]
    off = {p: games[games.player == p].won.mean() for p in OFF_SCATTER if (games.player == p).any()}
    color = lambda p: GREY if p == "solver" else (BLUE if p in SMALL else BIG)
    g = (games[games.player.isin(keep)].groupby("player")
         .agg(n=("won", "size"), win=("won", "mean"), turns=("turns", "mean"), lo=("lo", "mean"), hi=("hi", "mean"))
         .sort_values("win", ascending=False))
    g["cost"] = (g.lo + g.hi) / 2
    lab = lambda p, r: f"{p} ({PARAMS[p]})" + (f"  {int(r.n)}/300 so far" if r.n < 300 else "")
    mk = lambda p: (dict(s=150, color=BLUE, edgecolor="#0b2e59", linewidth=2.2, zorder=4) if p == HL
                    else dict(s=60, edgecolor="white", zorder=3))
    fw = lambda p: "bold" if p == HL else "normal"
    fs = lambda p: 8.6 if p == HL else 7.5

    title = ("Wordle, 300 test words, all models (blue: under 500B total params, purple: 500B and up)" if all_models
             else "Wordle, 300 test words, models under 500B total params")
    return _win_vs_all(g, path, mk, fw, fs, color, title, off)


def _billions(p):
    """'26B' -> 26, '2.75T' -> 2750; None for the scripted players."""
    v = PARAMS.get(p, "")
    return float(v[:-1]) * (1000 if v.endswith("T") else 1) if v[-1:] in ("B", "T") else None


def _win_vs_all(g, path, mk, fw, fs, color, title, off=None):
    """All-models variant, three panels stacked: win rate vs turns, vs cost, vs total parameters. Too many points to
    label in place, so each panel gets a label column outside its right edge, each label at its dot's height."""
    fig, axs = plt.subplots(3, 1, figsize=(12, 17), dpi=130, gridspec_kw=dict(hspace=0.32))
    a1, a2, a3 = axs
    g = g.assign(params=[_billions(p) for p in g.index])
    m_ = g.drop(index="solver", errors="ignore")
    order = g.sort_values(["win", "turns"], ascending=[False, True])
    lo_y = g.win.min() - 0.05
    ys, gap = [], (1.015 - lo_y) * 0.042   # labels at their dot's height, pushed down just enough not to overlap
    for w in order.win:
        ys.append(min(w, ys[-1] - gap) if ys else min(w, 1.01))
    panels = ((a1, "turns", 1, g, lambda r: f"{r.turns:.2f} turns"),
              (a2, "cost", 1000, m_[m_.cost.notna()], lambda r: f"${r.cost * 1000:.2f}"),
              (a3, "params", 1, m_, lambda r: ""))
    for ax, xcol, scale, pts, extra in panels:
        for p, r in pts.iterrows():
            ax.scatter(r[xcol] * scale, r.win, **{"color": color(p), **mk(p)})
        for y, (p, r) in zip(ys, order.iterrows()):
            if p not in pts.index:
                continue
            txt = f"{p} ({PARAMS[p]})  {extra(r)}".rstrip() + (f"  {int(r.n)}/300 so far" if r.n < 300 else "")
            ax.annotate(txt, (r[xcol] * scale, r.win), xytext=(1.03, y),
                        textcoords=("axes fraction", "data"), fontsize=fs(p), ha="left", va="center", fontweight=fw(p),
                        color="#555" if p == "solver" else "#222", annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color="#ccc", lw=.6, shrinkA=2, shrinkB=3))
        ok = pts[pts[xcol].notna()].drop(index="solver", errors="ignore")
        _pareto(ax, ok[xcol] * scale, ok.win)
        ax.set_ylim(lo_y, 1.015)
        ax.set_ylabel("win rate")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        _style(ax)
    a1.set_xlim(min(3.5, g.turns.min() - 0.1), max(5.25, g.turns.max() + 0.1))
    a1.set_xlabel("turns per game (every move, invalid ones included)")
    a1.set_title("Win rate vs turns per game", loc="left", fontsize=10.5)
    a2.set_xlim(0, m_.hi.max() * 1000 * 1.08)
    a2.xaxis.set_major_formatter(lambda v, _: f"${v:g}")
    a2.set_xlabel("cost per 1,000 games, USD (Fireworks serverless Standard prices)")
    a2.set_title("Win rate vs cost per game", loc="left", fontsize=10.5)
    a3.set_xscale("log")
    hi_p = m_.params.max()
    a3.set_xlim(15, 4500 if hi_p > 1000 else 700)
    ticks = [t for t in [20, 50, 100, 200, 500, 1000, 2000, 4000] if t <= (4500 if hi_p > 1000 else 700)]
    a3.set_xticks(ticks, [f"{t // 1000}T" if t >= 1000 else f"{t}B" for t in ticks])
    a3.minorticks_off()
    a3.set_xlabel("total parameters (log scale; MoE models count every expert)")
    a3.set_title("Win rate vs model size", loc="left", fontsize=10.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    unpriced = [p for p in m_.index if pd.isna(m_.cost[p])]
    notes = ["Cost: API-reported tokens at Fireworks serverless Standard prices, cached prompt tokens at the cached "
             "price. Reasoning effort low, up to 32k output tokens per move."]
    if unpriced:
        notes.append(f"No published price, so not on the cost panel: {', '.join(unpriced)}.")
    for p, w in (off or {}).items():
        notes.append(f"Not shown: {p} ({PARAMS[p]}), {w:.0%} wins; most games end after two moves cut off at 32k tokens.")
    fig.text(0.99, 0.008, "\n".join(notes), ha="right", va="bottom", fontsize=7, color="#777")
    fig.subplots_adjust(left=0.08, right=0.66, top=0.955, bottom=0.06)
    fig.savefig(path)
    return fig


def guesses(games, path=FIG_DIR / "guesses.png"):
    """One bar per model: share of games won in 1..6 guesses, then lost, split by how the game was lost."""
    ends = ["1", "2", "3", "4", "5", "6", "lost: 6 wrong guesses", "lost: invalid move", "lost: out of tokens"]
    h = pd.crosstab(games.player, games.end, normalize="index").reindex(columns=ends).fillna(0)
    exp = sum(int(c) * h[c] for c in ends[:6])
    h = h.assign(_w=h[ends[:6]].sum(axis=1), _g=exp).sort_values(["_w", "_g"], ascending=[False, True])[ends]
    greens = ["#0b5d1e", "#1f7a33", "#3a9a4c", "#66b86f", "#9cd39c", "#cde9c9"]
    colors = dict(zip(ends, greens + ["#b0b0b0", "#d9a0a0", "#e8665a"]))
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(h) + 1.5), dpi=130)
    left = [0.0] * len(h)
    for c in ends:
        v = h[c].values
        ax.barh(range(len(h)), v, left=left, color=colors[c], height=.72, edgecolor="white", linewidth=.6,
                label=f"won in {c}" if c.isdigit() else c)
        for i, (x, w) in enumerate(zip(left, v)):
            if w >= 0.06:
                ax.text(x + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=7.5,
                        color="white" if c in ("1", "2", "3", "lost: out of tokens") else "#222")
        left = [a + b for a, b in zip(left, v)]
    ax.set_yticks(range(len(h)), [f"{p} ({PARAMS.get(p, '?')})" for p in h.index], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, ncol=5, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8, handlelength=1.2)
    ax.set_title("How each game ended", loc="left", pad=40, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    return fig


def openers(games, path=FIG_DIR / "openers_bars.png", n_top=5):
    """First valid guess: share of each model's games, top openers across all models plus 'other'."""
    g = games[~games.player.isin(["random", "solver"])]
    top = [w for w, _ in collections.Counter(g.opener).most_common(n_top)]
    col = dict(zip(top, ["#257de0", "#f47230", "#00b894", "#9c6ade", "#e8b100"]))
    s = pd.crosstab(g.player, g.opener.where(g.opener.isin(top), "other"), normalize="index")
    s = s.reindex(columns=top + ["other"]).fillna(0).sort_values(top[0], ascending=False)
    fig, ax = plt.subplots(figsize=(10, 0.43 * len(s) + 1.4), dpi=130)
    left = [0.0] * len(s)
    for w in s.columns:
        v = s[w].values
        ax.barh(range(len(s)), v, left=left, color=col.get(w, "#c9c9c9"), height=.72, edgecolor="white", lw=.8, label=w)
        for i, (x, a) in enumerate(zip(left, v)):
            if a >= .06:
                ax.text(x + a / 2, i, f"{a:.0%}", ha="center", va="center", fontsize=7.5,
                        color="white" if w == top[0] else "#222")
        left = [a + b for a, b in zip(left, v)]
    ax.set_yticks(range(len(s)), s.index, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(frameon=False, ncol=n_top + 1, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("First guess: share of each model's 300 games", loc="left", pad=24, fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    return fig


def _solver_turns(args):
    word, n_runs, pool = args
    gs = [W.play("solver", 50_000 + k, secret=word, pool=pool) for k in range(n_runs)]
    return word, sum(g["guesses"] if g["won"] else 7 for g in gs) / n_runs


def solver_difficulty(n_runs=40, workers=8, path=RES_DIR / "difficulty.csv", refresh=False):
    """Difficulty of each test word, independent of every model: the pool-aware solver's mean guesses over n_runs
    games (a loss counts as 7). It picks at random among the words still consistent with the feedback, so many
    runs are averaged. Tiers are thirds of the 300 words: easy, medium, hard. Free; about a minute; cached."""
    from concurrent.futures import ProcessPoolExecutor
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col="secret")
    sp = W.common_splits()
    pool = sp["train"] + sp["val"] + sp["test"]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_solver_turns, [(w, n_runs, pool) for w in sp["test"]]))
    d = pd.DataFrame(rows, columns=["secret", "solver_guesses"]).set_index("secret")
    d["tier"] = pd.qcut(d.solver_guesses.rank(method="first"), 3, labels=["easy", "medium", "hard"])
    RES_DIR.mkdir(exist_ok=True)
    d.round(3).to_csv(path)
    return d


def by_tier(games, difficulty):
    """Win rate per model in each solver-difficulty tier (columns easy / medium / hard), best overall first."""
    g = games.merge(difficulty[["tier"]], left_on="secret", right_index=True)
    t = g.pivot_table(index="player", columns="tier", values="won", aggfunc="mean", observed=False)
    t = t[["easy", "medium", "hard"]]
    t["all"] = g.groupby("player").won.mean()
    return t.sort_values("all", ascending=False)


def difficulty_chart(games, difficulty, path=FIG_DIR / "by_difficulty.png"):
    """One row per model: win rate on the solver's easy, medium and hard thirds of the test words, joined by a line.
    Sorted by overall win rate; the gap from easy to hard shows how much a model leans on easy letter patterns."""
    t = by_tier(games[~games.player.isin(["random"])], difficulty)
    n = games.groupby("player").size()
    cols = {"easy": "#7fc8a9", "medium": "#e8b100", "hard": "#d1495b"}
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(t) + 1.6), dpi=130)
    for i, (p, r) in enumerate(t.iterrows()):
        ax.plot([r.min(), r[["easy", "medium", "hard"]].max()], [i, i], color="#ddd", lw=2.2, zorder=1)
        for (tier, c), dy in zip(cols.items(), (-0.17, 0, 0.17)):   # small offsets so ties stay visible
            ax.scatter(r[tier], i + dy, s=110 if p == HL else 60, color=c, edgecolor="#0b2e59" if p == HL else "white",
                       linewidth=1.8 if p == HL else 0.8, zorder=3, label=tier if i == 0 else None)
    labels = [f"{p} ({PARAMS.get(p, '?')})" + (f"  {n[p]}/300 so far" if n.get(p, 300) < 300 else "") for p in t.index]
    ax.set_yticks(range(len(t)), labels, fontsize=8.5)
    for lab, p in zip(ax.get_yticklabels(), t.index):
        lab.set_fontweight("bold" if p == HL else "normal")
        lab.set_color("#555" if p == "solver" else ("#5b3d8f" if p not in SMALL and p != "solver" else "#222"))
    ax.invert_yaxis()
    ax.set_xlim(max(0, t.values.min() - 0.05), 1.01)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("win rate on that third of the 300 test words")
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=8.5, title=None)
    ax.set_title("Win rate by word difficulty", loc="left", pad=26, fontsize=11)
    fig.text(0.99, 0.01, "Difficulty from the solver alone: its mean guesses over 40 games per word; each tier is a third of "
             "the 300 test words.", ha="right", fontsize=7, color="#777")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#eee", lw=.8)
    ax.set_axisbelow(True)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path)
    return fig


def preview(games, path=FIG_DIR / "preview.png"):
    """Thumbnail for the repo's root README: win rate vs cost, every priced model, a few labels, readable at 320px."""
    g = (games[~games.player.isin(["random", "solver"] + OFF_SCATTER)].groupby("player")
         .agg(win=("won", "mean"), cost=("hi", "mean")).dropna())
    g["cost"] *= 1000
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=110)
    for p, r in g.iterrows():
        hl = p == HL
        ax.scatter(r.cost, r.win, s=260 if hl else 90, color=BLUE if p in SMALL else BIG, zorder=3,
                   edgecolor="#0b2e59" if hl else "white", linewidth=2.5 if hl else 1)
    for p, dx, dy, ha in ((HL, 1.2, -0.035, "left"), ("deepseek-v4p1-flash-1214", 1.5, 0.018, "left"),
                          ("minimax-m3", 0, -0.045, "right")):
        if p in g.index:
            name = {"kimi-k3p2-flash": "Kimi K3.2 Flash", "deepseek-v4p1-flash-1214": "DeepSeek V4.1 Flash",
                    "ember-1": "Ember-1", "minimax-m3": "MiniMax M3"}[p]
            ax.annotate(f"{name}  ${g.cost[p]:.2f}", (g.cost[p] + dx, g.win[p] + dy), fontsize=12, ha=ha,
                        fontweight="bold" if p == HL else "normal")
    ax.set_xlim(0, g.cost.max() * 1.08)
    ax.set_ylim(g.win.min() - 0.08, 1.04)
    ax.xaxis.set_major_formatter(lambda v, _: f"${v:g}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.tick_params(labelsize=11)
    ax.set_xlabel("cost per 1,000 games", fontsize=12)
    ax.set_ylabel("Wordle win rate", fontsize=12)
    ax.annotate("purple: 500B+ params", (0.98, 0.03), xycoords="axes fraction", ha="right", fontsize=10, color=BIG)
    ax.set_title("Wordle: win rate vs cost, 14 open models", loc="left", fontsize=14)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    return fig


def all_figures(out_dir=OUT_DIR):
    FIG_DIR.mkdir(exist_ok=True)
    games = load_games(out_dir=out_dir)
    t = results_table(games)
    for f in (win_vs_turns_cost, guesses, openers):
        plt.close(f(games))
    plt.close(win_vs_turns_cost(games, all_models=True))
    plt.close(difficulty_chart(games, solver_difficulty()))
    plt.close(preview(games))
    return games, t


if __name__ == "__main__":
    _, t = all_figures()
    print(t.round(3).to_string())
