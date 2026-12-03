"""Figures for the hot-hand analysis. Run after the four analysis scripts:

    python hot_hand_analysis.py && python hot_hand_exact.py
    python hot_hand_players.py && python hot_hand_markov.py
    python hot_hand_figures.py

Writes PNGs to hot_hand_work/figures/.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "hot_hand_work"
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)

# Palette: first three categorical slots (validated all-pairs, light mode).
# Two sit below 3:1 contrast, so every series also gets its own marker shape
# and a legend / direct label.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#b3b3b3"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "DejaVu Sans", "font.size": 10.5,
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": NEUTRAL, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 30,
    "legend.frameon": False, "legend.fontsize": 10,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})

PP = 100  # proportions -> percentage points


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, color=TEXT2, fontsize=10, va="bottom")


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("wrote", FIG / name)


results = json.loads((OUT / "results.json").read_text())
rows = pd.DataFrame(results["rows"])
exact = json.loads((OUT / "exact_results.json").read_text())
players = pd.read_csv(OUT / "player_results.csv")
markov = json.loads((OUT / "markov_results.json").read_text())
nulls = np.load(OUT / "null_draws.npz")


# 1. Raw vs ability-adjusted effect, every context ------------------------------
def fig_contexts():
    d = rows.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    ax.axvline(0, color=TEXT2, lw=1)
    off = 0.22
    # Null 95% band, shifted onto the adjusted estimate, as an interval.
    for name, colour, marker, dy in [("season", ORANGE, "s", 0), ("game", AQUA, "D", -off)]:
        lo = (d["raw"] - d[f"{name}_null_hi"]) * PP
        hi = (d["raw"] - d[f"{name}_null_lo"]) * PP
        ax.hlines(y + dy, lo, hi, color=colour, lw=2, alpha=0.55)
        ax.plot(d[f"{name}_adjusted"] * PP, y + dy, marker, color=colour, ms=7,
                mec="white", mew=1.2, ls="none",
                label=f"Adjusted, same player & {name}  (95% band)")
    ax.plot(d["raw"] * PP, y + off, "o", color=BLUE, ms=7.5, mec="white", mew=1.2,
            ls="none", label="Raw gap (no adjustment)")
    ax.set_yticks(y, d["context"])
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("P(make | previous make) − P(make | previous miss), percentage points")
    ax.set_title("The raw hot-hand gap mostly disappears once shooter ability is controlled")
    subtitle(ax, "NBA regular-season free throws, 2022-23 to 2024-25 · 159,143 attempts · 999 permutations per null")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.09), ncol=3, fontsize=9.5)
    save(fig, "1_effects_by_context.png")


# 2. Headline test: permutation null vs observed --------------------------------
def fig_null():
    labels = list(nulls["labels"])
    i = labels.index("Within: 1 to 2 (two-shot)")
    obs = float(nulls["observed"][i]) * PP
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, name, colour, title in [
        (axes[0], "season", ORANGE, "Shuffle within player-season"),
        (axes[1], "game", AQUA, "Shuffle within player-game"),
    ]:
        draws = nulls[name][:, i] * PP
        ax.set_xlim(min(draws.min(), obs) - 0.15, max(draws.max(), obs) + 0.15)
        ax.hist(draws, bins=40, color=colour, alpha=0.85, edgecolor="white", linewidth=0.6)
        ax.axvline(obs, color=BLUE, lw=2)
        top = ax.get_ylim()[1] * 1.12; ax.set_ylim(0, top)
        e = exact[name]
        ax.annotate(f"observed {obs:.2f} pp", (obs, top * 0.92), xytext=(-8, 0),
                    textcoords="offset points", ha="right", color=TEXT, fontsize=10,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
        ax.set_title(title, fontsize=12, pad=20)
        ax.text(0, 1.015, f"adjusted effect {e['adjusted'] * PP:+.2f} pp · exact p = {e['p']:.4f}",
                transform=ax.transAxes, color=TEXT2, fontsize=10, va="bottom")
        ax.set_xlabel("Gap expected with no hot hand (pp)")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Permutations")
    fig.suptitle(f"Two-shot trips: is the observed {obs:.1f} pp gap bigger than ability alone explains?",
                 x=0.06, ha="left", fontweight="bold", fontsize=13, y=1.12)
    fig.text(0.06, 1.05, "Season-level shuffle leaves a small real gap; game-level shuffle explains it entirely.",
             color=TEXT2, fontsize=10)
    save(fig, "2_null_distributions.png")


# 3. Per-player funnel plot -----------------------------------------------------
def fig_players():
    d = players.copy()
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    n = np.linspace(d.pairs.min() * 0.95, d.pairs.max() * 1.05, 200)
    p, share_make = 0.78, d.first_make.sum() / d.pairs.sum()
    se = np.sqrt(p * (1 - p) * (1 / (n * share_make) + 1 / (n * (1 - share_make)))) * PP
    ax.fill_between(n, -1.96 * se, 1.96 * se, color=GRID, alpha=0.7, lw=0,
                    label="95% range expected by chance (approx.)")
    ax.axhline(0, color=TEXT2, lw=1)
    sig = d.game_p < 0.05
    ax.scatter(d.pairs[~sig], d.game_adjusted[~sig] * PP, s=42, color=BLUE, edgecolor="white",
               lw=0.8, label="Player (game-adjusted)", zorder=3)
    ax.scatter(d.pairs[sig], d.game_adjusted[sig] * PP, s=52, marker="D", color=ORANGE,
               edgecolor="white", lw=0.8, label="Uncorrected p < 0.05 (none survive FDR)", zorder=3)
    lab = pd.concat([d.nlargest(2, "game_adjusted"), d.nsmallest(3, "game_adjusted"),
                     d.nlargest(2, "pairs")]).drop_duplicates("player").sort_values("pairs")
    placed = []
    for _, r in lab.iterrows():
        x, yv = r.pairs, r.game_adjusted * PP
        # Put the label on the left when a neighbour already sits to the right,
        # or when the point is near the right edge.
        # Right edge -> label to the left; crowded by an earlier label -> drop below.
        left = x > 900
        below = any(abs(x - px) < 150 and abs(yv - py) < 1.5 for px, py in placed)
        ax.annotate(r.player, (x, yv), xytext=(-7 if left else 7, -14 if below else 4),
                    textcoords="offset points",
                    ha="right" if left else "left", fontsize=9, color=TEXT)
        placed.append((x, yv))
    ax.set_xlabel("Two-shot trips (sample size)")
    ax.set_ylabel("Game-adjusted hot-hand effect (pp)")
    ax.set_title("No individual player shows a reliable hot hand")
    subtitle(ax, f"{len(d)} players with ≥200 two-shot trips · smallest Benjamini-Hochberg q = "
                 f"{d.game_q.min():.2f} (game) / {d.season_q.min():.2f} (season)")
    ax.legend(loc="upper right")
    save(fig, "3_players_funnel.png")


# 4. Three-shot sequences: observed vs models -----------------------------------
def fig_markov():
    s = pd.DataFrame(markov["sequences"])
    total = markov["triple_count"]
    s["label"] = s.sequence.str.replace("F", "✗").str.replace("M", "✓")
    s = s.sort_values(["makes", "sequence"]).reset_index(drop=True)
    y = np.arange(len(s))[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    for col, colour, marker, lab, dy in [
        ("independent", ORANGE, "s", "Expected: shots independent", 0.18),
        ("markov", AQUA, "D", "Expected: depends on previous shot", -0.18),
    ]:
        ax.plot(s[col] * total, y + dy, marker, color=colour, ms=7, mec="white", mew=1, ls="none", label=lab)
    ax.plot(s.observed * total, y, "o", color=BLUE, ms=8.5, mec="white", mew=1.2, ls="none",
            label="Observed", zorder=4)
    for yi, (_, r) in zip(y, s.iterrows()):
        ax.annotate(f"{round(r.observed * total):,}", (r.observed * total, yi), xytext=(9, -4),
                    textcoords="offset points", fontsize=9, color=TEXT)
    ax.set_xscale("log")
    ax.set_xticks([10, 30, 100, 300, 1000], ["10", "30", "100", "300", "1,000"])
    ax.set_yticks(y, s.label, fontsize=12)
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Number of three-shot trips (log scale)")
    ax.set_title("Three-shot trips: the sequences look close to independent")
    subtitle(ax, f"{total:,} trips · ✓ = make, ✗ = miss · pooled across players, so ability differences inflate ✓✓✓ and ✗✗✗")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=9.5)
    save(fig, "4_three_shot_sequences.png")


# 5. Out-of-sample prediction ---------------------------------------------------
def fig_prediction():
    pred = {r["model"]: r for r in results["prediction"]}
    mk = markov["prediction"]
    pairs = [
        ("Logistic regression", pred["independent"]["log_loss"], pred["history"]["log_loss"]),
        ("Smoothed count model", mk["independent"]["log_loss"], mk["markov"]["log_loss"]),
    ]
    fig, ax = plt.subplots(figsize=(9.5, 3.0))
    y = np.arange(len(pairs))[::-1]
    deltas = [(h - i) / i * 100 for _, i, h in pairs]
    colours = [BLUE if dlt < 0 else ORANGE for dlt in deltas]
    ax.barh(y, deltas, height=0.3, color=colours)
    ax.axvline(0, color=TEXT2, lw=1)
    for yi, dlt, (name, i, h) in zip(y, deltas, pairs):
        ax.annotate(f"{dlt:+.2f}%  ({i:.4f} → {h:.4f})", (dlt, yi),
                    xytext=(8 if dlt >= 0 else -8, 0), textcoords="offset points",
                    ha="left" if dlt >= 0 else "right", va="center", fontsize=10, color=TEXT)
    ax.set_yticks(y, [p[0] for p in pairs])
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    ax.grid(axis="y", visible=False)
    lim = max(abs(v) for v in deltas) * 2.6
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Change in log-loss from adding the previous shot (%; negative = better)")
    ax.set_title("Knowing the last shot barely helps predict the next one")
    subtitle(ax, f"Trained on 2022-23 and 2023-24, tested on 2024-25 ({pred['history']['n']:,} free throws)")
    save(fig, "5_prediction.png")


for fn in (fig_contexts, fig_null, fig_players, fig_markov, fig_prediction):
    fn()
