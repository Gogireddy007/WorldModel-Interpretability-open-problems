"""Plot P43 near-6% pair-budget recovery from committed per-seed curves.

Run from the repository root:
    python experiments/controlled_scaling/plot_scaling_figure.py
Requires matplotlib and numpy. Outputs PNG and SVG beside this script.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
WIDTHS = (32, 64, 128)
SEEDS = (42, 43, 44, 45, 46)
BUDGETS = {32: 28, 64: 120, 128: 496}
HORIZONS = (1, 5, 10, 20)

def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))

def metric(rows, horizon, budget, method, column):
    matches = [float(r[column]) for r in rows
               if int(r["horizon"]) == horizon
               and int(r["budget"]) == budget
               and r["method"] == method]
    if len(matches) != 1:
        raise ValueError(f"Expected one row: horizon={horizon}, budget={budget}, method={method}")
    return matches[0]

def summarize():
    by_width = {}
    for width in WIDTHS:
        samples = []
        for seed in SEEDS:
            rows = read_rows(RESULTS / f"w{width}_s{seed}_curves.csv")
            values = []
            for horizon in HORIZONS:
                budget = BUDGETS[width]
                values.append([
                    metric(rows, horizon, budget, "mixed_gradient", "recall_pct"),
                    metric(rows, horizon, budget, "clique", "recall_pct"),
                    metric(rows, horizon, budget, "mixed_gradient", "coverage_pct"),
                    metric(rows, horizon, budget, "oracle", "coverage_pct"),
                ])
            samples.append(np.mean(values, axis=0))
        by_width[width] = np.asarray(samples)
    return by_width

def main():
    data = summarize()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "axes.titlesize": 10.5, "axes.labelsize": 9.5,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.65))
    panels = [
        (axes[0], "(a) Top-20 interaction recall",
         [(0, "Mixed-gradient"), (1, "Clique baseline")], 110, 20),
        (axes[1], "(b) Total interaction magnitude recovered",
         [(2, "Mixed-gradient"), (3, "Oracle upper bound")], 60, 10),
    ]
    for ax, title, series, upper, step in panels:
        ax.set_title(title, loc="left", fontweight="semibold", pad=10)
        for j, (index, label) in enumerate(series):
            x = np.arange(len(WIDTHS)) + (j - 0.5) * 0.34
            means = [np.mean(data[w][:, index]) for w in WIDTHS]
            sds = [np.std(data[w][:, index], ddof=1) for w in WIDTHS]
            color = ("#24658A", "#C87931")[j]
            ax.bar(x, means, width=0.32, color=color,
                   hatch="///" if j else "", edgecolor="#2D2D2D",
                   linewidth=0.55, label=label, zorder=3)
            ax.errorbar(x, means, yerr=sds, fmt="none",
                        ecolor="#242424", elinewidth=0.9,
                        capsize=3, capthick=0.9, zorder=4)
        ax.set_xticks(range(len(WIDTHS)), [str(w) for w in WIDTHS])
        ax.set_xlabel("Latent width")
        ax.set_ylabel("Percent (%)")
        ax.set_ylim(0, upper)
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.grid(axis="y", alpha=0.17, linewidth=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21),
                  ncol=2, frameon=False, fontsize=8.5, handlelength=2)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.92,
                        bottom=0.26, wspace=0.25)
    for suffix in ("png", "svg"):
        fig.savefig(ROOT / f"p43_scaling_results_final.{suffix}",
                    dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

if __name__ == "__main__":
    main()
