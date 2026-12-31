"""Turn results.json into the tables and the figure.

    python src/report.py runs/results.json
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from use_test import CHANGE, CONSUMERS, REALLY_USED, says_used, value

INK, SOFT, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
BLUE, ORANGE = "#257de0", "#f47230"
TITLES = {"M": "M predicts the next frame", "A": "Policy A, which brakes", "B": "Policy B, which never brakes"}

mean = lambda xs: sum(xs) / len(xs)
spread = lambda xs: f"{mean(xs):.2f} [{min(xs):.2f}, {max(xs):.2f}]"


def tables(results):
    seeds = list(results)
    print("MODELS\n  seed   error 1 step   error 10 steps   A stops   B stops")
    for s in seeds:
        q = results[s]["quality"]
        print(f"  {s:>4s}   {q['error_1']:8.2f} px   {q['error_10']:10.2f} px   {q['stops_A']:7.0%}   {q['stops_B']:7.0%}")

    print("\nREAD: R2 of a linear probe, mean [lowest, highest] over seeds"
          "\n              our model            untrained            shuffled")
    for name in CHANGE:
        print(f"  {name:10s}  " + "  ".join(f"{spread([results[s]['read'][name][k] for s in seeds]):19s}"
                                             for k in ("trained", "untrained", "shuffled")))

    for who in CONSUMERS:
        unit = "pixels" if who == "M" else "% of max push"
        print(f"\nUSE by {who}, {unit}\n              known    twin swap                probe nudge")
        for name in CHANGE:
            get = lambda method, key: [value(results[s]["use"], name, method, who, key) for s in seeds]
            print(f"  {name:10s} {mean(get('twin swap', 'expected')):7.2f}    "
                  f"{spread(get('twin swap', 'got')):23s}  {spread(get('probe nudge', 'got'))}")

    print("\nVERDICTS: right (of 12), real uses found (of 7)")
    for s in seeds:
        line = f"  seed {s}"
        for method in ("twin swap", "probe nudge"):
            said = {(n, w): says_used(results[s]["use"], n, w, method) for n in CHANGE for w in CONSUMERS}
            right = sum(said[k] == (k in REALLY_USED) for k in said)
            line += f"   {method}: {right:2d}, {sum(said[k] for k in REALLY_USED)}"
        print(line)

    print("\nABLATION, mean over seeds"
          "\n  removed                          linear   nonlinear   M error   A stops   B stops")
    for i, row in enumerate(results[seeds[0]]["ablation"]):
        get = lambda key: mean([results[s]["ablation"][i][key] for s in seeds])
        r2 = "     -          -" if row["linear_r2"] is None else f"{get('linear_r2'):6.2f}     {get('nonlinear_r2'):6.2f}"
        print(f"  {row['removed']:30s}  {r2}   {get('m_error'):5.2f} px   {get('stops_A'):6.0%}   {get('stops_B'):6.0%}")


def figure(results, out):
    seeds = list(results)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True, facecolor="white")
    top = {}
    for ax, who in zip(axes, CONSUMERS):
        top[who] = 0
        for i, name in enumerate(CHANGE):
            want = value(results[seeds[0]]["use"], name, "twin swap", who, "expected")
            for method, dy, col in [("twin swap", -0.17, BLUE), ("probe nudge", 0.17, ORANGE)]:
                xs = [value(results[s]["use"], name, method, who, "got") for s in seeds]
                ax.barh(i + dy, mean(xs), 0.28, color=col, label=f"{method} (mean)" if i == 0 else None)
                ax.plot(xs, [i + dy] * len(xs), "o", ms=5, mfc="white", mec=INK, mew=0.9, zorder=3,
                        label="one seed" if i == 0 and dy < 0 else None)
                edge = max(max(xs), want if dy < 0 else 0)
                top[who] = max(top[who], edge)
                ax.annotate(f"{mean(xs):.2f}" if who == "M" else f"{mean(xs):.0f}", (edge, i + dy),
                            xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=SOFT)
            ax.plot([want, want], [i - 0.36, i + 0.02], color=INK, lw=2, zorder=2,
                    label="known answer" if i == 0 else None)
        ax.set_title(TITLES[who], fontsize=11, color=INK, loc="left")
        ax.set_xlabel("ball moves (pixels)" if who == "M" else "push changes (% of maximum)", color=SOFT)
        ax.set_yticks(range(len(CHANGE)), list(CHANGE), color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0, colors=SOFT)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(GRID)
    axes[0].set_xlim(0, top["M"] * 1.2)
    for ax in axes[1:]:                       # same scale, so the two policies can be compared
        ax.set_xlim(0, max(top["A"], top["B"]) * 1.15)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.06))
    plt.tight_layout()
    for kind in ("pdf", "png"):
        fig.savefig(out / f"read_vs_use_seeds.{kind}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def report(results, out):
    tables(results)
    figure(results, out)
    print("\nsaved", out / "read_vs_use_seeds.png")


if __name__ == "__main__":
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/results.json")
    report(json.loads(path.read_text()), path.parent)
