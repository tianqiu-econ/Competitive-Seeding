"""Figure for the simulation test. Reads results/{networks,sources}.csv written by
simulation_test.py. Usage: python examples/make_figure.py [results]"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "cmr10.ttf"
font_manager.fontManager.addfont(str(ttf))
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
    "xtick.major.width": .6, "ytick.major.width": .6, "legend.frameon": False,
})
COL = {"cross": "#A33B2F", "random": "#8A8A8A", "homophily": "#1F3A63"}
LAB = {"cross": "Contacts cross preferences", "random": "Random", "homophily": "Homophilous"}
KINDS = ("cross", "random", "homophily")


def read(name):
    with open(RES / name) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


nets, srcs = read("networks.csv"), read("sources.csv")
rng = np.random.default_rng(0)
fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.1), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
fig.subplots_adjust(left=.07, right=.99, bottom=.2, top=.86, wspace=.38)

ax = axs[0]
for k in KINDS:
    S = [s for s in srcs if s["kind"] == k]
    ax.scatter([s["degree"] for s in S], [s["NF"] for s in S], s=4, color=COL[k], alpha=.35,
               lw=0, label=LAB[k], rasterized=True)
ax.axhline(0, color="0.6", lw=.5, zorder=0)
ax.set_xlabel("Contacts reached by the source")
ax.set_ylabel("Strategic premium, $N-F$")
ax.set_title("(a) Premium against reach", loc="left", fontsize=9.5)
leg = ax.legend(loc="lower left", fontsize=7.5, markerscale=2.5, handletextpad=.2)
for lh in leg.legend_handles:
    lh.set_alpha(1)

ax = axs[1]
for i, k in enumerate(KINDS):
    sh = np.array([n["shift"] for n in nets if n["kind"] == k])
    ax.scatter(i + rng.uniform(-.28, .28, len(sh)), sh, s=5, color=COL[k], alpha=.45, lw=0,
               rasterized=True)
    ax.plot([i - .33, i + .33], [sh.mean()] * 2, color="black", lw=1.4)
ax.axhline(0, color="0.6", lw=.5, zorder=0)
ax.set_xticks(range(3), ["Cross", "Random", "Homophilous"])
ax.set_ylabel(r"Shift in mean location, $N-F$")
ax.set_title("(b) Where competition moves acquisition", loc="left", fontsize=9.5)
ax.text(-.4, ax.get_ylim()[0] * .92, r"toward $A$", fontsize=7.5, va="bottom", color="0.35")
ax.text(-.4, ax.get_ylim()[1] * .92, r"toward $B$", fontsize=7.5, va="top", color="0.35")

ax = axs[2]
stats = [("top_differs", "Best source under\n$N$ differs from $F$"),
         ("top_N_is_top_degree", "Best source has\nmost contacts")]
w = .26
for i, k in enumerate(KINDS):
    R = [n for n in nets if n["kind"] == k]
    vals = [np.mean([r[s] for r in R]) for s, _ in stats]
    ax.bar(np.arange(len(stats)) + (i - 1) * w, vals, w, color=COL[k])
ax.set_xticks(range(len(stats)), [lab for _, lab in stats])
ax.set_ylim(0, 1)
ax.set_ylabel("Share of networks")
ax.set_title("(c) Rankings under competition", loc="left", fontsize=9.5)
for ext in ("png", "pdf"):
    fig.savefig(RES / f"simulation_test.{ext}", dpi=220)
print("wrote", RES / "simulation_test.png")
