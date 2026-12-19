"""Step 10 (DESCRIPTIVE): the raw answer stacked bar charts of the 14 Oct deck (fig01_raw), redrawn at n = 36.

Design kept as it was (fig01 in the archived MOM\\revisions\\scripts\\figures.py): one figure per question, Mushroom and
DT770 side by side, reverberation times in order with C1 shaded, all six rating categories stacked, percent inside.
Each bar holds every single rating of one headphone group in one condition (both signals, drums off and on), so no
averaging and no test. C6 is left out, as in the original. Output: 01_descriptive/stacked_raw_<q>.png (new files).
"""
import matplotlib.pyplot as plt
import numpy as np

from common import DATA, HP, QNAME, ROOT, QS

OUT = ROOT / "01_descriptive"
ORDER = ["C2", "C3", "C1", "C4", "C5"]
TICK = {"C1": "1.13 s\nreal room", "C2": "0.4 s", "C3": "0.6 s", "C4": "1.4 s", "C5": "1.8 s"}
COL = {"Mushroom": "#2a78d6", "DT770": "#eb6834"}                       # colors of the original figure
CAT = ["1 Clearly NO", "2 Mostly NO", "3 Rather NO", "4 Rather YES", "5 Mostly YES", "6 Clearly YES"]
CATCOL = ["#762a83", "#af8dc3", "#e7d4e8", "#d9f0d3", "#7fbf7b", "#1b7837"]
INK, SHADE = "#1f1f1f", "#efeeea"

for q in QS:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6), sharey=True)
    for ax, h in zip(axes, HP):
        d = DATA[DATA.headphone == h]
        n_l = d.participant.nunique(); n_bar = len(d[d.condition == "C1"])
        bottom = np.zeros(len(ORDER))
        for j in range(6):
            share = np.array([(d[d.condition == c][q] == j + 1).mean() for c in ORDER])
            ax.bar(np.arange(len(ORDER)), share, bottom=bottom, color=CATCOL[j], edgecolor="white", lw=0.6, width=0.7)
            for x, (b, s_) in enumerate(zip(bottom, share)):
                if s_ >= 0.08:
                    ax.text(x, b + s_ / 2, f"{s_ * 100:.0f}", ha="center", va="center", fontsize=6.5,
                            color="white" if j in (0, 5) else INK)
            bottom += share
        i1 = ORDER.index("C1"); ax.axvspan(i1 - 0.45, i1 + 0.45, color=SHADE, zorder=0)
        ax.set_xticks(np.arange(len(ORDER))); ax.set_xticklabels([TICK[c] for c in ORDER], fontsize=8)
        ax.set_title(f"{h} ({n_l} listeners, {n_bar} ratings per bar)", color=COL[h], fontsize=10, weight="bold")
        ax.set_ylim(0, 1); ax.set_yticks([0, .25, .5, .75, 1]); ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Share of ratings")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in CATCOL], CAT, ncol=6, loc="lower center",
               bbox_to_anchor=(0.5, 0.085), frameon=False, fontsize=7.5)
    fig.suptitle(f"{QNAME[q]}: what listeners answered (raw ratings)", x=0.01, ha="left", fontsize=11, weight="bold")
    fig.subplots_adjust(top=0.84, bottom=0.27, wspace=0.08, left=0.08, right=0.99)
    fig.text(0.01, 0.005, "Descriptive, no test. Each bar: every rating of one group in one condition (both signals, drums off "
             "and on). Numbers: percent. Shaded: C1, the measured room.", fontsize=7.5, color="#555555")
    fig.savefig(OUT / f"stacked_raw_{q}.png", dpi=170); plt.close(fig)       # own layout, as the original (no tight_layout)
    print("saved", f"stacked_raw_{q}.png")
