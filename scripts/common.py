"""Shared definitions for all analysis steps: data, scopes, unit, tests, plot style.

Unit for every test: one value per listener and condition (mean of that listener's trials in the scope).
Signal scope rule (test then pool, applied the same way to Q1 to Q5): a question is split by signal (speech, sax)
if any predefined signal test in s02_signal_drums.py is detected (Holm p < .05), otherwise pooled. The scopes are
read from 00_data/signal_scopes.csv, written by s02; run s02 before every other step except s00.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
DATA = pd.read_csv(ROOT / "00_data" / "trials_long.csv")
PART = pd.read_csv(ROOT / "00_data" / "participants_clean.csv")

QS = ["q1", "q2", "q3", "q4", "q5"]
QNAME = {"q1": "Q1 Externalization", "q2": "Q2 Source from the loudspeaker (AVSP)",
         "q3": "Q3 Sounds like the original room (RASP)", "q4": "Q4 Integrates into the room (AVRP)",
         "q5": "Q5 Liking"}
QSHORT = {"q1": "Q1 Externalization", "q2": "Q2 AVSP", "q3": "Q3 RASP", "q4": "Q4 AVRP", "q5": "Q5 Liking"}
CONDS = ["C1", "C2", "C3", "C4", "C5", "C6"]
CLAB = {"C1": "measured", "C2": "RT 0.4", "C3": "RT 0.6", "C4": "RT 1.4", "C5": "RT 1.8", "C6": "direct"}
# correction families: CORRECTION_FAMILIES.txt. C6 is an anchor, never in a C1..C5 family; Q5 never with Q1..Q4.
MAIN = CONDS[:5]
RTS = CONDS[1:5]
ANCHOR = "C6"
HP = ["Mushroom", "DT770"]
COL = {"Mushroom": "#2E7D5B", "DT770": "#B5532A"}
_RULE = ROOT / "00_data" / "signal_scopes.csv"
if _RULE.exists():
    # written by s02_signal_drums.py: split a question by signal only if a predefined signal test was detected
    _r = pd.read_csv(_RULE).set_index("question")["split_by_signal"]
    SCOPES = [(q, s) for q in QS for s in (["speech", "sax"] if bool(_r[q]) else ["pooled"])]
else:
    SCOPES = None  # s02_signal_drums.py must run first; it does not use SCOPES


def scope_name(q, sig):
    return f"{QSHORT[q]}, {'both signals' if sig == 'pooled' else sig}"


def listener_means(sig, by=("participant", "headphone", "condition"), data=None):
    data = DATA if data is None else data
    sub = data if sig == "pooled" else data[data.signal == sig]
    return sub.groupby(list(by))[QS].mean().reset_index()


def kw(a, b):
    """Two group Kruskal-Wallis; returns (H, p). Constant data -> (0, 1)."""
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    if len(a) == 0 or len(b) == 0 or pd.concat([a, b]).nunique() < 2:
        return 0.0, 1.0
    return stats.kruskal(a, b)


def holm(ps):
    return multipletests(list(ps), method="holm")[1]


def holm_across(df, p="p"):
    """Holm across scopes: one family for the Q1..Q4 rows, a separate one for the Q5 rows."""
    out = pd.Series(np.nan, index=df.index)
    for sel in (df.question != "q5", df.question == "q5"):
        if sel.any():
            out[sel] = holm(df.loc[sel, p])
    return out


def pfmt(p):
    return "< .001" if p < .001 else f"{p:.3f}".replace("0.", ".")


def save(fig, path, note=None):
    if note:
        fig.text(0.01, 0.01, note, fontsize=7, color="#555555")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def two_group_boxes(ax, groups, labels, values, colors, pvals=None):
    """Box plot of two groups at each x position; values[g][i] is the data of group g at position i."""
    pos = np.arange(len(labels))
    for k, g in enumerate(groups):
        off = -0.19 if k == 0 else 0.19
        data = values[g]
        bp = ax.boxplot(data, positions=pos + off, widths=0.32, patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", lw=1.5))
        for b in bp["boxes"]:
            b.set_facecolor(colors[g]); b.set_alpha(.35); b.set_edgecolor(colors[g])
        rng = np.random.default_rng(k + 1)
        for i, v in enumerate(data):
            ax.scatter(pos[i] + off + rng.uniform(-.08, .08, len(v)), v, s=8, color=colors[g], alpha=.75, lw=0)
        ax.plot([], [], "s", color=colors[g], alpha=.5, label=g)
    ax.set_xticks(pos)
    if pvals is None:
        ax.set_xticklabels(labels, fontsize=8)
    else:
        ax.set_xticklabels([f"{l}\np_holm {pfmt(p)}" for l, p in zip(labels, pvals)], fontsize=7.5)
