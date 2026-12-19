"""Step 1: describe the ratings. No tests.

One figure per analyzed scope (7): listener means per room condition, Mushroom and DT770 side by side, plus the
share of each scale point. No pooled overview: it would mix questions and break the signal rule.
Style follows Schneiderwind 2026, Fig. 5 (box plots per room condition and question).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (CLAB, COL, CONDS, DATA, HP, QNAME, QS, ROOT, SCOPES, listener_means, save, scope_name,
                    two_group_boxes)

OUT = ROOT / "01_descriptive"
SCALE = ["1 Clearly NO", "2 Mostly NO", "3 Rather NO", "4 Rather YES", "5 Mostly YES", "6 Clearly YES"]

listener_means("pooled").to_csv(ROOT / "00_data" / "listener_condition_means.csv", index=False)

rows = []
for q, sig in SCOPES:
    m = listener_means(sig)
    sub = DATA if sig == "pooled" else DATA[DATA.signal == sig]
    vals = {h: [m[(m.headphone == h) & (m.condition == c)][q].values for c in CONDS] for h in HP}
    for h in HP:
        for c, v in zip(CONDS, vals[h]):
            t = sub[(sub.headphone == h) & (sub.condition == c)][q]
            rows.append(dict(question=q, signal=sig, headphone=h, condition=c, n_listeners=len(v),
                             median=np.median(v), q25=np.percentile(v, 25), q75=np.percentile(v, 75),
                             mean=round(v.mean(), 3), n_ratings=len(t)))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    two_group_boxes(ax, HP, [f"{c}\n{CLAB[c]}" for c in CONDS], vals, COL)
    ax.set_ylim(.6, 6.4); ax.set_yticks(range(1, 7)); ax.set_yticklabels(SCALE, fontsize=7.5)
    ax.grid(axis="y", alpha=.3); ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.set_title(f"{scope_name(q, sig)}: ratings per room condition", fontsize=10.5)
    save(fig, OUT / f"{q}_{sig}_boxplot.png", "Descriptive only. Dot = one listener's mean rating; line = median.")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    cmap = plt.get_cmap("RdYlGn")
    for ax, h in zip(axes, HP):
        s = sub[sub.headphone == h]
        share = pd.crosstab(s.condition, s[q], normalize="index").reindex(columns=range(1, 7), fill_value=0).reindex(CONDS)
        left = np.zeros(6)
        for k in range(1, 7):
            ax.barh(range(6), share[k].values, left=left, color=cmap((k - 1) / 5), edgecolor="white", lw=.5,
                    label=SCALE[k - 1])
            left += share[k].values
        ax.set_yticks(range(6)); ax.set_yticklabels([f"{c} {CLAB[c]}" for c in CONDS], fontsize=8)
        ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_title(h, fontsize=10)
    axes[1].legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
    fig.suptitle(f"{scope_name(q, sig)}: share of each rating", fontsize=10.5)
    save(fig, OUT / f"{q}_{sig}_rating_shares.png", "Share of all single ratings per condition. Descriptive only.")

pd.DataFrame(rows).to_csv(OUT / "table_medians.csv", index=False)

print("step 1 done:", len(SCOPES) * 2, "figures")
