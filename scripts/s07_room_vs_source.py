"""Step 7 (EXPLORATORY, new analysis, our construction): do the room questions drop more than the source questions?

Question: when the reverberation time departs from the measured room, does the room part (Q3 RASP, Q4 AVRP) change
more than the source part (Q1 externalization, Q2 AVSP), inside each headphone?
Per listener, condition and signal:
  room change   = mean(Q3, Q4) at the condition minus mean(Q3, Q4) at C1
  source change = mean(Q1, Q2) at the condition minus mean(Q1, Q2) at C1
  d             = room change minus source change   (negative: the room part dropped more)
Test: Wilcoxon signed rank of d against 0 (the paired test Schneiderwind 2026 used), at the four RT conditions
C2..C5, Holm over 4, per headphone and per signal. All four questions are taken per signal, so room and source use
the same ratings (splitting Q1 and Q2 is finer than the pooling rule requires and hides nothing).
Averaging Q3 with Q4 and Q1 with Q2 into one room and one source value is our construction; no cited study does it.
Comparing these results with Schneiderwind 2026 is not a test (no shared data): discussion only.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import CLAB, COL, HP, ROOT, holm, listener_means, pfmt, save

OUT = ROOT / "13_room_vs_source"
RTS = ["C2", "C3", "C4", "C5"]
rows = []
for sig in ["speech", "sax"]:
    m = listener_means(sig)
    m["room"] = m[["q3", "q4"]].mean(axis=1)
    m["source"] = m[["q1", "q2"]].mean(axis=1)
    for h in HP:
        w = m[m.headphone == h].pivot(index="participant", columns="condition", values=["room", "source"])
        fam, vals = [], []
        for c in RTS:
            d = (w[("room", c)] - w[("room", "C1")]) - (w[("source", c)] - w[("source", "C1")])
            r = stats.wilcoxon(d, method="approx") if (d != 0).any() else None
            fam.append(dict(signal=sig, headphone=h, condition=c, n=len(d),
                            median_room_change=(w[("room", c)] - w[("room", "C1")]).median(),
                            median_source_change=(w[("source", c)] - w[("source", "C1")]).median(),
                            median_d=d.median(), Z=abs(r.zstatistic) if r else np.nan, p=r.pvalue if r else 1.0))
            vals.append(d.values)
        for f, ph in zip(fam, holm(f["p"] for f in fam)):
            f["p_holm"] = ph
        rows.extend(fam)

        fig, ax = plt.subplots(figsize=(6.6, 3.9))
        bp = ax.boxplot(vals, widths=.5, patch_artist=True, showfliers=False, medianprops=dict(color="black"))
        for b in bp["boxes"]:
            b.set_facecolor(COL[h]); b.set_alpha(.35); b.set_edgecolor(COL[h])
        for i, v in enumerate(vals):
            ax.scatter(np.full(len(v), i + 1) + np.random.default_rng(i).uniform(-.1, .1, len(v)), v, s=9,
                       color=COL[h], alpha=.75, lw=0)
        ax.axhline(0, color="grey", lw=.8)
        ax.set_xticks(range(1, 5))
        ax.set_xticklabels([f"{CLAB[c]}\np_holm {pfmt(f['p_holm'])}" for c, f in zip(RTS, fam)], fontsize=8)
        ax.set_ylabel("room change minus source change")
        ax.set_title(f"EXPLORATORY. {h}, {sig}: does the room part drop more than the source part?", fontsize=9.5)
        save(fig, OUT / f"{h}_{sig}.png", "Below 0: room questions dropped more. Wilcoxon signed rank vs 0, Holm over 4.")

t = pd.DataFrame(rows)
t.to_csv(OUT / "table_room_vs_source.csv", index=False)
pd.set_option("display.width", 200)
print(t.round(3).to_string(index=False))
