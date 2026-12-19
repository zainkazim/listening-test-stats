"""Step 2: the dedicated planned analysis of signal (speech vs sax) and drums (off vs on). Decides pooling.

A. Inside listeners: Wilcoxon signed rank of each listener's mean for the two levels (12 vs 12 trials), for all
   36 listeners and inside each headphone; Holm over the 5 questions. Schneiderwind 2026 tested signal type and
   the real side loudspeaker with Wilcoxon signed rank and Bonferroni-Holm before pooling.
B. Between headphones: is the per listener difference (speech minus sax, or off minus on) different for Mushroom
   and DT770? Two group Kruskal-Wallis (the test Richter 2023 used between listener groups), Holm over 5 questions.
Pooling rule taken from B: a question whose signal difference differs between headphones is analyzed per signal.
Figures, one test each, per factor and question: all 36 (Wilcoxon), each headphone alone (Wilcoxon),
Mushroom vs DT770 (Kruskal-Wallis).
Drums: block 2 (drums) always came second; the drum difference is drums plus later session position.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import COL, DATA, HP, QNAME, QS, ROOT, holm, kw, pfmt, save

OUT = ROOT / "03_signal_drums"
FACT = {"signal": ("speech", "sax"), "drums": ("off", "on")}

ra, rb = [], []
for fac, (l1, l2) in FACT.items():
    m = DATA.groupby(["participant", "headphone", fac])[QS].mean()
    diff = (m.xs(l1, level=fac) - m.xs(l2, level=fac)).reset_index()
    for scope in ["all 36"] + HP:
        sub = diff if scope == "all 36" else diff[diff.headphone == scope]
        fam = []
        for q in QS:
            x = sub[q].values
            r = stats.wilcoxon(x, method="approx") if (x != 0).any() else None
            fam.append(dict(factor=fac, scope=scope, question=q, comparison=f"{l1} minus {l2}", n=len(x),
                            median_diff=np.median(x), Z=abs(r.zstatistic) if r else np.nan, p=r.pvalue if r else 1.0))
        for f, ph in zip(fam, holm(f["p"] for f in fam)):
            f["p_holm"] = ph; ra.append(f)
    fam = []
    for q in QS:
        a = diff[diff.headphone == "Mushroom"][q]; b = diff[diff.headphone == "DT770"][q]
        H, p = kw(a, b)
        fam.append(dict(factor=fac, question=q, comparison=f"({l1} minus {l2}): Mushroom vs DT770",
                        median_mushroom=a.median(), median_dt770=b.median(), H=H, p=p))
    for f, ph in zip(fam, holm(f["p"] for f in fam)):
        f["p_holm"] = ph; rb.append(f)

    # figures, one test each: (1) all 36, Wilcoxon; (2) each headphone alone, Wilcoxon; (3) Mushroom vs DT770, KW
    def one_box(ax, v, col):
        bp = ax.boxplot([v], widths=.45, patch_artist=True, showfliers=False, medianprops=dict(color="black"))
        bp["boxes"][0].set_facecolor(col); bp["boxes"][0].set_alpha(.35); bp["boxes"][0].set_edgecolor(col)
        ax.scatter(1 + np.random.default_rng(0).uniform(-.1, .1, len(v)), v, s=10, color=col, alpha=.75, lw=0)
        ax.axhline(0, color="grey", lw=.8); ax.set_xticks([])
        ax.set_ylabel(f"{l1} minus {l2} (scale points)")

    for q in QS:
        for scope, sub, col in [("all36", diff, "#566573")] + [(h, diff[diff.headphone == h], COL[h]) for h in HP]:
            key = "all 36" if scope == "all36" else scope
            pw = [r for r in ra if r["factor"] == fac and r["scope"] == key and r["question"] == q][0]["p_holm"]
            fig, ax = plt.subplots(figsize=(3.6, 3.8))
            one_box(ax, sub[q].values, col)
            ax.set_title(f"{QNAME[q]}\n{fac}, {key} listeners", fontsize=9)
            save(fig, OUT / f"{fac}_{q}_{scope}.png", f"Wilcoxon signed rank vs 0: p_holm {pfmt(pw)}")
        pk = [r for r in rb if r["factor"] == fac and r["question"] == q][0]["p_holm"]
        fig, ax = plt.subplots(figsize=(4.6, 3.8))
        vals = [diff[diff.headphone == h][q].values for h in HP]
        bp = ax.boxplot(vals, widths=.5, patch_artist=True, showfliers=False, medianprops=dict(color="black"))
        for bx, h in zip(bp["boxes"], HP):
            bx.set_facecolor(COL[h]); bx.set_alpha(.35); bx.set_edgecolor(COL[h])
        for i, (v, h) in enumerate(zip(vals, HP)):
            ax.scatter(np.full(len(v), i + 1) + np.random.default_rng(i).uniform(-.1, .1, len(v)), v, s=10,
                       color=COL[h], alpha=.75, lw=0)
        ax.set_xticks([1, 2]); ax.set_xticklabels(HP, fontsize=8.5); ax.axhline(0, color="grey", lw=.8)
        ax.set_ylabel(f"{l1} minus {l2} (scale points)")
        ax.set_title(f"{QNAME[q]}\n{fac} effect: Mushroom vs DT770", fontsize=9)
        save(fig, OUT / f"{fac}_{q}_by_headphone.png", f"Two group Kruskal-Wallis: p_holm {pfmt(pk)}")

pd.DataFrame(ra).to_csv(OUT / "table_within_listener_wilcoxon.csv", index=False)

# Test-then-pool rule, applied the same way to every question: split by signal if ANY predefined signal test is
# detected (Holm p < .05): Wilcoxon all 36, Wilcoxon inside either headphone, or Kruskal-Wallis Mushroom vs DT770.
rule = []
for q in QS:
    hits = [f"Wilcoxon {r['scope']}" for r in ra if r["factor"] == "signal" and r["question"] == q and r["p_holm"] < .05]
    hits += ["Kruskal-Wallis between headphones" for r in rb if r["factor"] == "signal" and r["question"] == q and r["p_holm"] < .05]
    rule.append(dict(question=q, split_by_signal=bool(hits), detected_by="; ".join(hits) if hits else "none"))
rule = pd.DataFrame(rule)
rule.to_csv(ROOT / "00_data" / "signal_scopes.csv", index=False)
rule.to_csv(OUT / "table_signal_rule.csv", index=False)
print(rule.to_string(index=False))

rb = pd.DataFrame(rb)
rb.to_csv(OUT / "table_between_headphone_kruskal.csv", index=False)
pd.set_option("display.width", 200)
print(pd.DataFrame(ra).round(4).to_string(index=False))
print(rb.round(4).to_string(index=False))
