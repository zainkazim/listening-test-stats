"""Step 3: inside each headphone, which room conditions differ from the measured room (C1)?

Same sequence of tests as Schneiderwind 2026: Friedman over the room conditions C1..C5; then Wilcoxon signed rank of
each RT condition C2..C5 against C1 with Bonferroni-Holm (family: the 4 comparisons of one scope and headphone);
reported with median, corrected p and Z. Ours: one mean per listener, the 7 scopes of the signal rule.
C6 (direct sound anchor) vs C1 is tested separately, Holm over the 7 scopes per headphone (CORRECTION_FAMILIES.txt).
(Before 18 Oct 2026 refresh: Friedman over C1..C6 and Holm over 5 incl. C6; kept in _superseded_20261018b_before_families.)
Normality (Shapiro-Wilk on listener means, every cell), as Richter 2023 and Llado 2022 checked before rank tests,
is written to 02_shapiro.
This answers "does the room condition matter inside one headphone"; it does not compare the headphones.
Figures: one per scope and headphone.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import ANCHOR, CLAB, COL, CONDS, HP, MAIN, ROOT, RTS, SCOPES, holm, listener_means, pfmt, save, scope_name

OUT, SHAP = ROOT / "04_friedman_wilcoxon", ROOT / "02_shapiro"

norm = []
for q, sig in SCOPES:
    m = listener_means(sig)
    for h in HP:
        for c in CONDS:
            x = m[(m.headphone == h) & (m.condition == c)][q]
            w, p = stats.shapiro(x) if x.nunique() > 2 else (np.nan, 0.0)
            norm.append(dict(question=q, signal=sig, headphone=h, condition=c, W=w, p=p, normal_rejected=p < .05))
norm = pd.DataFrame(norm)
norm.to_csv(SHAP / "table_shapiro.csv", index=False)


def wilcoxon_vs_c1(mat, c, base):
    d = mat[c] - mat["C1"]
    r = stats.wilcoxon(mat[c], mat["C1"], method="approx") if (d != 0).any() else None
    return dict(base, comparison=f"{c} vs C1", condition=c, n=len(d), median_C1=mat["C1"].median(),
                median_cond=mat[c].median(), median_diff=d.median(), Z=abs(r.zstatistic) if r else np.nan,
                p=r.pvalue if r else 1.0)


fr, wx, anc, mats = [], [], [], {}
for q, sig in SCOPES:
    m = listener_means(sig)
    for h in HP:
        mat = m[m.headphone == h].pivot(index="participant", columns="condition", values=q)[CONDS]
        mats[(q, sig, h)] = mat
        chi, pf = stats.friedmanchisquare(*[mat[c].values for c in MAIN])
        fr.append(dict(question=q, signal=sig, headphone=h, n=len(mat), chi2=chi, df=len(MAIN) - 1, p=pf))
        base = dict(question=q, signal=sig, headphone=h)
        fam = [dict(wilcoxon_vs_c1(mat, c, base), friedman_p=pf) for c in RTS]
        for f, ph in zip(fam, holm(f["p"] for f in fam)):
            f["p_holm"] = ph; wx.append(f)
        anc.append(wilcoxon_vs_c1(mat, ANCHOR, base))
anc = pd.DataFrame(anc)
anc["p_holm"] = anc.groupby("headphone").p.transform(lambda s: holm(s))
wx = pd.DataFrame(wx)

for (q, sig, h), mat in mats.items():
    pf = [f for f in fr if (f["question"], f["signal"], f["headphone"]) == (q, sig, h)][0]["p"]
    ps = list(wx[(wx.question == q) & (wx.signal == sig) & (wx.headphone == h)].p_holm)
    pa = anc[(anc.question == q) & (anc.signal == sig) & (anc.headphone == h)].p_holm.iloc[0]
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    vals = [mat[c].values for c in CONDS]
    bp = ax.boxplot(vals, widths=.5, patch_artist=True, showfliers=False, medianprops=dict(color="black"))
    for i, b in enumerate(bp["boxes"]):
        col = "#999999" if CONDS[i] == ANCHOR else COL[h]
        b.set_facecolor(col); b.set_alpha(.35); b.set_edgecolor(col)
    for i, v in enumerate(vals):
        ax.scatter(np.full(len(v), i + 1) + np.random.default_rng(i).uniform(-.1, .1, len(v)), v, s=9,
                   color="#999999" if CONDS[i] == ANCHOR else COL[h], alpha=.75, lw=0)
    ax.axvline(5.5, color="grey", lw=.8, ls=":")
    ax.set_xticks(range(1, 7))
    ax.set_xticklabels([f"C1\n{CLAB['C1']}\nreference"] +
                       [f"{c}\n{CLAB[c]}\np_holm {pfmt(p)}" for c, p in zip(RTS, ps)] +
                       [f"{ANCHOR}\n{CLAB[ANCHOR]} (anchor)\np_holm {pfmt(pa)}"], fontsize=7.5)
    ax.set_ylim(.6, 6.4); ax.set_yticks(range(1, 7)); ax.grid(axis="y", alpha=.3)
    ax.set_ylabel("listener mean rating")
    ax.set_title(f"{h}: {scope_name(q, sig)}  (Friedman C1..C5 p {pfmt(pf)})", fontsize=10)
    save(fig, OUT / f"{h}_{q}_{sig}.png",
         "C2..C5 vs C1: Wilcoxon signed rank, Holm over 4. C6 anchor vs C1: Holm over 7 scopes of this headphone.")

pd.DataFrame(fr).to_csv(OUT / "table_friedman.csv", index=False)
wx.to_csv(OUT / "table_wilcoxon_vs_C1.csv", index=False)
anc.to_csv(OUT / "table_anchor_C6_vs_C1.csv", index=False)
pd.set_option("display.width", 200)
print(f"Shapiro-Wilk: normality rejected in {int(norm.normal_rejected.sum())} of {len(norm)} cells")
print(pd.DataFrame(fr).round(4).to_string(index=False))
print(wx[wx.p_holm < .05][["question", "signal", "headphone", "comparison", "median_diff", "Z", "p_holm"]].round(3).to_string(index=False))
print("--- C6 anchor vs C1 (Holm over 7 scopes per headphone)")
print(anc[["question", "signal", "headphone", "median_diff", "Z", "p", "p_holm"]].round(4).to_string(index=False))
