"""Step 5: equivalence to the measured room (TOST) and the tolerance pattern; correlations between questions.

TOST: Schneiderwind 2026 used a two one-sided test with an equivalence interval of +-0.5 scale points for one
condition (their synthesized original RT) against the reference; the paper names no correction or variant.
Ours: every scope, both headphones, the four RT conditions C2..C5 (the direct sound C6 is an anchor, not an RT
mismatch, so equivalence is not tested for it), paired t based TOST on each listener's change from their own C1,
Holm over the 4; a rank based TOST (two one-sided Wilcoxon tests) as a check.
Verdict per cell: "differs" (Wilcoxon vs C1, Holm, from step 3), else "equivalent" (TOST, Holm), else "inconclusive".
(Refresh 18 Oct 2026: the verdict column and table_tolerance_cells.csv are kept for the record; figures now show the
estimate, 90 % CI, TOST p and Wilcoxon p instead of the label. The +-0.5 margin is read as closeness under a
literature-based margin, see 07_tost/METHOD.txt; a CI that excludes 0 is never used as a difference.)
Tolerance (Chapter 4 definition, our operationalization): Q3 differs while Q4 is equivalent, same signal and RT.
Spearman: Schneiderwind 2026 report mean Spearman rho between attributes; ours: rho per listener over that
listener's 24 trials, mean per headphone; groups compared with two group Kruskal-Wallis, Holm over 10 pairs.
Figures: one TOST figure per scope and headphone; one correlation matrix per headphone.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import CLAB, COL, DATA, HP, QS, ROOT, SCOPES, holm, kw, listener_means, pfmt, save, scope_name

TO, SP = ROOT / "07_tost", ROOT / "08_spearman"
RTS = ["C2", "C3", "C4", "C5"]
DELTA = .5
wx = pd.read_csv(ROOT / "04_friedman_wilcoxon" / "table_wilcoxon_vs_C1.csv")


def tost_t(x):
    n, m, sd = len(x), x.mean(), x.std(ddof=1)
    if sd == 0:
        return 0.0 if abs(m) < DELTA else 1.0
    se = sd / np.sqrt(n)
    return max(1 - stats.t.cdf((m + DELTA) / se, n - 1), stats.t.cdf((m - DELTA) / se, n - 1))


def tost_rank(x):
    def one(v, alt):
        v = v[v != 0]
        return 1.0 if len(v) == 0 else stats.wilcoxon(v, alternative=alt).pvalue
    return max(one(x + DELTA, "greater"), one(x - DELTA, "less"))


rows = []
for q, sig in SCOPES:
    m = listener_means(sig)
    for h in HP:
        w = m[m.headphone == h].pivot(index="participant", columns="condition", values=q)
        fam = []
        for c in RTS:
            x = (w[c] - w["C1"]).values
            half = stats.t.ppf(.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
            pd_ = wx[(wx.question == q) & (wx.signal == sig) & (wx.headphone == h) & (wx.condition == c)].p_holm.iloc[0]
            fam.append(dict(question=q, signal=sig, headphone=h, condition=c, n=len(x), mean_change=x.mean(),
                            ci90_lo=x.mean() - half, ci90_hi=x.mean() + half, p_tost_t=tost_t(x),
                            p_tost_rank=tost_rank(x), p_differs_holm=pd_))
        for key in ["p_tost_t", "p_tost_rank"]:
            for f, ph in zip(fam, holm(f[key] for f in fam)):
                f[key + "_holm"] = ph
        for f in fam:
            f["verdict"] = ("differs" if f["p_differs_holm"] < .05 else
                            "equivalent" if f["p_tost_t_holm"] < .05 else "inconclusive")
        rows.extend(fam)

        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        ax.axhspan(-DELTA, DELTA, color="#D6EAF8", label="equivalence interval +-0.5")
        ax.axhline(0, color="grey", lw=.8)
        for i, f in enumerate(fam):
            ax.errorbar(i, f["mean_change"], yerr=[[f["mean_change"] - f["ci90_lo"]], [f["ci90_hi"] - f["mean_change"]]],
                        fmt="o", color=COL[h], capsize=4)
        ax.set_xticks(range(4))
        ax.set_xticklabels([f"{CLAB[f['condition']]}\nTOST p_holm {pfmt(f['p_tost_t_holm'])}\nWilcoxon p_holm {pfmt(f['p_differs_holm'])}"
                            for f in fam], fontsize=7.5)
        ax.set_ylim(-2.6, 1.6); ax.set_ylabel("mean change from own C1 (90 % CI)")
        ax.legend(fontsize=7.5, frameon=False, loc="lower left")
        ax.set_title(f"{h}: {scope_name(q, sig)}, compared with the measured room", fontsize=9.5)
        save(fig, TO / f"{h}_{q}_{sig}.png",
             "Closeness under the +-0.5 margin: 90 % CI and TOST (Holm over 4). Difference: Wilcoxon vs C1, Holm over 4 (step 3).")

t = pd.DataFrame(rows)
t.to_csv(TO / "table_tost.csv", index=False)
tol = []
for (sig, h, c), g in t[t.question.isin(["q3", "q4"])].groupby(["signal", "headphone", "condition"]):
    v3 = g[g.question == "q3"].verdict.iloc[0]; v4 = g[g.question == "q4"].verdict.iloc[0]
    tol.append(dict(signal=sig, headphone=h, condition=c, Q3=v3, Q4=v4, tolerant=(v3 == "differs") and (v4 == "equivalent")))
tol = pd.DataFrame(tol)
tol.to_csv(TO / "table_tolerance_cells.csv", index=False)

sp = []
for p_, g in DATA.groupby("participant"):
    r = g[QS].corr(method="spearman")
    for i, a in enumerate(QS):
        for b in QS[i + 1:]:
            sp.append(dict(participant=p_, headphone=g.headphone.iloc[0], pair=f"{a}-{b}", rho=r.loc[a, b]))
sp = pd.DataFrame(sp)
sp.to_csv(SP / "table_rho_per_listener.csv", index=False)
fam = []
for pair, g in sp.groupby("pair"):
    a = g[g.headphone == "Mushroom"].rho.dropna(); b = g[g.headphone == "DT770"].rho.dropna()
    H, p = kw(a, b)
    fam.append(dict(pair=pair, mean_rho_mushroom=a.mean(), mean_rho_dt770=b.mean(), H=H, p=p))
fam = pd.DataFrame(fam); fam["p_holm"] = holm(fam.p)
fam.to_csv(SP / "table_rho_by_headphone.csv", index=False)
QL = ["Q1\nExt.", "Q2\nAVSP", "Q3\nRASP", "Q4\nAVRP", "Q5\nLiking"]
for h in HP:
    M = np.eye(5)
    for i, a in enumerate(QS):
        for j, b in enumerate(QS):
            if i < j:
                M[i, j] = M[j, i] = sp[(sp.headphone == h) & (sp.pair == f"{a}-{b}")].rho.mean()
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(M, vmin=0, vmax=1, cmap="Blues")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8.5, color="white" if M[i, j] > .6 else "black")
    ax.set_xticks(range(5)); ax.set_xticklabels(QL, fontsize=8); ax.set_yticks(range(5)); ax.set_yticklabels(QL, fontsize=8)
    ax.set_title(f"{h}: mean Spearman rho between questions", fontsize=9.5)
    fig.colorbar(im, ax=ax, fraction=.046)
    save(fig, SP / f"rho_{h}.png")

# one figure per question pair: per listener rho, Mushroom vs DT770 (the Kruskal-Wallis test in the table)
QN = {"q1": "Q1", "q2": "Q2", "q3": "Q3", "q4": "Q4", "q5": "Q5"}
for _, row in fam.iterrows():
    g = sp[sp.pair == row.pair]
    vals = [g[g.headphone == h].rho.dropna().values for h in HP]
    fig, ax = plt.subplots(figsize=(4.2, 3.7))
    bp = ax.boxplot(vals, widths=.5, patch_artist=True, showfliers=False, medianprops=dict(color="black"))
    for bx, h in zip(bp["boxes"], HP):
        bx.set_facecolor(COL[h]); bx.set_alpha(.35); bx.set_edgecolor(COL[h])
    for i, (v, h) in enumerate(zip(vals, HP)):
        ax.scatter(np.full(len(v), i + 1) + np.random.default_rng(i).uniform(-.1, .1, len(v)), v, s=10,
                   color=COL[h], alpha=.75, lw=0)
    a, b = row.pair.split("-")
    ax.set_xticks([1, 2]); ax.set_xticklabels(HP); ax.set_ylim(-1.05, 1.05); ax.axhline(0, color="grey", lw=.8)
    ax.set_ylabel("Spearman rho per listener")
    ax.set_title(f"{QN[a]} with {QN[b]}: Mushroom vs DT770", fontsize=9.5)
    save(fig, SP / f"pair_{a}_{b}.png", f"Two group Kruskal-Wallis, Holm over 10 pairs: p_holm {pfmt(row.p_holm)}")

pd.set_option("display.width", 200)
print(tol.to_string(index=False))
print(t[t.verdict != "inconclusive"][["question", "signal", "headphone", "condition", "mean_change", "verdict",
                                       "p_tost_t_holm", "p_differs_holm"]].round(3).to_string(index=False))
print(fam.round(3).to_string(index=False))
