"""Step 13 (figures of step 12): the ordinal headphone x room test, plotted from 16_ordinal_interaction tables only.

overall_test.png       one figure: the likelihood ratio chi2 of headphone x room for all 7 scopes, Holm p printed, detected
                       scopes shaded (every tested scope is plotted, also where nothing was detected)
followup_<q>_<sig>.png one figure per detected scope: the 4 interaction contrasts (DT770 change minus Mushroom change from
                       C1) as odds ratios with 95 % CI and Holm p; below 1 means DT770 dropped more than Mushroom
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CLAB, ROOT, pfmt, save, scope_name

OUT = ROOT / "16_ordinal_interaction"
T = pd.read_csv(OUT / "table_ordinal_tests.csv")

fig, ax = plt.subplots(figsize=(8, 3.9))
y = np.arange(len(T))[::-1]
ax.barh(y, T.chisq, color=["#B5532A" if d else "#BBBBBB" for d in T.detected], height=0.6)
for yy, r in zip(y, T.itertuples()):
    ax.text(r.chisq + 0.4, yy, f"chi2({int(r.df)}) = {r.chisq:.2f}, Holm p {pfmt(r.p_holm)}", va="center", fontsize=8)
ax.set_yticks(y); ax.set_yticklabels([scope_name(r.question, r.signal) for r in T.itertuples()], fontsize=8)
ax.set_xlim(0, T.chisq.max() * 1.6); ax.set_xlabel("likelihood ratio chi2 of headphone x room (C1 to C5)")
ax.set_title("Headphone x room, ordinal mixed model per scope (shaded: detected)", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
save(fig, OUT / "overall_test.png", "CLMM on every rating, listener random effects, Holm over the 6 scopes of Q1..Q4; Q5 alone. C6 not included (anchor).")

if (OUT / "table_followup_contrasts.csv").exists():
    C = pd.read_csv(OUT / "table_followup_contrasts.csv")
    for (q, s), d in C.groupby(["question", "signal"], sort=False):
        fig, ax = plt.subplots(figsize=(7, 3.4))
        yy = np.arange(len(d))[::-1]
        ax.errorbar(d.odds_ratio, yy, xerr=[d.odds_ratio - d.or_lo, d.or_hi - d.odds_ratio], fmt="o", color="#B5532A", capsize=3)
        ax.axvline(1, color="black", lw=0.8, ls="--"); ax.set_xscale("log")
        ax.set_yticks(yy); ax.set_yticklabels([f"{CLAB[c.split()[0]]} vs measured\nHolm p {pfmt(p)}" for c, p in zip(d.contrast, d.p_holm)],
                                             fontsize=8)
        ax.set_xlabel("odds ratio: DT770 change from C1 relative to Mushroom change (log scale)")
        ax.set_title(f"{scope_name(q, s)}: which reverberation time drives the headphone x room difference", fontsize=9.5)
        ax.spines[["top", "right"]].set_visible(False)
        save(fig, OUT / f"followup_{q}_{s}.png", "Below 1: the DT770 group lost more of the higher ratings. Unadjusted Wald 95 % CI; Holm over 4 applies to the p values.")
print("figures written")
