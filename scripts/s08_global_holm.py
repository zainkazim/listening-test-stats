"""Step 8 (sensitivity check): Holm across scopes for the between-headphone level comparison of 05_kruskal.

05_kruskal corrects within each scope (C1..C5). Schneiderwind 2026 reports Bonferroni-Holm per attribute but does
not state the family. This check shows the across-scope correction of CORRECTION_FAMILIES.txt (family F): one Holm
over the 30 tests of Q1..Q4 (6 scopes x C1..C5) and a separate one over the 5 tests of Q5.
It replaces nothing. (Before the 18 Oct 2026 refresh: one Holm over all 42 tests incl. C6 and Q5; kept in
_superseded_20261018b_before_families.)
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CLAB, MAIN, ROOT, SCOPES, pfmt, save, scope_name

OUT = ROOT / "14_global_holm"
k = pd.read_csv(ROOT / "05_kruskal" / "table_kruskal_per_condition.csv")
k.to_csv(OUT / "table_global_holm.csv", index=False)
n_main = int((k.question != "q5").sum()); n_q5 = int((k.question == "q5").sum())

get = lambda q, s, c, col: k[(k.question == q) & (k.signal == s) & (k.condition == c)][col].iloc[0]
M = np.array([[get(q, s, c, "p_holm_across") for c in MAIN] for q, s in SCOPES])
P = np.array([[get(q, s, c, "p_holm") for c in MAIN] for q, s in SCOPES])
fig, ax = plt.subplots(figsize=(7.6, 4.4))
ax.imshow(M < .05, cmap="Reds", vmin=0, vmax=1.6, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{pfmt(M[i, j])}\n(per scope {pfmt(P[i, j])})", ha="center", va="center", fontsize=7)
ax.set_xticks(range(len(MAIN))); ax.set_xticklabels([f"{c}\n{CLAB[c]}" for c in MAIN], fontsize=8)
ax.set_yticks(range(len(SCOPES))); ax.set_yticklabels([scope_name(q, s) for q, s in SCOPES], fontsize=8)
ax.set_title(f"Mushroom vs DT770: Holm across scopes ({n_main} tests Q1..Q4, {n_q5} tests Q5; shaded: detected)", fontsize=9.5)
save(fig, OUT / "global_holm.png", "Kruskal-Wallis of 05_kruskal, C1..C5. Top: Holm across scopes; bracket: Holm per scope (as in 05).")

pd.set_option("display.width", 200)
print(f"family sizes: Q1..Q4 {n_main}, Q5 {n_q5}")
print(k[(k.p_holm < .05) | (k.p_holm_across < .05)][["question", "signal", "condition", "p", "p_holm", "p_holm_across"]]
      .round(4).to_string(index=False))
