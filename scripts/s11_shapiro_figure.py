"""Step 11 (figure only): the Shapiro-Wilk normality check of 02_shapiro as one overview figure.

Reads 02_shapiro/table_shapiro.csv (no new test). Rows: every scope x headphone; columns: the six conditions; each cell
shows the Shapiro-Wilk p on the listener means, shaded where normality is rejected (p < .05). This is the evidence for
using rank and count tests instead of ANOVA. Output: 02_shapiro/shapiro_overview.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CLAB, CONDS, HP, ROOT, SCOPES, pfmt, save, scope_name

OUT = ROOT / "02_shapiro"
t = pd.read_csv(OUT / "table_shapiro.csv")
rows = [(q, s, h) for q, s in SCOPES for h in HP]
P = np.array([[t[(t.question == q) & (t.signal == s) & (t.headphone == h) & (t.condition == c)].p.iloc[0] for c in CONDS]
              for q, s, h in rows])
fig, ax = plt.subplots(figsize=(8.4, 6.2))
ax.imshow(P < .05, cmap="Reds", vmin=0, vmax=1.6, aspect="auto")
for i in range(P.shape[0]):
    for j in range(P.shape[1]):
        ax.text(j, i, pfmt(P[i, j]), ha="center", va="center", fontsize=7.5)
ax.set_xticks(range(6)); ax.set_xticklabels([f"{c}\n{CLAB[c]}" for c in CONDS], fontsize=8)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{scope_name(q, s)}, {h}" for q, s, h in rows], fontsize=7.5)
ax.set_title(f"Shapiro-Wilk on listener means: normality rejected in {int((P < .05).sum())} of {P.size} cells (shaded)", fontsize=10)
save(fig, OUT / "shapiro_overview.png", "Each cell: Shapiro-Wilk p of 18 listener means. Shaded: p < .05, normality rejected.")
print("rejected", int((P < .05).sum()), "of", P.size)
