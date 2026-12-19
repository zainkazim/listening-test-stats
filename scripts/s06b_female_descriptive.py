# Step 10 addition (20 Oct 2026): female listeners per headphone, descriptive only.
# 3 Mushroom vs 4 DT770: the smallest two-sided exact rank p is 2/35 = .057, so no test can reach .05; medians only.
# Run from scripts\:  python -E -s s06b_female_descriptive.py
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "10_gender"
COND = ["C1", "C2", "C3", "C4", "C5"]
SCOPES = [("q1", None), ("q2", None), ("q3", "speech"), ("q3", "sax"), ("q4", "speech"), ("q4", "sax"), ("q5", None)]

t = pd.read_csv(ROOT / "00_data" / "trials_long.csv")
p = pd.read_csv(ROOT / "00_data" / "participants_clean.csv")[["participant", "gender"]]
t = t.merge(p, on="participant")
t = t[t.condition.isin(COND)]
rows = []
for q, sig in SCOPES:
    d = t if sig is None else t[t.signal == sig]
    m = d.groupby(["participant", "headphone", "gender", "condition"])[q].mean().reset_index()
    for g in ["female", "male"]:
        for hp in ["Mushroom", "DT770"]:
            s = m[(m.gender == g) & (m.headphone == hp)]
            for c in COND:
                v = s[s.condition == c][q]
                rows.append(dict(question=q, signal=sig or "pooled", gender=g, headphone=hp, condition=c,
                                 n=len(v), median=v.median()))
out = pd.DataFrame(rows)
out.to_csv(OUT / "table_female_male_medians.csv", index=False)
print(out.pivot_table(index=["question", "signal", "gender", "headphone"], columns="condition", values="median").to_string())
