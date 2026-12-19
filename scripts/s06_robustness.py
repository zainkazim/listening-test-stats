"""Step 6: robustness of the question-level headphone comparison to listener characteristics.

The same comparison as 05_kruskal (two group Kruskal-Wallis, Mushroom vs DT770, at each room condition C1..C5, Holm over
5, all 7 scopes; before the 18 Oct 2026 refresh: C1..C6, Holm over 6) is refitted inside listener subgroups. Nothing is selected by result: every scope is refitted.
  09_experience  (a) inside experienced and inside inexperienced listeners;
                 (b) experienced vs inexperienced inside each headphone, at each condition: the comparison Richter
                     2023 made for expert vs non-expert listeners (there on the ratings, here on listener means).
  10_gender      inside male listeners only (15 Mushroom, 13 DT770). Female (3 + 4) and diverse (0 + 1) listeners
                 are too few for their own subgroup; this refit shows whether the result depends on them.
  11_age_height  inside the lower and the upper half of age and of height (split at the median of all 36; values at
                 the median go to the lower half; the split is our choice). Group balance of age and height
                 (Kruskal-Wallis) is in the log. Height is included because the BRIRs were measured at a KEMAR ear
                 height of 1.59 m.
Signal and drums are not refitted here: they have their dedicated analysis in 03_signal_drums.
Small subgroups (4 to 15 listeners per headphone; the upper age half is smallest because many listeners are exactly
at the median age): a result not detected inside a subgroup is weak evidence either way.
"""
import matplotlib.pyplot as plt
import pandas as pd

from common import CLAB, COL, DATA, MAIN, HP, PART, ROOT, SCOPES, holm, kw, listener_means, save, scope_name, two_group_boxes

log = []


def compare(data, a_col, a_vals, colors, title, path, note):
    """Two group KW at each condition for every scope; one figure per scope."""
    out = []
    for q, sig in SCOPES:
        m = listener_means(sig, by=("participant", a_col, "condition"), data=data)
        fam = []
        for c in MAIN:
            x = m[m.condition == c]
            a = x[x[a_col] == a_vals[0]][q]; b = x[x[a_col] == a_vals[1]][q]
            H, p = kw(a, b)
            fam.append(dict(question=q, signal=sig, condition=c, group_a=a_vals[0], n_a=len(a), median_a=a.median(),
                            group_b=a_vals[1], n_b=len(b), median_b=b.median(), H=H, p=p))
        for f, ph in zip(fam, holm(f["p"] for f in fam)):
            f["p_holm"] = ph
        out.extend(fam)
        vals = {g: [m[(m[a_col] == g) & (m.condition == c)][q].values for c in MAIN] for g in a_vals}
        fig, ax = plt.subplots(figsize=(8, 4.1))
        two_group_boxes(ax, a_vals, [f"{c}\n{CLAB[c]}" for c in MAIN], vals, colors, [f["p_holm"] for f in fam])
        ax.set_ylim(.6, 6.4); ax.set_yticks(range(1, 7)); ax.grid(axis="y", alpha=.3)
        ax.set_ylabel("listener mean rating"); ax.legend(fontsize=8, frameon=False, loc="lower left")
        ax.set_title(f"{title}: {scope_name(q, sig)}", fontsize=10)
        save(fig, path / f"{q}_{sig}.png", note)
    return out


def refit(subsets, folder, label):
    rows = []
    for name, data in subsets.items():
        n = data.drop_duplicates("participant").headphone.value_counts().to_dict()
        sub = folder / name.replace(" ", "_")
        sub.mkdir(parents=True, exist_ok=True)
        res = compare(data, "headphone", HP, COL, f"{label} {name} (Mushroom {n.get('Mushroom', 0)}, DT770 {n.get('DT770', 0)})",
                      sub, "Mushroom vs DT770, two group Kruskal-Wallis per condition, Holm over 5.")
        for r in res:
            r["subgroup"] = name
        rows.extend(res)
    pd.DataFrame(rows).to_csv(folder / "table_refit_mushroom_vs_dt770.csv", index=False)
    return pd.DataFrame(rows)


def summary(df, title):
    s = df[df.p_holm < .05]
    log.append(f"--- {title}: cells with p_holm < .05")
    log.append(s[["subgroup", "question", "signal", "condition", "median_a", "median_b", "p_holm"]].round(3).to_string(index=False)
               if len(s) else "none")


# 09 experience
EXPF = ROOT / "09_experience"
r = refit({e: DATA[DATA.experience == e] for e in ["experienced", "not experienced"]}, EXPF / "refit", "")
summary(r, "experience refit")
rows = []
for h in HP:
    sub = EXPF / f"experienced_vs_not_{h}"
    sub.mkdir(parents=True, exist_ok=True)
    res = compare(DATA[DATA.headphone == h], "experience", ["experienced", "not experienced"],
                  {"experienced": "#34495E", "not experienced": "#A6ACAF"}, f"{h}, experienced vs not", sub,
                  "Experienced vs inexperienced listeners, two group Kruskal-Wallis per condition, Holm over 5.")
    for x in res:
        x["subgroup"] = h
    rows.extend(res)
ex = pd.DataFrame(rows)
ex.to_csv(EXPF / "table_experienced_vs_not.csv", index=False)
summary(ex, "experienced vs not inside headphone")

# 10 gender
r = refit({"male only": DATA[DATA.participant.isin(PART[PART.gender == "male"].participant)]}, ROOT / "10_gender", "")
summary(r, "gender refit (male only)")
log.append(pd.crosstab(PART.headphone, PART.gender).to_string())

# 11 age and height
AH = ROOT / "11_age_height"
for var, unit in [("age", "years"), ("height_cm", "cm")]:
    med = PART[var].median()
    lower = PART[PART[var] <= med].participant; upper = PART[PART[var] > med].participant
    a = PART[PART.headphone == "Mushroom"][var]; b = PART[PART.headphone == "DT770"][var]
    H, p = kw(a, b)
    log.append(f"{var}: median of all {med} {unit}; Mushroom median {a.median()}, DT770 median {b.median()}, "
               f"Kruskal-Wallis p = {p:.3f}")
    r = refit({f"{var} lower half": DATA[DATA.participant.isin(lower)], f"{var} upper half": DATA[DATA.participant.isin(upper)]},
              AH / var, "")
    summary(r, f"{var} refit")
print("\n".join(log))
