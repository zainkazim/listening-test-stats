"""Step 9 (SENSITIVITY CHECK): leave one listener out for the between-headphone comparison of 05_kruskal.

The 05_kruskal comparison (two group Kruskal-Wallis per condition) is repeated 36 times, each time without one
listener (17 vs 18 listeners). Both correction families are kept separate: Holm per scope (C1..C5, as in 05)
and Holm across scopes (Q1..Q4 30 tests, Q5 5 tests, as in 14). Before the 18 Oct 2026 refresh: 6 conditions and
all 42 tests; kept in _superseded_20261018b_before_families. Records only, no Results item. For every cell the largest p across the 36 runs shows whether a detected
result depends on one listener; cells that become detected only without one listener are listed too.
No listener is excluded from any other step by this check.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CLAB, COL, DATA, MAIN, ROOT, SCOPES, holm, holm_across, kw, listener_means, pfmt, save, scope_name

OUT = ROOT / "15_leave_one_out"
OUT.mkdir(exist_ok=True)
ppl = DATA[["participant", "headphone"]].drop_duplicates().sort_values("participant")


def run(data):
    rows = []
    for q, sig in SCOPES:
        m = listener_means(sig, data=data)
        fam = []
        for c in MAIN:
            x = m[m.condition == c]
            H, p = kw(x[x.headphone == "Mushroom"][q], x[x.headphone == "DT770"][q])
            fam.append(dict(question=q, signal=sig, condition=c, p=p))
        for f, ph in zip(fam, holm(f["p"] for f in fam)):
            f["p_holm"] = ph; rows.append(f)
    r = pd.DataFrame(rows)
    r["p_holm_all42"] = holm_across(r)  # column name kept from the first version: now Holm across scopes
    return r


full = run(DATA).assign(left_out="none", left_out_headphone="none")
runs = [run(DATA[DATA.participant != pid]).assign(left_out=pid, left_out_headphone=h)
        for pid, h in ppl.itertuples(index=False)]
loo = pd.concat(runs, ignore_index=True)
pd.concat([full, loo]).to_csv(OUT / "table_leave_one_out.csv", index=False)

key = ["question", "signal", "condition"]
summ = full[key + ["p_holm", "p_holm_all42"]].rename(columns={"p_holm": "full_p_holm", "p_holm_all42": "full_p_holm_all42"})
for fam in ["p_holm", "p_holm_all42"]:
    g = loo.groupby(key)
    worst = loo.loc[g[fam].idxmax(), key + [fam, "left_out"]].rename(columns={fam: f"max_{fam}", "left_out": f"max_{fam}_without"})
    summ = summ.merge(worst, on=key).merge(g[fam].min().rename(f"min_{fam}").reset_index(), on=key)
    summ = summ.merge(g[fam].apply(lambda s: int((s < .05).sum())).rename(f"runs_detected_{fam}").reset_index(), on=key)
summ.to_csv(OUT / "table_leave_one_out_summary.csv", index=False)

# one figure per cell that is detected in the full data or in any leave-one-out run, under either family
show = summ[(summ.full_p_holm < .05) | (summ.runs_detected_p_holm > 0) |
            (summ.full_p_holm_all42 < .05) | (summ.runs_detected_p_holm_all42 > 0)]
for r in show.itertuples(index=False):
    d = loo[(loo.question == r.question) & (loo.signal == r.signal) & (loo.condition == r.condition)]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(d))
    for fam, mk, lab, full_p in [("p_holm", "o", "Holm per scope (C1..C5)", r.full_p_holm),
                                 ("p_holm_all42", "^", "Holm across scopes", r.full_p_holm_all42)]:
        ec = "none" if mk == "o" else "black"
        ax.scatter(x, d[fam], marker=mk, c=[COL[h] for h in d.left_out_headphone], s=22, edgecolors=ec, linewidths=.4)
        ax.scatter([], [], marker=mk, c="#888888", s=22, edgecolors=ec, linewidths=.4, label=f"{lab}; all 36: {pfmt(full_p)}")
    ax.axhline(.05, color="black", lw=.8, ls="--")
    ax.set_yscale("log"); ax.set_ylim(top=1.5); ax.set_ylabel("Holm p without this listener")
    ax.set_xticks(x); ax.set_xticklabels(d.left_out, rotation=90, fontsize=6.5)
    for t, h in zip(ax.get_xticklabels(), d.left_out_headphone):
        t.set_color(COL[h])
    ax.legend(fontsize=7.5, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_title(f"{scope_name(r.question, r.signal)}, {CLAB[r.condition]}: Mushroom vs DT770, one listener left out",
                 fontsize=10, pad=22)
    save(fig, OUT / f"{r.question}_{r.signal}_{r.condition}.png",
         "Kruskal-Wallis on listener means, 36 runs of 35 listeners. Label color: headphone of the left-out listener. Dashed: .05.")

pd.set_option("display.width", 220)
print(show.round(4).to_string(index=False))
