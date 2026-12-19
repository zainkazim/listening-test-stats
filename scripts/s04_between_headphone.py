"""Step 4: Mushroom vs DT770 condition by condition. Three separate outputs, none of them an omnibus test.

Correction families: CORRECTION_FAMILIES.txt (refresh 18 Oct 2026; C6 anchor in its own family over the 7 scopes,
across-scope columns with Q1..Q4 and Q5 as separate families). Earlier outputs (Holm over 6 incl. C6, change test
over 5 incl. C6) are kept in _superseded_20261018b_before_families.

05_kruskal  Two group Kruskal-Wallis on listener means at each room condition, the test Richter 2023 used between
            two listener groups per condition (there on the ratings, without correction).
            Ours: listener means, Holm over C1..C5 of a scope; p_holm_across over all scopes (Q1..Q4 / Q5).
06_fisher   Fisher exact on the number of listeners on the YES side. Werner 2016, 2017 and Goetz 2016 used Fisher
            on yes/no externalization judgments. The yes/no split of our six point ratings (listener mean > 3.5;
            check with >= 3.5) is our construction. Holm over C1..C5.
12_exploratory_change  Kruskal-Wallis on each listener's change from their own C1 at C2..C5, Holm over 4;
            p_holm_across over all scopes (Q1..Q4 / Q5). What it assumes and establishes: 12_exploratory_change/METHOD.txt.
C6 in all three: one test per scope, Holm over the 7 scopes (table_anchor_C6.csv in each folder).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

from common import (ANCHOR, CLAB, COL, CONDS, HP, MAIN, ROOT, RTS, SCOPES, holm, holm_across, kw, listener_means,
                    pfmt, save, scope_name, two_group_boxes)

KW, FI, EX = ROOT / "05_kruskal", ROOT / "06_fisher", ROOT / "12_exploratory_change"
RULES = [("> 3.5", lambda v: v > 3.5, "above_3.5"), (">= 3.5", lambda v: v >= 3.5, "from_3.5_sensitivity")]


def odds_ratio(a, b, c, e):
    if 0 in (a, b, c, e):
        a, b, c, e = a + .5, b + .5, c + .5, e + .5
    o = (a * e) / (b * c); se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / e)
    return o, np.exp(np.log(o) - 1.96 * se), np.exp(np.log(o) + 1.96 * se)


def fisher_row(x, q, thr, base):
    pm = thr(x[x.headphone == "Mushroom"][q]); pdt = thr(x[x.headphone == "DT770"][q])
    a, b, cc, e = int(pm.sum()), int((~pm).sum()), int(pdt.sum()), int((~pdt).sum())
    o, lo, hi = odds_ratio(a, b, cc, e)
    ml, mh = proportion_confint(a, a + b, method="beta"); dl, dh = proportion_confint(cc, cc + e, method="beta")
    return dict(base, mushroom_yes=a, mushroom_n=a + b, mushroom_share=a / (a + b), mushroom_ci_lo=ml,
                mushroom_ci_hi=mh, dt770_yes=cc, dt770_n=cc + e, dt770_share=cc / (cc + e), dt770_ci_lo=dl,
                dt770_ci_hi=dh, odds_ratio=o, or_ci_lo=lo, or_ci_hi=hi, p=stats.fisher_exact([[a, b], [cc, e]])[1])


def holm_within(df, keys):
    return df.groupby(keys).p.transform(lambda s: holm(s))


rk, rf, rc, ak, af, ac, M = [], [], [], [], [], [], {}
for q, sig in SCOPES:
    m = listener_means(sig); M[(q, sig)] = m
    w = m.pivot_table(index=["participant", "headphone"], columns="condition", values=q).reset_index()
    for c in CONDS:
        x = m[m.condition == c]
        a = x[x.headphone == "Mushroom"][q]; b = x[x.headphone == "DT770"][q]
        H, p = kw(a, b)
        (ak if c == ANCHOR else rk).append(dict(question=q, signal=sig, condition=c, median_mushroom=a.median(),
                                                median_dt770=b.median(), H=H, p=p))
        for rule, thr, _ in RULES:
            (af if c == ANCHOR else rf).append(fisher_row(x, q, thr, dict(question=q, signal=sig, rule=rule, condition=c)))
        if c != "C1":
            ch = w[c] - w["C1"]
            a = ch[w.headphone == "Mushroom"]; b = ch[w.headphone == "DT770"]
            H, p = kw(a, b)
            (ac if c == ANCHOR else rc).append(dict(question=q, signal=sig, condition=c, median_change_mushroom=a.median(),
                                                    median_change_dt770=b.median(), H=H, p=p))
rk, rf, rc, ak, af, ac = map(pd.DataFrame, (rk, rf, rc, ak, af, ac))
rk["p_holm"] = holm_within(rk, ["question", "signal"]); rk["p_holm_across"] = holm_across(rk)
rf["p_holm"] = holm_within(rf, ["question", "signal", "rule"])
rc["p_holm"] = holm_within(rc, ["question", "signal"]); rc["p_holm_across"] = holm_across(rc)
ak["p_holm"] = holm(ak.p); ac["p_holm"] = holm(ac.p); af["p_holm"] = holm_within(af, ["rule"])

for (q, sig), m in M.items():
    sel = lambda d: d[(d.question == q) & (d.signal == sig)]
    pk = list(sel(rk).p_holm) + [sel(ak).p_holm.iloc[0]]
    vals = {h: [m[(m.headphone == h) & (m.condition == c)][q].values for c in CONDS] for h in HP}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    two_group_boxes(ax, HP, [f"{c}\n{CLAB[c]}" + (" (anchor)" if c == ANCHOR else "") for c in CONDS], vals, COL, pk)
    ax.axvline(4.5, color="grey", lw=.8, ls=":")
    ax.set_ylim(.6, 6.4); ax.set_yticks(range(1, 7)); ax.grid(axis="y", alpha=.3)
    ax.set_ylabel("listener mean rating"); ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.set_title(f"{scope_name(q, sig)}: Mushroom vs DT770 at each room condition", fontsize=10)
    save(fig, KW / f"{q}_{sig}.png", "Two group Kruskal-Wallis per condition, Holm over C1..C5; C6 anchor: Holm over 7 scopes.")

    for rule, _, tag in RULES:
        f6 = pd.concat([sel(rf)[sel(rf).rule == rule], sel(af)[sel(af).rule == rule]])
        fig, ax = plt.subplots(figsize=(7.4, 3.9))
        x = np.arange(6)
        for off, key, h in [(-.1, "mushroom", "Mushroom"), (.1, "dt770", "DT770")]:
            s_ = f6[f"{key}_share"].values; lo = f6[f"{key}_ci_lo"].values; hi = f6[f"{key}_ci_hi"].values
            ax.errorbar(x + off, s_, yerr=[s_ - lo, hi - s_], fmt="o", color=COL[h], capsize=3, label=h)
        ax.axvline(4.5, color="grey", lw=.8, ls=":")
        ax.set_xticks(x); ax.set_xticklabels([f"{c}\n{CLAB[c]}\np_holm {pfmt(p)}" for c, p in zip(f6.condition, f6.p_holm)], fontsize=7.5)
        ax.set_ylim(-.05, 1.05); ax.set_ylabel("share of listeners on the YES side")
        ax.legend(fontsize=8, frameon=False, loc="lower left")
        ax.set_title(f"{scope_name(q, sig)}: listeners on the YES side (mean {rule})", fontsize=10)
        save(fig, FI / f"{q}_{sig}_{tag}.png",
             "Fisher exact, Holm over C1..C5; C6 anchor: Holm over 7 scopes; 95 % binomial CI. Threshold is our construction.")

    w = m.pivot_table(index=["participant", "headphone"], columns="condition", values=q).reset_index()
    pc = list(sel(rc).p_holm) + [sel(ac).p_holm.iloc[0]]
    vals = {h: [(w[c] - w["C1"])[w.headphone == h].values for c in CONDS[1:]] for h in HP}
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    two_group_boxes(ax, HP, [f"{c}\n{CLAB[c]}" + (" (anchor)" if c == ANCHOR else "") for c in CONDS[1:]], vals, COL, pc)
    ax.axvline(3.5, color="grey", lw=.8, ls=":")
    ax.axhline(0, color="grey", lw=.8); ax.grid(axis="y", alpha=.3)
    ax.set_ylabel("change from own C1 (scale points)"); ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.set_title(f"{scope_name(q, sig)}: change from the measured room", fontsize=10)
    save(fig, EX / f"{q}_{sig}.png", "Kruskal-Wallis on change from own C1, Holm over C2..C5; C6 anchor: Holm over 7 scopes.")

for df, path in [(rk, KW / "table_kruskal_per_condition.csv"), (ak, KW / "table_anchor_C6.csv"),
                 (rf, FI / "table_fisher.csv"), (af, FI / "table_anchor_C6.csv"),
                 (rc, EX / "table_change_from_C1.csv"), (ac, EX / "table_anchor_C6.csv")]:
    df.to_csv(path, index=False)
pd.set_option("display.width", 200)
for name, d in [("KRUSKAL per condition", rk), ("FISHER > 3.5", rf[rf.rule == "> 3.5"]),
                ("FISHER >= 3.5", rf[rf.rule == ">= 3.5"]), ("CHANGE from C1", rc),
                ("C6 anchor: KRUSKAL", ak), ("C6 anchor: CHANGE", ac), ("C6 anchor: FISHER", af)]:
    print(f"--- {name}: p_holm < .05")
    print(d[d.p_holm < .05].round(4).to_string(index=False) if (d.p_holm < .05).any() else "none")
