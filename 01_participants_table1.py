"""Step 1: analytic samples, participant flow counts and Table 1.

Outputs
  data/processed/participants.csv   participant-level analysis file (all completers, with flags)
  results/01_analytic_samples.csv   n per analytic sample and the excluded IDs
  results/Table1.csv                characteristics by UPF quartile (primary sample, n = 48)
  results/T1_fisher.csv             Fisher-Freeman-Halton tests for categorical rows
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf.config import load_config, out  # noqa: E402
from upf.data import SAMPLES, analytic, load_participants, save_participants  # noqa: E402
from upf.stats import fisher_rxc, group_test  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
df = load_participants(cfg)
save_participants(cfg, df)

rows = []
for name, col in SAMPLES.items():
    rows.append(dict(sample=name, n=int(df[col].sum()),
                     excluded=";".join(df.index[~df[col].astype(bool)])))
pd.DataFrame(rows).to_csv(out(cfg, "01_analytic_samples.csv"), index=False)
print(pd.DataFrame(rows)[["sample", "n"]].to_string(index=False))

d = analytic(df, "primary")
quart = ["Q1", "Q2", "Q3", "Q4"]


def fmt_cont(x, normal):
    x = x.dropna()
    if normal:
        return f"{x.mean():.1f} ± {x.std(ddof=1):.1f}"
    return f"{x.median():.1f} ({x.quantile(.25):.1f}, {x.quantile(.75):.1f})"


cont = {"UPF, % of energy": "upf", "Age, years": "age", "BMI, kg m-2": "BMI",
        "Energy intake, kcal per day": "energy", "Physical activity, MET-min per week": "MET-min/wk"}
t1 = []
for label, col in cont.items():
    if col not in d:
        continue
    gt = group_test(d[col], d["Q"], order=quart)
    normal = gt["test"] in ("ANOVA", "Welch ANOVA")
    row = {"Characteristic": label, "All": fmt_cont(d[col], normal)}
    for q in quart:
        row[q] = fmt_cont(d.loc[d.Q == q, col], normal)
    row.update(test=gt["test"], statistic=f"{gt['stat_name']}({gt['df1']:.0f}"
               + (f",{gt['df2']:.1f})" if not np.isnan(gt["df2"]) else ")") + f" = {gt['stat']:.2f}",
               P=gt["p"])
    t1.append(row)

fish = []
for label, raw in cfg["table1_categorical"].items():
    if raw not in d:
        continue
    tab = pd.crosstab(d[raw], d["Q"]).reindex(columns=quart, fill_value=0)
    p = fisher_rxc(tab)
    fish.append(dict(var=label, p=p, method="Fisher-Freeman-Halton", levels=len(tab)))
    if p < 0.05:  # Holm-adjusted pairwise Fisher tests between quartiles (letters in Table 1)
        from itertools import combinations
        from upf.stats import holm
        pr = [dict(var=label, g1=a, g2=b, p=fisher_rxc(tab[[a, b]].loc[tab[[a, b]].sum(axis=1) > 0]))
              for a, b in combinations(quart, 2)]
        pr = pd.DataFrame(pr)
        pr["p_holm"] = holm(pr["p"])
        pr.to_csv(out(cfg, f"T1_pairs_{raw}.csv"), index=False)
    t1.append({"Characteristic": label, "test": "Fisher exact", "P": p})
    for lev, r in tab.iterrows():
        tot = r.sum()
        row = {"Characteristic": f"   {lev}", "All": f"{tot} ({100 * tot / len(d):.0f})"}
        for q in quart:
            nq = (d.Q == q).sum()
            row[q] = f"{r[q]} ({100 * r[q] / nq:.0f})"
        t1.append(row)

pd.DataFrame(t1).to_csv(out(cfg, "Table1.csv"), index=False)
pd.DataFrame(fish).to_csv(out(cfg, "T1_fisher.csv"), index=False)
print("Table 1 written")
