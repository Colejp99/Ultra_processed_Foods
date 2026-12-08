"""Step 2: UPF intake vs diet, body composition, cardiometabolic, symptom and behavior outcomes.

For each family (diet 30, body composition 15, cardiometabolic 4, symptoms/behavior 12):
  * correlation with continuous UPF % (Pearson/Spearman rule, 95% CI), BH q within family
  * OLS per 10 percentage points: model 1 (age + sex), model 2 (+ energy), model 3 (+ BMI)
  * quartile omnibus test with statistic, df and post hoc contrasts; high vs low test
HbA1c: Jonckheere-Terpstra trend test, adjustment models and leave-one-out range.

Outputs: results/S3_<family>.csv, S3_group_omnibus.csv, S3_group_posthoc.csv, S3_HbA1c_models.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf.config import load_config, out, rng  # noqa: E402
from upf.data import analytic, read_participants  # noqa: E402
from upf.stats import bh, correlate, group_test, jonckheere, leave_one_out_p, ols_hc3, two_group_test  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
d = analytic(read_participants(cfg), "primary")
QUART = ["Q1", "Q2", "Q3", "Q4"]

omni_rows, ph_rows = [], []
for fam, label in [("diet", "Diet"), ("body_composition", "Body composition"),
                   ("cardiometabolic", "Cardiometabolic"), ("behavior", "Behavioral")]:
    rows = []
    for var in cfg[fam]:
        if var not in d or d[var].notna().sum() < 5:
            continue
        r = correlate(d["upf"], d[var])
        m1 = ols_hc3(d, var, ["upf10", "age", "female"], "upf10")
        m2 = ols_hc3(d, var, ["upf10", "age", "female", "energy"], "upf10")
        m3 = ols_hc3(d, var, ["upf10", "age", "female", "BMI"], "upf10")
        hl = two_group_test(d[var], d["HL"], ["High", "Low"])
        gt = group_test(d[var], d["Q"], order=QUART)
        rows.append(dict(var=var, method=r["method"], r=r["r"], lo=r["lo"], hi=r["hi"], p=r["p"], n=r["n"],
                         M1_b=m1["b"], M1_lo=m1["lo"], M1_hi=m1["hi"], M1_p=m1["p"],
                         M2_b=m2["b"], M2_lo=m2["lo"], M2_hi=m2["hi"], M2_p=m2["p"],
                         M3_b=m3["b"], M3_p=m3["p"], HL_test=hl.get("test"), HL_p=hl.get("p"),
                         Q_test=gt["test"], Q_p=gt["p"]))
        posthoc = gt.pop("posthoc")
        omni_rows.append(dict(block=label, var=var, **gt))
        for _, prow in posthoc.iterrows():
            ph_rows.append(dict(block=label, var=var, g1=prow.g1, g2=prow.g2, p_adj=prow.p_adj,
                                posthoc=gt["posthoc_name"], omnibus_p=gt["p"]))
    res = pd.DataFrame(rows)
    res["q"] = bh(res["p"])
    res["q_Q"] = bh(res["Q_p"])
    res.to_csv(out(cfg, f"S3_{fam}.csv"), index=False)
    print(f"{fam}: {int((res.q < 0.05).sum())} of {len(res)} variables at q < 0.05")

omni = pd.DataFrame(omni_rows)
omni["statistic"] = [
    f"{s}({a:.0f},{b:.1f}) = {v:.2f}" if s == "F" and t == "Welch ANOVA" else
    f"{s}({a:.0f},{b:.0f}) = {v:.2f}" if s == "F" else f"{s}({a:.0f}) = {v:.2f}"
    for s, a, b, v, t in zip(omni.stat_name, omni.df1, omni.df2, omni.stat, omni.test)]
omni.to_csv(out(cfg, "S3_group_omnibus.csv"), index=False)       # source of Supplementary Table 6
pd.DataFrame(ph_rows).to_csv(out(cfg, "S3_group_posthoc.csv"), index=False)

# ---------------------------------------------------------------- HbA1c
h = d.dropna(subset=["HbA1c"])
jt = jonckheere(h["HbA1c"], h["Q"], QUART, n_perm=20000, rng=rng(cfg, 2))
lo_p, hi_p = leave_one_out_p(h["upf"], h["HbA1c"])
models = [("Unadjusted", ["upf10"], h),
          ("Age + sex", ["upf10", "age", "female"], h),
          ("Age + sex + energy", ["upf10", "age", "female", "energy"], h),
          ("Age + sex + BMI", ["upf10", "age", "female", "BMI"], h),
          ("Age + sex, BMI ≤ 40", ["upf10", "age", "female"], h.loc[~h["bmi_gt40"].astype(bool)])]
hm = pd.DataFrame([dict(model=m, **ols_hc3(dd, "HbA1c", t, "upf10")) for m, t, dd in models])
hm["JT_p"] = jt["p"]
hm["loo_p_min"], hm["loo_p_max"] = lo_p, hi_p
hm.to_csv(out(cfg, "S3_HbA1c_models.csv"), index=False)
print(hm.to_string(index=False))
