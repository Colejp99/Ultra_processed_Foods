"""Step 4: alpha diversity and fungal richness vs UPF intake.

Alpha-diversity family (10 indices; BH within family): Shannon, Chao1 and Faith's PD for gut and
oral bacteria; Shannon and Chao1 for gut and oral fungi.
For each index: correlation with UPF %, quartile and high/low tests, OLS per 10 pp adjusted for
age and sex (M1), + BMI (M3), + log read depth, + sequencing run, first run only, excluding BMI > 40.

Fungal richness (Results, "Gut fungal richness"):
  * negative-binomial models of unrarefied observed ASVs (samples >= 100 reads) on UPF per 10 pp
    with log read depth (+ age + sex; + run; first run only); rate ratio per 10 pp
  * Fisher's exact test of whether samples lost at the rarefaction depth differ by high/low intake
  * rarefied Chao1 at alternative depths
  * optional: Poisson model of the number of dominant fungal genera detected (earlier profile)

Outputs: results/S6_alpha.csv, S6_fungal_sensitivity.csv, S6_fungal_genus_profile.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf.config import load_config, out, processed  # noqa: E402
from upf.data import analytic, read_participants  # noqa: E402
from upf.stats import bh, correlate, group_test, ols_hc3, two_group_test  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
part = read_participants(cfg)
d0 = analytic(part, "primary")
QUART = ["Q1", "Q2", "Q3", "Q4"]
INDICES = {"gut16S": ["shannon", "chao1", "faith_pd"], "oral16S": ["shannon", "chao1", "faith_pd"],
           "gutITS": ["shannon", "chao1"], "oralITS": ["shannon", "chao1"]}


def nb_model(df, formula):
    fit = smf.negativebinomial(formula, data=df).fit(disp=False, maxiter=500)
    b, (lo, hi) = fit.params["upf10"], fit.conf_int().loc["upf10"]
    return dict(n=int(fit.nobs), RR=np.exp(b), RR_lo=np.exp(lo), RR_hi=np.exp(hi), p=float(fit.pvalues["upf10"]))


rows, fung = [], []
for site, idx in INDICES.items():
    a = pd.read_csv(processed(cfg, f"{site}_alpha.csv"), index_col=0)
    run_col = cfg["columns"].get(f"run_{site}")
    d = d0.join(a, how="inner")
    d["log_depth"] = np.log(d["depth"])
    d["run2"] = (d[run_col] == 2).astype(float) if run_col in d else np.nan
    for ix in idx:
        r = correlate(d["upf"], d[ix])
        rs = correlate(d["upf"], d[ix], method="Spearman")
        gt = group_test(d[ix], d["Q"], order=QUART)
        hl = two_group_test(d[ix], d["HL"], ["High", "Low"])
        m1 = ols_hc3(d, ix, ["upf10", "age", "female"], "upf10")
        m3 = ols_hc3(d, ix, ["upf10", "age", "female", "BMI"], "upf10")
        md = ols_hc3(d, ix, ["upf10", "age", "female", "log_depth"], "upf10")
        mr = ols_hc3(d, ix, ["upf10", "age", "female", "run2"], "upf10") if d["run2"].notna().any() else {}
        r1 = d.loc[d["run2"] == 0] if d["run2"].notna().any() else d.iloc[0:0]
        r1c = correlate(r1["upf"], r1[ix]) if len(r1) > 4 else {}
        nf = d.loc[~d["bmi_gt40"].astype(bool)]
        mnf = ols_hc3(nf, ix, ["upf10", "age", "female"], "upf10")
        dep = correlate(d["upf"], d["depth"], method="Spearman")
        rows.append(dict(
            site=site, index=ix, n=r["n"], Q_n=",".join(str((d.Q == q).sum()) for q in QUART),
            corr_method=r["method"], r=r["r"], r_lo=r["lo"], r_hi=r["hi"], p_corr=r["p"],
            spearman_rho=rs["r"], spearman_p=rs["p"], Q_test=gt["test"], Q_stat=gt["stat"],
            Q_df1=gt["df1"], Q_df2=gt["df2"], Q_p=gt["p"], Q_es=gt["es"],
            Q_medians=",".join(f"{gt.get(q + '_median', np.nan):.2f}" for q in QUART),
            HL_test=hl.get("test"), HL_stat=hl.get("stat"), HL_p=hl.get("p"), HL_es=hl.get("es"),
            M1_b=m1["b"], M1_lo=m1["lo"], M1_hi=m1["hi"], M1_p=m1["p"], M3_b=m3["b"], M3_p=m3["p"],
            Mdepth_b=md["b"], Mdepth_p=md["p"], Mrun_b=mr.get("b"), Mrun_p=mr.get("p"),
            run1only_n=r1c.get("n"), run1only_r=r1c.get("r"), run1only_p=r1c.get("p"),
            noBMI40_n=mnf["n"], noBMI40_b=mnf["b"], noBMI40_p=mnf["p"],
            depth_vs_upf_rho=dep["r"], depth_vs_upf_p=dep["p"]))

    if site.endswith("ITS"):
        counts = pd.read_csv(processed(cfg, f"{site}_counts.csv"), index_col=0)
        nb = d0.copy()
        nb["obs"] = (counts > 0).sum(axis=1).reindex(nb.index)
        nb["depth_raw"] = counts.sum(axis=1).reindex(nb.index)
        nb = nb.loc[nb["depth_raw"] >= cfg["fungal_min_reads_nb"]].copy()
        nb["log_depth"] = np.log(nb["depth_raw"])
        nb["run2"] = (nb[run_col] == 2).astype(float) if run_col in nb else np.nan
        for name, f, dd in [
            ("NB obs ~ UPF + log depth", "obs ~ upf10 + log_depth", nb),
            ("NB obs ~ UPF + log depth + age + sex", "obs ~ upf10 + log_depth + age + female", nb),
            ("NB obs ~ UPF + log depth + age + sex + run", "obs ~ upf10 + log_depth + age + female + run2", nb),
            ("NB run-1 only", "obs ~ upf10 + log_depth + age + female", nb.loc[nb["run2"] == 0])]:
            if "run2" in f or name.startswith("NB run"):
                if nb["run2"].isna().all():
                    continue
            fung.append(dict(site=site, model=name, **nb_model(dd, f)))
        # samples lost at the rarefaction depth, by high/low intake
        have = d0.index.intersection(counts.index)
        lost = counts.loc[have].sum(axis=1) < cfg["rarefaction_depth"][site]
        tab = pd.crosstab(lost, d0.loc[have, "HL"])
        if tab.shape == (2, 2):
            fung.append(dict(site=site, model="Fisher: lost at rarefaction depth by High/Low",
                             n=int(tab.values.sum()), p=stats.fisher_exact(tab.values)[1],
                             lost_high=int(tab.loc[True, "High"]), lost_low=int(tab.loc[True, "Low"])))
        for dep in cfg["fungal_depth_sensitivity"]:
            ad = pd.read_csv(processed(cfg, f"{site}_alpha_depth{dep}.csv"), index_col=0)
            dd = d0.join(ad, how="inner")
            c = correlate(dd["upf"], dd["chao1"], method="Spearman")
            fung.append(dict(site=site, model=f"rarefied Chao1 @{dep}", n=c["n"], rho=c["r"], p=c["p"]))

res = pd.DataFrame(rows)
for col, qcol in [("p_corr", "q_corr"), ("M1_p", "q_M1"), ("Q_p", "q_Q")]:
    res[qcol] = bh(res[col])
res.to_csv(out(cfg, "S6_alpha.csv"), index=False)
pd.DataFrame(fung).to_csv(out(cfg, "S6_fungal_sensitivity.csv"), index=False)
print(res[["site", "index", "n", "r", "p_corr", "q_corr"]].to_string(index=False))
print(pd.DataFrame(fung).to_string(index=False))

# ---------------------------------------------------------------- optional: earlier genus profile
gp = cfg["paths"]["fungal_genus_profile"]
if Path(gp).exists():
    prof = pd.read_csv(gp, index_col=0)                        # participants x 20 genera (presence 0/1)
    dd = part.join(prof.sum(axis=1).rename("n_genera"), how="inner")
    fit = smf.poisson("n_genera ~ upf10 + age + female", data=dd).fit(disp=False)
    ci = fit.conf_int().loc["upf10"]
    pd.DataFrame([dict(n=int(fit.nobs), RR=np.exp(fit.params["upf10"]), RR_lo=np.exp(ci[0]),
                       RR_hi=np.exp(ci[1]), p=fit.pvalues["upf10"],
                       rho=correlate(dd["upf"], dd["n_genera"], "Spearman")["r"],
                       p_rho=correlate(dd["upf"], dd["n_genera"], "Spearman")["p"])]
                 ).to_csv(out(cfg, "S6_fungal_genus_profile.csv"), index=False)
