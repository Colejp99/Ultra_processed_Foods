"""Step 12: robustness to the analytic sample and to diet quality (Supplementary Tables 18 and 19).

S18 - four analytic samples: primary (n = 48; implausible energy excluded), all completers (n = 51),
      Goldberg-plausible (EI:BMR 1.003-2.395), primary excluding BMI > 40.
      Key host, diet and fungal outcomes, and the UPF % | age, sex PERMANOVA for bacterial communities.
      Also writes the per-participant energy-plausibility table.
S19 - diet quality:
      alpha diversity and the fungal NB model with per-SD fiber density or HEI-2020 added;
      UPF % marginal PERMANOVA after age, sex and fiber or HEI-2020 (five blocks);
      diet-variable screen: each of the 31 terms (UPF % + 30 diet variables) in a marginal
      PERMANOVA after age and sex, BH within block;
      whole diet profile (autoscaled 30 variables, Euclidean) vs each community: Mantel and PROTEST.

Outputs: results/S18_robustness.csv, S18_permanova.csv, S18_energy_plausibility.csv,
         S19_diet_quality_alpha.csv, S19_permanova_diet_adjusted.csv, S19_diet_screen.csv, S19_diet_profile.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf.config import load_config, out, processed  # noqa: E402
from upf.data import analytic, read_participants, schofield_bmr_kcal  # noqa: E402
from upf.rbridge import mantel_protest, run_permanova  # noqa: E402
from upf.stats import bh, correlate, ols_hc3, zscore  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
part = read_participants(cfg)
perm, seed = cfg["permutations_permanova"], cfg["seed"]
LAB = {"gut16S": "Gut bacteria", "oral16S": "Oral bacteria", "gutITS": "Gut fungi", "oralITS": "Oral fungi"}
SCEN = {"primary": "Primary", "all51": "All completers", "goldberg": "Goldberg-plausible",
        "no_bmi40": "Primary, BMI ≤ 40"}
KEY_DIET = {"Fiber": "Fiber density", "Potassium": "Potassium density", "Magnesium": "Magnesium density",
            "Added sugars (%E)": "Added sugars (% energy)"}


def nb_rr(d, counts):
    nb = d.copy()
    nb["obs"] = (counts > 0).sum(axis=1).reindex(nb.index)
    nb["depth_raw"] = counts.sum(axis=1).reindex(nb.index)
    nb = nb.loc[nb["depth_raw"] >= cfg["fungal_min_reads_nb"]].copy()
    nb["log_depth"] = np.log(nb["depth_raw"])
    fit = smf.negativebinomial("obs ~ upf10 + log_depth + age + female", data=nb).fit(disp=False, maxiter=500)
    lo, hi = fit.conf_int().loc["upf10"]
    return dict(est=np.exp(fit.params["upf10"]), lo=np.exp(lo), hi=np.exp(hi), p=fit.pvalues["upf10"], n=int(fit.nobs))


gut_its = pd.read_csv(processed(cfg, "gutITS_counts.csv"), index_col=0)
gut_its_alpha = pd.read_csv(processed(cfg, "gutITS_alpha.csv"), index_col=0)
rows, prow = [], []
for key, label in SCEN.items():
    d = analytic(part, key)
    lab = f"{label} (n = {len(d)})"
    diet = pd.DataFrame([dict(var=v, **correlate(d["upf"], d[v])) for v in cfg["diet"]])
    diet["q"] = bh(diet["p"])
    rows.append(dict(scenario=lab, outcome="Diet variables with q < 0.05 (of 30)", method="count",
                     est=int((diet["q"] < 0.05).sum()), n=len(d)))
    for v, nm in KEY_DIET.items():
        r = diet.set_index("var").loc[v]
        rows.append(dict(scenario=lab, outcome=nm, method="r" if r["method"] == "Pearson" else "ρ", est=r["r"],
                         n=r["n"], lo=r["lo"], hi=r["hi"], p=r["p"], q=r["q"]))
    for v, nm in [("Energy (kcal/d)", "Energy intake"), ("BMI", "BMI")]:
        c = correlate(d["upf"], d[v])
        rows.append(dict(scenario=lab, outcome=nm, method="r" if c["method"] == "Pearson" else "ρ", est=c["r"],
                         n=c["n"], lo=c["lo"], hi=c["hi"], p=c["p"]))
    o = ols_hc3(d, "BMI", ["upf10", "age", "female"], "upf10")
    rows.append(dict(scenario=lab, outcome="BMI, β per 10 pp (age, sex)", method="β", est=o["b"], n=o["n"],
                     lo=o["lo"], hi=o["hi"], p=o["p"]))
    for v, nm in [("FMI", "Fat-mass index"), ("HbA1c", "HbA1c"), ("GSRS total", "GSRS total")]:
        c = correlate(d["upf"], d[v])
        rows.append(dict(scenario=lab, outcome=nm, method="r" if c["method"] == "Pearson" else "ρ", est=c["r"],
                         n=c["n"], lo=c["lo"], hi=c["hi"], p=c["p"]))
    c = correlate(d["upf"], gut_its_alpha["chao1"].reindex(d.index), method="Spearman")
    rows.append(dict(scenario=lab, outcome="Gut fungal Chao1", method="ρ", est=c["r"], n=c["n"], lo=c["lo"],
                     hi=c["hi"], p=c["p"]))
    rows.append(dict(scenario=lab, outcome="Gut fungal ASVs, NB rate ratio per 10 pp", method="RR",
                     **nb_rr(d, gut_its)))
    for site in ["gut16S", "oral16S"]:
        for dist in ["BrayCurtis", "Aitchison"]:
            D = pd.read_csv(processed(cfg, f"{site}_{dist.lower()}.csv"), index_col=0)
            r = run_permanova([dict(name="m", formula="~ age + female + upf10", by="margin",
                                    subset=list(d.index))], D, part[["age", "female", "upf10"]], perm, seed)
            r = r[r["term"] == "upf10"].iloc[0]
            prow.append(dict(scenario=lab, site=site, distance=dist, n=r["n"], R2=r["R2"], p=r["p"]))
pd.DataFrame(rows).to_csv(out(cfg, "S18_robustness.csv"), index=False)
pd.DataFrame(prow).to_csv(out(cfg, "S18_permanova.csv"), index=False)

c = cfg["columns"]
ep = part[["female", "age", c["weight"], "energy", "EI_BMR", "implausible_energy", "BMI", "upf"]].copy()
ep["BMR_schofield"] = schofield_bmr_kcal(part[c["weight"]], part["female"])
g = cfg["goldberg"]
ep["goldberg_class"] = np.select([ep["EI_BMR"] < g["lower"], ep["EI_BMR"] > g["upper"]], ["under", "over"],
                                 "plausible")
ep.to_csv(out(cfg, "S18_energy_plausibility.csv"))

# ================================================================ S19: diet quality
d = analytic(part, "primary")
d["fiber_z"] = zscore(d["Fiber"])
d["hei_z"] = zscore(d["HEI-2020"])
a_rows = []
for site, lab in LAB.items():
    a = pd.read_csv(processed(cfg, f"{site}_alpha.csv"), index_col=0)
    for ix, nm in [("shannon", "Shannon"), ("chao1", "Chao1"), ("faith_pd", "Faith's PD")]:
        if ix not in a:
            continue
        dd = d.join(a[[ix]], how="inner")
        sd_y = dd[ix].std(ddof=1)
        sd_x = dd["upf10"].std(ddof=1)
        for model, extra in [("Age + sex", []), ("+ fiber density", ["fiber_z"]), ("+ HEI-2020", ["hei_z"])]:
            o = ols_hc3(dd, ix, ["upf10", "age", "female"] + extra, "upf10")
            row = dict(endpoint=f"{lab} {nm}", model=model, n=o["n"], b_upf=o["b"], lo=o["lo"], hi=o["hi"], p=o["p"],
                       b_upf_sd=o["b"] * sd_x / sd_y)
            if extra:
                od = ols_hc3(dd, ix, ["upf10", "age", "female"] + extra, extra[0])
                row.update(diet_term=extra[0], b_diet_sd=od["b"] / sd_y, p_diet=od["p"])
            a_rows.append(row)
nb = d.copy()
nb["obs"] = (gut_its > 0).sum(axis=1).reindex(nb.index)
nb["depth_raw"] = gut_its.sum(axis=1).reindex(nb.index)
nb = nb.loc[nb["depth_raw"] >= cfg["fungal_min_reads_nb"]].copy()
nb["log_depth"] = np.log(nb["depth_raw"])
for model, extra in [("Age + sex", ""), ("+ fiber density", " + fiber_z"), ("+ HEI-2020", " + hei_z")]:
    fit = smf.negativebinomial(f"obs ~ upf10 + log_depth + age + female{extra}", data=nb).fit(disp=False, maxiter=500)
    lo, hi = fit.conf_int().loc["upf10"]
    row = dict(endpoint="Gut fungal ASVs (NB rate ratio)", model=model, n=int(fit.nobs),
               b_upf=np.exp(fit.params["upf10"]), lo=np.exp(lo), hi=np.exp(hi), p=fit.pvalues["upf10"])
    if extra:
        t = extra.split("+ ")[1]
        row.update(diet_term=t, b_diet_sd=np.exp(fit.params[t]), p_diet=fit.pvalues[t])
    a_rows.append(row)
pd.DataFrame(a_rows).to_csv(out(cfg, "S19_diet_quality_alpha.csv"), index=False)

# community blocks: Bray-Curtis for microbial communities, Euclidean for the metabolome
dists = {LAB[s]: pd.read_csv(processed(cfg, f"{s}_braycurtis.csv"), index_col=0) for s in LAB}
met = processed(cfg, "metabolome_autoscaled.csv")
if met.exists():
    X = pd.read_csv(met, index_col=0)
    dists["Fecal metabolome"] = pd.DataFrame(squareform(pdist(X.values)), index=X.index, columns=X.index)
diet_vars = list(cfg["diet"].keys())
meta = d[["age", "female", "upf10", "fiber_z", "hei_z"]].copy()
safe = {v: f"diet{i:02d}" for i, v in enumerate(diet_vars)}
for v, s in safe.items():
    meta[s] = zscore(d[v])

adj, screen, prof = [], [], []
Z = d[diet_vars].apply(zscore).dropna()
Ddiet = pd.DataFrame(squareform(pdist(Z.values)), index=Z.index, columns=Z.index)
for block, D in dists.items():
    pm = cfg["permutations_metabolome"] if block == "Fecal metabolome" else perm
    for t, lab in [("fiber_z", "Fiber"), ("hei_z", "HEI-2020")]:
        r = run_permanova([dict(name="m", formula=f"~ age + female + {t} + upf10", by="margin", subset=None)],
                          D, meta, pm, seed).set_index("term")
        adj.append(dict(block=block, adjusted_for=lab, n=r.loc["upf10", "n"], R2_upf=r.loc["upf10", "R2"],
                        p_upf=r.loc["upf10", "p"], R2_diet=r.loc[t, "R2"], p_diet=r.loc[t, "p"]))
    models = [dict(name="UPF%", formula="~ age + female + upf10", by="margin", subset=None)]
    models += [dict(name=v, formula=f"~ age + female + {s}", by="margin", subset=None) for v, s in safe.items()]
    r = run_permanova(models, D, meta, pm, seed)
    r = r[~r["term"].isin(["age", "female", "Residual", "Total"])]
    blk = pd.DataFrame(dict(block=block, term=r["model"].values, n=r["n"].values, R2=r["R2"].values, p=r["p"].values))
    blk["q"] = bh(blk["p"])
    screen.append(blk)
    mp = mantel_protest(Ddiet, D, perm, seed)
    prof.append(dict(block=block, n=mp["n"], mantel_r=mp["mantel_r"], mantel_p=mp["mantel_p"],
                     protest_r=mp["protest_r"], protest_p=mp["protest_p"]))
pd.DataFrame(adj).to_csv(out(cfg, "S19_permanova_diet_adjusted.csv"), index=False)
pd.concat(screen).to_csv(out(cfg, "S19_diet_screen.csv"), index=False)
pd.DataFrame(prof).to_csv(out(cfg, "S19_diet_profile.csv"), index=False)
print("sensitivity analyses complete")
