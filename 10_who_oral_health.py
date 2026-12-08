"""Step 10: WHO oral-health composite score (WHO_ORAL; Petersen et al. 2013, as scored by Erdrich et al. 2025).

The missing code (999) is recoded to missing. The score direction is taken from the scoring
instrument (convergent correlations should be checked before interpretation).

Families (BH within family; correlations: Pearson if both Shapiro-Wilk P > 0.05, else Spearman;
OLS with HC3 SEs, standardized beta = SD of the outcome per SD of the score, adjusted for age and sex):
  Diet   : UPF %, added sugars, total sugars, carbohydrate, fiber density, fruits, HEI-2020, energy
  Host   : BMI, body fat %, HbA1c, GSRS total, GDST-25, GAD-7, PSS, PSQI, MET-min/wk
  Alpha  : 10 alpha-diversity indices
  Oral genera: 18 a priori genera (CLR on the full genus table) and the periodontal:health log-ratio
Sensitivity: drop the lowest score; adjust for PSS and GAD-7; HEI adjusted for UPF %;
added sugars adjusted for energy.
Community: marginal PERMANOVA for the score (per SD) after age and sex (+ added sugars; + UPF);
dispersion by score tertile; ANCOM-BC2 (R/ancombc2.R, z_only) and MaAsLin2 of all oral genera on the score per SD.

Outputs: results/S23_WHO_oral_health*.csv
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf import microbiome as mb  # noqa: E402
from upf.config import REPO, load_config, out, processed  # noqa: E402
from upf.data import analytic, read_participants  # noqa: E402
from upf.rbridge import run_dispersion_pairwise, run_permanova  # noqa: E402
from upf.stats import bh, correlate, ols_hc3, zscore  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
d0 = analytic(read_participants(cfg), "primary")
d = d0.loc[d0["WHO oral health"].notna()].copy()
d["who"] = d["WHO oral health"].astype(float)
d["who_z"] = zscore(d["who"])
print(f"WHO oral health: n = {len(d)} of {len(d0)}; median {d['who'].median():.1f} "
      f"(IQR {d['who'].quantile(.25):.1f}, {d['who'].quantile(.75):.1f})")

FAM = {
    "Diet": ["UPF%", "Added sugars (%E)", "Total sugars (g/1000 kcal)", "Carbohydrate (%E)", "Fiber", "Fruits",
             "HEI-2020", "Energy (kcal/d)"],
    "Host": ["BMI", "Body fat %", "HbA1c", "GSRS total", "GDST-25", "GAD-7", "PSS", "PSQI", "MET-min/wk"],
}
alpha_labels = {"gut16S": "Gut bacteria", "oral16S": "Oral bacteria", "gutITS": "Gut fungi", "oralITS": "Oral fungi"}
alpha_cols = []
for site, lab in alpha_labels.items():
    a = pd.read_csv(processed(cfg, f"{site}_alpha.csv"), index_col=0)
    for ix, nm in [("shannon", "Shannon"), ("chao1", "Chao1"), ("faith_pd", "Faith PD")]:
        if ix in a:
            d[f"{lab} {nm}"] = a[ix].reindex(d.index)
            alpha_cols.append(f"{lab} {nm}")
FAM["Alpha"] = alpha_cols

oc = pd.read_csv(processed(cfg, "oral16S_genus_counts.csv"), index_col=0)
oc = oc.loc[oc.index.intersection(d.index)]
oclr = mb.clr(oc)
ap = cfg["oral_apriori_genera"]
genera = [g for grp in ["caries", "periodontal", "health"] for g in ap[grp] if g in oclr]
for g in genera:
    d[f"{g} (CLR)"] = oclr[g].reindex(d.index)
peri = [g for g in ap["periodontal"] if g in oclr]
health = [g for g in ap["health"] if g in oclr]
d["Periodontal:health log-ratio"] = (oclr[peri].mean(axis=1) - oclr[health].mean(axis=1)).reindex(d.index)
FAM["Oral genera"] = [f"{g} (CLR)" for g in genera] + ["Periodontal:health log-ratio"]

rows = []
for fam, vars_ in FAM.items():
    block = []
    for v in vars_:
        c = correlate(d["who"], d[v])
        dd = d[["who_z", "age", "female"]].assign(y=zscore(d[v]))
        o = ols_hc3(dd, "y", ["who_z", "age", "female"], "who_z")
        block.append(dict(family=fam, variable=v, n=c["n"], method=c["method"], rho_or_r=c["r"], p=c["p"],
                          beta_SD_per_SD_adj_age_sex=o["b"], beta_95CI_low=o["lo"], beta_95CI_high=o["hi"],
                          p_beta=o["p"]))
    block = pd.DataFrame(block)
    block["q_BH_within_family"] = bh(block["p"])
    block["q_beta"] = bh(block["p_beta"])
    rows.append(block)
pd.concat(rows).to_csv(out(cfg, "S23_WHO_oral_health.csv"), index=False)

# ---------------------------------------------------------------- sensitivity analyses
sens = []
low = d["who"].idxmin()
dl = d.drop(index=low)
for v in ["Added sugars (%E)", "HEI-2020", "Body fat %", "GSRS total", "GDST-25", "GAD-7", "PSS", "PSQI",
          "Fruits", "Fiber", "UPF%"]:
    c = correlate(dl["who"], dl[v])
    sens.append(dict(analysis=f"drop lowest score (n={len(dl)})", variable=v, est=c["r"], p=c["p"], n=c["n"]))


def adj(v, extra, label):
    dd = d[["who_z", "age", "female"] + extra].copy()
    dd["y"] = zscore(d[v])
    o = ols_hc3(dd, "y", ["who_z", "age", "female"] + extra, "who_z")
    sens.append(dict(analysis=label, variable=v, est=o["b"], lo=o["lo"], hi=o["hi"], p=o["p"], n=o["n"]))


d["pss_"], d["gad_"], d["upf_"], d["energy_"] = d["PSS"], d["GAD-7"], d["upf"], d["energy"]
for v in ["GSRS total", "GDST-25", "PSQI", "HEI-2020", "Body fat %", "Added sugars (%E)"]:
    adj(v, ["pss_", "gad_"], "adjusted age, sex, PSS, GAD-7")
adj("HEI-2020", ["upf_"], "adjusted age, sex, UPF%")
adj("Added sugars (%E)", ["energy_"], "adjusted age, sex, energy")
pd.DataFrame(sens).to_csv(out(cfg, "S23_WHO_sensitivity.csv"), index=False)

# ---------------------------------------------------------------- community composition
meta = d[["age", "female", "who_z", "upf10"]].copy()
meta["addsug_z"] = zscore(d["Added sugars (%E)"])
meta["WHO_tertile"] = pd.qcut(d["who"].rank(method="first"), 3, labels=["T1", "T2", "T3"]).astype(str)
models = [dict(name="age + female + who_z", formula="~ age + female + who_z", by="margin", subset=None),
          dict(name="age + female + addsug_z + who_z", formula="~ age + female + addsug_z + who_z", by="margin",
               subset=None),
          dict(name="age + female + upf10 + who_z", formula="~ age + female + upf10 + who_z", by="margin",
               subset=None)]
perm = cfg["permutations_permanova"]
blocks = [(alpha_labels[s], s, dist) for s in ["oral16S", "gut16S", "oralITS", "gutITS"]
          for dist in ["BrayCurtis", "Aitchison"]]
res = []
for lab, site, dist in blocks:
    D = pd.read_csv(processed(cfg, f"{site}_{dist.lower()}.csv"), index_col=0)
    r = run_permanova(models, D, meta, perm, cfg["seed"])
    r = r[r["term"] == "who_z"]
    disp, _ = run_dispersion_pairwise(D, meta, "WHO_tertile", perm, cfg["seed"])
    for _, row in r.iterrows():
        res.append(dict(block=lab, distance=dist, model=row["model"], n=row["n"], R2=row["R2"], F=row["F"],
                        p=row["p"], disp_p_tertile=disp["p"].iloc[0] if row["model"].endswith("upf10 + who_z") else np.nan))
met = processed(cfg, "metabolome_autoscaled.csv")
if met.exists():
    from scipy.spatial.distance import pdist, squareform
    X = pd.read_csv(met, index_col=0)
    D = pd.DataFrame(squareform(pdist(X.values)), index=X.index, columns=X.index)
    r = run_permanova(models[:1], D, meta, cfg["permutations_metabolome"], cfg["seed"])
    for _, row in r[r["term"] == "who_z"].iterrows():
        res.append(dict(block="Fecal metabolome", distance="Euclidean", model=row["model"], n=row["n"],
                        R2=row["R2"], F=row["F"], p=row["p"]))
pd.DataFrame(res).to_csv(out(cfg, "S23_WHO_permanova.csv"), index=False)

# ---------------------------------------------------------------- ANCOM-BC2 (oral genera ~ score per SD)
ok = shutil.which("Rscript") and subprocess.run(
    ["Rscript", "-e", "q(status = as.integer(!requireNamespace('ANCOMBC', quietly = TRUE)))"]).returncode == 0
if ok:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        oc.T.to_csv(td / "counts.csv")
        meta[["age", "female", "who_z"]].to_csv(td / "meta.csv")
        subprocess.run(["Rscript", "--vanilla", str(REPO / "R" / "ancombc2.R"), td / "counts.csv", td / "meta.csv",
                        td / "who", str(cfg["da_prevalence"]), str(cfg["seed"]), "z_only"], check=True)
        r = pd.read_csv(td / "who_nutrient_who_z.csv")
        r[[c for c in r.columns if c == "taxon" or c.endswith("who_z")]].sort_values("p_who_z").to_csv(
            out(cfg, "S23_WHO_ancombc2.csv"), index=False)
        if subprocess.run(["Rscript", "-e", "q(status = as.integer(!requireNamespace('Maaslin2', quietly = TRUE)))"]
                          ).returncode == 0:
            (td / "ma").mkdir()
            meta[["age", "female", "who_z"]].to_csv(td / "meta.csv")
            subprocess.run(["Rscript", "--vanilla", str(REPO / "R" / "maaslin2.R"), td / "counts.csv", td / "meta.csv",
                            td / "ma", str(cfg["da_prevalence"])], check=True)
            pd.concat([pd.read_csv(f) for f in (td / "ma").glob("*_results.csv")]).to_csv(
                out(cfg, "S23_WHO_maaslin2.csv"), index=False)
else:
    print("ANCOMBC not installed: skipping the ANCOM-BC2 / MaAsLin2 part of the WHO analysis")
print("WHO oral-health analysis complete")
