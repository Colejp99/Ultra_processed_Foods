"""Step 7: untargeted fecal metabolome.

Input
  feature_table.csv : one row per injection; columns sample_id, sample_type (sample, QC,
                      matrix_blank, solvent_blank) and one column per feature (peak area)
  feature_annotation.csv : feature, name (blank if unannotated), mz, rt, annotation_level

Preprocessing (Methods, "Metabolomics")
  1. blank filter: median intensity in study samples >= blank_fold (3; 5 in sensitivity) x the larger
     of the matrix-blank and solvent-blank signals
  2. detection in >= 50% of study samples
  3. total-ion-current normalization, then probabilistic quotient normalization (median reference)
  4. half-minimum imputation per feature, log2 transformation, autoscaling (unit variance)

Analyses (n = participants in the primary sample with a fecal metabolome)
  * PCA: variance explained, PC1-PC3 vs UPF %
  * per-feature Spearman with UPF %, and OLS (HC3) per 10 pp adjusted for age and sex;
    BH across all retained features and across annotated features only
  * marginal PERMANOVA (Euclidean, 4,999 permutations): each factor adjusted for age and sex
    (age and sex themselves unadjusted) (S12), and each alpha index adjusted for age and sex (S13)
  * Mantel (Spearman) and PROTEST (5 PCoA axes) between the metabolome and each microbial
    distance matrix (S13)
  * sensitivity: 5x blank filter

Outputs: data/processed/metabolome_autoscaled.csv, results/S11_metab_features_UPF.csv,
         S12_metab_PERMANOVA.csv, S13_metab_microbiome.csv, S11_metab_pca.csv, S11_metab_blank5x.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf.config import load_config, out, processed  # noqa: E402
from upf.data import analytic, read_participants  # noqa: E402
from upf.rbridge import mantel_protest, run_permanova  # noqa: E402
from upf.stats import bh, ols_hc3  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
mcfg = cfg["metabolome"]
d0 = analytic(read_participants(cfg), "primary")


def preprocess(raw: pd.DataFrame, blank_fold: float) -> pd.DataFrame:
    st = raw[mcfg["sample_type_column"]].str.lower()
    feats = raw.drop(columns=["sample_id", mcfg["sample_type_column"]]).astype(float).fillna(0)
    smp = feats.loc[st == "sample"]
    smp.index = raw.loc[st == "sample", "sample_id"].values
    blank = pd.concat([feats.loc[st == b].mean() for b in ["matrix_blank", "solvent_blank"]
                       if (st == b).any()], axis=1)
    blank_max = blank.max(axis=1) if blank.shape[1] else pd.Series(0.0, index=feats.columns)
    keep = smp.median() >= blank_fold * blank_max
    keep &= (smp > 0).mean() >= mcfg["min_detection"]
    x = smp.loc[:, keep]
    x = x.div(x.sum(axis=1), axis=0) * x.sum(axis=1).median()        # TIC
    ref = x.replace(0, np.nan).median()
    quot = x.replace(0, np.nan).div(ref, axis=1).median(axis=1)       # PQN
    x = x.div(quot, axis=0)
    half_min = x.replace(0, np.nan).min() / 2
    x = x.mask(x <= 0).fillna(half_min)
    x = np.log2(x)
    return (x - x.mean()) / x.std(ddof=1)


raw = pd.read_csv(cfg["paths"]["metabolome"])
ann = pd.read_csv(cfg["paths"]["metabolome_annotation"]).set_index("feature")
ann.index = ann.index.astype(str)
X = preprocess(raw, mcfg["blank_fold"])
X.columns = X.columns.astype(str)
X = X.loc[X.index.intersection(d0.index)]
X.to_csv(processed(cfg, "metabolome_autoscaled.csv"))
d = d0.loc[X.index]
print(f"metabolome: {X.shape[0]} participants, {X.shape[1]} features retained")

# ---------------------------------------------------------------- PCA
U, S, Vt = np.linalg.svd(X.values - X.values.mean(0), full_matrices=False)
ve = S ** 2 / np.sum(S ** 2)
scores = pd.DataFrame(U[:, :5] * S[:5], index=X.index, columns=[f"PC{i}" for i in range(1, 6)])
pca = []
for i in range(3):
    rho, p = stats.spearmanr(scores.iloc[:, i], d["upf"])
    pca.append(dict(pc=f"PC{i + 1}", var_explained=ve[i], rho_upf=rho, p=p))
pd.DataFrame(pca).to_csv(out(cfg, "S11_metab_pca.csv"), index=False)
scores.to_csv(out(cfg, "S11_metab_pca_scores.csv"))

# ---------------------------------------------------------------- per-feature associations
rows = []
dd = d[["upf10", "age", "female"]].copy()
for f in X.columns:
    rho, p = stats.spearmanr(X[f], d["upf"])
    dd["y"] = X[f]
    m = ols_hc3(dd, "y", ["upf10", "age", "female"], "upf10")
    rows.append(dict(feature=f, rho=rho, p=p, b_adj=m["b"], p_adj=m["p"]))
feat = pd.DataFrame(rows).set_index("feature").join(ann, how="left")
feat["q"] = bh(feat["p"])
feat["q_adj"] = bh(feat["p_adj"])
annotated = feat["name"].notna() if "name" in feat else pd.Series(False, index=feat.index)
feat.loc[annotated, "q_annotated"] = bh(feat.loc[annotated, "p"])
feat.sort_values("p").to_csv(out(cfg, "S11_metab_features_UPF.csv"))
print(f"  features q < 0.05: {(feat['q'] < 0.05).sum()} (all), "
      f"{(feat['q_annotated'] < 0.05).sum()} (annotated, n = {annotated.sum()})")

# ---------------------------------------------------------------- PERMANOVA (Euclidean)
D = pd.DataFrame(squareform(pdist(X.values)), index=X.index, columns=X.index)
alpha = pd.read_csv(processed(cfg, "gut16S_alpha.csv"), index_col=0)
meta = d[["age", "female", "BMI", "upf", "upf10", "Q", "HL", "Added sugars (%E)", "Fiber", "HEI-2020",
          "energy"]].copy()
meta.columns = ["age", "female", "BMI", "upf", "upf10", "Q", "HL", "added_sugars", "fiber", "hei", "energy"]
meta["gut_shannon"] = alpha["shannon"].reindex(meta.index)
labels = {"age": "Age", "female": "Sex", "BMI": "BMI", "gut_shannon": "Gut bacterial Shannon",
          "upf": "UPF%", "Q": "UPF quartile (3 df)", "HL": "High vs Low", "added_sugars": "Added sugars",
          "fiber": "Fiber", "hei": "HEI-2020", "energy": "Energy"}
perm = cfg["permutations_metabolome"]
models = [dict(name=k, formula=f"~ {k}" if k in ("age", "female") else f"~ age + female + {k}",
               by="margin", subset=None) for k in labels]
res = run_permanova(models, D, meta, perm, cfg["seed"])
res = res[res["term"] == res["model"]].copy()
res["factor"] = res["model"].map(labels)
res["adjustment"] = np.where(res["model"].isin(["age", "female"]), "unadjusted", "age, sex")
res[["factor", "adjustment", "R2", "F", "p", "n"]].to_csv(out(cfg, "S12_metab_PERMANOVA.csv"), index=False)

# ---------------------------------------------------------------- metabolome vs microbiome
mm = []
for site in cfg["sites"]:
    if not site.startswith("gut") and not site.startswith("oral"):
        continue
    a = pd.read_csv(processed(cfg, f"{site}_alpha.csv"), index_col=0)
    idx = ["shannon", "chao1", "faith_pd"] if site.endswith("16S") else ["shannon", "chao1"]
    if site.startswith("gut"):
        m2 = meta.join(a[idx], how="left")
        r = run_permanova([dict(name=i, formula=f"~ age + female + {i}", by="margin", subset=None) for i in idx],
                          D, m2, perm, cfg["seed"])
        for _, row in r[r["term"] == r["model"]].iterrows():
            mm.append(dict(test="PERMANOVA metabolome ~ alpha | age, sex", site=site, measure=row["model"],
                           n=row["n"], stat=row["R2"], p=row["p"]))
    for dist in ["Aitchison", "BrayCurtis"]:
        f = processed(cfg, f"{site}_{dist.lower()}.csv")
        M = pd.read_csv(f, index_col=0)
        r = mantel_protest(D, M, perm, cfg["seed"])
        mm.append(dict(test="Mantel (Spearman)", site=site, measure=dist, n=r["n"], stat=r["mantel_r"], p=r["mantel_p"]))
        mm.append(dict(test="Procrustes (PROTEST, 5 PCoA axes)", site=site, measure=dist, n=r["n"],
                       stat=r["protest_r"], p=r["protest_p"]))
pd.DataFrame(mm).to_csv(out(cfg, "S13_metab_microbiome.csv"), index=False)

# ---------------------------------------------------------------- sensitivity: 5x blank filter
X5 = preprocess(raw, mcfg["blank_fold_sensitivity"])
X5 = X5.loc[X5.index.intersection(d0.index)]
p5 = [stats.spearmanr(X5[f], d0.loc[X5.index, "upf"]).pvalue for f in X5.columns]
pd.DataFrame([dict(blank_fold=mcfg["blank_fold_sensitivity"], n=len(X5), features=X5.shape[1],
                   n_q05=int((bh(p5) < 0.05).sum()), min_q=float(np.nanmin(bh(p5))))]).to_csv(
    out(cfg, "S11_metab_blank5x.csv"), index=False)
print("metabolome complete")
