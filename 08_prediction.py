"""Step 8: can each omic block predict UPF intake? (repeated nested cross-validation)

Feature blocks (participants with complete data for the block):
  Diet (positive control): the 30 dietary variables
  Gut bacteria / Oral bacteria: CLR genera present in >= 20% of samples plus a residual 'Other' category
  Gut fungi / Oral fungi: CLR ASVs present in >= 10% of samples
  Fecal metabolome: autoscaled features (step 7)
  All microbiota: the four microbial blocks concatenated
  Metabolome + gut microbiota: metabolome + gut bacteria + gut fungi

Targets: UPF % of energy (regression) and high vs low intake (classification).
Models:
  ridge regression / ridge classifier (AUC from the decision function), penalty tuned by inner
  5-fold CV over alpha = logspace(-3, 4, 29); imputation and standardization inside the pipeline
  random forest classifier (200 trees)
  elastic net (sensitivity; l1_ratio in {0.1, 0.5, 0.9}, inner 5-fold CV)
Outer loop: 5-fold (stratified for classification) x 10 repeats; out-of-fold predictions give
  Q2 = 1 - PRESS / TSS, Spearman rho (predicted, observed) and AUC, averaged over repeats.
Significance: the whole pipeline (inner tuning included) is rerun on permuted outcomes
  (200 permutations; 100 for random forest); P = (1 + #null >= observed) / (1 + n_perm).

Outputs: results/S14_prediction.csv, results/S14_prediction_enet.csv
"""
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNetCV, RidgeClassifierCV, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf import microbiome as mb  # noqa: E402
from upf.config import load_config, out, processed  # noqa: E402
from upf.data import analytic, read_participants  # noqa: E402

warnings.filterwarnings("ignore")
cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
P = cfg["prediction"]
lo, hi, k = P["ridge_alphas_log10"]
ALPHAS = np.logspace(lo, hi, k)
N_JOBS = int(os.environ.get("UPF_N_JOBS", "-1"))
d0 = analytic(read_participants(cfg), "primary")

# ---------------------------------------------------------------- blocks
def clr_block(site, prev):
    bacteria = site.endswith("16S")
    f = processed(cfg, f"{site}_genus_counts.csv") if bacteria else processed(cfg, f"{site}_counts.csv")
    c = pd.read_csv(f, index_col=0)
    c = c.loc[c.index.intersection(d0.index)]
    c = c.loc[c.sum(axis=1) > 0]
    x = mb.clr(mb.prevalence_filter(c, prev, other=bacteria))
    return x.add_prefix(f"{site}:")


blocks = {"Diet (positive control)": d0[list(cfg["diet"].keys())]}
for site, name in [("gut16S", "Gut bacteria"), ("oral16S", "Oral bacteria")]:
    blocks[name] = clr_block(site, cfg["pred_prevalence_bacteria"])
for site, name in [("gutITS", "Gut fungi"), ("oralITS", "Oral fungi")]:
    blocks[name] = clr_block(site, cfg["pred_prevalence_fungi"])
met = processed(cfg, "metabolome_autoscaled.csv")
if met.exists():
    blocks["Fecal metabolome"] = pd.read_csv(met, index_col=0).add_prefix("met:")
blocks["All microbiota"] = pd.concat([blocks[b] for b in ["Gut bacteria", "Oral bacteria", "Gut fungi",
                                                          "Oral fungi"]], axis=1, join="inner")
if "Fecal metabolome" in blocks:
    blocks["Metabolome + gut microbiota"] = pd.concat(
        [blocks["Fecal metabolome"], blocks["Gut bacteria"], blocks["Gut fungi"]], axis=1, join="inner")


# ---------------------------------------------------------------- pipeline
def ridge():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         RidgeCV(alphas=ALPHAS, cv=KFold(5)))


def ridge_clf():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         RidgeClassifierCV(alphas=ALPHAS, cv=StratifiedKFold(5)))


def enet(seed):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=KFold(5, shuffle=True, random_state=seed),
                                      max_iter=20000))


def rf(seed):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=P["rf_trees"], random_state=seed))


def oof(X, y, make, classify, seed):
    """Out-of-fold predictions for one repeat."""
    cv = (StratifiedKFold if classify else KFold)(P["outer_folds"], shuffle=True, random_state=seed)
    pred = np.empty(len(y))
    for tr, te in cv.split(X, y):
        m = make().fit(X[tr], y[tr])
        if not classify:
            pred[te] = m.predict(X[te])
        elif hasattr(m, "predict_proba"):
            pred[te] = m.predict_proba(X[te])[:, 1]
        else:
            pred[te] = m.decision_function(X[te])
    return pred


def score_regression(X, y, make, seed0):
    q2, rho = [], []
    for r in range(P["repeats"]):
        p = oof(X, y, make, False, seed0 + r)
        q2.append(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
        rho.append(stats.spearmanr(p, y)[0])
    return float(np.mean(q2)), float(np.mean(rho))


def score_auc(X, y, make, seed0):
    return float(np.mean([roc_auc_score(y, oof(X, y, make, True, seed0 + r)) for r in range(P["repeats"])]))


def perm_p(obs, null):
    null = np.asarray(null)
    return (1 + np.sum(null >= obs)) / (1 + len(null)), float(np.quantile(null, 0.95))


rows, erows = [], []
seed = cfg["seed"]
for b, (name, Xdf) in enumerate(blocks.items()):
    ids = Xdf.dropna(how="all").index.intersection(d0.index)
    Xdf = Xdf.loc[ids]
    X = Xdf.values.astype(float)
    y = d0.loc[ids, "upf"].values.astype(float)
    yb = (d0.loc[ids, "HL"] == "High").astype(int).values
    rng = np.random.default_rng(seed + 1000 * (b + 1))
    perms = [rng.permutation(len(y)) for _ in range(P["permutations"])]

    q2, rho = score_regression(X, y, ridge, seed)
    auc = score_auc(X, yb, ridge_clf, seed)
    auc_rf = score_auc(X, yb, lambda: rf(seed), seed)
    null_q2 = Parallel(n_jobs=N_JOBS)(delayed(lambda pi: score_regression(X, y[pi], ridge, seed)[0])(pi) for pi in perms)
    null_auc = Parallel(n_jobs=N_JOBS)(delayed(lambda pi: score_auc(X, yb[pi], ridge_clf, seed))(pi) for pi in perms)
    null_rf = Parallel(n_jobs=N_JOBS)(delayed(lambda pi: score_auc(X, yb[pi], lambda: rf(seed), seed))(pi)
                                      for pi in perms[:P["permutations_rf"]])
    p_q2, n95_q2 = perm_p(q2, null_q2)
    p_auc, n95_auc = perm_p(auc, null_auc)
    p_rf, _ = perm_p(auc_rf, null_rf)
    rows.append(dict(block=name, n=len(ids), features=X.shape[1], Q2=q2, rho=rho, AUC_ridge=auc, AUC_rf=auc_rf,
                     p_Q2=p_q2, p_AUC=p_auc, p_AUC_rf=p_rf, null95_Q2=n95_q2, null95_AUC=n95_auc,
                     n_perm=len(null_q2), n_perm_rf=len(null_rf)))
    print(f"{name}: n = {len(ids)}, {X.shape[1]} features, Q2 = {q2:.2f} (P = {p_q2:.3f}), "
          f"AUC = {auc:.2f} (P = {p_auc:.3f}), RF AUC = {auc_rf:.2f} (P = {p_rf:.3f})")

    q2e, rhoe = score_regression(X, y, lambda: enet(seed), seed)
    erows.append(dict(block=name, n=len(ids), features=X.shape[1], Q2_enet=q2e, rho_enet=rhoe))

pd.DataFrame(rows).to_csv(out(cfg, "S14_prediction.csv"), index=False)
pd.DataFrame(erows).to_csv(out(cfg, "S14_prediction_enet.csv"), index=False)
print("prediction complete")
