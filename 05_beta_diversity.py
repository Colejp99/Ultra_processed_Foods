"""Step 5: community structure (PERMANOVA, PERMDISP, pairwise tests, PCoA) for each site.

Distances: Bray-Curtis (mean of 100 rarefactions) and robust Aitchison (unrarefied counts).
Models (vegan::adonis2, 9,999 permutations):
  Quartile (unadjusted); High vs Low (unadjusted); Quartile | age, sex (marginal);
  UPF % per 10 pp | age, sex (marginal, M1); + BMI (M3); excluding BMI > 40; + sequencing run;
  first run only; Aitchison + log read depth.
PERMDISP for quartiles and high/low; Holm-adjusted pairwise quartile PERMANOVA.

Outputs: results/S7_beta.csv, S7_beta_pairwise.csv, S7_permdisp.csv, data/processed/{site}_{dist}_pcoa.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from skbio import DistanceMatrix
from skbio.stats.ordination import pcoa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf.config import load_config, out, processed  # noqa: E402
from upf.data import analytic, read_participants  # noqa: E402
from upf.rbridge import run_dispersion_pairwise, run_permanova  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
d0 = analytic(read_participants(cfg), "primary")
perm, seed = cfg["permutations_permanova"], cfg["seed"]

beta, pairs, disp = [], [], []
for site in cfg["sites"]:
    run_col = cfg["columns"].get(f"run_{site}")
    counts = pd.read_csv(processed(cfg, f"{site}_counts.csv"), index_col=0)
    meta = d0[["upf10", "age", "female", "BMI", "Q", "HL", "bmi_gt40"]].copy()
    meta["log_depth"] = np.log(counts.sum(axis=1)).reindex(meta.index)
    has_run = run_col in d0 and d0[run_col].nunique() > 1
    if has_run:
        meta["run"] = d0[run_col].astype("Int64").astype(str)
    for dist in ["braycurtis", "aitchison"]:
        D = pd.read_csv(processed(cfg, f"{site}_{dist}.csv"), index_col=0)
        ids = [i for i in D.index if i in meta.index]
        D = D.loc[ids, ids]
        noflag = [i for i in ids if not bool(meta.loc[i, "bmi_gt40"])]
        models = [
            dict(name="Quartile (unadjusted)", formula="~ Q", by="terms", subset=None),
            dict(name="High vs Low (unadjusted)", formula="~ HL", by="terms", subset=None),
            dict(name="Quartile | age, sex", formula="~ age + female + Q", by="margin", subset=None),
            dict(name="UPF% | age, sex (M1)", formula="~ age + female + upf10", by="margin", subset=None),
            dict(name="UPF% | age, sex, BMI (M3)", formula="~ age + female + BMI + upf10", by="margin", subset=None),
            dict(name="UPF% | age, sex; excl. flagged", formula="~ age + female + upf10", by="margin", subset=noflag),
        ]
        if has_run:
            run1 = [i for i in ids if meta.loc[i, "run"] == "1"]
            models += [dict(name="UPF% | age, sex, run", formula="~ age + female + run + upf10", by="margin", subset=None),
                       dict(name="UPF% | age, sex; run 1 only", formula="~ age + female + upf10", by="margin", subset=run1)]
        if dist == "aitchison":
            models.append(dict(name="UPF% | age, sex, log depth", formula="~ age + female + log_depth + upf10",
                               by="margin", subset=None))
        r = run_permanova(models, D, meta, perm, seed)
        r.insert(0, "distance", dist)
        r.insert(0, "site", site)
        beta.append(r)
        for grp in ["Q", "HL"]:
            dd, pp = run_dispersion_pairwise(D, meta, grp, perm, seed)
            dd.insert(0, "distance", dist)
            dd.insert(0, "site", site)
            disp.append(dd)
            if grp == "Q":
                pp.insert(0, "distance", dist)
                pp.insert(0, "site", site)
                pairs.append(pp)
        ord_ = pcoa(DistanceMatrix(D.values, ids=ids))
        coords = ord_.samples.iloc[:, :2].copy()
        coords.columns = ["PC1", "PC2"]
        coords.attrs = {}
        coords["PC1_pct"] = 100 * ord_.proportion_explained.iloc[0]
        coords["PC2_pct"] = 100 * ord_.proportion_explained.iloc[1]
        coords.join(meta[["Q", "HL", "upf10"]]).to_csv(processed(cfg, f"{site}_{dist}_pcoa.csv"))

beta = pd.concat(beta)
beta.to_csv(out(cfg, "S7_beta.csv"), index=False)
pd.concat(pairs).to_csv(out(cfg, "S7_beta_pairwise.csv"), index=False)
pd.concat(disp).to_csv(out(cfg, "S7_permdisp.csv"), index=False)
print(beta.loc[beta.term == "upf10", ["site", "distance", "model", "n", "R2", "F", "p"]].to_string(index=False))
