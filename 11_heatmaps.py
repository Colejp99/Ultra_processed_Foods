"""Step 11: host-variable x feature Spearman correlation heatmaps (Fig. 6 / Supplementary Table 17).

Rows: 17 host variables (config heatmap_host_variables).
Blocks:
  Alpha diversity : 10 indices (step 3)
  Gut genera      : CLR gut bacterial genera, prevalence >= 20%
  Oral genera     : CLR oral bacterial genera, prevalence >= 20%
  Metabolites     : annotated metabolome features (step 7)
Spearman rho; BH within each block x host variable (one family per heatmap row).

Outputs: results/S17_heatmap_corr.csv, S17_heatmap_features.csv, S17_diet_variables.csv
"""
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from upf import microbiome as mb  # noqa: E402
from upf.config import load_config, out, processed  # noqa: E402
from upf.data import analytic, read_participants  # noqa: E402
from upf.stats import bh  # noqa: E402

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
d0 = analytic(read_participants(cfg), "primary")
host = cfg["heatmap_host_variables"]
LAB = {"gut16S": "Gut bacteria", "oral16S": "Oral bacteria", "gutITS": "Gut fungi", "oralITS": "Oral fungi"}
NAMES = {"shannon": "Shannon", "chao1": "Chao1", "faith_pd": "Faith's PD"}

blocks, feats = {}, []
alpha = []
for site, lab in LAB.items():
    a = pd.read_csv(processed(cfg, f"{site}_alpha.csv"), index_col=0)
    for ix, nm in NAMES.items():
        if ix in a:
            alpha.append(a[ix].rename(f"{lab} {nm}"))
            feats.append(dict(feature=f"{lab} {nm}", block="Alpha diversity", group=lab))
blocks["Alpha diversity"] = pd.concat(alpha, axis=1)

for site, block in [("gut16S", "Gut genera"), ("oral16S", "Oral genera")]:
    c = pd.read_csv(processed(cfg, f"{site}_genus_counts.csv"), index_col=0)
    c = c.loc[c.index.intersection(d0.index)]
    keep = (c > 0).mean() >= cfg["pred_prevalence_bacteria"]
    blocks[block] = mb.clr(c.loc[:, keep])
    lin = pd.read_csv(processed(cfg, f"{site}_genus_lineage.csv"), index_col=0)
    ra = mb.relative_abundance(c)
    for g in blocks[block].columns:
        feats.append(dict(feature=g, block=block, group=LAB[site],
                          phylum=lin["Phylum"].get(g) if "Phylum" in lin else None,
                          meanRA=ra[g].mean(), prev=(c[g] > 0).mean()))

met = processed(cfg, "metabolome_autoscaled.csv")
if met.exists():
    X = pd.read_csv(met, index_col=0)
    ann = pd.read_csv(cfg["paths"]["metabolome_annotation"])
    ann["feature"] = ann["feature"].astype(str)
    named = ann.dropna(subset=["name"]).set_index("feature")["name"]
    cols = [f for f in X.columns if f in named.index]
    blocks["Metabolites"] = X[cols].rename(columns=named.to_dict())
    feats += [dict(feature=named[f], block="Metabolites", group="Fecal metabolome") for f in cols]

rows = []
for block, B in blocks.items():
    for v in host:
        res = []
        for f in B.columns:
            dd = pd.concat([B[f], d0[v]], axis=1, join="inner").dropna()
            if len(dd) < 5:
                continue
            rho, p = stats.spearmanr(dd.iloc[:, 0], dd.iloc[:, 1])
            res.append(dict(feature=f, rho=rho, p=p, n=len(dd)))
        res = pd.DataFrame(res)
        res["q"] = bh(res["p"])
        rows.append(res.assign(var=v, block=block))
corr = pd.concat(rows)
corr.to_csv(out(cfg, "S17_heatmap_corr.csv"), index=False)
pd.DataFrame(feats).to_csv(out(cfg, "S17_heatmap_features.csv"), index=False)
pd.Series(list(cfg["diet"].keys())).to_csv(out(cfg, "S17_diet_variables.csv"), index=False)
print(corr.groupby(["block", "var"])["q"].apply(lambda q: (q < 0.05).sum()).unstack(0).fillna(0).astype(int))
print("heatmaps complete")
